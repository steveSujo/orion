use serde::{Serialize, Deserialize};
use crate::error::VdbError;
use crate::types::{
    Vector, QuantizedVector, DistanceMetric, Version, VectorEntry, VectorDelta,
    quantize_sq8, dequantize_sq8,
};
use crate::graph::{HnswGraph, HnswConfig};
use crate::crypto::{derive_key, encrypt_payload, decrypt_payload, compute_checksum};
use std::path::{Path, PathBuf};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write, ErrorKind};
use std::collections::{BTreeMap, HashMap};
use std::time::{SystemTime, UNIX_EPOCH};
use rand::RngCore;

pub type DatabaseError = VdbError;

pub trait Database {
    type Vector: Serialize + for<'de> Deserialize<'de>;

    /// Insert a vector into the database.
    fn insert(&mut self, id: u64, vector: Self::Vector) -> Result<(), DatabaseError>;

    /// Retrieve a vector by its ID.
    fn get(&self, id: u64) -> Result<Self::Vector, DatabaseError>;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompactionPolicy {
    /// Trigger compact() when `.vdb.delta` reaches this many frames.
    pub max_delta_frames: usize,
    /// Trigger compact() when `.vdb.delta` reaches this size in bytes.
    pub max_delta_bytes: u64,
    /// Trigger compact() when tombstones exceed this fraction of total entries,
    /// provided `min_tombstones_for_ratio` is also met.
    pub max_tombstone_ratio: f32,
    /// Prevents tiny databases from thrashing on ratio alone.
    pub min_tombstones_for_ratio: usize,
    /// Minimum age (ms) before a tombstone can be dropped during compact().
    pub tombstone_ttl_ms: u64,
    /// Hard cap on retained tombstones. Prunes oldest first when exceeded.
    pub max_retained_tombstones: Option<usize>,
}

impl CompactionPolicy {
    pub fn multi_device() -> Self {
        Self {
            max_delta_frames: 1_000,
            max_delta_bytes: 4 * 1024 * 1024,
            max_tombstone_ratio: 0.20,
            min_tombstones_for_ratio: 100,
            tombstone_ttl_ms: 864_000_000, // 10 days
            max_retained_tombstones: Some(50_000),
        }
    }

    pub fn local_only() -> Self {
        Self {
            max_delta_frames: 1_000,
            max_delta_bytes: 4 * 1024 * 1024,
            max_tombstone_ratio: 0.20,
            min_tombstones_for_ratio: 100,
            tombstone_ttl_ms: 0,
            max_retained_tombstones: Some(0),
        }
    }
}

impl Default for CompactionPolicy {
    fn default() -> Self {
        Self::multi_device()
    }
}

#[derive(Serialize, Deserialize)]
struct DatabasePayload {
    graph: HnswGraph,
    #[serde(default)]
    node_id: u64,
    #[serde(default)]
    entries: Option<HashMap<u64, VectorEntry>>,
}

pub struct VectorDatabase {
    path: PathBuf,
    delta_path: PathBuf,
    key: Option<[u8; 32]>,
    salt: [u8; 32],
    graph: HnswGraph,
    metric: DistanceMetric,
    node_id: u64,
    last_version: Version,
    entries: HashMap<u64, VectorEntry>,
    delta_frames: usize,
    delta_bytes: u64,
    policy: CompactionPolicy,
    auto_compact: bool,
}

pub struct Transaction<'a> {
    db: &'a mut VectorDatabase,
    staged_ops: HashMap<u64, Option<Vector>>,
    committed: bool,
}

impl<'a> Transaction<'a> {
    pub fn insert(&mut self, id: u64, vector: Vector) -> Result<(), VdbError> {
        let live_in_db = self.db.entries.get(&id).is_some_and(|e| e.value.is_some());
        if live_in_db || matches!(self.staged_ops.get(&id), Some(Some(_))) {
            return Err(VdbError::DuplicateId(id));
        }
        self.staged_ops.insert(id, Some(vector));
        Ok(())
    }

    pub fn upsert(&mut self, id: u64, vector: Vector) -> Result<(), VdbError> {
        self.staged_ops.insert(id, Some(vector));
        Ok(())
    }

    pub fn delete(&mut self, id: u64) -> Result<(), VdbError> {
        self.staged_ops.insert(id, None);
        Ok(())
    }

    pub fn commit(mut self) -> Result<(), VdbError> {
        let ops = std::mem::take(&mut self.staged_ops);
        let mut frames = Vec::with_capacity(ops.len());
        for (id, maybe_vec) in ops {
            let version = self.db.next_version();
            match maybe_vec {
                Some(vector) => {
                    let qv = quantize_sq8(&vector.data);
                    let dequantized = dequantize_sq8(&qv);
                    self.db.graph.upsert(id, dequantized, self.db.metric)?;
                    self.db.entries.insert(id, VectorEntry { version, value: Some(qv.clone()) });
                    frames.push((id, version, Some(qv)));
                }
                None => {
                    self.db.entries.insert(id, VectorEntry { version, value: None });
                    frames.push((id, version, None));
                }
            }
        }
        self.db.append_delta_frames(&frames)?;
        self.db.maybe_compact()?;
        self.committed = true;
        Ok(())
    }

    pub fn rollback(mut self) {
        self.staged_ops.clear();
        self.committed = true;
    }
}

impl<'a> Drop for Transaction<'a> {
    fn drop(&mut self) {
        if !self.committed {
            self.staged_ops.clear();
        }
    }
}

fn delta_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".delta");
    PathBuf::from(os)
}

fn temp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

fn current_time_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn generate_node_id() -> u64 {
    let mut bytes = [0u8; 8];
    rand::thread_rng().fill_bytes(&mut bytes);
    let id = u64::from_le_bytes(bytes);
    if id == 0 { 1 } else { id }
}

impl VectorDatabase {
    pub fn open(path: impl AsRef<Path>, key: Option<[u8; 32]>) -> Result<Self, VdbError> {
        Self::open_with_node_id(path, key, None)
    }

    pub fn open_with_node_id(
        path: impl AsRef<Path>,
        key: Option<[u8; 32]>,
        node_id: Option<u64>,
    ) -> Result<Self, VdbError> {
        let path = path.as_ref().to_path_buf();
        let delta_path = delta_path_for(&path);
        if !path.exists() {
            let resolved_node_id = node_id.unwrap_or_else(generate_node_id);
            let db = Self {
                path,
                delta_path,
                key,
                salt: [0u8; 32],
                graph: HnswGraph::new(HnswConfig::default()),
                metric: DistanceMetric::L2,
                node_id: resolved_node_id,
                last_version: Version { timestamp_ms: 0, counter: 0, node_id: resolved_node_id },
                entries: HashMap::new(),
                delta_frames: 0,
                delta_bytes: 0,
                policy: CompactionPolicy::default(),
                auto_compact: true,
            };
            db.flush()?;
            return Ok(db);
        }

        Self::validate_file_mmap(&path)?;

        let mut file = File::open(&path)
            .map_err(|e| VdbError::Io(e.to_string()))?;

        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)
            .map_err(|e| VdbError::Io(e.to_string()))?;
        if &magic != b"VDB_DATA" {
            return Err(VdbError::Serialization("Invalid magic bytes".to_string()));
        }

        let mut version_bytes = [0u8; 4];
        file.read_exact(&mut version_bytes)
            .map_err(|e| VdbError::Io(e.to_string()))?;
        let _version = u32::from_le_bytes(version_bytes);

        let mut salt = [0u8; 32];
        file.read_exact(&mut salt)
            .map_err(|e| VdbError::Io(e.to_string()))?;

        let mut checksum = [0u8; 32];
        file.read_exact(&mut checksum)
            .map_err(|e| VdbError::Io(e.to_string()))?;

        let mut encrypted_payload = Vec::new();
        file.read_to_end(&mut encrypted_payload)
            .map_err(|e| VdbError::Io(e.to_string()))?;

        let computed_checksum = compute_checksum(&encrypted_payload);
        if computed_checksum != checksum {
            return Err(VdbError::ChecksumMismatch {
                expected: format!("{:?}", checksum),
                found: format!("{:?}", computed_checksum),
            });
        }

        let decrypted_payload = if let Some(k) = key {
            decrypt_payload(&k, &encrypted_payload)?
        } else {
            encrypted_payload
        };

        let payload: DatabasePayload = serde_cbor::from_slice(&decrypted_payload)
            .map_err(|e| VdbError::Serialization(e.to_string()))?;

        let resolved_node_id = node_id.unwrap_or_else(|| {
            if payload.node_id == 0 { generate_node_id() } else { payload.node_id }
        });

        let entries = match payload.entries {
            Some(map) => map,
            None => {
                // Legacy v1 snapshot upgrade: synthesize deterministic zero-versions.
                payload.graph.nodes.iter().map(|(&id, node)| {
                    let entry = VectorEntry {
                        version: Version { timestamp_ms: 0, counter: 0, node_id: 0 },
                        value: Some(quantize_sq8(&node.vector)),
                    };
                    (id, entry)
                }).collect()
            }
        };

        let mut last_version = Version { timestamp_ms: 0, counter: 0, node_id: resolved_node_id };
        for entry in entries.values() {
            if (entry.version.timestamp_ms, entry.version.counter)
                > (last_version.timestamp_ms, last_version.counter)
            {
                last_version.timestamp_ms = entry.version.timestamp_ms;
                last_version.counter = entry.version.counter;
            }
        }

        let mut db = Self {
            path,
            delta_path,
            key,
            salt,
            graph: payload.graph,
            metric: DistanceMetric::L2,
            node_id: resolved_node_id,
            last_version,
            entries,
            delta_frames: 0,
            delta_bytes: 0,
            policy: CompactionPolicy::default(),
            auto_compact: true,
        };
        db.replay_delta_log()?;
        db.maybe_compact()?;
        Ok(db)
    }

    pub fn validate_file_mmap(path: &Path) -> Result<bool, VdbError> {
        let file = File::open(path).map_err(|e| VdbError::Io(e.to_string()))?;
        let metadata = file.metadata().map_err(|e| VdbError::Io(e.to_string()))?;
        if metadata.len() == 0 {
            return Ok(true);
        }
        let mmap = unsafe { memmap2::Mmap::map(&file) };
        match mmap {
            Ok(map) => {
                if map.len() < 8 {
                    return Err(VdbError::Serialization("File too short for header".to_string()));
                }
                if &map[0..8] != b"VDB_DATA" {
                    return Err(VdbError::Serialization("Invalid magic bytes in mmap".to_string()));
                }
                Ok(true)
            }
            Err(_) => Ok(false),
        }
    }

    pub fn set_compaction_policy(&mut self, policy: CompactionPolicy) {
        self.policy = policy;
    }

    pub fn set_auto_compact(&mut self, enabled: bool) {
        self.auto_compact = enabled;
    }

    pub fn node_id(&self) -> u64 {
        self.node_id
    }

    pub fn delta_stats(&self) -> (usize, u64) {
        (self.delta_frames, self.delta_bytes)
    }

    pub fn tombstone_count(&self) -> usize {
        self.entries.values().filter(|e| e.value.is_none()).count()
    }

    pub fn entries_len(&self) -> usize {
        self.entries.len()
    }

    pub fn begin(&mut self) -> Transaction<'_> {
        Transaction {
            db: self,
            staged_ops: HashMap::new(),
            committed: false,
        }
    }

    pub fn create_encrypted(path: impl AsRef<Path>, passphrase: &str) -> Result<Self, VdbError> {
        let mut salt = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut salt);
        let key = derive_key(passphrase.as_bytes(), &salt)?;
        let path = path.as_ref().to_path_buf();
        let delta_path = delta_path_for(&path);
        let node_id = generate_node_id();
        let db = Self {
            path,
            delta_path,
            key: Some(key),
            salt,
            graph: HnswGraph::new(HnswConfig::default()),
            metric: DistanceMetric::L2,
            node_id,
            last_version: Version { timestamp_ms: 0, counter: 0, node_id },
            entries: HashMap::new(),
            delta_frames: 0,
            delta_bytes: 0,
            policy: CompactionPolicy::default(),
            auto_compact: true,
        };
        db.flush()?;
        Ok(db)
    }

    pub fn open_encrypted(_path: impl AsRef<Path>, _passphrase: &str) -> Result<Self, VdbError> {
        todo!("TASK-M2-001")
    }

    pub fn open_with_metric(
        _path: impl AsRef<Path>,
        _key: Option<[u8; 32]>,
        _metric: DistanceMetric,
    ) -> Result<Self, VdbError> {
        todo!("TASK-M2-002")
    }

    fn next_version(&mut self) -> Version {
        let now_ms = current_time_ms();
        let (timestamp_ms, counter) = if now_ms > self.last_version.timestamp_ms {
            (now_ms, 0)
        } else {
            (self.last_version.timestamp_ms, self.last_version.counter + 1)
        };
        let v = Version {
            timestamp_ms,
            counter,
            node_id: self.node_id,
        };
        self.last_version = v;
        v
    }

    fn append_delta_frames(
        &mut self,
        frames: &[(u64, Version, Option<QuantizedVector>)],
    ) -> Result<(), VdbError> {
        if frames.is_empty() {
            return Ok(());
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.delta_path)
            .map_err(|e| VdbError::Io(e.to_string()))?;

        let mut added_bytes = 0u64;
        for frame in frames {
            let encoded = serde_cbor::to_vec(frame)
                .map_err(|e| VdbError::Serialization(e.to_string()))?;
            let payload = if let Some(k) = self.key {
                encrypt_payload(&k, &encoded)?
            } else {
                encoded
            };
            let len_bytes = (payload.len() as u32).to_le_bytes();
            file.write_all(&len_bytes)
                .map_err(|e| VdbError::Io(e.to_string()))?;
            file.write_all(&payload)
                .map_err(|e| VdbError::Io(e.to_string()))?;
            added_bytes += 4 + payload.len() as u64;
        }
        file.sync_all().map_err(|e| VdbError::Io(e.to_string()))?;
        self.delta_frames += frames.len();
        self.delta_bytes += added_bytes;
        Ok(())
    }

    fn replay_delta_log(&mut self) -> Result<(), VdbError> {
        if !self.delta_path.exists() {
            return Ok(());
        }
        let mut file = File::open(&self.delta_path)
            .map_err(|e| VdbError::Io(e.to_string()))?;
        let mut valid_offset = 0u64;
        let mut frames_count = 0usize;

        loop {
            let mut len_buf = [0u8; 4];
            match file.read_exact(&mut len_buf) {
                Ok(()) => {}
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                    self.truncate_delta_to(valid_offset)?;
                    break;
                }
                Err(e) => return Err(VdbError::Io(e.to_string())),
            }
            let frame_len = u32::from_le_bytes(len_buf) as usize;
            let mut payload = vec![0u8; frame_len];
            match file.read_exact(&mut payload) {
                Ok(()) => {}
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                    self.truncate_delta_to(valid_offset)?;
                    break;
                }
                Err(e) => return Err(VdbError::Io(e.to_string())),
            }

            let decoded_bytes = if let Some(k) = self.key {
                match decrypt_payload(&k, &payload) {
                    Ok(pt) => pt,
                    Err(_) => {
                        self.truncate_delta_to(valid_offset)?;
                        break;
                    }
                }
            } else {
                payload
            };

            let (id, remote_ver, remote_val): (u64, Version, Option<QuantizedVector>) =
                match serde_cbor::from_slice(&decoded_bytes) {
                    Ok(v) => v,
                    Err(_) => {
                        self.truncate_delta_to(valid_offset)?;
                        break;
                    }
                };

            let should_apply = self
                .entries
                .get(&id)
                .is_none_or(|local| remote_ver > local.version);
            if should_apply {
                if let Some(ref qv) = remote_val {
                    self.graph.upsert(id, dequantize_sq8(qv), self.metric)?;
                }
                self.entries.insert(
                    id,
                    VectorEntry {
                        version: remote_ver,
                        value: remote_val,
                    },
                );
                if (remote_ver.timestamp_ms, remote_ver.counter)
                    > (self.last_version.timestamp_ms, self.last_version.counter)
                {
                    self.last_version.timestamp_ms = remote_ver.timestamp_ms;
                    self.last_version.counter = remote_ver.counter;
                }
            }

            valid_offset += 4 + frame_len as u64;
            frames_count += 1;
        }

        self.delta_frames = frames_count;
        self.delta_bytes = valid_offset;
        Ok(())
    }

    fn truncate_delta_to(&self, len: u64) -> Result<(), VdbError> {
        let file = OpenOptions::new()
            .write(true)
            .open(&self.delta_path)
            .map_err(|e| VdbError::Io(e.to_string()))?;
        file.set_len(len).map_err(|e| VdbError::Io(e.to_string()))?;
        file.sync_all().map_err(|e| VdbError::Io(e.to_string()))?;
        Ok(())
    }

    pub fn upsert(&mut self, id: u64, vector: Vector) -> Result<Version, VdbError> {
        let qv = quantize_sq8(&vector.data);
        let dequantized = dequantize_sq8(&qv);
        self.graph.upsert(id, dequantized, self.metric)?;
        let version = self.next_version();
        self.entries.insert(
            id,
            VectorEntry {
                version,
                value: Some(qv.clone()),
            },
        );
        self.append_delta_frames(&[(id, version, Some(qv))])?;
        self.maybe_compact()?;
        Ok(version)
    }

    pub fn delete(&mut self, id: u64) -> Result<Version, VdbError> {
        let version = self.next_version();
        self.entries.insert(
            id,
            VectorEntry {
                version,
                value: None,
            },
        );
        self.append_delta_frames(&[(id, version, None)])?;
        self.maybe_compact()?;
        Ok(version)
    }

    pub fn should_compact(&self) -> bool {
        if self.delta_frames >= self.policy.max_delta_frames
            || self.delta_bytes >= self.policy.max_delta_bytes
        {
            return true;
        }
        let total = self.entries.len();
        if total == 0 {
            return false;
        }
        let tombstones = self.tombstone_count();
        tombstones >= self.policy.min_tombstones_for_ratio
            && (tombstones as f32 / total as f32) >= self.policy.max_tombstone_ratio
    }

    pub fn maybe_compact(&mut self) -> Result<(), VdbError> {
        if self.auto_compact && self.should_compact() {
            self.compact()?;
        }
        Ok(())
    }

    pub fn compact(&mut self) -> Result<(), VdbError> {
        self.compact_at(current_time_ms())
    }

    pub fn compact_at(&mut self, now_ms: u64) -> Result<(), VdbError> {
        // Step A: Prune tombstones that have exceeded tombstone_ttl_ms.
        let ttl = self.policy.tombstone_ttl_ms;
        self.entries.retain(|_, entry| {
            entry.value.is_some() || now_ms.saturating_sub(entry.version.timestamp_ms) < ttl
        });

        // Step B: Enforce hard cap on retained tombstones (oldest first).
        if let Some(cap) = self.policy.max_retained_tombstones {
            let mut tombstones: Vec<(u64, u64)> = self
                .entries
                .iter()
                .filter(|(_, e)| e.value.is_none())
                .map(|(&id, e)| (e.version.timestamp_ms, id))
                .collect();
            if tombstones.len() > cap {
                tombstones.sort_unstable();
                let to_drop = tombstones.len() - cap;
                for (_, id) in tombstones.into_iter().take(to_drop) {
                    self.entries.remove(&id);
                }
            }
        }

        // Step C: Rebuild HnswGraph from live entries only, flush atomically, truncate delta.
        let mut new_graph = HnswGraph::new(self.graph.config.clone());
        let mut live_ids: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, e)| e.value.is_some())
            .map(|(&id, _)| id)
            .collect();
        live_ids.sort_unstable();
        for id in live_ids {
            if let Some(Some(qv)) = self.entries.get(&id).map(|e| &e.value) {
                new_graph.insert(id, dequantize_sq8(qv), self.metric)?;
            }
        }
        self.graph = new_graph;
        self.flush()?;

        if self.delta_path.exists() {
            self.truncate_delta_to(0)?;
        }
        self.delta_frames = 0;
        self.delta_bytes = 0;
        Ok(())
    }

    pub fn watermarks(&self) -> BTreeMap<u64, Version> {
        let mut map: BTreeMap<u64, Version> = BTreeMap::new();
        for entry in self.entries.values() {
            let origin = entry.version.node_id;
            map.entry(origin)
                .and_modify(|existing| {
                    if entry.version > *existing {
                        *existing = entry.version;
                    }
                })
                .or_insert(entry.version);
        }
        map
    }

    pub fn export_delta(&self, since: &BTreeMap<u64, Version>) -> VectorDelta {
        let mut entries: Vec<(u64, Version, Option<QuantizedVector>)> = self
            .entries
            .iter()
            .filter(|(_, entry)| {
                since
                    .get(&entry.version.node_id)
                    .is_none_or(|w| entry.version > *w)
            })
            .map(|(&id, entry)| (id, entry.version, entry.value.clone()))
            .collect();
        entries.sort_unstable_by_key(|(id, _, _)| *id);
        VectorDelta { entries }
    }

    pub fn merge(&mut self, delta: VectorDelta) -> Result<usize, VdbError> {
        let mut applied_frames = Vec::new();
        for (id, remote_ver, remote_val) in delta.entries {
            let should_apply = self
                .entries
                .get(&id)
                .is_none_or(|local| remote_ver > local.version);
            if should_apply {
                if let Some(ref qv) = remote_val {
                    self.graph.upsert(id, dequantize_sq8(qv), self.metric)?;
                }
                self.entries.insert(
                    id,
                    VectorEntry {
                        version: remote_ver,
                        value: remote_val.clone(),
                    },
                );
                if (remote_ver.timestamp_ms, remote_ver.counter)
                    > (self.last_version.timestamp_ms, self.last_version.counter)
                {
                    self.last_version.timestamp_ms = remote_ver.timestamp_ms;
                    self.last_version.counter = remote_ver.counter;
                }
                applied_frames.push((id, remote_ver, remote_val));
            }
        }
        let applied = applied_frames.len();
        if applied > 0 {
            self.append_delta_frames(&applied_frames)?;
            self.maybe_compact()?;
        }
        Ok(applied)
    }

    pub fn flush(&self) -> Result<(), VdbError> {
        let payload = DatabasePayload {
            graph: self.graph.clone(),
            node_id: self.node_id,
            entries: Some(self.entries.clone()),
        };
        let serialized_payload = serde_cbor::to_vec(&payload)
            .map_err(|e| VdbError::Serialization(e.to_string()))?;

        let final_payload = if let Some(k) = self.key {
            encrypt_payload(&k, &serialized_payload)?
        } else {
            serialized_payload
        };

        let checksum = compute_checksum(&final_payload);
        let tmp_path = temp_path_for(&self.path);

        {
            let mut file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp_path)
                .map_err(|e| VdbError::Io(e.to_string()))?;

            file.write_all(b"VDB_DATA")
                .map_err(|e| VdbError::Io(e.to_string()))?;
            file.write_all(&1u32.to_le_bytes())
                .map_err(|e| VdbError::Io(e.to_string()))?;
            file.write_all(&self.salt)
                .map_err(|e| VdbError::Io(e.to_string()))?;
            file.write_all(&checksum)
                .map_err(|e| VdbError::Io(e.to_string()))?;
            file.write_all(&final_payload)
                .map_err(|e| VdbError::Io(e.to_string()))?;
            file.sync_all()
                .map_err(|e| VdbError::Io(e.to_string()))?;
        }

        std::fs::rename(&tmp_path, &self.path)
            .map_err(|e| VdbError::Io(e.to_string()))?;
        Ok(())
    }

    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<(u64, f32)>, VdbError> {
        self.search_with_filter(query, k, |_| true)
    }

    pub fn search_with_filter<F>(&self, query: &[f32], k: usize, predicate: F) -> Result<Vec<(u64, f32)>, VdbError>
    where
        F: Fn(u64) -> bool,
    {
        self.graph.search_with_filter(query, k, self.metric, |id| {
            self.entries.get(&id).is_some_and(|e| e.value.is_some()) && predicate(id)
        })
    }
}

impl Database for VectorDatabase {
    type Vector = Vector;

    fn insert(&mut self, id: u64, vector: Self::Vector) -> Result<(), DatabaseError> {
        if self.entries.get(&id).is_some_and(|e| e.value.is_some()) {
            return Err(VdbError::DuplicateId(id));
        }
        self.upsert(id, vector)?;
        Ok(())
    }

    fn get(&self, id: u64) -> Result<Self::Vector, DatabaseError> {
        let entry = self.entries.get(&id).ok_or(VdbError::VectorNotFound(id))?;
        match &entry.value {
            Some(qv) => Ok(Vector { data: dequantize_sq8(qv) }),
            None => Err(VdbError::VectorNotFound(id)),
        }
    }
}
