use crate::error::VdbError;
use crate::types::{
    Vector, QuantizedVector, DistanceMetric, Version, VectorEntry, VectorDelta,
    quantize_sq8, dequantize_sq8,
};
use crate::graph::{HnswGraph, HnswConfig, HnswNode};
use std::path::{Path, PathBuf};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write, ErrorKind};
use std::collections::{BTreeMap, HashMap};
use std::time::{SystemTime, UNIX_EPOCH};

pub type DatabaseError = VdbError;

pub trait Database {
    type Vector;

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

struct DatabasePayload {
    graph: HnswGraph,
    node_id: u64,
    entries: HashMap<u64, VectorEntry>,
}

fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn read_u32(cur: &mut &[u8]) -> Result<u32, VdbError> {
    if cur.len() < 4 {
        return Err(VdbError::Serialization("Unexpected EOF reading u32".to_string()));
    }
    let v = u32::from_le_bytes(cur[..4].try_into().unwrap());
    *cur = &cur[4..];
    Ok(v)
}

fn read_u64(cur: &mut &[u8]) -> Result<u64, VdbError> {
    if cur.len() < 8 {
        return Err(VdbError::Serialization("Unexpected EOF reading u64".to_string()));
    }
    let v = u64::from_le_bytes(cur[..8].try_into().unwrap());
    *cur = &cur[8..];
    Ok(v)
}

fn read_f32(cur: &mut &[u8]) -> Result<f32, VdbError> {
    if cur.len() < 4 {
        return Err(VdbError::Serialization("Unexpected EOF reading f32".to_string()));
    }
    let v = f32::from_le_bytes(cur[..4].try_into().unwrap());
    *cur = &cur[4..];
    Ok(v)
}

fn read_f64(cur: &mut &[u8]) -> Result<f64, VdbError> {
    if cur.len() < 8 {
        return Err(VdbError::Serialization("Unexpected EOF reading f64".to_string()));
    }
    let v = f64::from_le_bytes(cur[..8].try_into().unwrap());
    *cur = &cur[8..];
    Ok(v)
}

fn encode_qv(buf: &mut Vec<u8>, qv: &QuantizedVector) {
    write_u32(buf, qv.data.len() as u32);
    buf.extend_from_slice(&qv.data);
    write_f32(buf, qv.min);
    write_f32(buf, qv.scale);
}

fn decode_qv(cur: &mut &[u8]) -> Result<QuantizedVector, VdbError> {
    let len = read_u32(cur)? as usize;
    if cur.len() < len {
        return Err(VdbError::Serialization("Unexpected EOF reading QuantizedVector data".to_string()));
    }
    let data = cur[..len].to_vec();
    *cur = &cur[len..];
    let min = read_f32(cur)?;
    let scale = read_f32(cur)?;
    let dim = data.len();
    Ok(QuantizedVector { data, min, scale, dim })
}

fn encode_delta_frame(id: u64, ver: Version, val: &Option<QuantizedVector>) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64);
    write_u64(&mut buf, id);
    write_u64(&mut buf, ver.timestamp_ms);
    write_u64(&mut buf, ver.counter);
    write_u64(&mut buf, ver.node_id);
    match val {
        Some(qv) => {
            buf.push(1);
            encode_qv(&mut buf, qv);
        }
        None => buf.push(0),
    }
    buf
}

fn decode_delta_frame(bytes: &[u8]) -> Result<(u64, Version, Option<QuantizedVector>), VdbError> {
    let mut cur = bytes;
    let id = read_u64(&mut cur)?;
    let timestamp_ms = read_u64(&mut cur)?;
    let counter = read_u64(&mut cur)?;
    let node_id = read_u64(&mut cur)?;
    if cur.is_empty() {
        return Err(VdbError::Serialization("Unexpected EOF reading delta tag".to_string()));
    }
    let tag = cur[0];
    cur = &cur[1..];
    let val = match tag {
        0 => None,
        1 => Some(decode_qv(&mut cur)?),
        _ => return Err(VdbError::Serialization("Invalid delta tag".to_string())),
    };
    if !cur.is_empty() {
        return Err(VdbError::Serialization("Trailing bytes in delta frame".to_string()));
    }
    Ok((id, Version { timestamp_ms, counter, node_id }, val))
}

fn encode_payload(payload: &DatabasePayload) -> Vec<u8> {
    let mut buf = Vec::new();
    write_u64(&mut buf, payload.node_id);
    // HnswConfig
    write_u32(&mut buf, payload.graph.config.m as u32);
    write_u32(&mut buf, payload.graph.config.m0 as u32);
    write_u32(&mut buf, payload.graph.config.ef_construction as u32);
    write_u32(&mut buf, payload.graph.config.ef_search as u32);
    write_f64(&mut buf, payload.graph.config.ml);
    match payload.graph.entry_point {
        Some(ep) => {
            buf.push(1);
            write_u64(&mut buf, ep as u64);
        }
        None => buf.push(0),
    }
    write_u32(&mut buf, payload.graph.max_level as u32);
    write_u32(&mut buf, payload.graph.nodes.len() as u32);
    for node in &payload.graph.nodes {
        write_u64(&mut buf, node.id);
        write_u32(&mut buf, node.vector.len() as u32);
        for &x in &node.vector {
            write_f32(&mut buf, x);
        }
        write_u32(&mut buf, node.level as u32);
        write_u32(&mut buf, node.neighbors.len() as u32);
        for layer in &node.neighbors {
            write_u32(&mut buf, layer.len() as u32);
            for &nbr in layer {
                write_u64(&mut buf, nbr as u64);
            }
        }
    }
    write_u32(&mut buf, payload.entries.len() as u32);
    for (&id, entry) in &payload.entries {
        write_u64(&mut buf, id);
        write_u64(&mut buf, entry.version.timestamp_ms);
        write_u64(&mut buf, entry.version.counter);
        write_u64(&mut buf, entry.version.node_id);
        match &entry.value {
            Some(qv) => {
                buf.push(1);
                encode_qv(&mut buf, qv);
            }
            None => buf.push(0),
        }
    }
    buf
}

fn decode_payload(bytes: &[u8]) -> Result<DatabasePayload, VdbError> {
    let mut cur = bytes;
    let node_id = read_u64(&mut cur)?;
    let config = HnswConfig {
        m: read_u32(&mut cur)? as usize,
        m0: read_u32(&mut cur)? as usize,
        ef_construction: read_u32(&mut cur)? as usize,
        ef_search: read_u32(&mut cur)? as usize,
        ml: read_f64(&mut cur)?,
    };
    if cur.is_empty() {
        return Err(VdbError::Serialization("Unexpected EOF reading entry_point".to_string()));
    }
    let has_ep = cur[0];
    cur = &cur[1..];
    let entry_point = if has_ep == 1 { Some(read_u64(&mut cur)? as usize) } else { None };
    let max_level = read_u32(&mut cur)? as usize;
    let node_count = read_u32(&mut cur)? as usize;
    let mut nodes = Vec::with_capacity(node_count);
    let mut id_to_slot = HashMap::with_capacity(node_count);
    for slot in 0..node_count {
        let id = read_u64(&mut cur)?;
        let vec_len = read_u32(&mut cur)? as usize;
        let mut vector = Vec::with_capacity(vec_len);
        for _ in 0..vec_len {
            vector.push(read_f32(&mut cur)?);
        }
        let level = read_u32(&mut cur)? as usize;
        let layer_count = read_u32(&mut cur)? as usize;
        let mut neighbors = Vec::with_capacity(layer_count);
        for _ in 0..layer_count {
            let nbr_count = read_u32(&mut cur)? as usize;
            let mut layer = Vec::with_capacity(nbr_count);
            for _ in 0..nbr_count {
                layer.push(read_u64(&mut cur)? as usize);
            }
            neighbors.push(layer);
        }
        id_to_slot.insert(id, slot);
        nodes.push(HnswNode { id, vector, level, neighbors });
    }
    let entry_count = read_u32(&mut cur)? as usize;
    let mut entries = HashMap::with_capacity(entry_count);
    for _ in 0..entry_count {
        let id = read_u64(&mut cur)?;
        let timestamp_ms = read_u64(&mut cur)?;
        let counter = read_u64(&mut cur)?;
        let ver_node_id = read_u64(&mut cur)?;
        if cur.is_empty() {
            return Err(VdbError::Serialization("Unexpected EOF reading entry value".to_string()));
        }
        let tag = cur[0];
        cur = &cur[1..];
        let value = match tag {
            0 => None,
            1 => Some(decode_qv(&mut cur)?),
            _ => return Err(VdbError::Serialization("Invalid entry tag".to_string())),
        };
        entries.insert(
            id,
            VectorEntry {
                version: Version { timestamp_ms, counter, node_id: ver_node_id },
                value,
            },
        );
    }
    Ok(DatabasePayload {
        graph: HnswGraph { config, nodes, id_to_slot, entry_point, max_level },
        node_id,
        entries,
    })
}

pub struct VectorDatabase {
    path: PathBuf,
    delta_path: PathBuf,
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
    let mut z = current_time_ms() ^ ((std::process::id() as u64) << 32) ^ 0x9e37_79b9_7f4a_7c15;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    if z == 0 { 1 } else { z }
}

impl VectorDatabase {
    pub fn open(path: impl AsRef<Path>, key: Option<[u8; 32]>) -> Result<Self, VdbError> {
        Self::open_with_node_id(path, key, None)
    }

    pub fn open_with_node_id(
        path: impl AsRef<Path>,
        _key: Option<[u8; 32]>,
        node_id: Option<u64>,
    ) -> Result<Self, VdbError> {
        let path = path.as_ref().to_path_buf();
        let delta_path = delta_path_for(&path);
        if !path.exists() {
            let resolved_node_id = node_id.unwrap_or_else(generate_node_id);
            let db = Self {
                path,
                delta_path,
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

        let mut checksum_bytes = [0u8; 4];
        file.read_exact(&mut checksum_bytes)
            .map_err(|e| VdbError::Io(e.to_string()))?;
        let expected_checksum = u32::from_le_bytes(checksum_bytes);

        let mut raw_payload = Vec::new();
        file.read_to_end(&mut raw_payload)
            .map_err(|e| VdbError::Io(e.to_string()))?;

        let computed_checksum = crc32fast::hash(&raw_payload);
        if computed_checksum != expected_checksum {
            return Err(VdbError::ChecksumMismatch {
                expected: format!("{expected_checksum:#010x}"),
                found: format!("{computed_checksum:#010x}"),
            });
        }

        let payload = decode_payload(&raw_payload)?;

        let resolved_node_id = node_id.unwrap_or_else(|| {
            if payload.node_id == 0 { generate_node_id() } else { payload.node_id }
        });

        let entries = payload.entries;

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
        for &(id, ver, ref val) in frames {
            let payload = encode_delta_frame(id, ver, val);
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

            let (id, remote_ver, remote_val) = match decode_delta_frame(&payload) {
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
            entries: self.entries.clone(),
        };
        let raw_payload = encode_payload(&payload);
        let checksum = crc32fast::hash(&raw_payload);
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
            file.write_all(&2u32.to_le_bytes())
                .map_err(|e| VdbError::Io(e.to_string()))?;
            file.write_all(&checksum.to_le_bytes())
                .map_err(|e| VdbError::Io(e.to_string()))?;
            file.write_all(&raw_payload)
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
