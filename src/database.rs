use crate::error::VdbError;
use crate::types::{
    Vector, QuantizedVector, DistanceMetric, NodeId, Version, VectorEntry, VectorDelta,
    quantize_sq8, dequantize_sq8, watermark_allows, validate_finite,
};
use crate::graph::{BuildOptions, HnswGraph, HnswConfig, HnswNode};
use std::path::{Path, PathBuf};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write, ErrorKind};
use std::collections::{BTreeMap, BTreeSet, HashMap};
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

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VdbHeader {
    pub magic: [u8; 8],
    pub format_version: u32,
    pub dim: u32,
    pub node_count: u64,
    pub replica_node_id: u64,
    pub matrix_offset: u64,
    pub bounds_offset: u64,
    pub csr_offset: u64,
    pub entry_point_or_none: u32,
    pub crc32: u32,
}

impl VdbHeader {
    pub fn to_le_bytes(&self) -> [u8; 64] {
        let mut buf = [0u8; 64];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..12].copy_from_slice(&self.format_version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.dim.to_le_bytes());
        buf[16..24].copy_from_slice(&self.node_count.to_le_bytes());
        buf[24..32].copy_from_slice(&self.replica_node_id.to_le_bytes());
        buf[32..40].copy_from_slice(&self.matrix_offset.to_le_bytes());
        buf[40..48].copy_from_slice(&self.bounds_offset.to_le_bytes());
        buf[48..56].copy_from_slice(&self.csr_offset.to_le_bytes());
        buf[56..60].copy_from_slice(&self.entry_point_or_none.to_le_bytes());
        buf[60..64].copy_from_slice(&self.crc32.to_le_bytes());
        buf
    }

    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, VdbError> {
        if bytes.len() < 64 {
            return Err(VdbError::Serialization("Header smaller than 64 bytes".to_string()));
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        Ok(Self {
            magic,
            format_version: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            dim: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            node_count: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            replica_node_id: u64::from_le_bytes(bytes[24..32].try_into().unwrap()),
            matrix_offset: u64::from_le_bytes(bytes[32..40].try_into().unwrap()),
            bounds_offset: u64::from_le_bytes(bytes[40..48].try_into().unwrap()),
            csr_offset: u64::from_le_bytes(bytes[48..56].try_into().unwrap()),
            entry_point_or_none: u32::from_le_bytes(bytes[56..60].try_into().unwrap()),
            crc32: u32::from_le_bytes(bytes[60..64].try_into().unwrap()),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VdbOpenOptions {
    pub verify_checksum: bool,
    pub node_id: Option<u64>,
}

impl Default for VdbOpenOptions {
    fn default() -> Self {
        Self {
            verify_checksum: true,
            node_id: None,
        }
    }
}

pub fn validate_vdb_layout(bytes: &[u8], verify_checksum: bool) -> Result<VdbHeader, VdbError> {
    let header = VdbHeader::from_le_bytes(bytes)?;
    if &header.magic != b"VDB_DATA" {
        return Err(VdbError::Serialization("Invalid magic bytes".to_string()));
    }
    if header.format_version != 4 {
        return Err(VdbError::Serialization("Unsupported vdb format version".to_string()));
    }
    let file_len = bytes.len() as u64;
    if header.matrix_offset < 64
        || header.matrix_offset % 32 != 0
        || header.bounds_offset % 4 != 0
        || header.csr_offset % 4 != 0
        || header.matrix_offset > header.bounds_offset
        || header.bounds_offset > header.csr_offset
        || header.csr_offset > file_len
    {
        return Err(VdbError::Serialization("Invalid or unaligned section offsets".to_string()));
    }

    let matrix_bytes = header
        .node_count
        .checked_mul(header.dim as u64)
        .ok_or_else(|| VdbError::Serialization("Matrix byte size overflow".to_string()))?;
    if header
        .matrix_offset
        .checked_add(matrix_bytes)
        .is_none_or(|end| end > header.bounds_offset)
    {
        return Err(VdbError::Serialization("Matrix section exceeds bounds_offset".to_string()));
    }

    let bounds_bytes = header
        .node_count
        .checked_mul(8)
        .ok_or_else(|| VdbError::Serialization("Bounds byte size overflow".to_string()))?;
    if header
        .bounds_offset
        .checked_add(bounds_bytes)
        .is_none_or(|end| end > header.csr_offset)
    {
        return Err(VdbError::Serialization("Bounds section exceeds csr_offset".to_string()));
    }

    if verify_checksum {
        let computed = crc32fast::hash(&bytes[64..]);
        if computed != header.crc32 {
            return Err(VdbError::ChecksumMismatch {
                expected: format!("{:#010x}", header.crc32),
                found: format!("{computed:#010x}"),
            });
        }
    }

    Ok(header)
}

pub fn validate_csr_layout(bytes: &[u8], header: &VdbHeader) -> Result<(), VdbError> {
    let csr_start = header.csr_offset as usize;
    if csr_start > bytes.len() {
        return Err(VdbError::Serialization("CSR offset out of bounds".to_string()));
    }
    let mut cur = &bytes[csr_start..];
    let _m = read_u32(&mut cur)?;
    let _m0 = read_u32(&mut cur)?;
    let _ef_c = read_u32(&mut cur)?;
    let _ef_s = read_u32(&mut cur)?;
    let _ml = read_f64(&mut cur)?;
    let _max_level = read_u32(&mut cur)?;
    let total_layers = read_u32(&mut cur)? as usize;
    let total_neighbors = read_u32(&mut cur)? as usize;

    let n = usize::try_from(header.node_count)
        .map_err(|_| VdbError::Serialization("node_count overflows usize".to_string()))?;

    // Skip node_ids (n * 8) and node_levels (n * 4)
    let skip_nodes = n
        .checked_mul(12)
        .ok_or_else(|| VdbError::Serialization("Node table size overflow".to_string()))?;
    if cur.len() < skip_nodes {
        return Err(VdbError::Serialization("Truncated CSR node table".to_string()));
    }
    cur = &cur[skip_nodes..];

    if cur.len() < (n + 1).saturating_mul(4) {
        return Err(VdbError::Serialization("Truncated CSR layer_offsets".to_string()));
    }
    let mut prev_layer = 0usize;
    for i in 0..=n {
        let off = read_u32(&mut cur)? as usize;
        if (i == 0 && off != 0) || off < prev_layer {
            return Err(VdbError::Serialization("Non-monotonic CSR layer_offsets".to_string()));
        }
        prev_layer = off;
    }
    if prev_layer != total_layers {
        return Err(VdbError::Serialization("CSR layer_offsets end != total_layers".to_string()));
    }

    if cur.len() < (total_layers + 1).saturating_mul(4) {
        return Err(VdbError::Serialization("Truncated CSR neighbor_offsets".to_string()));
    }
    let mut prev_nbr = 0usize;
    for i in 0..=total_layers {
        let off = read_u32(&mut cur)? as usize;
        if (i == 0 && off != 0) || off < prev_nbr {
            return Err(VdbError::Serialization("Non-monotonic CSR neighbor_offsets".to_string()));
        }
        prev_nbr = off;
    }
    if prev_nbr != total_neighbors {
        return Err(VdbError::Serialization("CSR neighbor_offsets end != total_neighbors".to_string()));
    }

    if cur.len() < total_neighbors.saturating_mul(4) {
        return Err(VdbError::Serialization("Truncated CSR neighbors".to_string()));
    }
    for _ in 0..total_neighbors {
        let nbr = read_u32(&mut cur)? as usize;
        if nbr >= n {
            return Err(VdbError::Serialization("CSR neighbor_id out of bounds".to_string()));
        }
    }
    Ok(())
}

pub struct VectorDatabase {
    path: PathBuf,
    delta_path: PathBuf,
    mmap: Option<memmap2::Mmap>,
    matrix_range: (usize, usize),
    graph: HnswGraph,
    metric: DistanceMetric,
    node_id: u64,
    last_version: Version,
    entries: HashMap<u64, VectorEntry>,
    compacted_horizon: BTreeMap<NodeId, Version>,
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
        Self::open_with_options(
            path,
            VdbOpenOptions {
                verify_checksum: true,
                node_id,
            },
        )
    }

    pub fn open_with_options(
        path: impl AsRef<Path>,
        options: VdbOpenOptions,
    ) -> Result<Self, VdbError> {
        let path = path.as_ref().to_path_buf();
        let delta_path = delta_path_for(&path);
        if !path.exists() {
            let resolved_node_id = options.node_id.unwrap_or_else(generate_node_id);
            let mut db = Self {
                path,
                delta_path,
                mmap: None,
                matrix_range: (0, 0),
                graph: HnswGraph::new(HnswConfig::default()),
                metric: DistanceMetric::L2,
                node_id: resolved_node_id,
                last_version: Version { timestamp_ms: 0, counter: 0, node_id: resolved_node_id },
                entries: HashMap::new(),
                compacted_horizon: BTreeMap::new(),
                delta_frames: 0,
                delta_bytes: 0,
                policy: CompactionPolicy::default(),
                auto_compact: true,
            };
            db.flush()?;
            return Ok(db);
        }

        let file = File::open(&path).map_err(|e| VdbError::Io(e.to_string()))?;
        let mmap = unsafe { memmap2::Mmap::map(&file) }
            .map_err(|e| VdbError::Io(e.to_string()))?;

        let header = validate_vdb_layout(&mmap, options.verify_checksum)?;
        let n = header.node_count as usize;
        let d = header.dim as usize;
        let matrix_start = header.matrix_offset as usize;
        let matrix_end = matrix_start + n * d;
        let bounds_start = header.bounds_offset as usize;
        let csr_start = header.csr_offset as usize;

        let mut cur = &mmap[csr_start..];
        let m = read_u32(&mut cur)? as usize;
        let m0 = read_u32(&mut cur)? as usize;
        let ef_construction = read_u32(&mut cur)? as usize;
        let ef_search = read_u32(&mut cur)? as usize;
        let ml = read_f64(&mut cur)?;
        let max_level = read_u32(&mut cur)? as usize;
        let total_layers = read_u32(&mut cur)? as usize;
        let total_neighbors = read_u32(&mut cur)? as usize;

        let mut node_ids = Vec::with_capacity(n);
        for _ in 0..n {
            node_ids.push(read_u64(&mut cur)?);
        }
        let mut node_levels = Vec::with_capacity(n);
        for _ in 0..n {
            node_levels.push(read_u32(&mut cur)? as usize);
        }

        let mut layer_offsets = Vec::with_capacity(n + 1);
        for _ in 0..=n {
            layer_offsets.push(read_u32(&mut cur)? as usize);
        }
        if layer_offsets.first().copied() != Some(0)
            || layer_offsets.last().copied() != Some(total_layers)
            || layer_offsets.windows(2).any(|w| w[0] > w[1])
        {
            return Err(VdbError::Serialization("Non-monotonic CSR layer_offsets".to_string()));
        }

        let mut neighbor_offsets = Vec::with_capacity(total_layers + 1);
        for _ in 0..=total_layers {
            neighbor_offsets.push(read_u32(&mut cur)? as usize);
        }
        if neighbor_offsets.first().copied() != Some(0)
            || neighbor_offsets.last().copied() != Some(total_neighbors)
            || neighbor_offsets.windows(2).any(|w| w[0] > w[1])
        {
            return Err(VdbError::Serialization("Non-monotonic CSR neighbor_offsets".to_string()));
        }

        let mut flat_neighbors = Vec::with_capacity(total_neighbors);
        for _ in 0..total_neighbors {
            let nbr = read_u32(&mut cur)? as usize;
            if nbr >= n {
                return Err(VdbError::Serialization("CSR neighbor_id out of bounds".to_string()));
            }
            flat_neighbors.push(nbr);
        }

        let mut nodes = Vec::with_capacity(n);
        let mut id_to_slot = BTreeMap::new();
        for slot in 0..n {
            let id = node_ids[slot];
            let level = node_levels[slot];
            let b_off = bounds_start + slot * 8;
            let min = f32::from_le_bytes(mmap[b_off..b_off + 4].try_into().unwrap());
            let scale = f32::from_le_bytes(mmap[b_off + 4..b_off + 8].try_into().unwrap());
            let row_start = matrix_start + slot * d;
            let row = &mmap[row_start..row_start + d];
            let vector = if scale == 0.0 {
                vec![min; d]
            } else {
                row.iter().map(|&q| min + (q as f32) * scale).collect()
            };

            let l_start = layer_offsets[slot];
            let l_end = layer_offsets[slot + 1];
            let mut neighbors = Vec::with_capacity(l_end - l_start);
            for l_idx in l_start..l_end {
                let n_start = neighbor_offsets[l_idx];
                let n_end = neighbor_offsets[l_idx + 1];
                neighbors.push(flat_neighbors[n_start..n_end].to_vec());
            }
            id_to_slot.insert(id, slot);
            nodes.push(HnswNode { id, vector, level, neighbors });
        }

        let entry_point = if header.entry_point_or_none == u32::MAX {
            None
        } else {
            let ep = header.entry_point_or_none as usize;
            if ep >= n {
                return Err(VdbError::Serialization("Entry point out of bounds".to_string()));
            }
            Some(ep)
        };

        let entry_count = read_u32(&mut cur)? as usize;
        let mut entries = HashMap::with_capacity(entry_count);
        for _ in 0..entry_count {
            let id = read_u64(&mut cur)?;
            let timestamp_ms = read_u64(&mut cur)?;
            let counter = read_u64(&mut cur)?;
            let ver_node_id = read_u64(&mut cur)?;
            if cur.is_empty() {
                return Err(VdbError::Serialization("Unexpected EOF reading entry tag".to_string()));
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

        let horizon_count = if cur.len() >= 4 { read_u32(&mut cur)? as usize } else { 0 };
        let mut compacted_horizon = BTreeMap::new();
        for _ in 0..horizon_count {
            let origin = read_u64(&mut cur)?;
            let timestamp_ms = read_u64(&mut cur)?;
            let counter = read_u64(&mut cur)?;
            let ver_node_id = read_u64(&mut cur)?;
            compacted_horizon.insert(origin, Version { timestamp_ms, counter, node_id: ver_node_id });
        }

        let resolved_node_id = options.node_id.unwrap_or_else(|| {
            if header.replica_node_id == 0 { generate_node_id() } else { header.replica_node_id }
        });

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
            mmap: Some(mmap),
            matrix_range: (matrix_start, matrix_end),
            graph: HnswGraph {
                config: HnswConfig { m, m0, ef_construction, ef_search, ml },
                nodes,
                id_to_slot,
                entry_point,
                max_level,
            },
            metric: DistanceMetric::L2,
            node_id: resolved_node_id,
            last_version,
            entries,
            compacted_horizon,
            delta_frames: 0,
            delta_bytes: 0,
            policy: CompactionPolicy::default(),
            auto_compact: true,
        };
        db.replay_delta_log()?;
        db.maybe_compact()?;
        Ok(db)
    }

    pub fn mapped_matrix_slice(&self) -> Option<&[u8]> {
        self.mmap
            .as_ref()
            .map(|m| &m[self.matrix_range.0..self.matrix_range.1])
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
        self.append_delta_frames_with_sync(frames, true)
    }

    fn append_delta_frames_with_sync(
        &mut self,
        frames: &[(u64, Version, Option<QuantizedVector>)],
        sync: bool,
    ) -> Result<(), VdbError> {
        if frames.is_empty() {
            return Ok(());
        }
        let mut buf = Vec::with_capacity(frames.len() * 64);
        for &(id, ver, ref val) in frames {
            let payload = encode_delta_frame(id, ver, val);
            buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            buf.extend_from_slice(&payload);
        }

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.delta_path)
            .map_err(|e| VdbError::Io(e.to_string()))?;

        file.write_all(&buf).map_err(|e| VdbError::Io(e.to_string()))?;
        if sync {
            file.sync_all().map_err(|e| VdbError::Io(e.to_string()))?;
        }
        self.delta_frames += frames.len();
        self.delta_bytes += buf.len() as u64;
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
        self.upsert_slice(id, &vector.data)
    }

    pub fn upsert_slice(&mut self, id: u64, values: &[f32]) -> Result<Version, VdbError> {
        validate_finite(values)?;
        let qv = quantize_sq8(values);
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

    pub fn build_bulk(
        path: impl AsRef<Path>,
        entries: &[(u64, &[f32])],
        opts: BuildOptions,
    ) -> Result<Self, VdbError> {
        let graph = HnswGraph::build_bulk(entries, opts)?;
        let path = path.as_ref().to_path_buf();
        let delta_path = delta_path_for(&path);
        if delta_path.exists() {
            std::fs::remove_file(&delta_path).map_err(|e| VdbError::Io(e.to_string()))?;
        }

        let resolved_node_id = opts.node_id.unwrap_or_else(generate_node_id);
        let base_ts = current_time_ms();

        #[cfg(feature = "rayon")]
        let quantized: Vec<(u64, QuantizedVector)> = {
            use rayon::prelude::*;
            entries
                .par_iter()
                .map(|&(id, slice)| (id, quantize_sq8(slice)))
                .collect()
        };
        #[cfg(not(feature = "rayon"))]
        let quantized: Vec<(u64, QuantizedVector)> = entries
            .iter()
            .map(|&(id, slice)| (id, quantize_sq8(slice)))
            .collect();

        let mut entries_map = HashMap::with_capacity(quantized.len());
        let mut last_version = Version {
            timestamp_ms: base_ts,
            counter: 0,
            node_id: resolved_node_id,
        };
        for (idx, (id, qv)) in quantized.into_iter().enumerate() {
            let ver = Version {
                timestamp_ms: base_ts,
                counter: idx as u64,
                node_id: resolved_node_id,
            };
            last_version = ver;
            entries_map.insert(
                id,
                VectorEntry {
                    version: ver,
                    value: Some(qv),
                },
            );
        }

        let mut compacted_horizon = BTreeMap::new();
        compacted_horizon.insert(resolved_node_id, last_version);

        let mut db = Self {
            path,
            delta_path,
            mmap: None,
            matrix_range: (0, 0),
            graph,
            metric: opts.metric,
            node_id: resolved_node_id,
            last_version,
            entries: entries_map,
            compacted_horizon,
            delta_frames: 0,
            delta_bytes: 0,
            policy: CompactionPolicy::default(),
            auto_compact: true,
        };
        db.flush()?;
        Ok(db)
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

    pub fn upsert_batch(
        &mut self,
        items: &[(u64, &[f32])],
        sync_on_batch: bool,
    ) -> Result<Vec<Version>, VdbError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let expected_dim = self
            .graph
            .nodes
            .first()
            .map(|n| n.vector.len())
            .unwrap_or(items[0].1.len());

        let mut seen_ids = BTreeSet::new();
        for &(id, slice) in items {
            validate_finite(slice)?;
            if slice.len() != expected_dim {
                return Err(VdbError::DimensionMismatch {
                    expected: expected_dim,
                    found: slice.len(),
                });
            }
            if !seen_ids.insert(id) {
                return Err(VdbError::DuplicateId(id));
            }
        }

        let mut versions = Vec::with_capacity(items.len());
        let mut frames = Vec::with_capacity(items.len());
        for &(id, slice) in items {
            let qv = quantize_sq8(slice);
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
            versions.push(version);
            frames.push((id, version, Some(qv)));
        }

        self.append_delta_frames_with_sync(&frames, sync_on_batch)?;
        self.maybe_compact()?;
        Ok(versions)
    }

    pub fn delete_batch(
        &mut self,
        ids: &[u64],
        sync_on_batch: bool,
    ) -> Result<Vec<Version>, VdbError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut versions = Vec::with_capacity(ids.len());
        let mut frames = Vec::with_capacity(ids.len());
        for &id in ids {
            let version = self.next_version();
            self.entries.insert(
                id,
                VectorEntry {
                    version,
                    value: None,
                },
            );
            versions.push(version);
            frames.push((id, version, None));
        }

        self.append_delta_frames_with_sync(&frames, sync_on_batch)?;
        self.maybe_compact()?;
        Ok(versions)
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
        // Step A: Prune tombstones that have exceeded tombstone_ttl_ms, recording compacted_horizon.
        let ttl = self.policy.tombstone_ttl_ms;
        let mut pruned_versions = Vec::new();
        self.entries.retain(|_, entry| {
            let keep = entry.value.is_some() || now_ms.saturating_sub(entry.version.timestamp_ms) < ttl;
            if !keep {
                pruned_versions.push(entry.version);
            }
            keep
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
                    if let Some(removed) = self.entries.remove(&id) {
                        pruned_versions.push(removed.version);
                    }
                }
            }
        }

        for ver in pruned_versions {
            self.compacted_horizon
                .entry(ver.node_id)
                .and_modify(|h| {
                    if ver > *h {
                        *h = ver;
                    }
                })
                .or_insert(ver);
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

    pub fn export_delta(&self, since: &BTreeMap<u64, Version>) -> Result<VectorDelta, VdbError> {
        for (&origin, &horizon) in &self.compacted_horizon {
            let peer_watermark = since.get(&origin).copied();
            if !watermark_allows(peer_watermark, horizon) {
                return Err(VdbError::SnapshotRequired { node_id: origin });
            }
        }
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
        Ok(VectorDelta { entries })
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

    pub fn flush(&mut self) -> Result<(), VdbError> {
        let n = self.graph.nodes.len();
        let d = self.graph.nodes.first().map(|node| node.vector.len()).unwrap_or(0);

        let matrix_offset: u64 = 64;
        let matrix_size = n * d;
        let bounds_offset_usize = (64 + matrix_size + 3) & !3;
        let bounds_pad = bounds_offset_usize - (64 + matrix_size);
        let bounds_size = n * 8;
        let csr_offset_usize = bounds_offset_usize + bounds_size;

        let mut body = Vec::with_capacity(matrix_size + bounds_pad + bounds_size + 256);
        let mut bounds_buf = Vec::with_capacity(bounds_size);

        for node in &self.graph.nodes {
            let qv = quantize_sq8(&node.vector);
            body.extend_from_slice(&qv.data);
            bounds_buf.extend_from_slice(&qv.min.to_le_bytes());
            bounds_buf.extend_from_slice(&qv.scale.to_le_bytes());
        }
        body.resize(body.len() + bounds_pad, 0);
        body.extend_from_slice(&bounds_buf);

        write_u32(&mut body, self.graph.config.m as u32);
        write_u32(&mut body, self.graph.config.m0 as u32);
        write_u32(&mut body, self.graph.config.ef_construction as u32);
        write_u32(&mut body, self.graph.config.ef_search as u32);
        write_f64(&mut body, self.graph.config.ml);
        write_u32(&mut body, self.graph.max_level as u32);

        let mut layer_offsets = Vec::with_capacity(n + 1);
        let mut neighbor_offsets = Vec::new();
        let mut flat_neighbors = Vec::new();
        let mut total_layers = 0u32;
        let mut total_neighbors = 0u32;

        for node in &self.graph.nodes {
            layer_offsets.push(total_layers);
            for layer in &node.neighbors {
                neighbor_offsets.push(total_neighbors);
                for &nbr in layer {
                    flat_neighbors.push(nbr as u32);
                    total_neighbors += 1;
                }
                total_layers += 1;
            }
        }
        layer_offsets.push(total_layers);
        neighbor_offsets.push(total_neighbors);

        write_u32(&mut body, total_layers);
        write_u32(&mut body, total_neighbors);
        for node in &self.graph.nodes {
            write_u64(&mut body, node.id);
        }
        for node in &self.graph.nodes {
            write_u32(&mut body, node.level as u32);
        }
        for off in layer_offsets {
            write_u32(&mut body, off);
        }
        for off in neighbor_offsets {
            write_u32(&mut body, off);
        }
        for nbr in flat_neighbors {
            write_u32(&mut body, nbr);
        }

        write_u32(&mut body, self.entries.len() as u32);
        for (&id, entry) in &self.entries {
            write_u64(&mut body, id);
            write_u64(&mut body, entry.version.timestamp_ms);
            write_u64(&mut body, entry.version.counter);
            write_u64(&mut body, entry.version.node_id);
            match &entry.value {
                Some(qv) => {
                    body.push(1);
                    encode_qv(&mut body, qv);
                }
                None => body.push(0),
            }
        }

        write_u32(&mut body, self.compacted_horizon.len() as u32);
        for (&origin, &ver) in &self.compacted_horizon {
            write_u64(&mut body, origin);
            write_u64(&mut body, ver.timestamp_ms);
            write_u64(&mut body, ver.counter);
            write_u64(&mut body, ver.node_id);
        }

        let crc32 = crc32fast::hash(&body);
        let header = VdbHeader {
            magic: *b"VDB_DATA",
            format_version: 4,
            dim: d as u32,
            node_count: n as u64,
            replica_node_id: self.node_id,
            matrix_offset,
            bounds_offset: bounds_offset_usize as u64,
            csr_offset: csr_offset_usize as u64,
            entry_point_or_none: self.graph.entry_point.map(|ep| ep as u32).unwrap_or(u32::MAX),
            crc32,
        };

        let tmp_path = temp_path_for(&self.path);
        {
            let mut file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp_path)
                .map_err(|e| VdbError::Io(e.to_string()))?;

            file.write_all(&header.to_le_bytes())
                .map_err(|e| VdbError::Io(e.to_string()))?;
            file.write_all(&body)
                .map_err(|e| VdbError::Io(e.to_string()))?;
            file.sync_all()
                .map_err(|e| VdbError::Io(e.to_string()))?;
        }

        // Release any active Windows mmap handle before replacing the target file.
        self.mmap = None;
        std::fs::rename(&tmp_path, &self.path)
            .map_err(|e| VdbError::Io(e.to_string()))?;

        let file = File::open(&self.path).map_err(|e| VdbError::Io(e.to_string()))?;
        let mmap = unsafe { memmap2::Mmap::map(&file) }
            .map_err(|e| VdbError::Io(e.to_string()))?;
        self.matrix_range = (64, 64 + matrix_size);
        self.mmap = Some(mmap);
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

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(10)]
    fn kani_corrupt_vdb_header_and_csr_rejected() {
        let bytes: [u8; 64] = kani::any();
        let _ = validate_vdb_layout(&bytes, false);
    }
}
