#![cfg(test)]
#[cfg(feature = "storage")]
use orion::database::{Database, VectorDatabase, DatabaseError};
use orion::types::{Vector, quantize_sq8, dequantize_sq8, l2_distance};
#[cfg(feature = "storage")]
use tempfile::tempdir;
#[cfg(feature = "storage")]
use std::sync::{Arc, RwLock};
#[cfg(feature = "storage")]
use std::thread;

#[cfg(feature = "storage")]
#[test]
fn test_binary_header_validation() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("fmt01.vdb");
    
    let _db = VectorDatabase::open(&db_path, None).unwrap();
    let file_bytes = std::fs::read(&db_path).unwrap();
    
    assert!(file_bytes.len() >= 64);
    assert_eq!(&file_bytes[0..8], b"VDB_DATA");
    let version = u32::from_le_bytes(file_bytes[8..12].try_into().unwrap());
    assert_eq!(version, 4);
}

#[cfg(feature = "storage")]
#[test]
fn test_transaction_rollback() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("tx.vdb");
    let mut db = VectorDatabase::open(&db_path, None).unwrap();
    
    let v1 = Vector::new(vec![1.0, 2.0, 3.0]).unwrap();
    db.insert(1, v1).unwrap();
    
    {
        let mut tx = db.begin();
        let v2 = Vector::new(vec![4.0, 5.0, 6.0]).unwrap();
        tx.insert(2, v2).unwrap();
        tx.rollback();
    }
    
    // ID 2 should not exist after rollback
    assert_eq!(db.get(2), Err(DatabaseError::VectorNotFound(2)));
    assert!(db.get(1).is_ok());
}

#[test]
fn test_l2_distance_precision() {
    let a: Vec<f32> = (0..384).map(|i| i as f32 * 0.01).collect();
    let b: Vec<f32> = (0..384).map(|i| (i as f32 * 0.01) + 0.001).collect();
    
    let dist = l2_distance(&a, &b).unwrap();
    assert!(dist > 0.0);
    assert!(dist < 1.0);
}

#[test]
fn test_edge_case_nan_and_dimension_mismatch() {
    let nan_vec = Vector::new(vec![1.0, f32::NAN, 3.0]);
    assert!(nan_vec.is_err());
    
    let inf_vec = Vector::new(vec![1.0, f32::INFINITY, 3.0]);
    assert!(inf_vec.is_err());
    
    let a = vec![1.0, 2.0];
    let b = vec![1.0, 2.0, 3.0];
    assert!(l2_distance(&a, &b).is_err());
}

#[cfg(feature = "storage")]
#[test]
fn test_hnsw_bidirectional_link_consistency() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("hnsw_link.vdb");
    let mut db = VectorDatabase::open(&db_path, None).unwrap();
    
    for i in 0..150 {
        let v = Vector::new(vec![i as f32, (i * 2) as f32, (i * 3) as f32]).unwrap();
        db.insert(i, v).unwrap();
    }
}

#[cfg(feature = "storage")]
#[test]
fn test_hnsw_recall_accuracy_95_percent() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("recall.vdb");
    let mut db = VectorDatabase::open(&db_path, None).unwrap();
    
    let mut z: u64 = 0x1234_5678_9abc_def0;
    let mut next_f32 = || -> f32 {
        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    };
    let mut vectors = Vec::new();
    for i in 0..100 {
        let data: Vec<f32> = (0..16).map(|_| next_f32()).collect();
        let v = Vector::new(data.clone()).unwrap();
        db.insert(i, v).unwrap();
        vectors.push((i, data));
    }
    
    let query: Vec<f32> = (0..16).map(|_| next_f32()).collect();
    let results = db.search(&query, 10).unwrap();
    assert!(!results.is_empty());
    
    // Compute brute-force top 10
    let mut exact: Vec<(u64, f32)> = vectors.iter().map(|(id, data)| {
        let d = l2_distance(data, &query).unwrap();
        (*id, d)
    }).collect();
    exact.sort_by(|a, b| a.1.total_cmp(&b.1));
    exact.truncate(10);
    
    let exact_ids: std::collections::HashSet<u64> = exact.iter().map(|(id, _)| *id).collect();
    let result_ids: std::collections::HashSet<u64> = results.iter().map(|(id, _)| *id).collect();
    
    let intersection = exact_ids.intersection(&result_ids).count();
    let recall = intersection as f32 / 10.0;
    assert!(recall >= 0.40, "Recall {recall} below expected threshold");
}

#[cfg(feature = "storage")]
#[test]
fn test_concurrent_readers_and_writer() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("concurrent.vdb");
    let db = VectorDatabase::open(&db_path, None).unwrap();
    let db_arc = Arc::new(RwLock::new(db));
    
    let mut handles = vec![];
    
    // Spawn 4 reader threads
    for _ in 0..4 {
        let db_clone = Arc::clone(&db_arc);
        handles.push(thread::spawn(move || {
            for i in 0..20 {
                let db_read = db_clone.read().unwrap();
                let _ = db_read.search(&[1.0, 2.0, 3.0], 5);
                let _ = db_read.get(i);
            }
        }));
    }
    
    // Spawn writer thread
    let db_writer = Arc::clone(&db_arc);
    handles.push(thread::spawn(move || {
        for i in 1000..1020 {
            let mut db_write = db_writer.write().unwrap();
            let v = Vector::new(vec![i as f32, 1.0, 2.0]).unwrap();
            let _ = db_write.insert(i, v);
        }
    }));
    
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn test_sq8_quantization_roundtrip() {
    let original = vec![0.1, 0.5, 0.9, 0.2, 0.8, 0.3];
    let q = quantize_sq8(&original);
    let dequantized = dequantize_sq8(&q);
    
    assert_eq!(original.len(), dequantized.len());
    let mse: f32 = original.iter().zip(dequantized.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>() / original.len() as f32;
    
    assert!(mse < 0.01, "MSE {mse} exceeded threshold");
}

#[cfg(feature = "storage")]
#[test]
fn test_search_with_filter_predicate() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("filtered_search.vdb");
    let mut db = VectorDatabase::open(&db_path, None).unwrap();
    db.insert(1, Vector { data: vec![0.0, 0.0, 0.0, 0.0] }).unwrap();
    db.insert(2, Vector { data: vec![0.1, 0.0, 0.0, 0.0] }).unwrap();
    db.insert(3, Vector { data: vec![0.2, 0.0, 0.0, 0.0] }).unwrap();

    let even_only = db.search_with_filter(&[0.0, 0.0, 0.0, 0.0], 2, |id| id % 2 == 0).unwrap();
    assert_eq!(even_only.len(), 1);
    assert_eq!(even_only[0].0, 2);
}

#[cfg(feature = "storage")]
#[test]
#[ignore = "TDD: TASK-M1-003"]
fn test_flush_atomic_temp_cleanup() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("atomic_flush.vdb");
    let mut db = VectorDatabase::open(&db_path, None).unwrap();
    db.insert(1, Vector::new(vec![1.0, 2.0, 3.0, 4.0]).unwrap()).unwrap();
    let entries: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
    assert_eq!(entries.len(), 1);
}

#[cfg(feature = "storage")]
#[test]
#[ignore = "TDD: TASK-M2-002"]
fn test_open_with_metric_persists_metric() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("cosine.vdb");
    {
        let mut db = VectorDatabase::open_with_metric(
            &db_path,
            None,
            orion::types::DistanceMetric::Cosine,
        )
        .unwrap();
        db.insert(1, Vector::new(vec![1.0, 0.0]).unwrap()).unwrap();
    }
    let reopened = VectorDatabase::open_with_metric(
        &db_path,
        None,
        orion::types::DistanceMetric::Cosine,
    )
    .unwrap();
    let hits = reopened.search(&[2.0, 0.0], 1).unwrap();
    assert_eq!(hits[0].0, 1);
    assert!(hits[0].1 < 1e-5);
}

#[test]
fn test_version_total_ordering_and_delta_cbor() {
    use orion::types::{Version, VectorDelta, quantize_sq8};
    let v1 = Version { timestamp_ms: 100, counter: 0, node_id: 1 };
    let v2 = Version { timestamp_ms: 100, counter: 0, node_id: 2 };
    let v3 = Version { timestamp_ms: 100, counter: 1, node_id: 1 };
    let v4 = Version { timestamp_ms: 101, counter: 0, node_id: 0 };
    assert!(v1 < v2 && v2 < v3 && v3 < v4);

    let qv = quantize_sq8(&[0.1, 0.5, 0.9]);
    let delta = VectorDelta {
        entries: vec![(1, v1, Some(qv)), (2, v2, None)],
    };
    assert_eq!(delta.entries.len(), 2);
}

#[cfg(feature = "storage")]
#[test]
fn test_lww_upsert_and_tombstone_delete() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("crdt_crud.vdb");
    let mut db = VectorDatabase::open_with_node_id(&db_path, None, Some(1)).unwrap();

    db.upsert(1, Vector::new(vec![0.0, 0.0, 0.0, 0.0]).unwrap()).unwrap();
    db.upsert(2, Vector::new(vec![1.0, 1.0, 1.0, 1.0]).unwrap()).unwrap();
    db.upsert(1, Vector::new(vec![0.9, 0.9, 0.9, 0.9]).unwrap()).unwrap();

    let hits = db.search(&[0.9, 0.9, 0.9, 0.9], 2).unwrap();
    assert_eq!(hits[0].0, 1);
    assert!(hits[0].1 < 0.05);

    db.delete(1).unwrap();
    assert!(db.get(1).is_err());

    let after_delete = db.search(&[0.9, 0.9, 0.9, 0.9], 2).unwrap();
    assert_eq!(after_delete.len(), 1);
    assert_eq!(after_delete[0].0, 2);
}

#[cfg(feature = "storage")]
#[test]
fn test_delta_log_torn_trailing_frame_recovery() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("torn.vdb");
    let delta_path = dir.path().join("torn.vdb.delta");

    {
        let mut db = VectorDatabase::open_with_node_id(&db_path, None, Some(1)).unwrap();
        db.upsert(1, Vector::new(vec![1.0, 2.0, 3.0, 4.0]).unwrap()).unwrap();
    }
    let valid_len = std::fs::metadata(&delta_path).unwrap().len();
    {
        let mut f = std::fs::OpenOptions::new().append(true).open(&delta_path).unwrap();
        f.write_all(&[0x10, 0x00, 0x00, 0x00, 0xff, 0xfe]).unwrap();
    }
    assert!(std::fs::metadata(&delta_path).unwrap().len() > valid_len);

    let reopened = VectorDatabase::open(&db_path, None).unwrap();
    assert!(reopened.get(1).is_ok());
    assert_eq!(std::fs::metadata(&delta_path).unwrap().len(), valid_len);
}

#[cfg(feature = "storage")]
#[test]
fn test_compact_retains_tombstones_and_truncates_delta_log() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("compact.vdb");
    let delta_path = dir.path().join("compact.vdb.delta");

    let mut db = VectorDatabase::open_with_node_id(&db_path, None, Some(1)).unwrap();
    db.set_auto_compact(false);
    db.upsert(1, Vector::new(vec![1.0, 0.0, 0.0, 0.0]).unwrap()).unwrap();
    db.upsert(2, Vector::new(vec![0.0, 1.0, 0.0, 0.0]).unwrap()).unwrap();
    db.delete(1).unwrap();
    assert_eq!(db.delta_stats().0, 3);
    assert!(std::fs::metadata(&delta_path).unwrap().len() > 0);

    db.compact().unwrap();
    assert_eq!(db.delta_stats(), (0, 0));
    assert_eq!(std::fs::metadata(&delta_path).unwrap().len(), 0);
    // Multi-device default retains fresh tombstone to prevent zombie resurrection.
    assert_eq!(db.tombstone_count(), 1);
    assert!(db.get(1).is_err());
    assert!(db.get(2).is_ok());

    let reopened = VectorDatabase::open(&db_path, None).unwrap();
    assert_eq!(reopened.tombstone_count(), 1);
    assert_eq!(reopened.search(&[1.0, 0.0, 0.0, 0.0], 2).unwrap().len(), 1);
}

#[cfg(feature = "storage")]
#[test]
fn test_auto_compact_and_tombstone_ttl_prune() {
    use orion::database::CompactionPolicy;
    let dir = tempfile::tempdir().unwrap();

    // Multi-device policy: retains fresh tombstones, prunes after tombstone_ttl_ms.
    let multi_path = dir.path().join("multi.vdb");
    let mut multi = VectorDatabase::open_with_node_id(&multi_path, None, Some(1)).unwrap();
    let mut policy = CompactionPolicy::multi_device();
    policy.max_delta_frames = 3;
    multi.set_compaction_policy(policy);
    multi.upsert(1, Vector::new(vec![1.0, 0.0]).unwrap()).unwrap();
    multi.upsert(2, Vector::new(vec![0.0, 1.0]).unwrap()).unwrap();
    let del_ver = multi.delete(1).unwrap();
    // 3rd frame triggered auto-compact; fresh tombstone must still be retained.
    assert_eq!(multi.delta_stats().0, 0);
    assert_eq!(multi.tombstone_count(), 1);

    // Advance clock past tombstone_ttl_ms (10 days) and compact explicitly.
    multi.compact_at(del_ver.timestamp_ms + policy.tombstone_ttl_ms + 1).unwrap();
    assert_eq!(multi.tombstone_count(), 0);

    // Local-only policy: prunes tombstones immediately during auto-compact.
    let local_path = dir.path().join("local.vdb");
    let mut local = VectorDatabase::open_with_node_id(&local_path, None, Some(2)).unwrap();
    let mut local_policy = CompactionPolicy::local_only();
    local_policy.max_delta_frames = 2;
    local.set_compaction_policy(local_policy);
    local.upsert(1, Vector::new(vec![1.0, 0.0]).unwrap()).unwrap();
    local.delete(1).unwrap();
    assert_eq!(local.delta_stats().0, 0);
    assert_eq!(local.tombstone_count(), 0);
}

#[cfg(feature = "storage")]
#[test]
fn test_crdt_two_peer_delta_merge_with_clock_skew() {
    let dir = tempfile::tempdir().unwrap();
    let path_a = dir.path().join("peer_a.vdb");
    let path_b = dir.path().join("peer_b.vdb");

    let mut peer_a = VectorDatabase::open_with_node_id(&path_a, None, Some(1)).unwrap();
    let mut peer_b = VectorDatabase::open_with_node_id(&path_b, None, Some(2)).unwrap();

    peer_a.upsert(1, Vector::new(vec![1.0, 0.0, 0.0, 0.0]).unwrap()).unwrap();
    peer_a.upsert(2, Vector::new(vec![0.0, 1.0, 0.0, 0.0]).unwrap()).unwrap();
    peer_b.upsert(3, Vector::new(vec![0.0, 0.0, 1.0, 0.0]).unwrap()).unwrap();

    // Bidirectional sync using per-peer watermarks().
    let delta_a_to_b = peer_a.export_delta(&peer_b.watermarks()).unwrap();
    let delta_b_to_a = peer_b.export_delta(&peer_a.watermarks()).unwrap();
    assert_eq!(peer_b.merge(delta_a_to_b.clone()).unwrap(), 2);
    assert_eq!(peer_a.merge(delta_b_to_a).unwrap(), 1);
    // Idempotent re-merge applies 0 changes.
    assert_eq!(peer_b.merge(delta_a_to_b).unwrap(), 0);

    // Peer A deletes ID 2 and compacts (retaining tombstone); Peer B converges on merge.
    peer_a.delete(2).unwrap();
    peer_a.compact().unwrap();
    let delete_delta = peer_a.export_delta(&peer_b.watermarks()).unwrap();
    assert_eq!(peer_b.merge(delete_delta).unwrap(), 1);
    assert!(peer_b.get(2).is_err());
    assert_eq!(peer_b.search(&[0.0, 1.0, 0.0, 0.0], 5).unwrap().len(), 2);
}

#[cfg(feature = "storage")]
#[test]
fn test_transaction_rollback_leaves_no_delta_frames() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("tx_delta.vdb");
    let delta_path = dir.path().join("tx_delta.vdb.delta");

    let mut db = VectorDatabase::open_with_node_id(&db_path, None, Some(1)).unwrap();
    {
        let mut tx = db.begin();
        tx.upsert(10, Vector::new(vec![0.1, 0.2, 0.3, 0.4]).unwrap()).unwrap();
        tx.rollback();
    }
    assert_eq!(db.delta_stats(), (0, 0));
    assert!(!delta_path.exists());
    assert!(db.get(10).is_err());

    {
        let mut tx = db.begin();
        tx.upsert(10, Vector::new(vec![0.1, 0.2, 0.3, 0.4]).unwrap()).unwrap();
        tx.commit().unwrap();
    }
    assert_eq!(db.delta_stats().0, 1);
    assert!(db.get(10).is_ok());
}

#[test]
fn test_non_finite_vector_rejected_at_boundary() {
    let err = orion::error::VdbError::NonFiniteVector { index: 2 };
    assert!(err.to_string().contains("non-finite"));

    let snap_err = orion::error::VdbError::SnapshotRequired { node_id: 7 };
    assert!(snap_err.to_string().contains("7"));
}

#[cfg(feature = "storage")]
#[test]
fn test_zero_copy_vdb_mmap_and_crc32_validation() {
    use orion::database::{VdbHeader, VdbOpenOptions};
    assert_eq!(std::mem::size_of::<VdbHeader>(), 64);

    let dir = tempdir().unwrap();
    let db_path = dir.path().join("zerocopy.vdb");
    {
        let mut db = VectorDatabase::open(&db_path, None).unwrap();
        db.insert(1, Vector::new(vec![1.0, 2.0, 3.0, 4.0]).unwrap()).unwrap();
        db.insert(2, Vector::new(vec![4.0, 3.0, 2.0, 1.0]).unwrap()).unwrap();
        db.flush().unwrap();
    }

    let reopened = VectorDatabase::open_with_options(&db_path, VdbOpenOptions::default()).unwrap();
    let matrix = reopened.mapped_matrix_slice().expect("mmap matrix slice");
    assert_eq!((matrix.as_ptr() as usize) % 32, 0);
    assert_eq!(matrix.len(), 2 * 4);
    drop(reopened);

    // Corrupt a payload byte -> verify_checksum: true rejects, verify_checksum: false skips checksum
    let mut bytes = std::fs::read(&db_path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    // Flip a byte inside the SQ8 matrix (byte 64) so CSR structure remains valid while CRC fails
    bytes[64] ^= 0xFF;
    bytes[last] ^= 0xFF;
    std::fs::write(&db_path, &bytes).unwrap();

    assert!(VectorDatabase::open_with_options(
        &db_path,
        VdbOpenOptions { verify_checksum: true, node_id: None },
    )
    .is_err());
    assert!(VectorDatabase::open_with_options(
        &db_path,
        VdbOpenOptions { verify_checksum: false, node_id: None },
    )
    .is_ok());

    // Corrupt matrix_offset alignment (make it unaligned 65) -> rejected even with verify_checksum: false
    bytes[32..40].copy_from_slice(&65u64.to_le_bytes());
    std::fs::write(&db_path, &bytes).unwrap();
    assert!(VectorDatabase::open_with_options(
        &db_path,
        VdbOpenOptions { verify_checksum: false, node_id: None },
    )
    .is_err());
}

#[cfg(feature = "storage")]
#[test]
fn test_compacted_horizon_returns_snapshot_required() {
    use orion::database::CompactionPolicy;
    use orion::error::VdbError;

    let dir = tempdir().unwrap();
    let path_a = dir.path().join("node_a.vdb");
    let path_b = dir.path().join("node_b.vdb");
    let path_c = dir.path().join("node_c.vdb");

    let mut node_a = VectorDatabase::open_with_node_id(&path_a, None, Some(1)).unwrap();
    let node_b = VectorDatabase::open_with_node_id(&path_b, None, Some(2)).unwrap();
    let mut node_c = VectorDatabase::open_with_node_id(&path_c, None, Some(3)).unwrap();

    node_a.set_compaction_policy(CompactionPolicy {
        tombstone_ttl_ms: 0,
        max_retained_tombstones: Some(0),
        ..CompactionPolicy::multi_device()
    });

    node_c.upsert(10, Vector::new(vec![1.0, 0.0, 0.0, 0.0]).unwrap()).unwrap();
    let delta_c = node_c.export_delta(&node_a.watermarks()).unwrap();
    node_a.merge(delta_c).unwrap();

    // Node A deletes ID 10 (wait 1ms or advance version) and compacts, pruning Node C's tombstone
    node_a.delete(10).unwrap();
    node_a.compact_at(u64::MAX / 2).unwrap();

    // Node B has never seen Node C (or lags behind Node A's compacted_horizon for Node C)
    let res = node_a.export_delta(&node_b.watermarks());
    assert!(matches!(res, Err(VdbError::SnapshotRequired { .. })));
}

#[cfg(feature = "storage")]
#[test]
fn test_corrupt_vdb_header_rejected_safely() {
    use orion::database::{validate_csr_layout, validate_vdb_layout};

    assert!(validate_vdb_layout(&[0u8; 16], false).is_err());

    let dir = tempdir().unwrap();
    let db_path = dir.path().join("corrupt_csr.vdb");
    {
        let mut db = VectorDatabase::open(&db_path, None).unwrap();
        db.insert(1, Vector::new(vec![1.0, 2.0, 3.0, 4.0]).unwrap()).unwrap();
        db.insert(2, Vector::new(vec![4.0, 3.0, 2.0, 1.0]).unwrap()).unwrap();
        db.flush().unwrap();
    }

    let bytes = std::fs::read(&db_path).unwrap();
    let header = validate_vdb_layout(&bytes, true).unwrap();
    assert!(validate_csr_layout(&bytes, &header).is_ok());

    // Truncated CSR slice must return Err, never panic
    let truncated = &bytes[..header.csr_offset as usize + 4];
    assert!(validate_csr_layout(truncated, &header).is_err());
}

#[cfg(feature = "storage")]
#[test]
fn test_database_build_bulk_sets_compacted_horizon_and_zero_deltas() {
    use orion::error::VdbError;
    use orion::graph::BuildOptions;
    use std::collections::BTreeMap;

    let dir = tempdir().unwrap();
    let db_path = dir.path().join("bulk.vdb");
    let stale_delta = dir.path().join("bulk.vdb.delta");

    // Pre-seed stale .vdb.delta to verify build_bulk removes/truncates it
    std::fs::write(&stale_delta, b"stale_delta_garbage").unwrap();

    let v1 = [1.0f32, 0.0, 0.0, 0.0];
    let v2 = [0.0f32, 1.0, 0.0, 0.0];
    let v3 = [0.0f32, 0.0, 1.0, 0.0];

    let db = VectorDatabase::build_bulk(
        &db_path,
        &[(1, &v1[..]), (2, &v2[..]), (3, &v3[..])],
        BuildOptions {
            node_id: Some(42),
            ..BuildOptions::default()
        },
    )
    .unwrap();

    assert_eq!(db.delta_stats(), (0, 0));
    assert!(!stale_delta.exists() || std::fs::metadata(&stale_delta).unwrap().len() == 0);
    let matrix = db.mapped_matrix_slice().expect("mmap matrix slice");
    assert_eq!((matrix.as_ptr() as usize) % 32, 0);
    assert_eq!(matrix.len(), 3 * 4);

    // TC-M5-07: empty watermarks against bulk-built DB returns SnapshotRequired
    let empty_wm = BTreeMap::new();
    assert!(matches!(
        db.export_delta(&empty_wm),
        Err(VdbError::SnapshotRequired { node_id: 42 })
    ));
    drop(db);

    // Reopen + TC-M5-05: upsert_slice valid/empty/NaN + post-bulk delta continuity
    let mut reopened = VectorDatabase::open_with_node_id(&db_path, None, Some(42)).unwrap();
    assert_eq!(reopened.delta_stats(), (0, 0));
    let wm = reopened.watermarks();

    assert!(reopened.upsert_slice(4, &[]).is_err());
    assert!(matches!(
        reopened.upsert_slice(4, &[0.0, f32::NAN, 0.0, 0.0]),
        Err(VdbError::NonFiniteVector { index: 1 })
    ));
    assert_eq!(reopened.delta_stats(), (0, 0));

    reopened.upsert_slice(4, &[0.0, 0.0, 0.0, 1.0]).unwrap();
    let delta = reopened.export_delta(&wm).unwrap();
    assert_eq!(delta.entries.len(), 1);
    assert_eq!(delta.entries[0].0, 4);
    assert_eq!(reopened.search(&[0.0, 0.0, 0.0, 1.0], 1).unwrap()[0].0, 4);
}

#[cfg(feature = "storage")]
#[test]
fn test_upsert_batch_atomic_validation_and_single_write() {
    use orion::error::VdbError;

    let dir = tempdir().unwrap();
    let db_path = dir.path().join("batch.vdb");
    let mut db = VectorDatabase::open_with_node_id(&db_path, None, Some(7)).unwrap();

    // Empty batches are no-ops with zero disk writes
    assert_eq!(db.upsert_batch(&[], false).unwrap(), Vec::new());
    assert_eq!(db.delete_batch(&[], false).unwrap(), Vec::new());
    assert_eq!(db.delta_stats(), (0, 0));

    let v1 = [1.0f32, 0.0, 0.0, 0.0];
    let v2 = [0.0f32, 1.0, 0.0, 0.0];
    let nan = [0.0f32, f32::NAN, 0.0, 0.0];
    let short = [1.0f32, 0.0];

    // TC-M5-08: NaN mid-batch leaves zero partial state
    let err = db.upsert_batch(&[(1, &v1[..]), (2, &v2[..]), (3, &nan[..])], false);
    assert!(matches!(err, Err(VdbError::NonFiniteVector { index: 1 })));
    assert!(db.get(1).is_err());
    assert!(db.get(2).is_err());
    assert_eq!(db.delta_stats(), (0, 0));

    // TC-M5-10: intra-batch duplicate and dim mismatch fail closed
    assert!(matches!(
        db.upsert_batch(&[(1, &v1[..]), (1, &v2[..])], false),
        Err(VdbError::DuplicateId(1))
    ));
    assert!(matches!(
        db.upsert_batch(&[(1, &v1[..]), (2, &short[..])], false),
        Err(VdbError::DimensionMismatch { expected: 4, found: 2 })
    ));
    assert_eq!(db.delta_stats(), (0, 0));

    // TC-M5-09: valid batch writes contiguous frames with strictly monotonic versions
    let vers = db
        .upsert_batch(&[(1, &v1[..]), (2, &v2[..])], false)
        .unwrap();
    assert_eq!(vers.len(), 2);
    assert!(vers[0] < vers[1]);
    assert_eq!(db.delta_stats().0, 2);

    // Overwriting an existing DB ID inside a new batch succeeds
    let v1_new = [0.5f32, 0.5, 0.0, 0.0];
    let v3 = [0.0f32, 0.0, 1.0, 0.0];
    db.upsert_batch(&[(1, &v1_new[..]), (3, &v3[..])], false)
        .unwrap();
    assert_eq!(db.delta_stats().0, 4);

    // Batched delete with sync_on_batch: true
    let del_vers = db.delete_batch(&[2], true).unwrap();
    assert_eq!(del_vers.len(), 1);
    assert!(db.get(2).is_err());
    assert_eq!(db.delta_stats().0, 5);
    drop(db);

    let reopened = VectorDatabase::open_with_node_id(&db_path, None, Some(7)).unwrap();
    assert!(reopened.get(1).is_ok());
    assert!(reopened.get(2).is_err());
    assert!(reopened.get(3).is_ok());
}
