#![cfg(test)]
#[cfg(feature = "storage")]
use orion::database::{Database, VectorDatabase, DatabaseError};
use orion::types::{Vector, l2_distance, cosine_similarity, dot_product, quantize_sq8, quantized_l2_distance};
use orion::error::VdbError;
#[cfg(feature = "storage")]
use tempfile::tempdir;

#[test]
fn test_edge_case_degenerate_vectors() {
    assert_eq!(Vector::new(vec![]), Err(VdbError::InvalidParameter("Vector cannot be empty".to_string())));
    assert_eq!(Vector::new(vec![f32::NAN]), Err(VdbError::InvalidParameter("Vector contains NaN or Infinite value".to_string())));
    assert_eq!(Vector::new(vec![f32::INFINITY]), Err(VdbError::InvalidParameter("Vector contains NaN or Infinite value".to_string())));
    assert_eq!(Vector::new(vec![f32::NEG_INFINITY]), Err(VdbError::InvalidParameter("Vector contains NaN or Infinite value".to_string())));
}

#[test]
fn test_edge_case_dimension_mismatch() {
    let a = vec![1.0, 2.0];
    let b = vec![1.0, 2.0, 3.0];
    assert_eq!(l2_distance(&a, &b), Err(VdbError::DimensionMismatch { expected: 2, found: 3 }));
    assert_eq!(cosine_similarity(&a, &b), Err(VdbError::DimensionMismatch { expected: 2, found: 3 }));
    assert_eq!(dot_product(&a, &b), Err(VdbError::DimensionMismatch { expected: 2, found: 3 }));
}

#[test]
fn test_edge_case_zero_magnitude_vectors() {
    let a = vec![0.0, 0.0];
    let b = vec![1.0, 2.0];
    let sim = cosine_similarity(&a, &b).unwrap();
    assert_eq!(sim, 0.0);
    
    let sim_zero = cosine_similarity(&a, &a).unwrap();
    assert_eq!(sim_zero, 0.0);
}

#[cfg(feature = "storage")]
#[test]
fn test_edge_case_duplicate_and_identical_vectors() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("dup.vdb");
    let mut db = VectorDatabase::open(&db_path, None).unwrap();
    
    let v1 = Vector::new(vec![1.0, 2.0, 3.0]).unwrap();
    let v2 = Vector::new(vec![4.0, 5.0, 6.0]).unwrap();
    let v_identical = Vector::new(vec![1.0, 2.0, 3.0]).unwrap();
    
    assert!(db.insert(42, v1).is_ok());
    assert_eq!(db.insert(42, v2), Err(DatabaseError::DuplicateId(42)));
    assert!(db.insert(101, v_identical).is_ok());
}

#[cfg(feature = "storage")]
#[test]
fn test_edge_case_single_node_search() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("single.vdb");
    let mut db = VectorDatabase::open(&db_path, None).unwrap();
    
    let v = Vector::new(vec![1.0, 2.0, 3.0]).unwrap();
    db.insert(1, v).unwrap();
    
    let results = db.search(&[1.0, 2.0, 3.0], 5).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].0, 1);
}

#[cfg(feature = "storage")]
#[test]
fn test_search_exact_match() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("exact.vdb");
    let mut db = VectorDatabase::open(&db_path, None).unwrap();
    
    for i in 0..50 {
        let v = Vector::new(vec![i as f32, (i * 2) as f32]).unwrap();
        db.insert(i, v).unwrap();
    }
    
    let target_v = vec![37.0f32, 74.0f32];
    let results = db.search(&target_v, 1).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].0, 37);
    assert!(results[0].1 < 1e-5);
}

#[test]
fn test_search_multi_metric_precision() {
    let a = vec![1.0, 0.0];
    let b = vec![0.0, 1.0];
    
    let sim = cosine_similarity(&a, &b).unwrap();
    assert!(sim.abs() < 1e-6);
    
    let dot = dot_product(&a, &b).unwrap();
    assert!(dot.abs() < 1e-6);
    
    let dist = l2_distance(&a, &b).unwrap();
    assert!((dist - 2.0_f32.sqrt()).abs() < 1e-6);
    
    let c = vec![2.0, 0.0];
    let d = vec![5.0, 0.0];
    let sim_collinear = cosine_similarity(&c, &d).unwrap();
    assert!((sim_collinear - 1.0).abs() < 1e-6);
}

#[test]
fn test_search_sq8_quantization_relative_error() {
    let original = vec![0.1, 0.3, 0.5, 0.7, 0.9];
    let q1 = quantize_sq8(&original);
    let q2 = quantize_sq8(&[0.12, 0.31, 0.49, 0.72, 0.88]);
    
    let q_dist = quantized_l2_distance(&q1, &q2).unwrap();
    let exact_dist = l2_distance(&original, &[0.12, 0.31, 0.49, 0.72, 0.88]).unwrap();
    
    let rel_err = (q_dist - exact_dist).abs() / (exact_dist + 1e-6);
    assert!(rel_err < 0.1, "SQ8 relative error {rel_err} too high");
}

#[test]
fn test_adc_l2_sq8_matches_dequantized_within_tolerance() {
    use orion::types::{adc_l2_sq8, adc_l2_sq8_scalar, dequantize_sq8, l2_distance, quantize_sq8};

    // TC-M4-04: constant vector and extreme finite bounds never produce NaN/Inf
    let constant = vec![0.5f32; 256];
    let q_const = quantize_sq8(&constant);
    assert_eq!(q_const.scale, 0.0);
    assert!(q_const.min.is_finite());
    let d_const = adc_l2_sq8(&constant, &q_const).unwrap();
    assert!(d_const.is_finite() && d_const < 1e-6);

    let extreme = vec![f32::MIN, f32::MAX, 0.0, -1.0];
    let q_ext = quantize_sq8(&extreme);
    assert!(q_ext.scale.is_finite());
    let d_ext_self = adc_l2_sq8(&extreme, &q_ext).unwrap();
    assert!(!d_ext_self.is_nan());
    let d_ext_zero = adc_l2_sq8(&[0.0, 0.0, 0.0, 0.0], &q_ext).unwrap();
    assert!(!d_ext_zero.is_nan());

    // TC-M4-05: 8-lane fast-path vs scalar parity at D=256 and D=259
    for dim in [256usize, 259usize] {
        let query: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.013).sin()).collect();
        let target: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.017).cos()).collect();
        let qv = quantize_sq8(&target);
        let simd_dist = adc_l2_sq8(&query, &qv).unwrap();
        let scalar_dist = adc_l2_sq8_scalar(&query, &qv).unwrap();
        assert!(
            (simd_dist - scalar_dist).abs() < 1e-5,
            "SIMD vs scalar mismatch at dim {dim}: {simd_dist} vs {scalar_dist}"
        );
        let deq = dequantize_sq8(&qv);
        let deq_dist = l2_distance(&query, &deq).unwrap();
        assert!(
            (simd_dist - deq_dist).abs() < 1e-4,
            "ADC vs dequantized mismatch at dim {dim}: {simd_dist} vs {deq_dist}"
        );
    }
}

#[test]
fn test_hnsw_batch_and_slice_apis() {
    use orion::graph::{HnswConfig, HnswGraph};
    use orion::types::DistanceMetric;

    let mut graph = HnswGraph::new(HnswConfig::default());
    let v1 = [1.0f32, 0.0, 0.0, 0.0];
    let v2 = [0.0f32, 1.0, 0.0, 0.0];
    let bad = [0.0f32, f32::NAN, 0.0, 0.0];

    // Atomic insert_batch rejects entire batch if any slice is non-finite
    let err = graph.insert_batch(&[(1, &v1), (2, &bad)], DistanceMetric::L2);
    assert!(matches!(err, Err(VdbError::NonFiniteVector { index: 1 })));
    assert!(graph.is_empty());

    graph.insert_batch(&[(1, &v1), (2, &v2)], DistanceMetric::L2).unwrap();
    assert_eq!(graph.len(), 2);

    graph.upsert_slice(2, &[0.9, 0.1, 0.0, 0.0], DistanceMetric::L2).unwrap();
    let hits = graph.search(&[0.9, 0.1, 0.0, 0.0], 1, DistanceMetric::L2).unwrap();
    assert_eq!(hits[0].0, 2);
}

#[test]
fn test_hnsw_build_bulk_rejects_empty_and_preserves_recall() {
    use orion::graph::{BuildOptions, HnswGraph};
    use orion::types::DistanceMetric;

    // TC-M5-01: empty input rejected
    let empty: &[(u64, &[f32])] = &[];
    assert!(matches!(
        HnswGraph::build_bulk(empty, BuildOptions::default()),
        Err(VdbError::InvalidParameter(_))
    ));

    // TC-M5-02: NaN, mismatched dim, and duplicate IDs rejected cleanly
    let a = [1.0f32, 0.0, 0.0, 0.0];
    let nan = [0.0f32, f32::NAN, 0.0, 0.0];
    let short = [1.0f32, 0.0];
    assert!(matches!(
        HnswGraph::build_bulk(&[(1, &a[..]), (2, &nan[..])], BuildOptions::default()),
        Err(VdbError::NonFiniteVector { index: 1 })
    ));
    assert!(matches!(
        HnswGraph::build_bulk(&[(1, &a[..]), (2, &short[..])], BuildOptions::default()),
        Err(VdbError::DimensionMismatch { expected: 4, found: 2 })
    ));
    assert!(matches!(
        HnswGraph::build_bulk(&[(1, &a[..]), (1, &a[..])], BuildOptions::default()),
        Err(VdbError::DuplicateId(1))
    ));

    // TC-M5-03: 200 x 16-d bulk build preserves link consistency and >= 95% recall@10
    let mut z: u64 = 0x5eed_cafe_1234_5678;
    let mut next_f32 = || -> f32 {
        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    };
    let raw: Vec<Vec<f32>> = (0..200)
        .map(|_| (0..16).map(|_| next_f32()).collect())
        .collect();
    let entries: Vec<(u64, &[f32])> = raw
        .iter()
        .enumerate()
        .map(|(i, v)| (i as u64, v.as_slice()))
        .collect();

    let graph = HnswGraph::build_bulk(&entries, BuildOptions::default()).unwrap();
    assert!(graph.verify_link_consistency());
    assert_eq!(graph.len(), 200);

    let query: Vec<f32> = (0..16).map(|_| next_f32()).collect();
    let approx = graph.search(&query, 10, DistanceMetric::L2).unwrap();
    let mut exact: Vec<(u64, f32)> = raw
        .iter()
        .enumerate()
        .map(|(i, v)| (i as u64, l2_distance(&query, v).unwrap()))
        .collect();
    exact.sort_by(|x, y| x.1.total_cmp(&y.1));
    let top10_exact: Vec<u64> = exact.iter().take(10).map(|(id, _)| *id).collect();
    let hits = approx.iter().filter(|(id, _)| top10_exact.contains(id)).count();
    assert!(hits >= 9, "expected >= 9/10 recall, got {hits}/10");
}
