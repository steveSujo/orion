use crate::error::VdbError;

#[derive(Debug, Clone, PartialEq)]
pub struct Vector {
    pub data: Vec<f32>,
}

impl Vector {
    pub fn new(data: Vec<f32>) -> Result<Self, VdbError> {
        if data.is_empty() {
            return Err(VdbError::InvalidParameter("Vector cannot be empty".to_string()));
        }
        for &val in &data {
            if val.is_nan() || val.is_infinite() {
                return Err(VdbError::InvalidParameter("Vector contains NaN or Infinite value".to_string()));
            }
        }
        Ok(Self { data })
    }

    pub fn dim(&self) -> usize {
        self.data.len()
    }
}

pub fn validate_finite(slice: &[f32]) -> Result<(), VdbError> {
    if slice.is_empty() {
        return Err(VdbError::InvalidParameter("Vector cannot be empty".to_string()));
    }
    for (index, &val) in slice.iter().enumerate() {
        if !val.is_finite() {
            return Err(VdbError::NonFiniteVector { index });
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedVector {
    pub data: Vec<u8>,
    pub min: f32,
    pub scale: f32,
    pub dim: usize,
}

pub use orion_core_verified::{LwwSlot, NodeId, Version, version_cmp, watermark_allows};

#[derive(Debug, Clone, PartialEq)]
pub struct VectorEntry {
    pub version: Version,
    pub value: Option<QuantizedVector>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VectorDelta {
    pub entries: Vec<(u64, Version, Option<QuantizedVector>)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceMetric {
    L2,
    Cosine,
    DotProduct,
}

pub fn l2_distance(a: &[f32], b: &[f32]) -> Result<f32, VdbError> {
    if a.len() != b.len() {
        return Err(VdbError::DimensionMismatch { expected: a.len(), found: b.len() });
    }
    
    // Deterministic unrolled chunk iteration
    let (chunks_a, remainder_a) = a.as_chunks::<4>();
    let (chunks_b, remainder_b) = b.as_chunks::<4>();

    let sum_chunks: f32 = chunks_a.iter().zip(chunks_b.iter())
        .map(|(chunk_a, chunk_b)| {
            let d0 = chunk_a[0] - chunk_b[0];
            let d1 = chunk_a[1] - chunk_b[1];
            let d2 = chunk_a[2] - chunk_b[2];
            let d3 = chunk_a[3] - chunk_b[3];
            d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
        })
        .sum();

    let sum_remainder: f32 = remainder_a.iter()
        .zip(remainder_b.iter())
        .map(|(x, y)| {
            let diff = x - y;
            diff * diff
        })
        .sum();

    Ok((sum_chunks + sum_remainder).sqrt())
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32, VdbError> {
    if a.len() != b.len() {
        return Err(VdbError::DimensionMismatch { expected: a.len(), found: b.len() });
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return Ok(0.0);
    }
    Ok(dot / (norm_a * norm_b))
}

pub fn dot_product(a: &[f32], b: &[f32]) -> Result<f32, VdbError> {
    if a.len() != b.len() {
        return Err(VdbError::DimensionMismatch { expected: a.len(), found: b.len() });
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    Ok(dot)
}

pub fn quantize_sq8(vector: &[f32]) -> QuantizedVector {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &val in vector {
        if val < min { min = val; }
        if val > max { max = val; }
    }

    // Compute span in f64 so extreme finite bounds (f32::MAX - f32::MIN) never overflow to +Inf.
    let span = (max as f64) - (min as f64);
    let scale = if span == 0.0 || !span.is_finite() {
        0.0
    } else {
        (span / 255.0) as f32
    };

    let data = if scale == 0.0 {
        vec![0u8; vector.len()]
    } else {
        vector.iter().map(|&val| {
            let normalized = ((val as f64) - (min as f64)) / span;
            (normalized * 255.0).round().clamp(0.0, 255.0) as u8
        }).collect()
    };

    QuantizedVector {
        data,
        min,
        scale,
        dim: vector.len(),
    }
}

pub fn dequantize_sq8(quantized: &QuantizedVector) -> Vec<f32> {
    if quantized.scale == 0.0 {
        return vec![quantized.min; quantized.dim];
    }
    quantized.data.iter().map(|&q| {
        quantized.min + (q as f32) * quantized.scale
    }).collect()
}

pub fn adc_l2_sq8_raw(query: &[f32], code: &[u8], min: f32, scale: f32) -> Result<f32, VdbError> {
    if query.len() != code.len() {
        return Err(VdbError::DimensionMismatch {
            expected: query.len(),
            found: code.len(),
        });
    }
    validate_finite(query)?;

    let (q_chunks, q_rem) = query.as_chunks::<8>();
    let (c_chunks, c_rem) = code.as_chunks::<8>();

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut acc4 = 0.0f32;
    let mut acc5 = 0.0f32;
    let mut acc6 = 0.0f32;
    let mut acc7 = 0.0f32;

    for (qc, cc) in q_chunks.iter().zip(c_chunks.iter()) {
        let d0 = qc[0] - (min + (cc[0] as f32) * scale);
        let d1 = qc[1] - (min + (cc[1] as f32) * scale);
        let d2 = qc[2] - (min + (cc[2] as f32) * scale);
        let d3 = qc[3] - (min + (cc[3] as f32) * scale);
        let d4 = qc[4] - (min + (cc[4] as f32) * scale);
        let d5 = qc[5] - (min + (cc[5] as f32) * scale);
        let d6 = qc[6] - (min + (cc[6] as f32) * scale);
        let d7 = qc[7] - (min + (cc[7] as f32) * scale);
        acc0 += d0 * d0;
        acc1 += d1 * d1;
        acc2 += d2 * d2;
        acc3 += d3 * d3;
        acc4 += d4 * d4;
        acc5 += d5 * d5;
        acc6 += d6 * d6;
        acc7 += d7 * d7;
    }

    let mut sum = (acc0 + acc1) + (acc2 + acc3) + (acc4 + acc5) + (acc6 + acc7);
    for (&q, &c) in q_rem.iter().zip(c_rem.iter()) {
        let d = q - (min + (c as f32) * scale);
        sum += d * d;
    }
    Ok(sum.sqrt())
}

pub fn adc_l2_sq8(query: &[f32], quantized: &QuantizedVector) -> Result<f32, VdbError> {
    adc_l2_sq8_raw(query, &quantized.data, quantized.min, quantized.scale)
}

pub fn adc_l2_sq8_scalar(query: &[f32], quantized: &QuantizedVector) -> Result<f32, VdbError> {
    if query.len() != quantized.data.len() {
        return Err(VdbError::DimensionMismatch {
            expected: query.len(),
            found: quantized.data.len(),
        });
    }
    validate_finite(query)?;
    let sum: f32 = query
        .iter()
        .zip(quantized.data.iter())
        .map(|(&q, &c)| {
            let d = q - (quantized.min + (c as f32) * quantized.scale);
            d * d
        })
        .sum();
    Ok(sum.sqrt())
}

pub fn quantized_l2_distance(a: &QuantizedVector, b: &QuantizedVector) -> Result<f32, VdbError> {
    let decomp_a = dequantize_sq8(a);
    let decomp_b = dequantize_sq8(b);
    l2_distance(&decomp_a, &decomp_b)
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(10)]
    fn kani_sq8_finite_quantize_and_adc() {
        let v: [f32; 4] = kani::any();
        let q: [f32; 4] = kani::any();
        for x in v.iter().chain(q.iter()) {
            kani::assume(x.is_finite());
        }
        let qv = quantize_sq8(&v);
        assert!(qv.scale.is_finite());
        let d = adc_l2_sq8(&q, &qv).unwrap();
        assert!(!d.is_nan());
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_rejects_non_finite_inputs() {
        let v: [f32; 4] = kani::any();
        kani::assume(!v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() || !v[3].is_finite());
        let res = validate_finite(&v);
        assert!(matches!(res, Err(VdbError::NonFiniteVector { .. })));
    }
}
