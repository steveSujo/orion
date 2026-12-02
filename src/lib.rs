//! Embedded vector database in pure Rust with a zero-dependency math core,
//! opt-in zero-copy `memmap2` storage, and LWW-Element-Map delta CRDT sync.
//!
//! Disabling default features (`default-features = false`) exposes [`types`],
//! [`graph`], and [`error`] with zero external crate dependencies so the
//! HNSW index, per-vector SQ8 quantizer, and asymmetric distance kernel run in
//! pure in-memory or `wasm32` environments. Enabling the default `storage`
//! feature adds [`database`] with a 64-byte [`database::VdbHeader`], a
//! 32-byte-aligned SQ8 matrix, flat CSR HNSW persistence, `crc32fast`
//! integrity checks, and length-prefixed `.vdb.delta` logs.
//!
//! # Examples
//!
//! ```
//! use orion::graph::{HnswConfig, HnswGraph};
//! use orion::types::{DistanceMetric, adc_l2_sq8, quantize_sq8};
//!
//! let mut graph = HnswGraph::new(HnswConfig::default());
//! graph.insert_slice(1, &[0.1, 0.2, 0.3, 0.4], DistanceMetric::L2)?;
//! graph.insert_slice(2, &[0.9, 0.8, 0.7, 0.6], DistanceMetric::L2)?;
//!
//! let hits = graph.search(&[0.1, 0.2, 0.3, 0.4], 1, DistanceMetric::L2)?;
//! assert_eq!(hits[0].0, 1);
//!
//! let qv = quantize_sq8(&[0.1, 0.2, 0.3, 0.4]);
//! let dist = adc_l2_sq8(&[0.1, 0.2, 0.3, 0.4], &qv)?;
//! assert!(dist < 0.02);
//! # Ok::<(), orion::error::VdbError>(())
//! ```

#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(rustdoc::broken_intra_doc_links)]

#[cfg(feature = "storage")]
#[cfg_attr(docsrs, doc(cfg(feature = "storage")))]
pub mod database;
pub mod error;
pub mod graph;
pub mod types;
