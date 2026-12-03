//! Embedded vector database in pure Rust with a zero-dependency math core,
//! opt-in zero-copy `memmap2` storage, optional `rayon` bulk quantization, and
//! LWW-Element-Map delta CRDT sync.
//!
//! Disabling default features (`default-features = false`) exposes [`types`],
//! [`graph`], and [`error`] with zero external crate dependencies so
//! [`graph::HnswGraph::build_bulk`], per-vector SQ8 quantization, and
//! [`types::adc_l2_sq8`] run in pure in-memory or `wasm32` environments.
//! Enabling the default `storage` feature adds [`database`] with
//! [`database::VectorDatabase::build_bulk`], [`database::VectorDatabase::upsert_slice`],
//! atomic [`database::VectorDatabase::upsert_batch`] and
//! [`database::VectorDatabase::delete_batch`], a 64-byte [`database::VdbHeader`],
//! a 32-byte-aligned SQ8 matrix, flat CSR HNSW persistence, `crc32fast`
//! integrity checks, and length-prefixed `.vdb.delta` logs.
//!
//! # Examples
//!
//! ```
//! use orion::graph::{BuildOptions, HnswGraph};
//! use orion::types::{DistanceMetric, adc_l2_sq8, quantize_sq8};
//!
//! let v1 = [0.1f32, 0.2, 0.3, 0.4];
//! let v2 = [0.9f32, 0.8, 0.7, 0.6];
//! let graph = HnswGraph::build_bulk(
//!     &[(1, &v1[..]), (2, &v2[..])],
//!     BuildOptions::default(),
//! )?;
//!
//! let hits = graph.search(&v1, 1, DistanceMetric::L2)?;
//! assert_eq!(hits[0].0, 1);
//!
//! let qv = quantize_sq8(&v1);
//! let dist = adc_l2_sq8(&v1, &qv)?;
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
