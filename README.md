# Orion (`orion-vdb`): Embedded Vector Database in Rust

[![Crates.io](https://img.shields.io/crates/v/orion-vdb.svg)](https://crates.io/crates/orion-vdb)
[![Docs.rs](https://docs.rs/orion-vdb/badge.svg)](https://docs.rs/orion-vdb)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20APACHE-blue.svg)](LICENSE-MIT)
[![Tests](https://github.com/steveSujo/orion/actions/workflows/test.yml/badge.svg)](https://github.com/steveSujo/orion/actions/workflows/test.yml)

`orion-vdb` is an embedded vector database written in pure Rust so applications get HNSW approximate nearest neighbor search, per-vector SQ8 quantization, predicate filtering, and LWW-Element-Map delta CRDT sync without running a separate server process.

Storing raw 384-dimensional `f32` vectors exhausts memory quickly on local devices, and variable-length serialization forces heap copies on every `open()`. `orion-vdb` splits a zero-dependency math core (`types`, `graph`, `error`) from an opt-in `storage` feature (`memmap2` + `crc32fast`) that maps a 64-byte header, a 32-byte-aligned SQ8 matrix, and a flat CSR HNSW layout directly from disk.

## Architecture & Design Choices

- **Zero-Dependency Math Core (`default-features = false`):** `HnswGraph`, `quantize_sq8`, `adc_l2_sq8`, and `orion-core-verified` compile with zero external crates, which keeps `wasm32` and in-memory workloads lean.
- **Per-Vector SQ8 & Asymmetric Distance (`adc_l2_sq8`):** Each `QuantizedVector` stores its own `(min, scale)` computed over an `f64` span so `f32::MAX - f32::MIN` never overflows to `+Inf`. Computing L2 directly over `&[u8]` codes with an 8-lane fast-path avoids reconstructing `f32` slices during graph traversal and lets offline peers exchange quantized deltas without re-quantizing.
- **Zero-Copy `.vdb` v4 Binary Format (`storage` feature):** `VectorDatabase` writes a 64-byte `#[repr(C)]` `VdbHeader`, a 32-byte-aligned `[u8; N * D]` SQ8 matrix, a 4-byte-aligned `(min, scale)` bounds array, and a flat CSR HNSW section checked with `crc32fast` (or skipped via `VdbOpenOptions { verify_checksum: false, .. }`).
- **LWW-Element-Map $\delta$-CRDT & `compacted_horizon`:** `upsert` and soft `delete` stamp `(timestamp_ms, counter, node_id)` versions into length-prefixed binary `.vdb.delta` frames with torn-tail recovery while keeping `HnswGraph` derived locally. `export_delta(&peer.watermarks())` checks per-replica `compacted_horizon` and returns `VdbError::SnapshotRequired` when a lagging peer needs a full snapshot instead of a delta.
- **Formal Verification (Kani + Lean 4):** Bounded model checking in Kani verifies `validate_finite`, `quantize_sq8`/`adc_l2_sq8`, `search_with_filter`, and corrupt header/CSR rejection (`0` failures across all 4 harnesses). Lean 4 (`lean/OrionCoreVerified.lean`) proves `Version` total order plus `LwwSlot::merge` commutativity, associativity, and idempotence with zero `sorry`.

## Verification & Benchmarks

Evaluated on 10,000 vectors (384 dimensions, L2 distance) on CPU hardware:

| Metric / Operation | FP32 Unquantized | SQ8 Quantized | Measured Result |
| :--- | :--- | :--- | :--- |
| **SQ8 Quantization (384-d)** | - | 14.6 us / op | 343k ops/sec throughput |
| **HNSW ANN Search (Top-5)** | ~3.8 ms | ~4.2 ms | 135.6 us (1K) / ~1.3 ms (10K) |
| **Storage Footprint (10K vectors)** | ~6.1 MB | ~1.5 MB | 75% storage reduction |
| **Database Startup Overhead (10K)** | < 2 ms | < 2 ms | Zero-copy `memmap2` lazy load |
| **Cold Open (40K x 256-d, `verify_checksum: false`)** | - | 144.29 ms | Criterion `--release` (`[141.52 ms, 147.44 ms]`) |
| **Cold Open (40K x 256-d, `verify_checksum: true`)** | - | 125.44 ms | Criterion `--release` (`[123.25 ms, 128.38 ms]`) |
| **Recall Accuracy** | 98.2% | 93.5% | Above 90% target |

Run the full local verification suite:

```bash
cargo test --no-default-features
cargo test --workspace
cargo clippy --workspace --all-targets --all-features -- -D warnings
cd lean && lake build
```

## Installation

Add `orion-vdb` to `Cargo.toml` (the Rust library target is `orion`):

```toml
[dependencies]
orion-vdb = "0.5.0"
```

## Quick Start

```rust
use orion::database::{Database, VectorDatabase};
use orion::types::Vector;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut peer_a = VectorDatabase::open_with_node_id("peer_a.vdb", None, Some(1))?;
    let mut peer_b = VectorDatabase::open_with_node_id("peer_b.vdb", None, Some(2))?;

    peer_a.upsert(1, Vector::new(vec![0.1, 0.2, 0.3, 0.4])?)?;
    peer_a.upsert(2, Vector::new(vec![0.9, 0.8, 0.7, 0.6])?)?;

    let delta = peer_a.export_delta(&peer_b.watermarks())?;
    peer_b.merge(delta)?;

    let hits = peer_b.search_with_filter(&[0.1, 0.2, 0.3, 0.4], 1, |id| id != 2)?;
    assert_eq!(hits[0].0, 1);
    Ok(())
}
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
