# Orion (`orion-vdb`): Embedded Vector Database in Rust

[![Crates.io](https://img.shields.io/crates/v/orion-vdb.svg)](https://crates.io/crates/orion-vdb)
[![Docs.rs](https://docs.rs/orion-vdb/badge.svg)](https://docs.rs/orion-vdb)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20APACHE-blue.svg)](LICENSE-MIT)
[![Tests](https://github.com/steveSujo/orion/actions/workflows/test.yml/badge.svg)](https://github.com/steveSujo/orion/actions/workflows/test.yml)

`orion-vdb` is an embedded vector database written in pure Rust so applications get HNSW approximate nearest neighbor search, per-vector SQ8 quantization, bulk cold-build, predicate filtering, and LWW-Element-Map delta CRDT sync without running a separate server process.

Storing raw 384-dimensional `f32` vectors exhausts memory quickly on local devices, and per-item transaction commits bottleneck bulk ingestion. `orion-vdb` splits a zero-dependency math core (`types`, `graph`, `error`) from opt-in `storage` (`memmap2` + `crc32fast`) and `rayon` features, pairing `BuildOptions` / `build_bulk` and contiguous `upsert_batch` writes with a 64-byte header, a 32-byte-aligned SQ8 matrix, and a flat CSR HNSW layout.

## Architecture & Design Choices

- **Zero-Dependency Math Core (`default-features = false`):** `HnswGraph`, `quantize_sq8`, `adc_l2_sq8`, and `orion-core-verified` compile with zero external crates, keeping `wasm32` and in-memory workloads lean.
- **Bulk Cold-Build & Atomic Batches:** `HnswGraph::build_bulk` and `VectorDatabase::build_bulk` validate all `&[f32]` slices up front, quantize SQ8 (parallelized when `feature = "rayon"` is enabled), advance `compacted_horizon`, and flush one compacted `.vdb` snapshot with zero `.vdb.delta` frames. `upsert_slice`, `upsert_batch`, and `delete_batch` avoid per-vector `Vec<f32>` allocations and write contiguous CRDT frames with configurable `sync_on_batch`.
- **Per-Vector SQ8 & Asymmetric Distance (`adc_l2_sq8`):** Each `QuantizedVector` stores its own `(min, scale)` computed over an `f64` span so `f32::MAX - f32::MIN` never overflows to `+Inf`. Computing L2 directly over `&[u8]` codes with an 8-lane fast-path avoids reconstructing `f32` slices during graph traversal and lets offline peers exchange quantized deltas without re-quantizing.
- **Aligned `.vdb` v4 Binary Format (`storage` feature):** `VectorDatabase` writes a 64-byte `#[repr(C)]` `VdbHeader`, a 32-byte-aligned `[u8; N * D]` SQ8 matrix, a 4-byte-aligned `(min, scale)` bounds array, and a flat CSR HNSW section checked with `crc32fast` (or skipped via `VdbOpenOptions { verify_checksum: false, .. }`).
- **LWW-Element-Map $\delta$-CRDT & `compacted_horizon`:** `upsert_slice` and soft `delete` stamp `(timestamp_ms, counter, node_id)` versions into length-prefixed binary `.vdb.delta` frames with torn-tail recovery while keeping `HnswGraph` derived locally. `export_delta(&peer.watermarks())` checks per-replica `compacted_horizon` and returns `VdbError::SnapshotRequired` when a lagging peer needs a full snapshot instead of a delta.
- **Formal Verification (Kani + Lean 4):** Bounded model checking in Kani verifies `validate_finite`, `quantize_sq8`/`adc_l2_sq8`, `search_with_filter`, and corrupt header/CSR rejection (`0` failures across all 4 harnesses). Lean 4 (`lean/OrionCoreVerified.lean`) proves `Version` total order plus `LwwSlot::merge` commutativity, associativity, and idempotence with zero `sorry`.

## Verification & Benchmarks (`v0.5.0`)

Measured with `cargo bench --bench vdb_bench --all-features` (`--release`, Criterion) on `orion-vdb` `0.5.0`:

| Benchmark | Measured Mean | 95% Confidence Interval | Notes |
| :--- | :--- | :--- | :--- |
| **`sq8_quantization_384d`** | `13.343 us / op` | `[13.245 us, 13.439 us]` | Per-vector `f64`-span SQ8 quantize + dequantize |
| **`hnsw_search_1k_vectors_top5`** | `68.775 us / op` | `[68.050 us, 69.514 us]` | 1,000 × 384-d vectors, dense `Vec<bool>` visited |
| **`open_40k_256d_verify_false`** | `144.29 ms` | `[141.52 ms, 147.44 ms]` | 40,000 × 256-d cold open (CRC32 skipped) |
| **`open_40k_256d_verify_true`** | `125.44 ms` | `[123.25 ms, 128.38 ms]` | 40,000 × 256-d cold open + `crc32fast` verify |

Run the full local verification suite:

```bash
cargo test --no-default-features
cargo test --no-default-features --features rayon
cargo test --no-default-features --features storage
cargo test --workspace --all-features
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
use orion::graph::BuildOptions;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let v1 = [0.1f32, 0.2, 0.3, 0.4];
    let v2 = [0.9f32, 0.8, 0.7, 0.6];

    let mut peer_a = VectorDatabase::build_bulk(
        "peer_a.vdb",
        &[(1, &v1[..]), (2, &v2[..])],
        BuildOptions {
            node_id: Some(1),
            ..BuildOptions::default()
        },
    )?;
    let wm = peer_a.watermarks();

    let v3 = [0.15f32, 0.25, 0.35, 0.45];
    peer_a.upsert_batch(&[(3, &v3[..])], true)?;

    let mut peer_b = VectorDatabase::open_with_node_id("peer_b.vdb", None, Some(2))?;
    let delta = peer_a.export_delta(&wm)?;
    peer_b.merge(delta)?;

    let hits = peer_b.search_with_filter(&v3, 1, |id| id != 2)?;
    assert_eq!(hits[0].0, 3);
    Ok(())
}
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
