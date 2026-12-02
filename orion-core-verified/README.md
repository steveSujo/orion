# `orion-core-verified`

Formally verified `#![no_std]` LWW-Element-Map CRDT ordering and merge core for [`orion-vdb`](https://crates.io/crates/orion-vdb).

This crate is isolated at a `#![no_std]` crate boundary so Rust enforces zero `std` imports and Charon/Aeneas can extract pointwise CRDT primitives directly into Lean 4 (`lean/OrionCoreVerified.lean`) without traversing `memmap2` or `HnswGraph`.

## Verified Invariants

- `version_cmp` defines a strict total order on `(timestamp_ms, counter, node_id)`.
- `LwwSlot::merge` is unconditionally commutative, associative, and idempotent across all inputs (`LwwSlot` tie-breaks equal versions by tombstone precedence and `payload_hash`).
- `watermark_allows` gates delta exports against per-replica `compacted_horizon` versions.

## License

Dual-licensed under MIT or Apache-2.0.
