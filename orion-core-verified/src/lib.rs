//! Formally verified `#![no_std]` LWW-Element-Map CRDT ordering and merge core
//! for [`orion-vdb`](https://crates.io/crates/orion-vdb).
//!
//! Isolating these primitives in a standalone `#![no_std]` crate guarantees zero
//! `std` dependencies at compile time and provides a clean crate boundary for
//! Charon/Aeneas extraction into Lean 4.

#![no_std]

use core::cmp::Ordering;

pub type NodeId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Version {
    pub timestamp_ms: u64,
    pub counter: u64,
    pub node_id: NodeId,
}

pub const fn version_cmp(a: Version, b: Version) -> Ordering {
    if a.timestamp_ms < b.timestamp_ms {
        Ordering::Less
    } else if a.timestamp_ms > b.timestamp_ms {
        Ordering::Greater
    } else if a.counter < b.counter {
        Ordering::Less
    } else if a.counter > b.counter {
        Ordering::Greater
    } else if a.node_id < b.node_id {
        Ordering::Less
    } else if a.node_id > b.node_id {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LwwSlot {
    pub version: Version,
    pub is_tombstone: bool,
    pub payload_hash: u64,
}

impl LwwSlot {
    /// Joins two LWW slots under a strict total order:
    /// 1. Higher `Version` wins.
    /// 2. On equal `Version`, tombstone (`true`) beats live (`false`).
    /// 3. On equal `Version` and tombstone flag, higher `payload_hash` wins.
    ///
    /// Because this is `max` on a total order, `merge` is unconditionally
    /// commutative, associative, and idempotent for all inputs.
    pub const fn merge(a: Self, b: Self) -> Self {
        match version_cmp(a.version, b.version) {
            Ordering::Greater => a,
            Ordering::Less => b,
            Ordering::Equal => {
                if a.is_tombstone && !b.is_tombstone {
                    a
                } else if !a.is_tombstone && b.is_tombstone {
                    b
                } else if a.payload_hash >= b.payload_hash {
                    a
                } else {
                    b
                }
            }
        }
    }
}

/// Returns true when a peer's watermark for `origin` has not fallen behind `horizon`.
pub const fn watermark_allows(peer_watermark: Option<Version>, horizon: Version) -> bool {
    match peer_watermark {
        Some(w) => !matches!(version_cmp(w, horizon), Ordering::Less),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lww_slot_merge_laws() {
        let v1 = Version { timestamp_ms: 10, counter: 0, node_id: 1 };
        let v2 = Version { timestamp_ms: 10, counter: 0, node_id: 2 };
        let a = LwwSlot { version: v1, is_tombstone: false, payload_hash: 42 };
        let b = LwwSlot { version: v1, is_tombstone: true, payload_hash: 7 };
        let c = LwwSlot { version: v2, is_tombstone: false, payload_hash: 1 };

        assert_eq!(LwwSlot::merge(a, a), a);
        assert_eq!(LwwSlot::merge(a, b), LwwSlot::merge(b, a));
        assert_eq!(LwwSlot::merge(a, b), b);
        assert_eq!(
            LwwSlot::merge(a, LwwSlot::merge(b, c)),
            LwwSlot::merge(LwwSlot::merge(a, b), c)
        );
    }
}
