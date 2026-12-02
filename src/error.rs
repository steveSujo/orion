use std::fmt;

#[derive(Debug, PartialEq, Eq)]
pub enum VdbError {
    Io(String),
    Serialization(String),
    ChecksumMismatch { expected: String, found: String },
    VectorNotFound(u64),
    DuplicateId(u64),
    DimensionMismatch { expected: usize, found: usize },
    InvalidParameter(String),
    TransactionError(String),
    NonFiniteVector { index: usize },
    SnapshotRequired { node_id: u64 },
}

impl fmt::Display for VdbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
            Self::Serialization(msg) => write!(f, "Serialization error: {msg}"),
            Self::ChecksumMismatch { expected, found } => {
                write!(f, "Checksum mismatch: expected {expected}, found {found}")
            }
            Self::VectorNotFound(id) => write!(f, "Vector not found with id: {id}"),
            Self::DuplicateId(id) => write!(f, "Duplicate vector id: {id}"),
            Self::DimensionMismatch { expected, found } => {
                write!(f, "Dimension mismatch: expected {expected}, found {found}")
            }
            Self::InvalidParameter(msg) => write!(f, "Invalid parameter: {msg}"),
            Self::TransactionError(msg) => write!(f, "Transaction aborted or conflict: {msg}"),
            Self::NonFiniteVector { index } => {
                write!(f, "Vector contains non-finite coordinate at index {index}")
            }
            Self::SnapshotRequired { node_id } => {
                write!(f, "Snapshot required: peer lagging behind compacted horizon for node {node_id}")
            }
        }
    }
}

impl std::error::Error for VdbError {}
