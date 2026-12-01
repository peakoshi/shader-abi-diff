#![forbid(unsafe_code)]
//! Reflect and compare the resource ABI of compiled SPIR-V entry points.
//!
//! Use [`Module`] to read a binary or a word stream. [`AbiSnapshot::canonical_text`]
//! produces a deterministic text record. [`diff`] compares two snapshots.
//!
//! ```
//! use shader_abi_diff::{Module, diff};
//!
//! // A minimal synthetic module with an empty compute entry point named "main".
//! let words = [
//!     0x0723_0203, 0x0001_0000, 0, 5, 0,
//!     0x0002_0011, 1,
//!     0x0003_000e, 0, 1,
//!     0x0005_000f, 5, 1, 0x6e69_616d, 0,
//!     0x0006_0010, 1, 17, 1, 1, 1,
//!     0x0002_0013, 2,
//!     0x0003_0021, 3, 2,
//!     0x0005_0036, 2, 1, 0, 3,
//!     0x0002_00f8, 4,
//!     0x0001_00fd,
//!     0x0001_0038,
//! ];
//! let snapshot = Module::from_words(&words)?.snapshot()?;
//! assert_eq!(snapshot.canonical_text(), "shader-abi-diff v1\nentry compute \"main\"\n");
//! assert!(diff(&snapshot, &snapshot).is_empty());
//! # Ok::<(), shader_abi_diff::Error>(())
//! ```

mod model;
mod report;
mod spirv;

pub use model::{
    AbiSnapshot, ArrayLength, Binding, Descriptor, DescriptorKind, EntryAbi, EntryPoint, Field,
    Image, Layout, LayoutKind, Major, Scalar, SpecConstant, Stage,
};
pub use report::{Change, ChangeKind, PathPart, Severity, diff};
pub use spirv::{Error, MAX_MODULE_BYTES, Module};
