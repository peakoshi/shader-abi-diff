# shader-abi-diff

[![crates.io](https://img.shields.io/crates/v/shader-abi-diff.svg)](https://crates.io/crates/shader-abi-diff)
[![docs.rs](https://img.shields.io/docsrs/shader-abi-diff)](https://docs.rs/shader-abi-diff)
[![CI](https://github.com/peakoshi/shader-abi-diff/actions/workflows/ci.yml/badge.svg)](https://github.com/peakoshi/shader-abi-diff/actions/workflows/ci.yml)

Flag changed SPIR-V buffer layouts, descriptor bindings, push constant blocks, and specialization constant defaults in CI before they break host code. The Rust library and CLI use only the standard library.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/abi-diff-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/abi-diff-light.png">
  <img alt="SPIR-V uniform block offset change from 16 to 20 caught by shader-abi-diff" src="docs/abi-diff-light.png" width="100%">
</picture>

## Example output

```text
breaking: entry compute "main" / descriptor set 0 binding 2 / block / member[1] / offset: 16 -> 20
```

From the root of a clone, run that comparison against synthetic SPIR-V word streams. No external fixtures are needed.

```sh
cargo run --example ci_gate
```

| Exit | Meaning |
| --- | --- |
| 0 | Snapshot succeeded or the diff contains no breaking changes |
| 1 | Breaking ABI changes |
| 2 | Usage, I/O, malformed input, or unsupported reflection error |

## Install and run in CI

Building the library or CLI requires Rust 1.88 or later.

```sh
cargo install shader-abi-diff
# or from a local checkout:
cargo install --path . --locked

shader-abi-diff snapshot old.spv --entry main --stage compute
shader-abi-diff diff old.spv new.spv --entry main --stage compute
```

Omit `--entry` and `--stage` to compare every entry point in the module. The stage is a name such as `vertex`, `fragment`, or `compute`, or a numeric SPIR-V execution model. The canonical snapshot is a versioned UTF-8 text file for review or archival. Both CLI commands read compiled SPIR-V binaries.

New entry points and specialization IDs are compatible. Other reflected changes are breaking, including changed specialization defaults and descriptor additions or removals. A binding move appears as a removal and an addition. The snapshot keys fields by zero-based member index and omits debug names, result IDs, and the generator ID.

## Reflection coverage

- SPIR-V 1.0 through 1.6, with either binary byte order and entry names up to 1024 UTF-8 bytes. Resources come from each entry's declared interface and static call tree.
- Uniform and storage buffers, samplers, sampled and storage images, combined image samplers, texel buffers, input attachments, and acceleration structures. Descriptor arrays retain their dimensions.
- Explicit `Offset`, `ArrayStride`, `MatrixStride`, and matrix major order, including decorations applied via groups. Layouts include nested fields and push constant blocks. Sizes count occupied bytes through the final element and exclude trailing padding. A storage buffer with a runtime array reports its fixed prefix.
- Scalar `OpSpecConstantTrue`, `OpSpecConstantFalse`, and `OpSpecConstant` defaults up to 64 bits. For each entry, reachable constants with the same `SpecId` are merged, and differing types or default bits are rejected. Reachability follows composites, specialization expressions, array lengths, and `OpExecutionModeId`. Legacy `WorkgroupSize` constants are included for compute, task, and mesh entries. Layout array lengths must be literal constants or direct scalar specialization constants.

Use the tool on validated Vulkan-style SPIR-V. It covers the reflected resource ABI above. Pipeline I/O, execution modes themselves, access synchronization, shader semantics, descriptor aliasing, heaps, and untyped resources are outside this scope. Core function operands are filtered for literals. Unknown extension instructions are scanned conservatively and can over-report references. Explicit layout walks reject cycles, nesting deeper than 48 types, and expansions beyond the node budget.

Reflection returns an unsupported resource error for entries that use shader record buffers (`shaderRecordEXT`).

See the [SPIR-V specification](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html) and [Vulkan shader interfaces](https://docs.vulkan.org/spec/latest/chapters/interfaces.html) for the binary and resource definitions.

Licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
