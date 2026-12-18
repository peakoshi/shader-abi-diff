#![forbid(unsafe_code)]

use shader_abi_diff::{
    AbiSnapshot, ArrayLength, Binding, ChangeKind, DescriptorKind, EntryPoint, Error, LayoutKind,
    Major, Module, PathPart, Scalar, Severity, Stage, diff,
};

#[path = "../examples/support/mod.rs"]
mod support;
use support::{Words, shifted_uniform};

const V1: u32 = 0x0001_0000;
const V16: u32 = 0x0001_0600;

fn snapshot(words: &[u32]) -> AbiSnapshot {
    Module::from_words(words).unwrap().snapshot().unwrap()
}

fn main_entry() -> EntryPoint {
    EntryPoint::new(Stage::COMPUTE, "main")
}

fn error(words: &[u32]) -> Error {
    Module::from_words(words)
        .and_then(|m| m.snapshot())
        .unwrap_err()
}

#[test]
fn field_offset_breaks_abi_even_when_total_size_is_unchanged() {
    let old = snapshot(&shifted_uniform(16, 2, 0));
    let new = snapshot(&shifted_uniform(20, 2, 0));
    let set_binding = Binding { set: 0, binding: 2 };
    let old_block = old.entries()[&main_entry()].descriptors[&set_binding]
        .block
        .as_ref()
        .unwrap();
    assert_eq!(old_block.size, Some(48));
    let new_block = new.entries()[&main_entry()].descriptors[&set_binding]
        .block
        .as_ref()
        .unwrap();
    assert_eq!(new_block.size, Some(48));
    let [change] = &diff(&old, &new)[..] else {
        panic!("expected one offset change")
    };
    assert_eq!(
        change.path,
        [
            PathPart::Entry(main_entry()),
            PathPart::Descriptor(set_binding),
            PathPart::Block,
            PathPart::Member(1),
            PathPart::Property("offset"),
        ]
    );
    assert_eq!(change.kind, ChangeKind::Modified);
    assert_eq!(change.severity, Severity::Breaking);
    assert_eq!(change.before.as_deref(), Some("16"));
    assert_eq!(change.after.as_deref(), Some("20"));
    assert_eq!(
        change.to_string(),
        "breaking: entry compute \"main\" / descriptor set 0 binding 2 / block / member[1] / offset: 16 -> 20"
    );
}

#[test]
fn binding_move_is_a_removal_and_an_addition() {
    let old = snapshot(&shifted_uniform(16, 2, 0));
    let new = snapshot(&shifted_uniform(16, 4, 40));
    let changes = diff(&old, &new);
    assert_eq!(changes.len(), 2);
    assert_eq!(changes[0].kind, ChangeKind::Removed);
    assert_eq!(
        changes[0].path[1],
        PathPart::Descriptor(Binding { set: 0, binding: 2 })
    );
    assert_eq!(changes[1].kind, ChangeKind::Added);
    assert_eq!(
        changes[1].path[1],
        PathPart::Descriptor(Binding { set: 0, binding: 4 })
    );
    assert!(
        changes
            .iter()
            .all(|change| change.severity == Severity::Breaking)
    );
}

#[test]
fn canonical_form_ignores_result_ids_generator_and_debug_names() {
    let words = shifted_uniform(16, 2, 0);
    let mut renumbered = shifted_uniform(16, 2, 1000);
    renumbered[2] = 100;
    renumbered.splice(21..21, [0x0003_0005, 1007, u32::from_le_bytes(*b"ubo\0")]);
    let old = snapshot(&words);
    let new = snapshot(&renumbered);
    assert_eq!(old, new);
    assert_eq!(old.canonical_text(), new.canonical_text());
    assert!(diff(&old, &new).is_empty());
    assert_eq!(
        old.canonical_text(),
        concat!(
            "shader-abi-diff v1\n",
            "entry compute \"main\"\n",
            "  descriptor set 0 binding 2 = uniform-buffer\n",
            "    block\n",
            "      member[0]\n",
            "        components = 4\n",
            "        offset = 0\n",
            "        scalar = f32\n",
            "        size = 16\n",
            "        type = vector\n",
            "      member[1]\n",
            "        offset = 16\n",
            "        scalar = f32\n",
            "        size = 4\n",
            "        type = scalar\n",
            "      member[2]\n",
            "        components = 4\n",
            "        offset = 32\n",
            "        scalar = f32\n",
            "        size = 16\n",
            "        type = vector\n",
            "      size = 48\n",
            "      type = struct\n",
        )
    );
}

#[test]
fn decodes_both_byte_orders() {
    let words = shifted_uniform(16, 2, 0);
    let little: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let big: Vec<_> = words.iter().flat_map(|word| word.to_be_bytes()).collect();
    let expected = snapshot(&words);
    for bytes in [&little, &big] {
        assert_eq!(
            Module::from_bytes(bytes).unwrap().snapshot().unwrap(),
            expected
        );
    }
    assert!(Module::from_bytes(&little[..little.len() - 1]).is_err());
}

fn begin(module: &mut Words, id: u32, label: u32) {
    module.op(54, &[1, id, 0, 2]);
    module.op(248, &[label]);
}

fn end(module: &mut Words) {
    module.op(253, &[]);
    module.op(56, &[]);
}

fn preamble(module: &mut Words) {
    module.op(19, &[1]);
    module.op(33, &[2, 1]);
}

#[test]
fn static_calls_isolate_entry_resources_and_skip_literal_id_collisions() {
    let mut w = Words::new(V1);
    w.entry(5, 20, "main", &[]);
    w.entry(5, 30, "plain", &[]);
    w.op(16, &[20, 17, 1, 1, 1]);
    w.op(16, &[30, 17, 1, 1, 1]);
    w.bind(4, 3, 7);
    preamble(&mut w);
    w.op(26, &[3]);
    w.op(32, &[5, 0, 3]);
    w.op(59, &[5, 4, 0]);
    w.op(21, &[6, 32, 0]);
    w.op(43, &[6, 7, 1]);
    w.op(23, &[8, 6, 2]);
    w.op(44, &[8, 9, 7, 7]);

    begin(&mut w, 20, 21);
    w.op(57, &[1, 22, 40]);
    end(&mut w);
    begin(&mut w, 30, 31);
    // Line numbers, loop control and switch case literals are not resource uses.
    w.op(8, &[50, 40, 4]);
    w.op(81, &[6, 32, 9, 0]);
    w.op(246, &[33, 34, 4, 40]);
    w.op(251, &[32, 33, 4, 34]);
    end(&mut w);
    begin(&mut w, 40, 41);
    w.op(61, &[3, 42, 4]);
    end(&mut w);

    let module = Module::from_words(&w.0).unwrap();
    let all = module.snapshot().unwrap();
    let main = &all.entries()[&main_entry()];
    assert_eq!(
        main.descriptors[&Binding { set: 3, binding: 7 }].kind,
        DescriptorKind::Sampler
    );
    let plain = EntryPoint::new(Stage::COMPUTE, "plain");
    assert!(all.entries()[&plain].descriptors.is_empty());
    let selected = module.snapshot_entry(&plain).unwrap();
    assert_eq!(selected.entries().keys().collect::<Vec<_>>(), [&plain]);
}

#[test]
fn grouped_offsets_nested_layout_runtime_tail_and_push_constants() {
    let mut w = Words::new(V16);
    w.entry(5, 50, "main", &[15, 18, 25]);
    w.entry(5, 60, "plain", &[]);
    w.op(16, &[50, 17, 1, 1, 1]);
    w.op(16, &[60, 17, 1, 1, 1]);
    w.op(71, &[13, 2]);
    w.op(71, &[16, 2]);
    w.op(71, &[24, 3]); // legacy BufferBlock
    w.op(71, &[12, 6, 64]);
    w.op(71, &[10, 6, 4]);
    w.op(73, &[90]);
    w.op(71, &[90, 35, 0]);
    w.op(75, &[90, 9, 0, 13, 0, 24, 0]);
    w.offset(9, 1, 16);
    w.op(72, &[9, 1, 4]);
    w.op(72, &[9, 1, 7, 16]);
    w.offset(13, 1, 192);
    w.offset(16, 0, 4);
    w.bind(15, 1, 0);
    w.bind(25, 2, 0);
    preamble(&mut w);
    w.op(22, &[3, 32]);
    w.op(23, &[4, 3, 3]);
    w.op(24, &[5, 4, 2]);
    w.op(21, &[6, 32, 0]);
    w.op(43, &[6, 7, 3]);
    w.op(30, &[9, 6, 5]);
    w.op(29, &[10, 6]);
    w.op(28, &[12, 9, 7]);
    w.op(30, &[13, 12, 10]);
    w.op(32, &[14, 12, 13]);
    w.op(59, &[14, 15, 12]);
    w.op(30, &[16, 6]);
    w.op(32, &[17, 9, 16]);
    w.op(59, &[17, 18, 9]);
    w.op(30, &[24, 6]);
    w.op(32, &[26, 2, 24]);
    w.op(59, &[26, 25, 2]);
    begin(&mut w, 50, 51);
    end(&mut w);
    begin(&mut w, 60, 61);
    end(&mut w);

    let s = snapshot(&w.0);
    assert!(
        s.entries()[&EntryPoint::new(Stage::COMPUTE, "plain")]
            .push_constant
            .is_none()
    );
    let entry = &s.entries()[&main_entry()];
    assert_eq!(entry.push_constant.as_ref().unwrap().size, Some(8));
    let storage = &entry.descriptors[&Binding { set: 1, binding: 0 }];
    assert_eq!(storage.kind, DescriptorKind::StorageBuffer);
    assert_eq!(
        entry.descriptors[&Binding { set: 2, binding: 0 }].kind,
        DescriptorKind::StorageBuffer
    );
    let block = storage.block.as_ref().unwrap();
    assert_eq!(block.size, None);
    assert_eq!(block.prefix_size, 192);
    let LayoutKind::Struct(fields) = &block.kind else {
        panic!("expected struct")
    };
    assert_eq!(fields[0].layout.size, Some(184));
    assert_eq!(fields[1].offset, 192);
    assert_eq!(fields[1].layout.size, None);
    let LayoutKind::Array {
        length,
        stride,
        element,
    } = &fields[0].layout.kind
    else {
        panic!("expected array")
    };
    assert_eq!(
        (*length, *stride, element.size),
        (ArrayLength::Fixed(3), 64, Some(56))
    );
    let LayoutKind::Struct(nested) = &element.kind else {
        panic!("expected nested struct")
    };
    assert_eq!(nested[1].layout.size, Some(40));
    assert_eq!(
        nested[1].layout.kind,
        LayoutKind::Matrix {
            scalar: Scalar::Float(32),
            rows: 3,
            columns: 2,
            stride: 16,
            major: Major::Row
        }
    );
}

fn images(sampled_count: u32, image_format: u32) -> Vec<u32> {
    let mut w = Words::new(V16);
    w.entry(4, 100, "images", &[40, 41, 42, 43, 44, 45, 46, 47, 48]);
    w.op(16, &[100, 7]); // OriginUpperLeft
    for i in 0..9 {
        w.bind(40 + i, 0, i);
    }
    w.op(71, &[45, 43, 3]);
    w.op(71, &[9, 1, 10]);
    preamble(&mut w);
    w.op(22, &[3, 32]);
    w.op(21, &[8, 32, 0]);
    w.op(50, &[8, 9, sampled_count]);
    w.op(25, &[10, 3, 1, 0, 0, 0, 1, 0]);
    w.op(27, &[11, 10]);
    w.op(25, &[12, 3, 1, 0, 0, 0, 2, image_format]);
    w.op(26, &[13]);
    w.op(29, &[14, 13]);
    w.op(28, &[15, 10, 9]);
    w.op(25, &[16, 3, 6, 0, 0, 0, 2, 0]);
    w.op(25, &[17, 3, 5, 0, 0, 0, 1, 0]);
    w.op(25, &[18, 3, 5, 0, 0, 0, 2, 3]);
    w.op(5341, &[19]);
    for (i, ty) in [11, 12, 14, 15, 13, 16, 17, 18, 19].into_iter().enumerate() {
        let i = i as u32;
        w.op(32, &[20 + i, 0, ty]);
        w.op(59, &[20 + i, 40 + i, 0]);
    }
    begin(&mut w, 100, 101);
    end(&mut w);
    w.0
}

#[test]
fn descriptor_kinds_and_specialized_descriptor_ranges() {
    let baseline = snapshot(&images(8, 3));
    let entry = &baseline.entries()[&EntryPoint::new(Stage::FRAGMENT, "images")];
    let kinds: Vec<_> = entry.descriptors.values().map(|d| d.kind).collect();
    assert_eq!(
        kinds,
        [
            DescriptorKind::CombinedImageSampler,
            DescriptorKind::StorageImage,
            DescriptorKind::Sampler,
            DescriptorKind::SampledImage,
            DescriptorKind::Sampler,
            DescriptorKind::InputAttachment,
            DescriptorKind::UniformTexelBuffer,
            DescriptorKind::StorageTexelBuffer,
            DescriptorKind::AccelerationStructure,
        ]
    );
    assert_eq!(
        entry.descriptors[&Binding { set: 0, binding: 2 }].dimensions,
        [ArrayLength::Runtime]
    );
    assert_eq!(
        entry.descriptors[&Binding { set: 0, binding: 3 }].dimensions,
        [ArrayLength::Specialization {
            spec_id: 10,
            default: 8
        }]
    );
    assert_eq!(
        entry.descriptors[&Binding { set: 0, binding: 5 }].input_attachment_index,
        Some(3)
    );
    assert_eq!(entry.spec_constants[&10].default_bits, 8);
    let changes = diff(&baseline, &snapshot(&images(9, 6)));
    assert_eq!(changes.len(), 3);
    assert!(
        changes
            .iter()
            .any(|c| c.path.last() == Some(&PathPart::Property("format")))
    );
    assert!(
        changes
            .iter()
            .any(|c| c.path.last() == Some(&PathPart::Dimension(0)))
    );
    assert!(
        changes
            .iter()
            .any(|c| c.path.last() == Some(&PathPart::Property("default-bits")))
    );
    assert!(changes.iter().all(|c| c.severity == Severity::Breaking));
}

fn specs(added: bool, high_bits: u32) -> Vec<u32> {
    let mut w = Words::new(V16);
    w.entry(5, 20, "main", &[]);
    w.entry(5, 30, "other", &[]);
    w.op(331, &[20, 38, 10, 9, 9]); // LocalSizeId
    w.op(16, &[30, 17, 1, 1, 1]);
    w.op(71, &[7, 1, 4]);
    w.op(71, &[8, 1, 7]);
    w.op(71, &[11, 1, 11]);
    w.op(71, &[12, 1, 65]);
    preamble(&mut w);
    w.op(21, &[3, 32, 0]);
    w.op(21, &[4, 64, 0]);
    w.op(20, &[5]);
    w.op(50, &[3, 7, 8]);
    w.op(48, &[5, 8]);
    w.op(43, &[3, 9, 1]);
    w.op(52, &[3, 10, 128, 7, 9]); // OpIAdd
    w.op(50, &[4, 11, 0xabc, high_bits]);
    w.op(49, &[5, 12]);
    begin(&mut w, 20, 21);
    w.op(169, &[4, 22, 8, 11, 11]); // OpSelect
    if added {
        w.op(168, &[5, 23, 12]); // OpLogicalNot
    }
    end(&mut w);
    begin(&mut w, 30, 31);
    end(&mut w);
    w.0
}

#[test]
fn scalar_spec_defaults_follow_type_expression_and_execution_mode_dependencies() {
    let s = snapshot(&specs(false, 9));
    let main = &s.entries()[&main_entry()];
    assert_eq!(
        main.spec_constants.keys().copied().collect::<Vec<_>>(),
        [4, 7, 11]
    );
    assert_eq!(main.spec_constants[&4].default_bits, 8);
    assert_eq!(main.spec_constants[&7].scalar, Scalar::Bool);
    assert_eq!(main.spec_constants[&7].default_bits, 1);
    assert_eq!(main.spec_constants[&11].scalar, Scalar::Unsigned(64));
    assert_eq!(main.spec_constants[&11].default_bits, 0x0000_0009_0000_0abc);
    assert!(
        s.entries()[&EntryPoint::new(Stage::COMPUTE, "other")]
            .spec_constants
            .is_empty()
    );

    let added = snapshot(&specs(true, 9));
    let [change] = &diff(&s, &added)[..] else {
        panic!("expected one new spec constant")
    };
    assert_eq!(change.path.last(), Some(&PathPart::SpecConstant(65)));
    assert_eq!(
        (change.kind, change.severity),
        (ChangeKind::Added, Severity::Compatible)
    );
    assert_eq!(diff(&added, &s)[0].severity, Severity::Breaking);
    assert_eq!(
        diff(&s, &snapshot(&specs(false, 10)))[0].after.as_deref(),
        Some("0xa00000abc")
    );
}

#[test]
fn execution_model_is_part_of_the_entry_key_and_names_are_escaped() {
    let mut w = Words::new(V16);
    let name = "a\n\"\u{3bb}";
    w.entry(4, 10, name, &[]);
    w.entry(5, 20, name, &[]);
    preamble(&mut w);
    begin(&mut w, 10, 11);
    end(&mut w);
    begin(&mut w, 20, 21);
    end(&mut w);
    let parsed = Module::from_words(&w.0).unwrap();
    let all = parsed.snapshot().unwrap();
    let selected = parsed
        .snapshot_entry(&EntryPoint::new(Stage::FRAGMENT, name))
        .unwrap();
    assert_eq!(all.entries().len(), 2);
    assert_eq!(selected.entries().len(), 1);
    assert!(
        all.canonical_text()
            .contains("entry compute \"a\\n\\\"\\u{3bb}\"\n")
    );
    assert_eq!(diff(&all, &selected)[0].severity, Severity::Breaking);
    assert_eq!(diff(&selected, &all)[0].severity, Severity::Compatible);
}

#[test]
fn malformed_headers_instruction_frames_strings_and_calls_error() {
    let header = Words::new(V1).0;
    assert!(error(&[]).to_string().contains("header"));
    assert!(error(&header[..5]).to_string().contains("OpMemoryModel"));
    for (i, word) in [(0, 0), (1, 0x0001_0601), (3, 0), (4, 1)] {
        let mut broken = header.clone();
        broken[i] = word;
        assert_eq!(error(&broken).word_offset(), Some(i));
    }
    for (extra, message) in [
        (vec![0xff], "word count is zero"),
        (vec![0x0003_0014, 7], "truncated"),
        (vec![0x0001_0015], "invalid operands"),
        (vec![0x0004_000f, 5, 1, 0xffff_ffff], "null terminator"),
        (vec![0x0004_000f, 5, 1, 0x0000_00ff], "UTF-8"),
        (vec![0x0004_000f, 5, 1, 0x0061_0061], "padding"),
    ] {
        let mut broken = header.clone();
        broken.extend(extra);
        let error = error(&broken);
        assert_eq!(error.word_offset(), Some(header.len()));
        assert!(error.to_string().contains(message), "{error}");
    }
    let mut w = Words::new(V1);
    w.entry(5, 20, "main", &[]);
    preamble(&mut w);
    begin(&mut w, 20, 21);
    w.op(57, &[1, 22, 40]);
    assert!(error(&w.0).to_string().contains("missing OpFunctionEnd"));
    end(&mut w);
    assert!(error(&w.0).to_string().contains("missing function %40"));
}

fn hostile_buffer(add_types: impl FnOnce(&mut Words)) -> Vec<u32> {
    let mut w = Words::new(V16);
    w.entry(5, 400, "main", &[300]);
    w.op(71, &[100, 2]);
    w.bind(300, 0, 0);
    preamble(&mut w);
    add_types(&mut w);
    w.op(32, &[299, 12, 100]);
    w.op(59, &[299, 300, 12]);
    begin(&mut w, 400, 401);
    end(&mut w);
    w.0
}

#[test]
fn layout_refuses_self_and_mutual_cycles() {
    let self_cycle = hostile_buffer(|w| {
        w.offset(100, 0, 0);
        w.op(30, &[100, 100]);
    });
    assert!(error(&self_cycle).to_string().contains("cyclic ABI type"));

    let mutual_cycle = hostile_buffer(|w| {
        w.offset(100, 0, 0);
        w.op(71, &[101, 6, 8]);
        w.op(30, &[100, 101]);
        w.op(29, &[101, 100]);
    });
    assert!(error(&mutual_cycle).to_string().contains("cyclic ABI type"));

    let mut descriptor = Words::new(V16);
    descriptor.entry(4, 20, "main", &[9]);
    preamble(&mut descriptor);
    descriptor.bind(9, 0, 0);
    descriptor.op(29, &[7, 7]);
    descriptor.op(32, &[8, 0, 7]);
    descriptor.op(59, &[8, 9, 0]);
    begin(&mut descriptor, 20, 21);
    end(&mut descriptor);
    assert!(error(&descriptor.0).to_string().contains("cyclic ABI type"));
}

#[test]
fn layout_refuses_deep_chains_expanding_dags_and_size_overflow() {
    let deep = hostile_buffer(|w| {
        for id in 100..220 {
            w.offset(id, 0, 0);
            w.op(30, &[id, id + 1]);
        }
        w.op(22, &[220, 32]);
    });
    assert!(error(&deep).to_string().contains("nesting limit"));

    let wide = hostile_buffer(|w| {
        for id in 100..117 {
            w.offset(id, 0, 0);
            w.offset(id, 1, 4 << (116 - id));
            w.op(30, &[id, id + 1, id + 1]);
        }
        w.op(22, &[117, 32]);
    });
    assert!(error(&wide).to_string().contains("node limit"));

    let overflow = hostile_buffer(|w| {
        w.op(21, &[3, 64, 0]);
        w.op(43, &[3, 4, u32::MAX, u32::MAX]);
        w.op(71, &[5, 6, 8]);
        w.op(28, &[5, 3, 4]);
        w.offset(100, 0, 0);
        w.op(30, &[100, 5]);
    });
    assert!(error(&overflow).to_string().contains("extent overflow"));
}

#[test]
fn missing_offsets_and_derived_array_lengths_fail_closed() {
    let missing = hostile_buffer(|w| {
        w.op(22, &[3, 32]);
        w.op(30, &[100, 3]);
    });
    assert!(error(&missing).to_string().contains("requires Offset"));

    let derived = hostile_buffer(|w| {
        w.op(21, &[3, 32, 0]);
        w.op(43, &[3, 4, 4]);
        w.op(52, &[3, 5, 128, 4, 4]);
        w.op(71, &[6, 6, 4]);
        w.op(28, &[6, 3, 5]);
        w.offset(100, 0, 0);
        w.op(30, &[100, 6]);
    });
    assert!(
        error(&derived)
            .to_string()
            .contains("literal scalar constant")
    );
}

#[test]
fn matrix_layout_propagates_through_arrays_and_diff_names_the_major_order() {
    let module = |major| {
        hostile_buffer(|w| {
            w.op(22, &[3, 32]);
            w.op(23, &[4, 3, 3]);
            w.op(24, &[5, 4, 2]);
            w.op(21, &[6, 32, 0]);
            w.op(43, &[6, 7, 2]);
            w.op(28, &[8, 5, 7]);
            w.op(71, &[8, 6, 48]);
            w.offset(100, 0, 0);
            w.op(72, &[100, 0, major]);
            w.op(72, &[100, 0, 7, 16]);
            w.op(30, &[100, 8]);
        })
    };
    let row = snapshot(&module(4));
    let col = snapshot(&module(5));
    let block_size = |abi: &AbiSnapshot| {
        abi.entries()[&main_entry()].descriptors[&Binding { set: 0, binding: 0 }]
            .block
            .as_ref()
            .unwrap()
            .size
    };
    assert_eq!(block_size(&row), Some(88));
    assert_eq!(block_size(&col), Some(76));
    assert!(diff(&row, &col).iter().any(|change| {
        change.path.ends_with(&[
            PathPart::Member(0),
            PathPart::Element,
            PathPart::Property("major"),
        ]) && change.before.as_deref() == Some("row")
            && change.after.as_deref() == Some("column")
    }));
}

#[test]
fn implicit_workgroup_size_and_debug_ignored_references() {
    let mut w = Words::new(V1);
    w.op(
        11,
        &[50, 0x536e_6f4e, 0x6e61_6d65, 0x2e63_6974, 0x0000_0041],
    );
    w.entry(5, 20, "main", &[]);
    w.entry(4, 30, "pixel", &[]);
    w.op(71, &[7, 1, 9]);
    w.op(71, &[8, 1, 10]);
    w.op(71, &[10, 11, 25]);
    preamble(&mut w);
    w.op(21, &[3, 32, 0]);
    w.op(23, &[4, 3, 3]);
    w.op(50, &[3, 7, 8]);
    w.op(50, &[3, 8, 16]);
    w.op(43, &[3, 9, 1]);
    w.op(51, &[4, 10, 7, 9, 9]);
    begin(&mut w, 20, 21);
    w.op(12, &[1, 22, 50, 1, 8]);
    end(&mut w);
    begin(&mut w, 30, 31);
    end(&mut w);
    let abi = snapshot(&w.0);
    assert_eq!(
        abi.entries()[&main_entry()]
            .spec_constants
            .keys()
            .copied()
            .collect::<Vec<_>>(),
        [9]
    );
    assert!(
        abi.entries()[&EntryPoint::new(Stage::FRAGMENT, "pixel")]
            .spec_constants
            .is_empty()
    );
}

fn shared_workgroup_spec_ids(second_x_default: u32) -> Vec<u32> {
    let mut w = Words::new(V16);
    w.entry(5, 20, "main", &[]);
    w.op(331, &[20, 38, 7, 8, 9]); // LocalSizeId
    w.op(71, &[7, 1, 1]);
    w.op(71, &[8, 1, 2]);
    w.op(71, &[16, 1, 1]);
    w.op(71, &[17, 1, 2]);
    preamble(&mut w);
    w.op(21, &[3, 32, 0]);
    w.op(23, &[4, 3, 3]);
    w.op(50, &[3, 7, 4]);
    w.op(50, &[3, 8, 2]);
    w.op(43, &[3, 9, 1]);
    w.op(50, &[3, 16, second_x_default]);
    w.op(50, &[3, 17, 2]);
    w.op(51, &[4, 18, 16, 17, 9]);
    begin(&mut w, 20, 21);
    w.op(83, &[4, 22, 18]); // OpCopyObject
    end(&mut w);
    w.0
}

// Front ends emit this shape for a shader that sets `local_size_x_id` and also reads
// `gl_WorkGroupSize` when targeting SPIR-V 1.6.
#[test]
fn constants_sharing_a_spec_id_merge_when_type_and_default_agree() {
    let abi = snapshot(&shared_workgroup_spec_ids(4));
    let specs = &abi.entries()[&main_entry()].spec_constants;
    assert_eq!(specs.keys().copied().collect::<Vec<_>>(), [1, 2]);
    assert_eq!(specs[&1].scalar, Scalar::Unsigned(32));
    assert_eq!((specs[&1].default_bits, specs[&2].default_bits), (4, 2));

    let conflict = error(&shared_workgroup_spec_ids(5)).to_string();
    assert!(conflict.contains("SpecId 1"), "{conflict}");
}

#[test]
fn bounds_entry_names_by_utf8_bytes() {
    let max_name = "é".repeat(512);
    let mut w = Words::new(V16);
    w.entry(5, 20, &max_name, &[]);
    preamble(&mut w);
    begin(&mut w, 20, 21);
    end(&mut w);
    let module = Module::from_words(&w.0).unwrap();
    let entry = module.entry_points().next().unwrap();
    assert_eq!(*entry, EntryPoint::new(Stage::COMPUTE, max_name.clone()));
    let snapshot = module.snapshot().unwrap();
    let changes = diff(&snapshot, &AbiSnapshot::default());
    let [PathPart::Entry(removed)] = changes[0].path.as_slice() else {
        panic!("expected the removed entry");
    };
    assert!(std::sync::Arc::ptr_eq(&entry.name, &removed.name));

    let mut w = Words::new(V16);
    w.entry(5, 20, &(max_name + "a"), &[]);
    preamble(&mut w);
    begin(&mut w, 20, 21);
    end(&mut w);
    let err = Module::from_words(&w.0).err().expect("oversized name");
    assert!(err.to_string().contains("entry name exceeds 1024 bytes"));
    assert!(err.word_offset().is_some());
}

#[test]
fn shader_record_buffer_errors_for_the_entry_that_uses_it() {
    let mut w = Words::new(V16);
    w.entry(5316, 20, "hit", &[5]);
    w.entry(5317, 30, "miss", &[]);
    w.op(71, &[3, 2]); // Block
    w.offset(3, 0, 16);
    preamble(&mut w);
    w.op(22, &[6, 32]);
    w.op(30, &[3, 6]);
    w.op(32, &[4, 5343, 3]);
    w.op(59, &[4, 5, 5343]);
    begin(&mut w, 20, 21);
    end(&mut w);
    begin(&mut w, 30, 31);
    end(&mut w);
    let module = Module::from_words(&w.0).unwrap();
    assert!(
        module
            .snapshot()
            .unwrap_err()
            .to_string()
            .contains("shader record buffers")
    );
    assert!(
        module
            .snapshot_entry(&EntryPoint::new(Stage(5316), "hit"))
            .is_err()
    );
    assert!(
        module
            .snapshot_entry(&EntryPoint::new(Stage(5317), "miss"))
            .is_ok()
    );
}

#[test]
fn unsupported_used_resources_error_without_poisoning_other_entry_selections() {
    let mut w = Words::new(V16);
    w.entry(5, 20, "main", &[5]);
    w.entry(5, 30, "empty", &[]);
    preamble(&mut w);
    w.op(26, &[3]);
    w.op(32, &[4, 0, 3]);
    w.op(59, &[4, 5, 0]);
    begin(&mut w, 20, 21);
    end(&mut w);
    begin(&mut w, 30, 31);
    end(&mut w);
    let module = Module::from_words(&w.0).unwrap();
    assert!(
        module
            .snapshot()
            .unwrap_err()
            .to_string()
            .contains("requires DescriptorSet and Binding")
    );
    assert!(
        module
            .snapshot_entry(&EntryPoint::new(Stage::COMPUTE, "empty"))
            .unwrap()
            .entries()
            .values()
            .next()
            .unwrap()
            .descriptors
            .is_empty()
    );
}
