use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::{self, Write},
};

use crate::{AbiSnapshot, ArrayLength, Binding, EntryPoint, Layout, LayoutKind, Major};

/// One component of a structured ABI path. Member and dimension indices are zero-based.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PathPart {
    Entry(EntryPoint),
    Descriptor(Binding),
    PushConstant,
    SpecConstant(u32),
    Block,
    Image,
    Dimension(usize),
    Member(usize),
    Element,
    Property(&'static str),
}

impl fmt::Display for PathPart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Entry(entry) => write!(f, "entry {entry}"),
            Self::Descriptor(binding) => write!(f, "descriptor {binding}"),
            Self::PushConstant => f.write_str("push-constant"),
            Self::SpecConstant(id) => write!(f, "spec-id {id}"),
            Self::Block => f.write_str("block"),
            Self::Image => f.write_str("image"),
            Self::Dimension(index) => write!(f, "dimension[{index}]"),
            Self::Member(index) => write!(f, "member[{index}]"),
            Self::Element => f.write_str("element"),
            Self::Property(label) => f.write_str(label),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChangeKind {
    Added,
    Removed,
    Modified,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Compatible,
    Breaking,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    pub path: Vec<PathPart>,
    pub kind: ChangeKind,
    pub severity: Severity,
    /// Canonical property values when the changed nodes carry a value.
    pub before: Option<String>,
    pub after: Option<String>,
}

impl fmt::Display for Change {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let severity = match self.severity {
            Severity::Compatible => "compatible",
            Severity::Breaking => "breaking",
        };
        write!(f, "{severity}: ")?;
        for (index, part) in self.path.iter().enumerate() {
            if index > 0 {
                f.write_str(" / ")?;
            }
            write!(f, "{part}")?;
        }
        match self.kind {
            ChangeKind::Added => {
                f.write_str(" added")?;
                if let Some(after) = &self.after {
                    write!(f, " ({after})")?;
                }
            }
            ChangeKind::Removed => {
                f.write_str(" removed")?;
                if let Some(before) = &self.before {
                    write!(f, " ({before})")?;
                }
            }
            ChangeKind::Modified => {
                let before = self.before.as_deref().unwrap_or("absent");
                let after = self.after.as_deref().unwrap_or("absent");
                write!(f, ": {before} -> {after}")?;
            }
        }
        Ok(())
    }
}

type Children = BTreeMap<PathPart, Node>;

#[derive(Default)]
struct Node {
    value: Option<String>,
    children: Children,
}

impl Node {
    fn valued(value: impl ToString) -> Self {
        Self {
            value: Some(value.to_string()),
            children: BTreeMap::new(),
        }
    }

    fn property(&mut self, name: &'static str, value: impl ToString) {
        self.children
            .insert(PathPart::Property(name), Self::valued(value));
    }
}

impl AbiSnapshot {
    /// Serialize version 1 of the canonical review format with LF line endings.
    /// Debug names, result IDs, instruction order and the header generator ID are excluded.
    pub fn canonical_text(&self) -> String {
        let mut output = String::from("shader-abi-diff v1\n");
        write_nodes(&mut output, &nodes(self), 0).expect("writing to String is infallible");
        output
    }
}

/// Compare the old ABI against the new one. New entries and new specialization IDs are
/// compatible. Every other change to the reflected contract is breaking.
pub fn diff(old: &AbiSnapshot, new: &AbiSnapshot) -> Vec<Change> {
    if old == new {
        return Vec::new();
    }
    let mut changes = Vec::new();
    compare(&nodes(old), &nodes(new), &mut Vec::new(), &mut changes);
    changes
}

fn write_nodes(output: &mut String, nodes: &Children, depth: usize) -> fmt::Result {
    for (key, value) in nodes {
        for _ in 0..depth {
            output.push_str("  ");
        }
        write!(output, "{key}")?;
        if let Some(value) = &value.value {
            write!(output, " = {value}")?;
        }
        output.push('\n');
        write_nodes(output, &value.children, depth + 1)?;
    }
    Ok(())
}

fn compare(old: &Children, new: &Children, path: &mut Vec<PathPart>, changes: &mut Vec<Change>) {
    let keys = old.keys().chain(new.keys()).collect::<BTreeSet<_>>();
    for key in keys {
        path.push(key.clone());
        let before = old.get(key);
        let after = new.get(key);
        let kind = match (before, after) {
            (None, Some(_)) => Some(ChangeKind::Added),
            (Some(_), None) => Some(ChangeKind::Removed),
            (Some(before), Some(after)) => {
                let changed = before.value != after.value;
                if changed {
                    push_change(
                        changes,
                        path,
                        ChangeKind::Modified,
                        Some(before),
                        Some(after),
                    );
                }
                compare(&before.children, &after.children, path, changes);
                None
            }
            (None, None) => unreachable!("keys are from the two snapshots"),
        };
        if let Some(kind) = kind {
            push_change(changes, path, kind, before, after);
        }
        path.pop();
    }
}

fn push_change(
    changes: &mut Vec<Change>,
    path: &[PathPart],
    kind: ChangeKind,
    before: Option<&Node>,
    after: Option<&Node>,
) {
    let severity = if kind == ChangeKind::Added
        && matches!(
            path.last(),
            Some(PathPart::Entry(_) | PathPart::SpecConstant(_))
        ) {
        Severity::Compatible
    } else {
        Severity::Breaking
    };
    changes.push(Change {
        path: path.to_vec(),
        kind,
        severity,
        before: before.and_then(|node| node.value.clone()),
        after: after.and_then(|node| node.value.clone()),
    });
}

fn nodes(snapshot: &AbiSnapshot) -> Children {
    snapshot
        .entries()
        .iter()
        .map(|(entry, abi)| {
            let mut node = Node::default();
            for (&binding, descriptor) in &abi.descriptors {
                let mut resource = Node::valued(descriptor.kind.label());
                for (index, &dimension) in descriptor.dimensions.iter().enumerate() {
                    resource.children.insert(
                        PathPart::Dimension(index),
                        Node::valued(length_text(dimension)),
                    );
                }
                if let Some(image) = descriptor.image {
                    let mut info = Node::default();
                    info.property(
                        "sampled-type",
                        image
                            .sampled_type
                            .map_or_else(|| "void".into(), |ty| ty.to_string()),
                    );
                    info.property("dimension", image.dimension);
                    info.property("depth", image.depth);
                    info.property("arrayed", image.arrayed);
                    info.property("multisampled", image.multisampled);
                    info.property("sampled", image.sampled);
                    info.property("format", image.format);
                    if let Some(qualifier) = image.access_qualifier {
                        info.property("access-qualifier", qualifier);
                    }
                    resource.children.insert(PathPart::Image, info);
                }
                if let Some(index) = descriptor.input_attachment_index {
                    resource.property("input-attachment-index", index);
                }
                if let Some(block) = &descriptor.block {
                    resource
                        .children
                        .insert(PathPart::Block, layout_node(block));
                }
                node.children
                    .insert(PathPart::Descriptor(binding), resource);
            }
            if let Some(layout) = &abi.push_constant {
                node.children
                    .insert(PathPart::PushConstant, layout_node(layout));
            }
            for (&id, value) in &abi.spec_constants {
                let mut constant = Node::valued(value.scalar);
                constant.property("default-bits", format!("{:#x}", value.default_bits));
                node.children.insert(PathPart::SpecConstant(id), constant);
            }
            (PathPart::Entry(entry.clone()), node)
        })
        .collect()
}

fn layout_node(layout: &Layout) -> Node {
    let mut node = Node::default();
    if let Some(size) = layout.size {
        node.property("size", size);
    } else {
        node.property("size", "runtime");
        node.property("prefix-size", layout.prefix_size);
    }
    let shape = match &layout.kind {
        LayoutKind::Scalar(scalar) => {
            node.property("scalar", scalar);
            "scalar"
        }
        LayoutKind::Vector { scalar, components } => {
            node.property("scalar", scalar);
            node.property("components", components);
            "vector"
        }
        LayoutKind::Matrix {
            scalar,
            rows,
            columns,
            stride,
            major,
        } => {
            node.property("scalar", scalar);
            node.property("rows", rows);
            node.property("columns", columns);
            node.property("matrix-stride", stride);
            node.property(
                "major",
                match major {
                    Major::Row => "row",
                    Major::Column => "column",
                },
            );
            "matrix"
        }
        LayoutKind::Array {
            length,
            stride,
            element,
        } => {
            node.property("length", length_text(*length));
            node.property("array-stride", stride);
            node.children
                .insert(PathPart::Element, layout_node(element));
            "array"
        }
        LayoutKind::Struct(fields) => {
            for (index, field) in fields.iter().enumerate() {
                let mut member = layout_node(&field.layout);
                member.property("offset", field.offset);
                node.children.insert(PathPart::Member(index), member);
            }
            "struct"
        }
    };
    node.property("type", shape);
    node
}

fn length_text(length: ArrayLength) -> String {
    match length {
        ArrayLength::Fixed(value) => value.to_string(),
        ArrayLength::Specialization { spec_id, default } => {
            format!("spec-id {spec_id} default {default}")
        }
        ArrayLength::Runtime => String::from("runtime"),
    }
}
