use std::{collections::BTreeMap, fmt, str::FromStr, sync::Arc};

/// Numeric SPIR-V execution model. Vendor and future models retain their numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Stage(pub u32);

impl Stage {
    pub const VERTEX: Self = Self(0);
    pub const FRAGMENT: Self = Self(4);
    pub const COMPUTE: Self = Self(5);
}

const STAGES: &[(u32, &str)] = &[
    (0, "vertex"),
    (1, "tessellation-control"),
    (2, "tessellation-evaluation"),
    (3, "geometry"),
    (4, "fragment"),
    (5, "compute"),
    (6, "kernel"),
    (5267, "task-nv"),
    (5268, "mesh-nv"),
    (5313, "ray-generation"),
    (5314, "intersection"),
    (5315, "any-hit"),
    (5316, "closest-hit"),
    (5317, "miss"),
    (5318, "callable"),
    (5364, "task"),
    (5365, "mesh"),
];

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match STAGES.iter().find(|(number, _)| *number == self.0) {
            Some((_, name)) => f.write_str(name),
            None => write!(f, "model-{}", self.0),
        }
    }
}

impl FromStr for Stage {
    type Err = &'static str;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if let Some((number, _)) = STAGES.iter().find(|(_, name)| *name == text) {
            return Ok(Self(*number));
        }
        text.strip_prefix("model-")
            .unwrap_or(text)
            .parse()
            .map(Self)
            .map_err(|_| "expected a shader stage name or a numeric SPIR-V execution model")
    }
}

/// Stable entry point identity within a module.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct EntryPoint {
    pub stage: Stage,
    pub name: Arc<str>,
}

impl EntryPoint {
    pub fn new(stage: Stage, name: impl Into<String>) -> Self {
        Self {
            stage,
            name: Arc::from(name.into()),
        }
    }
}

impl fmt::Display for EntryPoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} \"{}\"", self.stage, self.name.escape_default())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Binding {
    pub set: u32,
    pub binding: u32,
}

impl fmt::Display for Binding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "set {} binding {}", self.set, self.binding)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scalar {
    Bool,
    Unsigned(u32),
    Signed(u32),
    Float(u32),
    FloatEncoding(u32, u32),
}

impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool => f.write_str("bool"),
            Self::Unsigned(width) => write!(f, "u{width}"),
            Self::Signed(width) => write!(f, "i{width}"),
            Self::Float(width) => write!(f, "f{width}"),
            Self::FloatEncoding(width, encoding) => write!(f, "f{width}-encoding-{encoding}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArrayLength {
    Fixed(u64),
    Specialization { spec_id: u32, default: u64 },
    Runtime,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Major {
    Row,
    Column,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorKind {
    UniformBuffer,
    StorageBuffer,
    Sampler,
    SampledImage,
    CombinedImageSampler,
    StorageImage,
    InputAttachment,
    UniformTexelBuffer,
    StorageTexelBuffer,
    AccelerationStructure,
}

impl DescriptorKind {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::UniformBuffer => "uniform-buffer",
            Self::StorageBuffer => "storage-buffer",
            Self::Sampler => "sampler",
            Self::SampledImage => "sampled-image",
            Self::CombinedImageSampler => "combined-image-sampler",
            Self::StorageImage => "storage-image",
            Self::InputAttachment => "input-attachment",
            Self::UniformTexelBuffer => "uniform-texel-buffer",
            Self::StorageTexelBuffer => "storage-texel-buffer",
            Self::AccelerationStructure => "acceleration-structure",
        }
    }
}

/// Reflection of the operands of an `OpTypeImage`. Numeric fields use SPIR-V enum values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    pub sampled_type: Option<Scalar>,
    pub dimension: u32,
    pub depth: u32,
    pub arrayed: bool,
    pub multisampled: bool,
    pub sampled: u32,
    pub format: u32,
    pub access_qualifier: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub kind: DescriptorKind,
    /// Outermost dimension first. An empty list describes one descriptor.
    pub dimensions: Vec<ArrayLength>,
    pub image: Option<Image>,
    pub input_attachment_index: Option<u32>,
    pub block: Option<Layout>,
}

/// Explicit binary layout. Sizes count occupied bytes from the start and exclude trailing padding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    /// End of occupied bytes using specialization defaults. A runtime array has no fixed end.
    pub size: Option<u64>,
    /// End of the fixed prefix using specialization defaults.
    pub prefix_size: u64,
    pub kind: LayoutKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutKind {
    Scalar(Scalar),
    Vector {
        scalar: Scalar,
        components: u32,
    },
    Matrix {
        scalar: Scalar,
        rows: u32,
        columns: u32,
        stride: u32,
        major: Major,
    },
    Array {
        length: ArrayLength,
        stride: u32,
        element: Box<Layout>,
    },
    Struct(Vec<Field>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field {
    pub offset: u32,
    pub layout: Layout,
}

/// Raw default bits, with word zero in the low 32 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecConstant {
    pub scalar: Scalar,
    pub default_bits: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EntryAbi {
    pub descriptors: BTreeMap<Binding, Descriptor>,
    pub push_constant: Option<Layout>,
    pub spec_constants: BTreeMap<u32, SpecConstant>,
}

/// Reflected entries in execution-model and name order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AbiSnapshot {
    pub(crate) entries: BTreeMap<EntryPoint, EntryAbi>,
}

impl AbiSnapshot {
    pub fn entries(&self) -> &BTreeMap<EntryPoint, EntryAbi> {
        &self.entries
    }
}
