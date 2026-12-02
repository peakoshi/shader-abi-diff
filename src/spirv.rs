use std::{
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    error, fmt,
};

use crate::{AbiSnapshot, EntryPoint, Major, Scalar, Stage};

mod layout;
mod uses;

const MAGIC: u32 = 0x0723_0203;
/// Maximum binary module size accepted by the library and CLI.
pub const MAX_MODULE_BYTES: usize = 16 * 1024 * 1024;
const MAX_ENTRY_NAME_BYTES: usize = 1024;
const UNIFORM_CONSTANT: u32 = 0;
const UNIFORM: u32 = 2;
const PUSH_CONSTANT: u32 = 9;
const STORAGE_BUFFER: u32 = 12;
const SHADER_RECORD_BUFFER: u32 = 5343;

type Id = u32;
type Member = (Id, u32);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    word: Option<usize>,
    message: String,
}

impl Error {
    fn new(message: impl Into<String>) -> Self {
        Self {
            word: None,
            message: message.into(),
        }
    }

    /// Zero-based word offset for an instruction or header error, when available.
    pub fn word_offset(&self) -> Option<usize> {
        self.word
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(word) = self.word {
            write!(f, "word {word}: ")?;
        }
        f.write_str(&self.message)
    }
}

impl error::Error for Error {}

#[derive(Clone, Copy)]
enum Decoration {
    SpecId(u32),
    Block,
    BufferBlock,
    Major(Major),
    ArrayStride(u32),
    MatrixStride(u32),
    WorkgroupSize,
    Binding(u32),
    Set(u32),
    Offset(u32),
    InputAttachmentIndex(u32),
}

impl Decoration {
    fn parse(words: &[u32]) -> Result<Option<Self>, Error> {
        let Some((&code, operands)) = words.split_first() else {
            return Err(Error::new("missing decoration"));
        };
        let value = || {
            let [value] = operands else {
                return Err(Error::new("ABI decoration requires one literal operand"));
            };
            Ok(*value)
        };
        let flag = |decoration| {
            if operands.is_empty() {
                Ok(Some(decoration))
            } else {
                Err(Error::new("ABI decoration takes no operands"))
            }
        };
        let decoration = match code {
            1 => Self::SpecId(value()?),
            2 => return flag(Self::Block),
            3 => return flag(Self::BufferBlock),
            4 => return flag(Self::Major(Major::Row)),
            5 => return flag(Self::Major(Major::Column)),
            6 => Self::ArrayStride(value()?),
            7 => Self::MatrixStride(value()?),
            11 if value()? == 25 => Self::WorkgroupSize,
            33 => Self::Binding(value()?),
            34 => Self::Set(value()?),
            35 => Self::Offset(value()?),
            43 => Self::InputAttachmentIndex(value()?),
            _ => return Ok(None),
        };
        Ok(Some(decoration))
    }
}

#[derive(Default)]
struct Decorations {
    spec_id: Option<u32>,
    block: Option<Block>,
    major: Option<Major>,
    array_stride: Option<u32>,
    matrix_stride: Option<u32>,
    workgroup_size: bool,
    binding: Option<u32>,
    set: Option<u32>,
    offset: Option<u32>,
    input_attachment_index: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Block {
    Block,
    BufferBlock,
}

impl Decorations {
    fn apply(&mut self, decoration: Decoration) -> Result<(), Error> {
        fn set<T: PartialEq>(slot: &mut Option<T>, value: T) -> Result<(), Error> {
            if slot.as_ref().is_some_and(|old| old != &value) {
                return Err(Error::new("conflicting ABI decorations"));
            }
            *slot = Some(value);
            Ok(())
        }

        match decoration {
            Decoration::SpecId(id) => set(&mut self.spec_id, id),
            Decoration::Block => set(&mut self.block, Block::Block),
            Decoration::BufferBlock => set(&mut self.block, Block::BufferBlock),
            Decoration::Major(major) => set(&mut self.major, major),
            Decoration::ArrayStride(stride) => set(&mut self.array_stride, stride),
            Decoration::MatrixStride(stride) => set(&mut self.matrix_stride, stride),
            Decoration::WorkgroupSize => {
                self.workgroup_size = true;
                Ok(())
            }
            Decoration::Binding(binding) => set(&mut self.binding, binding),
            Decoration::Set(descriptor_set) => set(&mut self.set, descriptor_set),
            Decoration::Offset(offset) => set(&mut self.offset, offset),
            Decoration::InputAttachmentIndex(index) => set(&mut self.input_attachment_index, index),
        }
    }
}

enum Type {
    Void,
    Scalar(Scalar),
    Vector(Id, u32),
    Matrix(Id, u32),
    Image {
        sampled_type: Id,
        dimension: u32,
        depth: u32,
        arrayed: bool,
        multisampled: bool,
        sampled: u32,
        format: u32,
        access_qualifier: Option<u32>,
    },
    Sampler,
    SampledImage(Id),
    Array(Id, Id),
    RuntimeArray(Id),
    Struct(Vec<Id>),
    Pointer(u32, Id),
    Function(Vec<Id>),
    AccelerationStructure,
}

enum ConstantValue {
    Literal(Vec<u32>),
    Bool(bool),
    Derived(Vec<Id>),
    Opaque,
}

struct Constant {
    ty: Id,
    is_spec: bool,
    value: ConstantValue,
}

#[derive(Clone, Copy)]
struct Variable {
    pointer: Id,
    storage: u32,
    initializer: Option<Id>,
}

#[derive(Default)]
struct Function {
    refs: BTreeSet<Id>,
    calls: BTreeSet<Id>,
}

struct EntryDecl {
    function: Id,
    interface: Vec<Id>,
}

#[derive(Clone, Copy)]
enum DecorationTarget {
    Id(Id),
    Member(Member),
}

#[derive(Default)]
struct Annotations {
    direct: Vec<(DecorationTarget, Decoration)>,
    groups: BTreeSet<Id>,
    applications: Vec<(Id, DecorationTarget)>,
}

impl Annotations {
    fn apply(self, module: &mut Module) -> Result<(), Error> {
        let mut group_values: BTreeMap<Id, Vec<Decoration>> = BTreeMap::new();
        for (target, decoration) in self.direct {
            match target {
                DecorationTarget::Id(id) if self.groups.contains(&id) => {
                    group_values.entry(id).or_default().push(decoration);
                }
                _ => module.decorate(target, decoration)?,
            }
        }
        let mut budget = Budget::default();
        for (group, target) in self.applications {
            if !self.groups.contains(&group) {
                return Err(Error::new(format!("missing decoration group %{group}")));
            }
            if matches!(target, DecorationTarget::Id(id) if self.groups.contains(&id)) {
                return Err(Error::new("decoration groups cannot target other groups"));
            }
            if let Some(values) = group_values.get(&group) {
                budget.refs(values.len())?;
                for &decoration in values {
                    module.decorate(target, decoration)?;
                }
            }
        }
        Ok(())
    }
}

/// Parsed SPIR-V resource declarations and static references.
pub struct Module {
    entries: BTreeMap<EntryPoint, EntryDecl>,
    types: BTreeMap<Id, Type>,
    constants: BTreeMap<Id, Constant>,
    variables: BTreeMap<Id, Variable>,
    functions: BTreeMap<Id, Function>,
    decorations: BTreeMap<Id, Decorations>,
    members: BTreeMap<Member, Decorations>,
    modes: BTreeMap<Id, Vec<Id>>,
    workgroup_sizes: BTreeSet<Id>,
    untyped: BTreeSet<Id>,
}

impl Module {
    /// Read a SPIR-V binary in either byte order.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() > MAX_MODULE_BYTES {
            return Err(Error::new("SPIR-V module exceeds the byte limit"));
        }
        let (chunks, remainder) = bytes.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(Error::new("SPIR-V byte length is not divisible by four"));
        }
        let read_word = if bytes.get(..4) == Some(&MAGIC.to_be_bytes()) {
            u32::from_be_bytes
        } else {
            u32::from_le_bytes
        };
        let words = chunks.iter().copied().map(read_word).collect::<Vec<_>>();
        Self::from_words(&words)
    }

    /// Read numeric SPIR-V words. The first word must be `0x07230203`.
    pub fn from_words(words: &[u32]) -> Result<Self, Error> {
        if words.len() > MAX_MODULE_BYTES / 4 {
            return Err(Error::new("SPIR-V module exceeds the word limit"));
        }
        let [magic, version, _, bound, schema, ..] = words else {
            return Err(Error::new("SPIR-V header requires five words"));
        };
        if *magic != MAGIC {
            return Err(at_word(0, Error::new("invalid SPIR-V magic")));
        }
        if !matches!(version, 0x0001_0000..=0x0001_0600) || version & 0xff != 0 {
            return Err(at_word(
                1,
                Error::new("expected SPIR-V version 1.0 through 1.6"),
            ));
        }
        if *bound == 0 || *bound > 0x0040_0000 {
            return Err(at_word(3, Error::new("invalid SPIR-V ID bound")));
        }
        if *schema != 0 {
            return Err(at_word(
                4,
                Error::new("reserved SPIR-V schema must be zero"),
            ));
        }
        Parser::new(*bound).parse(words)
    }

    pub fn entry_points(&self) -> impl ExactSizeIterator<Item = &EntryPoint> {
        self.entries.keys()
    }

    /// Reflect all entries. The work budget is shared across entries.
    pub fn snapshot(&self) -> Result<AbiSnapshot, Error> {
        self.snapshot_for(None)
    }

    /// Reflect one entry. A missing entry produces an empty snapshot so a diff can report its
    /// addition or removal.
    pub fn snapshot_entry(&self, entry: &EntryPoint) -> Result<AbiSnapshot, Error> {
        self.snapshot_for(Some(entry))
    }

    fn snapshot_for(&self, selected: Option<&EntryPoint>) -> Result<AbiSnapshot, Error> {
        let mut budget = Budget::default();
        let mut entries = BTreeMap::new();
        for (entry, decl) in &self.entries {
            if selected.is_none_or(|selected| selected == entry) {
                budget.node()?;
                let abi = self
                    .reflect_entry(entry, decl, &mut budget)
                    .map_err(|error| Error::new(format!("entry {entry}: {error}")))?;
                entries.insert(entry.clone(), abi);
            }
        }
        Ok(AbiSnapshot { entries })
    }

    fn decorate(&mut self, target: DecorationTarget, decoration: Decoration) -> Result<(), Error> {
        match target {
            DecorationTarget::Id(id) => self.decorations.entry(id).or_default().apply(decoration),
            DecorationTarget::Member(member) => {
                self.members.entry(member).or_default().apply(decoration)
            }
        }
    }

    fn ty(&self, id: Id) -> Result<&Type, Error> {
        self.types
            .get(&id)
            .ok_or_else(|| Error::new(format!("missing or unsupported type %{id}")))
    }
}

struct Budget {
    refs: usize,
    nodes: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            refs: 4 * 1024 * 1024,
            nodes: 32_768,
        }
    }
}

impl Budget {
    fn refs(&mut self, count: usize) -> Result<(), Error> {
        self.refs = self
            .refs
            .checked_sub(count)
            .ok_or_else(|| Error::new("entry reference work limit exceeded"))?;
        Ok(())
    }

    fn node(&mut self) -> Result<(), Error> {
        self.nodes = self
            .nodes
            .checked_sub(1)
            .ok_or_else(|| Error::new("ABI layout node limit exceeded"))?;
        Ok(())
    }
}

struct Parser {
    module: Module,
    bound: u32,
    definitions: BTreeSet<Id>,
    annotations: Annotations,
    current: Option<Id>,
    debug_imports: BTreeSet<Id>,
    memory_model: bool,
}

impl Parser {
    fn new(bound: u32) -> Self {
        Self {
            module: Module {
                entries: BTreeMap::new(),
                types: BTreeMap::new(),
                constants: BTreeMap::new(),
                variables: BTreeMap::new(),
                functions: BTreeMap::new(),
                decorations: BTreeMap::new(),
                members: BTreeMap::new(),
                modes: BTreeMap::new(),
                workgroup_sizes: BTreeSet::new(),
                untyped: BTreeSet::new(),
            },
            bound,
            definitions: BTreeSet::new(),
            annotations: Annotations::default(),
            current: None,
            debug_imports: BTreeSet::new(),
            memory_model: false,
        }
    }

    fn parse(mut self, words: &[u32]) -> Result<Module, Error> {
        let mut index = 5;
        while index < words.len() {
            let header = words[index];
            let count = (header >> 16) as usize;
            let opcode = header as u16;
            if count == 0 {
                return Err(at_word(index, Error::new("instruction word count is zero")));
            }
            let instruction = words
                .get(index + 1..index + count)
                .ok_or_else(|| at_word(index, Error::new("truncated instruction")))?;
            self.instruction(opcode, instruction)
                .map_err(|error| at_word(index, error))?;
            index += count;
        }
        if self.current.is_some() {
            return Err(Error::new("missing OpFunctionEnd"));
        }
        if !self.memory_model {
            return Err(Error::new("missing OpMemoryModel"));
        }
        self.annotations.apply(&mut self.module)?;
        self.module.workgroup_sizes.extend(
            self.module
                .decorations
                .iter()
                .filter_map(|(&id, d)| d.workgroup_size.then_some(id)),
        );
        for entry in self.module.entries.values() {
            if !self.module.functions.contains_key(&entry.function) {
                return Err(Error::new(format!(
                    "missing entry function %{}",
                    entry.function
                )));
            }
            for id in &entry.interface {
                if !self.module.variables.contains_key(id) && !self.module.untyped.contains(id) {
                    return Err(Error::new(format!(
                        "entry interface ID %{id} is not a global variable"
                    )));
                }
            }
        }
        Ok(self.module)
    }

    fn check_id(&self, id: Id) -> Result<(), Error> {
        if id == 0 || id >= self.bound {
            return Err(Error::new(format!("ID %{id} is outside the module bound")));
        }
        Ok(())
    }

    fn define(&mut self, id: Id) -> Result<(), Error> {
        self.check_id(id)?;
        if !self.definitions.insert(id) {
            return Err(Error::new(format!("duplicate definition of ID %{id}")));
        }
        Ok(())
    }

    fn instruction(&mut self, op: u16, args: &[u32]) -> Result<(), Error> {
        if op == 54 {
            let [result_type, id, _, signature] = *args else {
                return Err(operand_count(op));
            };
            if self.current.is_some() {
                return Err(Error::new("nested OpFunction"));
            }
            self.define(id)?;
            self.current = Some(id);
            self.module.functions.insert(
                id,
                Function {
                    refs: BTreeSet::from([result_type, signature]),
                    calls: BTreeSet::new(),
                },
            );
            return Ok(());
        }
        if op == 56 {
            if !args.is_empty() {
                return Err(operand_count(op));
            }
            if self.current.take().is_none() {
                return Err(Error::new("OpFunctionEnd outside a function"));
            }
            return Ok(());
        }
        if let Some(current) = self.current {
            return self.body(current, op, args);
        }

        match (op, args) {
            (11, [id, name @ ..]) if !name.is_empty() => {
                self.define(*id)?;
                let (name, count) = string(name, usize::MAX)?;
                if count != args.len() - 1 {
                    return Err(operand_count(op));
                }
                if name.starts_with("NonSemantic.") || name.contains("DebugInfo") {
                    self.debug_imports.insert(*id);
                }
            }
            (14, [_, _]) => {
                if std::mem::replace(&mut self.memory_model, true) {
                    return Err(Error::new("duplicate OpMemoryModel"));
                }
            }
            (15, [stage, function, name @ ..]) if !name.is_empty() => {
                self.check_id(*function)?;
                let (name, count) = string(name, MAX_ENTRY_NAME_BYTES)?;
                let interface = args[2 + count..].to_vec();
                let key = EntryPoint::new(Stage(*stage), name);
                match self.module.entries.entry(key) {
                    Entry::Occupied(entry) => {
                        return Err(Error::new(format!("duplicate entry {}", entry.key())));
                    }
                    Entry::Vacant(entry) => entry.insert(EntryDecl {
                        function: *function,
                        interface,
                    }),
                };
            }
            (331, [function, _, ids @ ..]) => {
                self.check_id(*function)?;
                for &id in ids {
                    self.check_id(id)?;
                }
                self.module.modes.entry(*function).or_default().extend(ids);
            }
            (19..=30 | 32 | 33 | 5341, [id, operands @ ..]) => {
                let ty = parse_type(op, operands)?;
                self.define(*id)?;
                self.module.types.insert(*id, ty);
            }
            (41..=46 | 48..=52, [ty, id, operands @ ..]) => {
                let constant = parse_constant(op, *ty, operands)?;
                self.define(*id)?;
                self.module.constants.insert(*id, constant);
            }
            (59, [pointer, id, storage, rest @ ..]) if rest.len() <= 1 => {
                self.define(*id)?;
                self.module.variables.insert(
                    *id,
                    Variable {
                        pointer: *pointer,
                        storage: *storage,
                        initializer: rest.first().copied(),
                    },
                );
            }
            (4418, [_, id, _, rest @ ..]) if rest.len() <= 2 => {
                self.define(*id)?;
                self.module.untyped.insert(*id);
            }
            (71, [id, decoration @ ..]) => {
                self.check_id(*id)?;
                if let Some(value) = Decoration::parse(decoration)? {
                    self.annotations
                        .direct
                        .push((DecorationTarget::Id(*id), value));
                }
            }
            (72, [id, field, decoration @ ..]) => {
                self.check_id(*id)?;
                if let Some(value) = Decoration::parse(decoration)? {
                    self.annotations
                        .direct
                        .push((DecorationTarget::Member((*id, *field)), value));
                }
            }
            (73, [id]) => {
                self.define(*id)?;
                self.annotations.groups.insert(*id);
            }
            (74, [group, ids @ ..]) if !ids.is_empty() => {
                for &id in ids {
                    self.check_id(id)?;
                    self.annotations
                        .applications
                        .push((*group, DecorationTarget::Id(id)));
                }
            }
            (75, [group, pairs @ ..]) if !pairs.is_empty() && pairs.len() % 2 == 0 => {
                for &[id, field] in pairs.as_chunks::<2>().0 {
                    self.check_id(id)?;
                    self.annotations
                        .applications
                        .push((*group, DecorationTarget::Member((id, field))));
                }
            }
            (17, [5128]) => {
                return Err(Error::new(
                    "DescriptorHeapEXT is outside the supported binding model",
                ));
            }
            (16, [function, _, ..]) => self.check_id(*function)?,
            (17, [_]) => (),
            (
                11
                | 14..=17
                | 19..=30
                | 32
                | 33
                | 41..=46
                | 48..=52
                | 59
                | 71..=75
                | 331
                | 4418
                | 5341,
                _,
            ) => {
                return Err(operand_count(op));
            }
            _ => {}
        }
        Ok(())
    }

    fn body(&mut self, current: Id, op: u16, args: &[u32]) -> Result<(), Error> {
        if matches!(op, 11 | 14..=17 | 19..=33 | 41..=46 | 48..=52 | 71..=75 | 331 | 5341) {
            return Err(Error::new(format!(
                "module declaration opcode {op} inside a function"
            )));
        }
        if matches!(op, 12 | 4433) {
            let [_, _, import, _, ..] = *args else {
                return Err(operand_count(op));
            };
            if self.debug_imports.contains(&import) {
                return Ok(());
            }
        }
        let call = if op == 57 {
            let [_, _, call, ..] = *args else {
                return Err(operand_count(op));
            };
            self.check_id(call)?;
            Some(call)
        } else {
            None
        };
        let f = self
            .module
            .functions
            .get_mut(&current)
            .expect("open function exists");
        if let Some(call) = call {
            f.calls.insert(call);
        }
        uses::record_references(&mut f.refs, op, args)
    }
}

fn parse_type(op: u16, args: &[u32]) -> Result<Type, Error> {
    Ok(match (op, args) {
        (19, []) => Type::Void,
        (20, []) => Type::Scalar(Scalar::Bool),
        (21, [width, 0]) => Type::Scalar(Scalar::Unsigned(*width)),
        (21, [width, 1]) => Type::Scalar(Scalar::Signed(*width)),
        (22, [width]) => Type::Scalar(Scalar::Float(*width)),
        (22, [width, encoding]) => Type::Scalar(Scalar::FloatEncoding(*width, *encoding)),
        (23, [component, count]) => Type::Vector(*component, *count),
        (24, [column, count]) => Type::Matrix(*column, *count),
        (
            25,
            [
                sampled_type,
                dim,
                depth,
                arrayed @ 0..=1,
                ms @ 0..=1,
                sampled,
                format,
                access @ ..,
            ],
        ) if access.len() <= 1 => Type::Image {
            sampled_type: *sampled_type,
            dimension: *dim,
            depth: *depth,
            arrayed: *arrayed != 0,
            multisampled: *ms != 0,
            sampled: *sampled,
            format: *format,
            access_qualifier: access.first().copied(),
        },
        (26, []) => Type::Sampler,
        (27, [image]) => Type::SampledImage(*image),
        (28, [element, length]) => Type::Array(*element, *length),
        (29, [element]) => Type::RuntimeArray(*element),
        (30, members) => Type::Struct(members.to_vec()),
        (32, [storage, pointee]) => Type::Pointer(*storage, *pointee),
        (33, signature @ [_, ..]) => Type::Function(signature.to_vec()),
        (5341, []) => Type::AccelerationStructure,
        _ => return Err(operand_count(op)),
    })
}

fn parse_constant(op: u16, ty: Id, args: &[u32]) -> Result<Constant, Error> {
    let value = match (op, args) {
        (41 | 48, []) => ConstantValue::Bool(true),
        (42 | 49, []) => ConstantValue::Bool(false),
        (43 | 50, [_, ..]) => ConstantValue::Literal(args.to_vec()),
        (44 | 51, _) => ConstantValue::Derived(args.to_vec()),
        (45, [_, _, _]) | (46, []) => ConstantValue::Opaque,
        (52, [op, args @ ..]) => {
            let op = u16::try_from(*op).map_err(|_| Error::new("invalid specialization opcode"))?;
            let mut refs = BTreeSet::new();
            // Spec ops omit the result type and result ID of the underlying instruction.
            let operands = [0, 0]
                .into_iter()
                .chain(args.iter().copied())
                .collect::<Vec<_>>();
            uses::record_references(&mut refs, op, &operands)?;
            refs.remove(&0);
            ConstantValue::Derived(refs.into_iter().collect())
        }
        _ => return Err(operand_count(op)),
    };
    Ok(Constant {
        ty,
        is_spec: op >= 48,
        value,
    })
}

fn operand_count(op: u16) -> Error {
    Error::new(format!("invalid operands for opcode {op}"))
}

fn at_word(word: usize, mut error: Error) -> Error {
    error.word = Some(word);
    error
}

fn string(words: &[u32], max_bytes: usize) -> Result<(String, usize), Error> {
    let mut bytes = Vec::new();
    for (index, word) in words.iter().enumerate() {
        let chunk = word.to_le_bytes();
        let terminator = chunk.iter().position(|byte| *byte == 0);
        let end = terminator.unwrap_or(chunk.len());
        if bytes.len() + end > max_bytes {
            return Err(Error::new(format!("entry name exceeds {max_bytes} bytes")));
        }
        bytes.extend_from_slice(&chunk[..end]);
        if terminator.is_some() {
            if chunk[end..].iter().any(|byte| *byte != 0) {
                return Err(Error::new("nonzero padding after entry name"));
            }
            let name =
                String::from_utf8(bytes).map_err(|_| Error::new("entry name is not UTF-8"))?;
            return Ok((name, index + 1));
        }
    }
    Err(Error::new("entry name has no null terminator"))
}
