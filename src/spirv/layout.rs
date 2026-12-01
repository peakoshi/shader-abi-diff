use crate::{
    ArrayLength, Binding, Descriptor, DescriptorKind, Field, Image, Layout, LayoutKind, Major,
    Scalar,
};

use super::{
    Block, Budget, Constant, ConstantValue, Decorations, Error, Id, Module, STORAGE_BUFFER, Type,
    UNIFORM, UNIFORM_CONSTANT, Variable,
};

const MAX_TYPE_DEPTH: usize = 48;

#[derive(Clone, Copy)]
struct MatrixLayout {
    major: Option<Major>,
    stride: Option<u32>,
}

impl Module {
    pub(super) fn pointee(&self, var: Variable) -> Result<Id, Error> {
        match self.ty(var.pointer)? {
            Type::Pointer(storage, pointee) if *storage == var.storage => Ok(*pointee),
            _ => Err(Error::new(
                "variable type must be a pointer with matching storage class",
            )),
        }
    }

    pub(super) fn descriptor(
        &self,
        id: Id,
        var: Variable,
        budget: &mut Budget,
    ) -> Result<(Binding, Descriptor), Error> {
        let attrs = self.decorations.get(&id);
        let binding = match attrs {
            Some(Decorations {
                set: Some(set),
                binding: Some(binding),
                ..
            }) => Binding {
                set: *set,
                binding: *binding,
            },
            _ => {
                return Err(Error::new(format!(
                    "descriptor %{id} requires DescriptorSet and Binding"
                )));
            }
        };
        self.descriptor_type(var, attrs.and_then(|d| d.input_attachment_index), budget)
            .map(|descriptor| (binding, descriptor))
            .map_err(|error| Error::new(format!("descriptor {binding}: {error}")))
    }

    fn descriptor_type(
        &self,
        var: Variable,
        attachment_index: Option<u32>,
        budget: &mut Budget,
    ) -> Result<Descriptor, Error> {
        let mut ty = self.pointee(var)?;
        let mut array_ids = Vec::new();
        let mut dimensions = Vec::new();
        loop {
            let (element, length) = match self.ty(ty)? {
                Type::Array(element, length) => (*element, self.array_length(*length)?),
                Type::RuntimeArray(element) => (*element, ArrayLength::Runtime),
                _ => break,
            };
            visit_type(&mut array_ids, ty, budget)?;
            dimensions.push(length);
            ty = element;
        }

        let mut image = None;
        let mut block = None;
        let kind = match (var.storage, self.ty(ty)?) {
            (UNIFORM | STORAGE_BUFFER, Type::Struct(_)) => {
                let kind = match (var.storage, self.decorations.get(&ty).and_then(|d| d.block)) {
                    (UNIFORM, Some(Block::Block)) => DescriptorKind::UniformBuffer,
                    (UNIFORM, Some(Block::BufferBlock)) | (STORAGE_BUFFER, Some(Block::Block)) => {
                        DescriptorKind::StorageBuffer
                    }
                    _ => {
                        return Err(Error::new(
                            "buffer struct requires Block or legacy BufferBlock",
                        ));
                    }
                };
                let layout = self.layout(ty, None, &mut array_ids, budget)?;
                if kind == DescriptorKind::UniformBuffer && layout.size.is_none() {
                    return Err(Error::new("uniform blocks require a fixed byte extent"));
                }
                block = Some(layout);
                kind
            }
            (UNIFORM_CONSTANT, Type::Sampler) => DescriptorKind::Sampler,
            (UNIFORM_CONSTANT, Type::AccelerationStructure) => {
                DescriptorKind::AccelerationStructure
            }
            (UNIFORM_CONSTANT, Type::Image { .. }) => {
                let info = self.image(ty)?;
                let kind = match (info.dimension, info.sampled) {
                    (6, 2) => DescriptorKind::InputAttachment,
                    (5, 1) => DescriptorKind::UniformTexelBuffer,
                    (5, 2) => DescriptorKind::StorageTexelBuffer,
                    (0..=4, 1) => DescriptorKind::SampledImage,
                    (0..=4, 2) => DescriptorKind::StorageImage,
                    _ => return Err(Error::new("unsupported image dimension or Sampled operand")),
                };
                image = Some(info);
                kind
            }
            (UNIFORM_CONSTANT, Type::SampledImage(inner)) => {
                let info = self.image(*inner)?;
                image = Some(info);
                match (info.dimension, info.sampled) {
                    (0..=4, 1) => DescriptorKind::CombinedImageSampler,
                    (5, 1) => DescriptorKind::UniformTexelBuffer,
                    _ => {
                        return Err(Error::new(
                            "combined image sampler requires a sampled image",
                        ));
                    }
                }
            }
            _ => {
                return Err(Error::new(
                    "unsupported descriptor type for its storage class",
                ));
            }
        };
        Ok(Descriptor {
            kind,
            dimensions,
            image,
            input_attachment_index: attachment_index,
            block,
        })
    }

    fn image(&self, ty: Id) -> Result<Image, Error> {
        let Type::Image {
            sampled_type,
            dimension,
            depth,
            arrayed,
            multisampled,
            sampled,
            format,
            access_qualifier,
        } = *self.ty(ty)?
        else {
            return Err(Error::new("expected OpTypeImage"));
        };
        let sampled_type = match self.ty(sampled_type)? {
            Type::Void => None,
            Type::Scalar(scalar) => Some(*scalar),
            _ => return Err(Error::new("image sampled type must be scalar or void")),
        };
        Ok(Image {
            sampled_type,
            dimension,
            depth,
            arrayed,
            multisampled,
            sampled,
            format,
            access_qualifier,
        })
    }

    pub(super) fn block_layout(&self, ty: Id, budget: &mut Budget) -> Result<Layout, Error> {
        if !matches!(self.ty(ty)?, Type::Struct(_))
            || self.decorations.get(&ty).and_then(|d| d.block) != Some(Block::Block)
        {
            return Err(Error::new("push constant pointer requires a Block struct"));
        }
        self.layout(ty, None, &mut Vec::new(), budget)
    }

    fn layout(
        &self,
        id: Id,
        matrix: Option<MatrixLayout>,
        active: &mut Vec<Id>,
        budget: &mut Budget,
    ) -> Result<Layout, Error> {
        visit_type(active, id, budget)?;
        let result = self.layout_inner(id, matrix, active, budget);
        active.pop();
        result
    }

    fn layout_inner(
        &self,
        id: Id,
        matrix: Option<MatrixLayout>,
        active: &mut Vec<Id>,
        budget: &mut Budget,
    ) -> Result<Layout, Error> {
        match self.ty(id)? {
            Type::Scalar(scalar) => {
                require_no_matrix(matrix)?;
                Ok(fixed(scalar_bytes(*scalar)?, LayoutKind::Scalar(*scalar)))
            }
            Type::Vector(component, components) => {
                require_no_matrix(matrix)?;
                let (scalar, size) = self.vector(*component, *components)?;
                Ok(fixed(
                    size,
                    LayoutKind::Vector {
                        scalar,
                        components: *components,
                    },
                ))
            }
            Type::Matrix(column, columns) => {
                let Some(MatrixLayout {
                    major: Some(major),
                    stride: Some(stride),
                }) = matrix
                else {
                    return Err(Error::new(
                        "matrix member requires MatrixStride and RowMajor or ColMajor",
                    ));
                };
                let Type::Vector(component, rows) = self.ty(*column)? else {
                    return Err(Error::new("matrix column must be a vector"));
                };
                let (scalar, column_size) = self.vector(*component, *rows)?;
                let row_size = scalar_bytes(scalar)? * u64::from(*columns);
                if !matches!(scalar, Scalar::Float(_) | Scalar::FloatEncoding(..))
                    || !(2..=4).contains(columns)
                {
                    return Err(Error::new("unsupported matrix shape"));
                }
                let (count, vector_size) = match major {
                    Major::Row => (*rows, row_size),
                    Major::Column => (*columns, column_size),
                };
                let size = repeated_span(u64::from(count), stride, vector_size)?;
                Ok(fixed(
                    size,
                    LayoutKind::Matrix {
                        scalar,
                        rows: *rows,
                        columns: *columns,
                        stride,
                        major,
                    },
                ))
            }
            Type::Array(element, len) => {
                let length = self.array_length(*len)?;
                self.array_layout(id, *element, length, matrix, active, budget)
            }
            Type::RuntimeArray(element) => {
                self.array_layout(id, *element, ArrayLength::Runtime, matrix, active, budget)
            }
            Type::Struct(members) => {
                require_no_matrix(matrix)?;
                self.struct_layout(id, members, active, budget)
            }
            _ => Err(Error::new(format!("unsupported buffer member type %{id}"))),
        }
    }

    fn vector(&self, component: Id, count: u32) -> Result<(Scalar, u64), Error> {
        let Type::Scalar(scalar) = *self.ty(component)? else {
            return Err(Error::new("vector component must be a scalar"));
        };
        if !(2..=4).contains(&count) {
            return Err(Error::new("unsupported vector component count"));
        }
        Ok((scalar, scalar_bytes(scalar)? * u64::from(count)))
    }

    fn array_layout(
        &self,
        id: Id,
        element: Id,
        length: ArrayLength,
        matrix: Option<MatrixLayout>,
        active: &mut Vec<Id>,
        budget: &mut Budget,
    ) -> Result<Layout, Error> {
        let stride = self
            .decorations
            .get(&id)
            .and_then(|d| d.array_stride)
            .ok_or_else(|| Error::new("buffer array requires ArrayStride"))?;
        let element = self.layout(element, matrix, active, budget)?;
        let Some(element_size) = element.size else {
            return Err(Error::new(
                "an array element cannot have a runtime byte extent",
            ));
        };
        let size = match length {
            ArrayLength::Fixed(count) | ArrayLength::Specialization { default: count, .. } => {
                Some(repeated_span(count, stride, element_size)?)
            }
            ArrayLength::Runtime => {
                repeated_span(1, stride, element_size)?;
                None
            }
        };
        Ok(Layout {
            size,
            prefix_size: size.unwrap_or(0),
            kind: LayoutKind::Array {
                length,
                stride,
                element: Box::new(element),
            },
        })
    }

    fn struct_layout(
        &self,
        id: Id,
        members: &[Id],
        active: &mut Vec<Id>,
        budget: &mut Budget,
    ) -> Result<Layout, Error> {
        let mut fields = Vec::new();
        let mut prefix = 0;
        let mut has_runtime = false;
        for (index, &ty) in members.iter().enumerate() {
            let member = (id, index as u32);
            let attrs = self.members.get(&member);
            let offset = attrs
                .and_then(|d| d.offset)
                .ok_or_else(|| Error::new(format!("type %{id} member[{index}] requires Offset")))?;
            let matrix = attrs
                .filter(|d| d.major.is_some() || d.matrix_stride.is_some())
                .map(|d| MatrixLayout {
                    major: d.major,
                    stride: d.matrix_stride,
                });
            let layout = self
                .layout(ty, matrix, active, budget)
                .map_err(|error| Error::new(format!("type %{id} member[{index}]: {error}")))?;
            if layout.size.is_none() {
                if index + 1 != members.len() || !matches!(self.ty(ty)?, Type::RuntimeArray(_)) {
                    return Err(Error::new(
                        "runtime array must be the final member of a storage block",
                    ));
                }
                has_runtime = true;
            }
            prefix = prefix.max(
                u64::from(offset)
                    .checked_add(layout.prefix_size)
                    .ok_or_else(overflow)?,
            );
            fields.push(Field { offset, layout });
        }
        Ok(Layout {
            size: (!has_runtime).then_some(prefix),
            prefix_size: prefix,
            kind: LayoutKind::Struct(fields),
        })
    }

    fn array_length(&self, id: Id) -> Result<ArrayLength, Error> {
        let constant = self.constants.get(&id).ok_or_else(|| {
            Error::new(format!("array length ID %{id} is missing or unsupported"))
        })?;
        let (scalar, length) = self.constant_bits(constant)?;
        let positive = match scalar {
            Scalar::Signed(width) => length != 0 && length >> (width - 1) == 0,
            Scalar::Unsigned(_) => length != 0,
            _ => false,
        };
        if !positive {
            return Err(Error::new(
                "array length must be a positive integer constant",
            ));
        }
        let spec_id = self.decorations.get(&id).and_then(|d| d.spec_id);
        match (constant.is_spec, spec_id) {
            (true, Some(spec_id)) => Ok(ArrayLength::Specialization {
                spec_id,
                default: length,
            }),
            _ => Ok(ArrayLength::Fixed(length)),
        }
    }

    pub(super) fn constant_bits(&self, constant: &Constant) -> Result<(Scalar, u64), Error> {
        let Type::Scalar(scalar) = *self.ty(constant.ty)? else {
            return Err(Error::new("expected a scalar constant"));
        };
        let bits = match (scalar, &constant.value) {
            (Scalar::Bool, ConstantValue::Bool(value)) => u64::from(*value),
            (
                Scalar::Unsigned(width)
                | Scalar::Signed(width)
                | Scalar::Float(width)
                | Scalar::FloatEncoding(width, _),
                ConstantValue::Literal(words),
            ) if (1..=64).contains(&width) && words.len() == width.div_ceil(32) as usize => {
                let high = words.get(1).copied().unwrap_or(0);
                (u64::from(words[0]) | (u64::from(high) << 32)) & (u64::MAX >> (64 - width))
            }
            _ => {
                return Err(Error::new(
                    "expected a literal scalar constant of at most 64 bits",
                ));
            }
        };
        Ok((scalar, bits))
    }
}

fn visit_type(active: &mut Vec<Id>, id: Id, budget: &mut Budget) -> Result<(), Error> {
    if active.contains(&id) {
        return Err(Error::new(format!("cyclic ABI type at %{id}")));
    }
    if active.len() >= MAX_TYPE_DEPTH {
        return Err(Error::new("ABI type nesting limit exceeded"));
    }
    budget.node()?;
    active.push(id);
    Ok(())
}

fn fixed(size: u64, kind: LayoutKind) -> Layout {
    Layout {
        size: Some(size),
        prefix_size: size,
        kind,
    }
}

fn scalar_bytes(scalar: Scalar) -> Result<u64, Error> {
    match scalar {
        Scalar::Unsigned(width)
        | Scalar::Signed(width)
        | Scalar::Float(width)
        | Scalar::FloatEncoding(width, _)
            if (8..=64).contains(&width) && width % 8 == 0 =>
        {
            Ok(u64::from(width / 8))
        }
        _ => Err(Error::new(
            "unsupported scalar width or type in explicit byte layout",
        )),
    }
}

fn require_no_matrix(matrix: Option<MatrixLayout>) -> Result<(), Error> {
    match matrix {
        Some(_) => Err(Error::new("matrix decorations on a non-matrix member")),
        None => Ok(()),
    }
}

fn repeated_span(count: u64, stride: u32, item_size: u64) -> Result<u64, Error> {
    let stride = u64::from(stride);
    if stride == 0 || stride < item_size {
        return Err(Error::new(
            "stride is smaller than the occupied element extent or is zero",
        ));
    }
    count
        .checked_sub(1)
        .and_then(|steps| steps.checked_mul(stride))
        .and_then(|last| last.checked_add(item_size))
        .ok_or_else(overflow)
}

fn overflow() -> Error {
    Error::new("ABI byte extent overflow")
}
