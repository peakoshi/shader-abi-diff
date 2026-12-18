use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use crate::{EntryAbi, EntryPoint, SpecConstant, Stage};

use super::{
    Budget, EntryDecl, Error, Id, Module, PUSH_CONSTANT, SHADER_RECORD_BUFFER, STORAGE_BUFFER,
    Type, UNIFORM, UNIFORM_CONSTANT, operand_count,
};

pub(super) fn record_references(
    refs: &mut BTreeSet<Id>,
    op: u16,
    args: &[u32],
) -> Result<(), Error> {
    if let Some((required, groups)) = match op {
        61 => Some((3, 1)), // OpLoad
        62 => Some((2, 1)), // OpStore
        63 => Some((2, 2)), // OpCopyMemory
        64 => Some((3, 2)), // OpCopyMemorySized
        _ => None,
    } {
        let Some(fixed) = args.get(..required) else {
            return Err(operand_count(op));
        };
        refs.extend(fixed);
        let mut remaining = &args[required..];
        for _ in 0..groups {
            if let Some((&mask, operands)) = remaining.split_first() {
                remaining = memory_access(refs, mask, operands)?;
            }
        }
        if !remaining.is_empty() {
            return Err(operand_count(op));
        }
        return Ok(());
    }

    for (index, &arg) in args.iter().enumerate() {
        // Literal positions in body instructions in the SPIR-V 1.0 to 1.6 grammar.
        // Switch cases carry literals and labels only, so their width is immaterial here.
        let literal = match op {
            8 => index >= 1,         // OpLine
            12 | 4433 => index == 3, // OpExtInst and OpExtInstWithForwardRefsKHR
            59 | 4418 => index == 2, // Variable storage class
            68 | 123 => index == 3,  // OpArrayLength member and OpGenericCastToPtrExplicit storage
            79 | 82 => index >= 4,   // Vector shuffle and composite insert indexes
            81 | 250 => index >= 3,  // Composite extract indexes and branch weights
            87 | 88 | 91 | 92 | 95 | 98 | 305 | 306 | 309 | 310 | 313 | 320 => index == 4,
            89 | 90 | 93 | 94 | 96 | 97 | 307 | 308 | 311 | 312 | 314 | 315 => index == 5,
            99 => index == 3,                          // OpImageWrite mask
            246 | 251 => index >= 2,                   // Loop control and switch cases
            247 | 256 | 257 => index == 1,             // Selection control and lifetime size
            264..=271 | 342 | 349..=364 => index == 3, // Group operation
            4450..=4452 => index == 4,                 // Dot-product packed vector format
            4453..=4455 => index == 5,
            _ => false,
        };
        if !literal {
            refs.insert(arg);
        }
    }
    Ok(())
}

fn memory_access<'a>(
    refs: &mut BTreeSet<Id>,
    mask: u32,
    operands: &'a [u32],
) -> Result<&'a [u32], Error> {
    if mask & !0x3_003f != 0 {
        return Err(Error::new("unsupported MemoryAccess mask"));
    }
    // Aligned carries a literal. Availability, visibility and alias masks carry IDs.
    let literals = usize::from(mask & 2 != 0);
    let ids = (mask & 0x3_0018).count_ones() as usize;
    if operands.len() < literals + ids {
        return Err(Error::new("truncated MemoryAccess operands"));
    }
    refs.extend(&operands[literals..literals + ids]);
    Ok(&operands[literals + ids..])
}

impl Module {
    fn reachable_ids(
        &self,
        entry: &EntryPoint,
        decl: &EntryDecl,
        budget: &mut Budget,
    ) -> Result<BTreeSet<Id>, Error> {
        let mut visited_functions = BTreeSet::new();
        let mut functions = vec![decl.function];
        let mut ids = Vec::new();
        enqueue(&mut ids, &decl.interface, budget)?;
        if let Some(modes) = self.modes.get(&decl.function) {
            enqueue(&mut ids, modes, budget)?;
        }
        if matches!(
            entry.stage,
            Stage::COMPUTE | Stage(5267 | 5268 | 5364 | 5365)
        ) {
            budget.refs(self.workgroup_sizes.len())?;
            ids.extend(&self.workgroup_sizes);
        }

        while let Some(id) = functions.pop() {
            if !visited_functions.insert(id) {
                continue;
            }
            let f = self
                .functions
                .get(&id)
                .ok_or_else(|| Error::new(format!("call to missing function %{id}")))?;
            budget.refs(f.calls.len() + f.refs.len())?;
            functions.extend(&f.calls);
            ids.extend(&f.refs);
        }

        let mut reached = BTreeSet::new();
        while let Some(id) = ids.pop() {
            if !reached.insert(id) {
                continue;
            }
            if let Some(ty) = self.types.get(&id) {
                match ty {
                    Type::Array(element, length) => {
                        enqueue(&mut ids, &[*element, *length], budget)?
                    }
                    Type::Vector(ty, _)
                    | Type::Matrix(ty, _)
                    | Type::Image {
                        sampled_type: ty, ..
                    }
                    | Type::SampledImage(ty)
                    | Type::RuntimeArray(ty)
                    | Type::Pointer(_, ty) => enqueue(&mut ids, &[*ty], budget)?,
                    Type::Struct(members) | Type::Function(members) => {
                        enqueue(&mut ids, members, budget)?
                    }
                    _ => {}
                }
            } else if let Some(constant) = self.constants.get(&id) {
                enqueue(&mut ids, &[constant.ty], budget)?;
                if let super::ConstantValue::Derived(refs) = &constant.value {
                    enqueue(&mut ids, refs, budget)?;
                }
            } else if let Some(var) = self.variables.get(&id) {
                enqueue(&mut ids, &[var.pointer], budget)?;
                if let Some(initializer) = var.initializer {
                    enqueue(&mut ids, &[initializer], budget)?;
                }
            }
        }
        Ok(reached)
    }

    pub(super) fn reflect_entry(
        &self,
        entry: &EntryPoint,
        decl: &EntryDecl,
        budget: &mut Budget,
    ) -> Result<EntryAbi, Error> {
        let mut abi = EntryAbi::default();
        let reached = self.reachable_ids(entry, decl, budget)?;
        for id in reached {
            if self.untyped.contains(&id) {
                return Err(Error::new(
                    "untyped global variables are outside the supported binding model",
                ));
            }
            if let Some(var) = self.variables.get(&id) {
                match var.storage {
                    UNIFORM_CONSTANT | UNIFORM | STORAGE_BUFFER => {
                        budget.node()?;
                        let (binding, descriptor) = self.descriptor(id, *var, budget)?;
                        if abi.descriptors.insert(binding, descriptor).is_some() {
                            return Err(Error::new(format!("duplicate descriptor at {binding}")));
                        }
                    }
                    PUSH_CONSTANT => {
                        if abi.push_constant.is_some() {
                            return Err(Error::new("multiple push constant blocks"));
                        }
                        let pointee = self.pointee(*var)?;
                        let layout = self.block_layout(pointee, budget)?;
                        if layout.size.is_none() {
                            return Err(Error::new("push constants require a fixed byte extent"));
                        }
                        abi.push_constant = Some(layout);
                    }
                    SHADER_RECORD_BUFFER => {
                        return Err(Error::new(
                            "shader record buffers are outside the supported binding model",
                        ));
                    }
                    _ => {
                        if self
                            .decorations
                            .get(&id)
                            .is_some_and(|d| d.set.is_some() || d.binding.is_some())
                        {
                            return Err(Error::new(format!(
                                "unsupported descriptor storage class {}",
                                var.storage
                            )));
                        }
                    }
                }
            }
            if let Some(spec_id) = self.decorations.get(&id).and_then(|d| d.spec_id) {
                budget.node()?;
                self.insert_spec(&mut abi.spec_constants, id, spec_id)?;
            }
        }
        Ok(abi)
    }

    fn insert_spec(
        &self,
        constants: &mut BTreeMap<u32, SpecConstant>,
        id: Id,
        spec_id: u32,
    ) -> Result<(), Error> {
        let constant = self
            .constants
            .get(&id)
            .filter(|constant| constant.is_spec)
            .ok_or_else(|| {
                Error::new(format!(
                    "SpecId {spec_id} does not decorate a specialization constant"
                ))
            })?;
        let (scalar, default_bits) = self
            .constant_bits(constant)
            .map_err(|error| Error::new(format!("SpecId {spec_id}: {error}")))?;
        let value = SpecConstant {
            scalar,
            default_bits,
        };
        match constants.entry(spec_id) {
            Entry::Vacant(entry) => {
                entry.insert(value);
                Ok(())
            }
            // Front ends repeat a SpecId, for example for LocalSizeId and gl_WorkGroupSize.
            Entry::Occupied(entry) if *entry.get() == value => Ok(()),
            Entry::Occupied(_) => Err(Error::new(format!(
                "SpecId {spec_id} has conflicting types or defaults"
            ))),
        }
    }
}

fn enqueue(ids: &mut Vec<Id>, more: &[Id], budget: &mut Budget) -> Result<(), Error> {
    budget.refs(more.len())?;
    ids.extend_from_slice(more);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_masks_keep_scopes_and_skip_alignments() {
        let mut refs = BTreeSet::new();
        record_references(&mut refs, 63, &[1, 2, 10, 64, 3, 16, 4]).unwrap();
        assert_eq!(refs, BTreeSet::from([1, 2, 3, 4]));
        assert!(record_references(&mut refs, 61, &[1, 2, 3, 2]).is_err());
        assert!(record_references(&mut refs, 62, &[1, 2, 0x80]).is_err());
    }

    #[test]
    fn switch_cases_cannot_reference_resources_at_either_literal_width() {
        let mut refs = BTreeSet::new();
        record_references(&mut refs, 251, &[1, 2, 100, 200, 3, 101, 201, 4]).unwrap();
        assert_eq!(refs, BTreeSet::from([1, 2]));
    }
}
