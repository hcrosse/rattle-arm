//! Exact 64-bit AArch64 type layout engine for Rattle MIR types.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::ast::{MirProgram, Ty, TypeDef};

/// Size and alignment of a type in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Layout {
    pub size: u64,
    pub align: u64,
}

/// Memory layout of a struct (or a single enum variant's payload).
///
/// `field_offsets[i]` is the byte offset of logical field `i` relative to the start of the struct
/// or variant payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructLayout {
    pub size: u64,
    pub align: u64,
    pub field_offsets: Vec<u64>,
}

/// Memory layout of an enum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumLayout {
    pub size: u64,
    pub align: u64,
    pub tag_size: u64,
    pub tag_offset: u64,
    pub payload_offset: u64,
    pub variants: Vec<StructLayout>,
}

/// Errors produced during layout computation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutError {
    UnknownType(u64),
    CyclicType(u64),
    GenericType(u64),
    InvalidVariant {
        type_id: u64,
        variant: u64,
    },
    InvalidField {
        type_id: u64,
        variant: u64,
        field: u64,
    },
    InvalidFieldOrder {
        type_id: u64,
        variant: u64,
    },
    Overflow,
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LayoutError::UnknownType(id) => write!(f, "unknown type id {id}"),
            LayoutError::CyclicType(id) => {
                write!(f, "cyclic type definition involving type id {id}")
            }
            LayoutError::GenericType(idx) => {
                write!(
                    f,
                    "cannot compute concrete layout of generic type parameter {idx}"
                )
            }
            LayoutError::InvalidVariant { type_id, variant } => {
                write!(f, "variant {variant} out of range for type id {type_id}")
            }
            LayoutError::InvalidField {
                type_id,
                variant,
                field,
            } => write!(
                f,
                "field {field} out of range for variant {variant} of type id {type_id}"
            ),
            LayoutError::InvalidFieldOrder { type_id, variant } => {
                write!(
                    f,
                    "invalid repr field order for type id {type_id} variant {variant}"
                )
            }
            LayoutError::Overflow => write!(f, "type layout size overflowed u64"),
        }
    }
}

impl std::error::Error for LayoutError {}

/// Round `offset` up to the next multiple of `align` (which must be >= 1).
pub fn align_up(offset: u64, align: u64) -> Result<u64, LayoutError> {
    let align = align.max(1);
    let rem = offset % align;
    if rem == 0 {
        Ok(offset)
    } else {
        offset.checked_add(align - rem).ok_or(LayoutError::Overflow)
    }
}

/// Stateful 64-bit AArch64 layout engine with memoization and cycle detection.
#[derive(Debug)]
pub struct LayoutEngine<'a> {
    types: &'a HashMap<u64, TypeDef>,
    named_cache: HashMap<u64, Layout>,
    struct_cache: HashMap<u64, StructLayout>,
    enum_cache: HashMap<u64, EnumLayout>,
    visiting: HashSet<u64>,
}

impl<'a> LayoutEngine<'a> {
    /// Create a layout engine backed by a `TypeDef` map.
    pub fn new(types: &'a HashMap<u64, TypeDef>) -> Self {
        Self {
            types,
            named_cache: HashMap::new(),
            struct_cache: HashMap::new(),
            enum_cache: HashMap::new(),
            visiting: HashSet::new(),
        }
    }

    /// Create a layout engine for a `MirProgram`.
    pub fn for_program(program: &'a MirProgram) -> Self {
        Self::new(&program.types)
    }

    /// Compute the exact 64-bit AArch64 `(size, align)` of `ty`.
    pub fn layout_of(&mut self, ty: &Ty) -> Result<Layout, LayoutError> {
        match ty {
            Ty::Unit => Ok(Layout { size: 0, align: 1 }),
            Ty::Bool => Ok(Layout { size: 1, align: 1 }),
            Ty::Usize | Ty::Isize | Ty::RawPointer | Ty::NonNull => {
                Ok(Layout { size: 8, align: 8 })
            }
            Ty::Int(int_ty) => {
                let s = int_ty.byte_size();
                Ok(Layout { size: s, align: s })
            }
            Ty::Float(fmt) | Ty::MaybeNan(fmt) => {
                let s = fmt.byte_size();
                Ok(Layout { size: s, align: s })
            }
            Ty::Array(elem, len) => {
                let elem_layout = self.layout_of(elem)?;
                let size = elem_layout
                    .size
                    .checked_mul(*len)
                    .ok_or(LayoutError::Overflow)?;
                Ok(Layout {
                    size,
                    align: elem_layout.align,
                })
            }
            Ty::Simd(lane, count) => {
                let lane_layout = self.layout_of(lane)?;
                let size = lane_layout
                    .size
                    .checked_mul(*count)
                    .ok_or(LayoutError::Overflow)?;
                let align = size.clamp(lane_layout.align, 16);
                Ok(Layout { size, align })
            }
            Ty::MaybeUninit(inner) => self.layout_of(inner),
            Ty::Generic(idx) => Err(LayoutError::GenericType(*idx)),
            Ty::Named(id) => self.named_layout(*id),
        }
    }

    /// Compute the layout of a single-variant named type (struct).
    pub fn struct_layout(&mut self, type_id: u64) -> Result<StructLayout, LayoutError> {
        if let Some(cached) = self.struct_cache.get(&type_id) {
            return Ok(cached.clone());
        }
        let td = self
            .types
            .get(&type_id)
            .ok_or(LayoutError::UnknownType(type_id))?;
        if td.variants.len() != 1 {
            return Err(LayoutError::InvalidVariant {
                type_id,
                variant: 0,
            });
        }
        if td.has_tag() {
            let el = self.enum_layout(type_id)?;
            let field_offsets = el.variants[0]
                .field_offsets
                .iter()
                .map(|&rel| {
                    el.payload_offset
                        .checked_add(rel)
                        .ok_or(LayoutError::Overflow)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let layout = StructLayout {
                size: el.size,
                align: el.align,
                field_offsets,
            };
            self.struct_cache.insert(type_id, layout.clone());
            return Ok(layout);
        }
        if !self.visiting.insert(type_id) {
            return Err(LayoutError::CyclicType(type_id));
        }
        let res = self.compute_fields_layout(
            type_id,
            0,
            &td.variants[0],
            td.repr.orders.first().map(|v| v.as_slice()),
            td.repr.align.max(1),
        );
        self.visiting.remove(&type_id);
        let layout = res?;
        self.struct_cache.insert(type_id, layout.clone());
        self.named_cache.insert(
            type_id,
            Layout {
                size: layout.size,
                align: layout.align,
            },
        );
        Ok(layout)
    }

    /// Compute the layout of an enum named type (including tag and variant payload offsets).
    pub fn enum_layout(&mut self, type_id: u64) -> Result<EnumLayout, LayoutError> {
        if let Some(cached) = self.enum_cache.get(&type_id) {
            return Ok(cached.clone());
        }
        let td = self
            .types
            .get(&type_id)
            .ok_or(LayoutError::UnknownType(type_id))?;
        if !self.visiting.insert(type_id) {
            return Err(LayoutError::CyclicType(type_id));
        }
        let res = self.compute_enum_layout(type_id, td);
        self.visiting.remove(&type_id);
        let layout = res?;
        self.enum_cache.insert(type_id, layout.clone());
        self.named_cache.insert(
            type_id,
            Layout {
                size: layout.size,
                align: layout.align,
            },
        );
        Ok(layout)
    }

    /// Compute the byte offset of `(variant, field)` from the base of `ty`.
    ///
    /// For structs, `variant` is `0` and the offset is `struct_layout.field_offsets[field]`.
    /// For enums, the offset is `enum_layout.payload_offset + variants[variant].field_offsets[field]`.
    pub fn field_offset(&mut self, ty: &Ty, variant: u64, field: u64) -> Result<u64, LayoutError> {
        let Ty::Named(type_id) = ty else {
            return Err(LayoutError::InvalidField {
                type_id: 0,
                variant,
                field,
            });
        };
        let td = self
            .types
            .get(type_id)
            .ok_or(LayoutError::UnknownType(*type_id))?;
        let f_idx = usize::try_from(field).map_err(|_| LayoutError::InvalidField {
            type_id: *type_id,
            variant,
            field,
        })?;

        if !td.has_tag() && td.variants.len() == 1 {
            if variant != 0 {
                return Err(LayoutError::InvalidVariant {
                    type_id: *type_id,
                    variant,
                });
            }
            let sl = self.struct_layout(*type_id)?;
            sl.field_offsets
                .get(f_idx)
                .copied()
                .ok_or(LayoutError::InvalidField {
                    type_id: *type_id,
                    variant,
                    field,
                })
        } else {
            let v_idx = usize::try_from(variant).map_err(|_| LayoutError::InvalidVariant {
                type_id: *type_id,
                variant,
            })?;
            let el = self.enum_layout(*type_id)?;
            let var_layout = el.variants.get(v_idx).ok_or(LayoutError::InvalidVariant {
                type_id: *type_id,
                variant,
            })?;
            let rel =
                var_layout
                    .field_offsets
                    .get(f_idx)
                    .copied()
                    .ok_or(LayoutError::InvalidField {
                        type_id: *type_id,
                        variant,
                        field,
                    })?;
            el.payload_offset
                .checked_add(rel)
                .ok_or(LayoutError::Overflow)
        }
    }

    fn named_layout(&mut self, type_id: u64) -> Result<Layout, LayoutError> {
        if let Some(&cached) = self.named_cache.get(&type_id) {
            return Ok(cached);
        }
        let td = self
            .types
            .get(&type_id)
            .ok_or(LayoutError::UnknownType(type_id))?;

        if td.variants.is_empty() {
            let layout = Layout {
                size: 0,
                align: td.repr.align.max(1),
            };
            self.named_cache.insert(type_id, layout);
            return Ok(layout);
        }

        if td.variants.len() == 1 && !td.has_tag() {
            let sl = self.struct_layout(type_id)?;
            return Ok(Layout {
                size: sl.size,
                align: sl.align,
            });
        }

        let el = self.enum_layout(type_id)?;
        Ok(Layout {
            size: el.size,
            align: el.align,
        })
    }

    fn compute_enum_layout(
        &mut self,
        type_id: u64,
        td: &TypeDef,
    ) -> Result<EnumLayout, LayoutError> {
        let min_align = td.repr.align.max(1);
        if td.variants.is_empty() {
            return Ok(EnumLayout {
                size: 0,
                align: min_align,
                tag_size: 0,
                tag_offset: 0,
                payload_offset: 0,
                variants: Vec::new(),
            });
        }

        let (tag_size, tag_align) = match td.effective_tag_ty() {
            Some(tag_ty) => {
                let s = tag_ty.byte_size();
                (s, s)
            }
            None => (0, 1),
        };

        let mut variant_layouts = Vec::with_capacity(td.variants.len());
        let mut max_payload_align = 1_u64;
        let mut max_payload_size = 0_u64;

        for (v_idx, fields) in td.variants.iter().enumerate() {
            let order = td.repr.orders.get(v_idx).map(|v| v.as_slice());
            let vl = self.compute_fields_layout(type_id, v_idx as u64, fields, order, 1)?;
            max_payload_align = max_payload_align.max(vl.align);
            max_payload_size = max_payload_size.max(vl.size);
            variant_layouts.push(vl);
        }

        let payload_offset = align_up(tag_size, max_payload_align)?;
        let align = min_align.max(tag_align).max(max_payload_align);
        let raw_size = payload_offset
            .checked_add(max_payload_size)
            .ok_or(LayoutError::Overflow)?;
        let size = align_up(raw_size, align)?;

        Ok(EnumLayout {
            size,
            align,
            tag_size,
            tag_offset: 0,
            payload_offset,
            variants: variant_layouts,
        })
    }

    fn compute_fields_layout(
        &mut self,
        type_id: u64,
        variant: u64,
        fields: &[Ty],
        order: Option<&[u64]>,
        min_align: u64,
    ) -> Result<StructLayout, LayoutError> {
        let n = fields.len();
        let mem_order: Vec<usize> = match order {
            Some(ord) if !ord.is_empty() => {
                if ord.len() != n {
                    return Err(LayoutError::InvalidFieldOrder { type_id, variant });
                }
                let mut seen = vec![false; n];
                let mut out = Vec::with_capacity(n);
                for &idx in ord {
                    let i = usize::try_from(idx)
                        .map_err(|_| LayoutError::InvalidFieldOrder { type_id, variant })?;
                    if i >= n || seen[i] {
                        return Err(LayoutError::InvalidFieldOrder { type_id, variant });
                    }
                    seen[i] = true;
                    out.push(i);
                }
                out
            }
            _ => (0..n).collect(),
        };

        let mut field_offsets = vec![0_u64; n];
        let mut offset = 0_u64;
        let mut align = min_align.max(1);

        for field_idx in mem_order {
            let fl = self.layout_of(&fields[field_idx])?;
            offset = align_up(offset, fl.align)?;
            field_offsets[field_idx] = offset;
            offset = offset.checked_add(fl.size).ok_or(LayoutError::Overflow)?;
            align = align.max(fl.align);
        }

        let size = align_up(offset, align)?;
        Ok(StructLayout {
            size,
            align,
            field_offsets,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{FloatFormat, Generics, IntTy, Repr};

    fn make_type(id: u64, variants: Vec<Vec<Ty>>, repr: Repr) -> TypeDef {
        TypeDef {
            id,
            name: None,
            generics: Generics::default(),
            variants,
            repr,
            hides_niche: false,
        }
    }

    #[test]
    fn primitive_and_array_layouts() {
        let types = HashMap::new();
        let mut engine = LayoutEngine::new(&types);

        assert_eq!(
            engine.layout_of(&Ty::Unit).unwrap(),
            Layout { size: 0, align: 1 }
        );
        assert_eq!(
            engine.layout_of(&Ty::Bool).unwrap(),
            Layout { size: 1, align: 1 }
        );
        assert_eq!(
            engine.layout_of(&Ty::Usize).unwrap(),
            Layout { size: 8, align: 8 }
        );
        assert_eq!(
            engine.layout_of(&Ty::NonNull).unwrap(),
            Layout { size: 8, align: 8 }
        );
        assert_eq!(
            engine.layout_of(&Ty::Int(IntTy::U128)).unwrap(),
            Layout {
                size: 16,
                align: 16
            }
        );
        assert_eq!(
            engine.layout_of(&Ty::Float(FloatFormat::F32)).unwrap(),
            Layout { size: 4, align: 4 }
        );
        assert_eq!(
            engine.layout_of(&Ty::MaybeNan(FloatFormat::F64)).unwrap(),
            Layout { size: 8, align: 8 }
        );
        assert_eq!(
            engine
                .layout_of(&Ty::Array(Box::new(Ty::Int(IntTy::U32)), 5))
                .unwrap(),
            Layout { size: 20, align: 4 }
        );
        assert_eq!(
            engine
                .layout_of(&Ty::MaybeUninit(Box::new(Ty::Int(IntTy::U64))))
                .unwrap(),
            Layout { size: 8, align: 8 }
        );
    }

    #[test]
    fn struct_padding_and_nested_types() {
        let mut types = HashMap::new();
        // struct Inner { a: u8, b: u32, c: u8 } -> offsets [0, 4, 8], size 12, align 4
        types.insert(
            1,
            make_type(
                1,
                vec![vec![
                    Ty::Int(IntTy::U8),
                    Ty::Int(IntTy::U32),
                    Ty::Int(IntTy::U8),
                ]],
                Repr::default(),
            ),
        );
        // struct Outer { inner: Inner, ptr: NonNull } -> offsets [0, 16], size 24, align 8
        types.insert(
            2,
            make_type(2, vec![vec![Ty::Named(1), Ty::NonNull]], Repr::default()),
        );

        let mut engine = LayoutEngine::new(&types);
        let inner = engine.struct_layout(1).unwrap();
        assert_eq!(inner.size, 12);
        assert_eq!(inner.align, 4);
        assert_eq!(inner.field_offsets, vec![0, 4, 8]);

        let outer = engine.struct_layout(2).unwrap();
        assert_eq!(outer.size, 24);
        assert_eq!(outer.align, 8);
        assert_eq!(outer.field_offsets, vec![0, 16]);
        assert_eq!(engine.field_offset(&Ty::Named(2), 0, 1).unwrap(), 16);
    }

    #[test]
    fn struct_respects_repr_align_and_field_order() {
        let mut types = HashMap::new();
        // Logical fields: [u8, u64], memory order: [1, 0] -> field 1 at 0, field 0 at 8, align 16 -> size 16
        let repr = Repr {
            orders: vec![vec![1, 0]],
            align: 16,
            ..Repr::default()
        };
        types.insert(
            1,
            make_type(1, vec![vec![Ty::Int(IntTy::U8), Ty::Int(IntTy::U64)]], repr),
        );
        let mut engine = LayoutEngine::new(&types);
        let sl = engine.struct_layout(1).unwrap();
        assert_eq!(sl.field_offsets, vec![8, 0]);
        assert_eq!(sl.align, 16);
        assert_eq!(sl.size, 16);
    }

    #[test]
    fn enum_tag_and_variant_offsets() {
        let mut types = HashMap::new();
        // enum E { A, B(u8, u64), C(u32) }
        // tag_size = 1, max_payload_align = 8, payload_offset = 8, max_payload_size = 16 -> size 24, align 8
        types.insert(
            10,
            make_type(
                10,
                vec![
                    vec![],
                    vec![Ty::Int(IntTy::U8), Ty::Int(IntTy::U64)],
                    vec![Ty::Int(IntTy::U32)],
                ],
                Repr::default(),
            ),
        );
        // #[repr(u32)] fieldless enum
        types.insert(
            11,
            make_type(
                11,
                vec![vec![], vec![]],
                Repr {
                    tag: Some(IntTy::U32),
                    ..Repr::default()
                },
            ),
        );

        let mut engine = LayoutEngine::new(&types);
        let el = engine.enum_layout(10).unwrap();
        assert_eq!(el.tag_size, 1);
        assert_eq!(el.tag_offset, 0);
        assert_eq!(el.payload_offset, 8);
        assert_eq!(el.align, 8);
        assert_eq!(el.size, 24);
        assert_eq!(el.variants[1].field_offsets, vec![0, 8]);
        assert_eq!(engine.field_offset(&Ty::Named(10), 1, 1).unwrap(), 16);

        let el2 = engine.enum_layout(11).unwrap();
        assert_eq!(el2.tag_size, 4);
        assert_eq!(el2.size, 4);
        assert_eq!(el2.align, 4);
    }

    #[test]
    fn detects_cycles_and_generics() {
        let mut types = HashMap::new();
        types.insert(1, make_type(1, vec![vec![Ty::Named(2)]], Repr::default()));
        types.insert(2, make_type(2, vec![vec![Ty::Named(1)]], Repr::default()));

        let mut engine = LayoutEngine::new(&types);
        assert_eq!(
            engine.layout_of(&Ty::Named(1)),
            Err(LayoutError::CyclicType(1))
        );
        assert_eq!(
            engine.layout_of(&Ty::Generic(0)),
            Err(LayoutError::GenericType(0))
        );
        assert_eq!(
            engine.layout_of(&Ty::Named(99)),
            Err(LayoutError::UnknownType(99))
        );
    }

    #[test]
    fn enum_layout_explicit_discriminants_and_struct_non_poisoning() {
        let mut types = HashMap::new();
        // Explicit discriminants [0, 300] without repr.tag -> requires 2-byte u16 tag.
        types.insert(
            1,
            make_type(
                1,
                vec![vec![], vec![]],
                Repr {
                    discriminants: vec![0, 300],
                    ..Repr::default()
                },
            ),
        );
        // Explicit negative discriminants [-1, 1] without repr.tag -> 1-byte signed i8 tag.
        types.insert(
            2,
            make_type(
                2,
                vec![vec![], vec![]],
                Repr {
                    discriminants: vec![-1, 1],
                    ..Repr::default()
                },
            ),
        );
        // Explicit negative + >127 discriminants [-1, 200] -> requires 2-byte signed i16 tag.
        types.insert(
            3,
            make_type(
                3,
                vec![vec![], vec![]],
                Repr {
                    discriminants: vec![-1, 200],
                    ..Repr::default()
                },
            ),
        );
        // 1-variant struct without repr.tag: calling enum_layout must get tag_size = 0 and not poison named_cache.
        types.insert(
            4,
            make_type(
                4,
                vec![vec![Ty::Int(IntTy::U32), Ty::Int(IntTy::U32)]],
                Repr::default(),
            ),
        );

        assert_eq!(types[&1].effective_tag_ty(), Some(IntTy::U16));
        assert_eq!(types[&2].effective_tag_ty(), Some(IntTy::I8));
        assert_eq!(types[&3].effective_tag_ty(), Some(IntTy::I16));
        assert!(!types[&4].has_tag());
        assert_eq!(types[&4].effective_tag_ty(), None);

        let mut engine = LayoutEngine::new(&types);
        let el1 = engine.enum_layout(1).unwrap();
        assert_eq!(el1.tag_size, 2);
        assert_eq!(el1.size, 2);
        assert_eq!(el1.align, 2);

        let el2 = engine.enum_layout(2).unwrap();
        assert_eq!(el2.tag_size, 1);
        assert_eq!(el2.size, 1);

        let el3 = engine.enum_layout(3).unwrap();
        assert_eq!(el3.tag_size, 2);
        assert_eq!(el3.size, 2);

        // Call enum_layout BEFORE layout_of on 1-variant struct; size/align must stay 8/4.
        let el4 = engine.enum_layout(4).unwrap();
        assert_eq!(el4.tag_size, 0);
        assert_eq!(el4.payload_offset, 0);
        assert_eq!(el4.size, 8);
        assert_eq!(el4.align, 4);
        assert_eq!(
            engine.layout_of(&Ty::Named(4)).unwrap(),
            Layout { size: 8, align: 4 }
        );
    }

    #[test]
    fn tagged_single_variant_struct_layout_agrees_in_both_query_orders() {
        let mut types = HashMap::new();
        // 1-variant type with explicit #[repr(u32)] tag and payload (u8, u32):
        // tag_size=4, payload_align=4, payload_offset=4, payload_size=8 (field offsets [0, 4]),
        // total size=12, align=4, absolute field offsets [4, 8].
        types.insert(
            1,
            make_type(
                1,
                vec![vec![Ty::Int(IntTy::U8), Ty::Int(IntTy::U32)]],
                Repr {
                    tag: Some(IntTy::U32),
                    ..Repr::default()
                },
            ),
        );

        // Order A: struct_layout then layout_of
        let mut engine_a = LayoutEngine::new(&types);
        let sl = engine_a.struct_layout(1).unwrap();
        assert_eq!(sl.size, 12);
        assert_eq!(sl.align, 4);
        assert_eq!(sl.field_offsets, vec![4, 8]);
        assert_eq!(
            engine_a.layout_of(&Ty::Named(1)).unwrap(),
            Layout { size: 12, align: 4 }
        );
        assert_eq!(engine_a.field_offset(&Ty::Named(1), 0, 0).unwrap(), 4);
        assert_eq!(engine_a.field_offset(&Ty::Named(1), 0, 1).unwrap(), 8);

        // Order B: enum_layout then layout_of then struct_layout
        let mut engine_b = LayoutEngine::new(&types);
        let el = engine_b.enum_layout(1).unwrap();
        assert_eq!(el.tag_size, 4);
        assert_eq!(el.payload_offset, 4);
        assert_eq!(el.size, 12);
        assert_eq!(el.align, 4);
        assert_eq!(
            engine_b.layout_of(&Ty::Named(1)).unwrap(),
            Layout { size: 12, align: 4 }
        );
        let sl_b = engine_b.struct_layout(1).unwrap();
        assert_eq!(sl_b, sl);
    }
}
