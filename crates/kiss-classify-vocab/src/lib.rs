// SPDX-License-Identifier: MIT OR Apache-2.0
//! # kiss-classify-vocab
//!
//! A Rust binding of the **KISS-Classify** pinned scalar dtype set
//! (`../../KISS/spec/classify.md` §6.1, "The pinned scalar dtype set"), bound to
//! the §6.1 dtype vocabulary introduced at **sk4**, unchanged at **sk5** (KISS `a33282c`), extended at **sk6** by three MX element formats
//! (`f4e2m1`, `f6e2m3`, `f6e3m2`; KISS `68dc233`) and unchanged at **sk7** (KISS `250663c`) and **sk8** (KISS `11407f72`: the key gains per-operand dtypes but the dtype set and its metadata do not move).
//!
//! KISS-Classify — not this crate — *owns* the dtype set. This crate is one
//! conformant embodiment of it with **no privilege** (KISS-Classify front-matter).
//! The source of truth is the spec; when the spec changes, this binding follows.
//!
//! **Foundational root.** This crate depends on nothing. In particular it never
//! imports `kiss-ops-vocab`: KISS-Classify §6.9-0001 pins that the data vocabulary
//! and the computation vocabulary are independent sibling roots, neither importing
//! the other. The Rust binding preserves that so a consumer needing only dtypes
//! does not pull in the op vocabulary.
//!
//! Dtypes are pinned by **bit layout, not by spelling** (KISS-Classify §2.2). The
//! `bits` here is the logical bit width from the §6.1 table; sub-byte and complex
//! packing details (`i4`/`u4` packed pairs, `b1` packed byte, `c64`/`c128`
//! interleaved re/im) are documented per-variant and belong to the storage layer.
//!
//! **sk4 vocabulary (§6.1, 24 tokens).** Integers carry a uniform `i`-prefix
//! (`i8`/`i16`/`i4`; `i32`/`i64` unchanged). FP8 is width-prefixed and
//! variant-explicit (`f8e4m3fn`, `f8e5m2`, with the byte-incompatible `f8e4m3fnuz`
//! / `f8e5m2fnuz` **reserved** — recognized on parse, no compute semantics at this
//! schema version). The OCP-Microscaling **scale** dtype `f8e8m0` is additive at sk4 (a
//! sibling-operand scale, never an element-value dtype); its 8-bit sibling spelling `f8e6m2` is
//! **reserved** (KISS #517), like the `fnuz` pair. Complex is
//! named by **total** width: `c64` = pair-of-`f32` (the sk3 `c32`), `c128` =
//! pair-of-`f64` (the sk3 `c64`) — the version prefix (§3.4) makes the flip loud.

#![cfg_attr(not(test), no_std)]

/// The five numeric kinds KISS-Classify §6.1 groups dtypes under.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NumericKind {
    /// IEEE-754 or non-IEEE floating-point (`f16 bf16 f32 f64`, the FP8 variants,
    /// the MX scale `f8e8m0`, and the reserved 8-bit `f8e6m2`).
    Float,
    /// Signed two's-complement integer (`i8 i16 i32 i64 i4`).
    Int,
    /// Unsigned integer (`u8 u16 u32 u64 u4 b1`).
    Uint,
    /// 1-byte truth value (`bool`); `0` = false, any non-zero = true.
    Bool,
    /// Interleaved (re, im) floating-point pair (`c64 c128`).
    Complex,
}

/// The KISS-Classify §6.1 pinned scalar dtype set — exactly 39 dtypes (24 at sk4/sk5; the three MX element formats are additive at sk6; the seven union-batch-1 tokens are additive at kiss-conformance 0.24.0; `f8e4m3b15` at 0.25.0; `f8ue5m3` at 0.35.0; `i2`/`u2` at 0.36.0).
///
/// Token spelling is normative and case-sensitive (KISS-CLASSIFY §6.1 / the same
/// exact-spelling discipline KISS-OPS-6.1-0002 applies to ops). At sk4 the integer
/// prefixes are uniform `i` (`i8`/`i16`/`i4`, `i32`/`i64`); the sk3 `s`-prefixed
/// spellings (`s8`/`s16`/`s4`), the bare FP8 spellings (`e4m3`/`e5m2`), and the sk3
/// complex spelling `c32` are no longer dtype tokens of this version.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Dtype {
    /// IEEE-754 binary16 (1s+5e+10m), half-precision storage.
    F16,
    /// bfloat16 (1s+8e+7m); f32 exponent range, reduced mantissa. Not IEEE-754.
    Bf16,
    /// IEEE-754 binary32 storage. (Compute precision is a KISS-Ops fidelity
    /// attribute, not a dtype — KISS-Classify §6.1-0005.)
    F32,
    /// IEEE-754 binary64.
    F64,
    /// Signed 8-bit two's-complement (sk3 `s8`).
    I8,
    /// Signed 16-bit two's-complement (sk3 `s16`).
    I16,
    /// Unsigned 8-bit; also the physical storage of `bool`.
    U8,
    /// Unsigned 16-bit.
    U16,
    /// Signed 32-bit two's-complement.
    I32,
    /// Signed 64-bit two's-complement.
    I64,
    /// Ordinary unsigned 32-bit storage (container width matches `i32`). The
    /// index/address *role* is an operand role in KISS-Ops, not a dtype class
    /// (KISS-CLASSIFY-6.1-0006).
    U32,
    /// Unsigned 64-bit.
    U64,
    /// 1-byte truth value; storage width equals `u8`; ops normalize to 0/1.
    Bool,
    /// FP8 E4M3 OCP *finite* (1s+4e+3m, bias 7); max finite ±448, no infinities,
    /// single NaN (OCP OFP8, §6.1-0010). sk3 `e4m3fn` + the `f8` width prefix.
    F8e4m3fn,
    /// FP8 E4M3 AMD `fnuz` variant (bias 8, no −0, no infinities); byte-incompatible
    /// with `f8e4m3fn`. **Reserved** at sk4: recognized on parse but carries no
    /// computation semantics — any use in a compute position is a typed decline
    /// distinct from an unknown token (§6.1-0001).
    F8e4m3fnuz,
    /// FP8 E5M2 IEEE-style (1s+5e+2m, bias 15); max finite ±57344, IEEE-style
    /// inf/NaN (OCP OFP8, §6.1-0011). sk3 `e5m2` + the `f8` prefix; no variant suffix.
    F8e5m2,
    /// FP8 E5M2 AMD `fnuz` variant (bias 16, no −0, no infinities); byte-incompatible
    /// with `f8e5m2`. **Reserved** at sk4 (recognized, no compute; see `F8e4m3fnuz`).
    F8e5m2fnuz,
    /// MX shared-exponent **scale** (unsigned: 0s+8e+0m); OCP Microscaling, §6.1-0013.
    /// A per-block scale carried as a *sibling operand*, **never** an element-value
    /// dtype — recognized on parse, declines compute in a value position. New at sk4.
    F8e8m0,
    /// 8-bit MX-family scale spelling. **Reserved** at sk4 (KISS #517, §6.1-0013): recognized
    /// on parse, no encoding is pinned and no op assigns it computation semantics — any use in a
    /// compute position is a typed decline distinct from an unknown token. (KISS had pinned it as an
    /// unsigned 6e+2m scale until #517; the 0.3.x line of this crate still described it that way.)
    F8e6m2,
    /// Signed 4-bit `[-8,+7]`; packed-pair storage, sign-extended on read (sk3 `s4`).
    I4,
    /// Unsigned 4-bit `[0,15]`; packed-pair storage, zero-extended on read.
    U4,
    /// 1-bit binary-GEMM operand; packed-byte storage (LSB = lowest index);
    /// xor+popcount accumulation, raw `i32` output.
    B1,
    /// Complex named by **total** width: interleaved (re, im) pair of `f32`, 64 bits
    /// total (§6.1-0012). **sk4 meaning-flip:** this is the sk3 `c32`.
    C64,
    /// Complex: interleaved (re, im) pair of `f64`, 128 bits total (§6.1-0012). This
    /// is the sk3 `c64`.
    C128,
    /// MX **element** FP4 E2M1 (sign 1, exponent 2, mantissa 1, bias 1); no infinity, no NaN;
    /// max finite ±6; packed-pair storage byte-identical to `i4` (low nibble = even index)
    /// (KISS-Classify §6.1-0014, OCP Microscaling v1.0). Additive at sk6.
    F4e2m1,
    /// MX **element** FP6 E2M3 (sign 1, exponent 2, mantissa 3, bias 1); no infinity, no NaN;
    /// max finite ±7.5; four elements per three bytes, LSB-first (§6.1-0015). Additive at sk6.
    F6e2m3,
    /// MX **element** FP6 E3M2 (sign 1, exponent 3, mantissa 2, bias 3); no infinity, no NaN;
    /// max finite ±28; four elements per three bytes, LSB-first (§6.1-0015). Additive at sk6.
    F6e3m2,
    /// IEEE-754 binary128 (sign 1, exponent 15, fraction 112, bias 16383), 128 bits
    /// (KISS-Classify §6.1-0018). Additive (union batch 1, kiss-conformance 0.24.0).
    F128,
    /// Signed 128-bit two's-complement (§6.1-0017). Additive (union batch 1).
    I128,
    /// Unsigned 128-bit (§6.1-0017). Additive (union batch 1).
    U128,
    /// Signed 256-bit two's-complement (§6.1-0017). Additive (union batch 1).
    I256,
    /// Unsigned 256-bit (§6.1-0017). Additive (union batch 1).
    U256,
    /// FP8 E3M4 **IEEE-style** (sign 1, exponent 3, mantissa 4, bias 3), with infinity and
    /// NaN; max finite ±15.5 (§6.1-0019, taken from LLVM `APFloat` `semFloat8E3M4` and ml_dtypes;
    /// Mojo's docstring says finite-only and disagrees, see the clause). Additive (union batch 1).
    F8e3m4,
    /// **Unsigned** FP8 E4M3 scale (no sign bit; exponent 4, mantissa 3, bias 7), no infinity,
    /// single NaN `0x7F`, finite range `[0, 448]` — the NVFP4 per-16 block scale (§6.1-0020).
    /// A scale type like `f8e8m0`: it declines compute in a value position. Additive (union batch 1).
    F8ue4m3,
    /// FP8 E4M3 with exponent bias **15** (sign 1, exponent 4, mantissa 3), every byte finite
    /// (§6.1-0021). **Reserved**: recognized on parse, no computation semantics. Additive (union batch 2).
    F8e4m3b15,
    /// Unsigned FP8 E5M3 (no sign, exponent 5, mantissa 3, bias 15): no infinity, single NaN `0xFF`,
    /// finite range `[0, 114688]` — an NVFP4 scale (§6.1-0022). A scale type like `f8ue4m3`: it declines
    /// compute in a value position. Additive (union batch 3).
    F8ue5m3,
    /// Signed 2-bit two's-complement, range [-2, 1], packed four per byte with element 0 in the two low
    /// bits (§6.1-0023). A storage name: no 2-bit matrix operation. Additive (union batch 4).
    I2,
    /// Unsigned 2-bit, range [0, 3], packed as `i2` (§6.1-0023). Additive (union batch 4).
    U2,
    /// Signed 16-bit integer with magnitude up to 2047, value range `[-2047, 2047]` (§6.1-0024). A distinct
    /// dtype from `i16`. Its in-memory encoding is not stated by the standard, so nothing here assumes
    /// sign-magnitude or two's-complement. A storage name: it adds no operation. Additive (union batch 5).
    S1z4m11,
}

impl Dtype {
    /// Every dtype in the KISS-Classify §6.1 set, in table order. The coverage
    /// gate iterates this to enumerate the (op × dtype) matrix.
    pub const ALL: [Dtype; 39] = [
        Dtype::F16,
        Dtype::Bf16,
        Dtype::F32,
        Dtype::F64,
        Dtype::I8,
        Dtype::I16,
        Dtype::U8,
        Dtype::U16,
        Dtype::I32,
        Dtype::I64,
        Dtype::U32,
        Dtype::U64,
        Dtype::Bool,
        Dtype::F8e4m3fn,
        Dtype::F8e4m3fnuz,
        Dtype::F8e5m2,
        Dtype::F8e5m2fnuz,
        Dtype::F8e8m0,
        Dtype::F8e6m2,
        Dtype::I4,
        Dtype::U4,
        Dtype::B1,
        Dtype::C64,
        Dtype::C128,
        Dtype::F4e2m1,
        Dtype::F6e2m3,
        Dtype::F6e3m2,
        Dtype::F128,
        Dtype::I128,
        Dtype::U128,
        Dtype::I256,
        Dtype::U256,
        Dtype::F8e3m4,
        Dtype::F8ue4m3,
        Dtype::F8e4m3b15,
        Dtype::F8ue5m3,
        Dtype::I2,
        Dtype::U2,
        Dtype::S1z4m11,
    ];

    /// The normative, case-sensitive KISS token for this dtype.
    pub const fn token(self) -> &'static str {
        match self {
            Dtype::F16 => "f16",
            Dtype::Bf16 => "bf16",
            Dtype::F32 => "f32",
            Dtype::F64 => "f64",
            Dtype::I8 => "i8",
            Dtype::I16 => "i16",
            Dtype::U8 => "u8",
            Dtype::U16 => "u16",
            Dtype::I32 => "i32",
            Dtype::I64 => "i64",
            Dtype::U32 => "u32",
            Dtype::U64 => "u64",
            Dtype::Bool => "bool",
            Dtype::F8e4m3fn => "f8e4m3fn",
            Dtype::F8e4m3fnuz => "f8e4m3fnuz",
            Dtype::F8e5m2 => "f8e5m2",
            Dtype::F8e5m2fnuz => "f8e5m2fnuz",
            Dtype::F8e8m0 => "f8e8m0",
            Dtype::F8e6m2 => "f8e6m2",
            Dtype::I4 => "i4",
            Dtype::U4 => "u4",
            Dtype::B1 => "b1",
            Dtype::C64 => "c64",
            Dtype::C128 => "c128",
            Dtype::F4e2m1 => "f4e2m1",
            Dtype::F6e2m3 => "f6e2m3",
            Dtype::F6e3m2 => "f6e3m2",
            Dtype::F128 => "f128",
            Dtype::I128 => "i128",
            Dtype::U128 => "u128",
            Dtype::I256 => "i256",
            Dtype::U256 => "u256",
            Dtype::F8e3m4 => "f8e3m4",
            Dtype::F8ue4m3 => "f8ue4m3",
            Dtype::F8e4m3b15 => "f8e4m3b15",
            Dtype::F8ue5m3 => "f8ue5m3",
            Dtype::I2 => "i2",
            Dtype::U2 => "u2",
            Dtype::S1z4m11 => "s1z4m11",
        }
    }

    /// Parse a dtype from its normative token. Returns `None` for any token
    /// outside the §6.1 set (KISS-CLASSIFY: a token outside the set is not a
    /// dtype of this version — the *unknown-token* verdict). A **reserved** dtype
    /// (`f8e4m3fnuz`/`f8e5m2fnuz`/`f8e6m2`/`f8e4m3b15`) and the MX **scale** `f8e8m0` DO parse
    /// here — they are recognized members of the closed vocabulary — but decline
    /// compute in a value position ([`Dtype::declines_compute`]).
    pub fn from_token(tok: &str) -> Option<Dtype> {
        Dtype::ALL.into_iter().find(|d| d.token() == tok)
    }

    /// The numeric kind this dtype belongs to (§6.1-0003 table). `f8e8m0`
    /// (an unsigned exponent scale) and the reserved `f8e6m2` are kind `float`; unsigned is a
    /// packing fact of §6.1-0013, not a distinct kind.
    pub const fn numeric_kind(self) -> NumericKind {
        match self {
            Dtype::F16
            | Dtype::Bf16
            | Dtype::F32
            | Dtype::F64
            | Dtype::F8e4m3fn
            | Dtype::F8e4m3fnuz
            | Dtype::F8e5m2
            | Dtype::F8e5m2fnuz
            | Dtype::F8e8m0
            | Dtype::F8e6m2
            | Dtype::F4e2m1
            | Dtype::F6e2m3
            | Dtype::F6e3m2
            | Dtype::F128
            | Dtype::F8e3m4
            | Dtype::F8ue4m3
            | Dtype::F8e4m3b15
            | Dtype::F8ue5m3 => NumericKind::Float,
            Dtype::I8
            | Dtype::I16
            | Dtype::I32
            | Dtype::I64
            | Dtype::I4
            | Dtype::I2
            | Dtype::S1z4m11
            | Dtype::I128
            | Dtype::I256 => NumericKind::Int,
            Dtype::U8
            | Dtype::U16
            | Dtype::U32
            | Dtype::U64
            | Dtype::U4
            | Dtype::U2
            | Dtype::B1
            | Dtype::U128
            | Dtype::U256 => NumericKind::Uint,
            Dtype::Bool => NumericKind::Bool,
            Dtype::C64 | Dtype::C128 => NumericKind::Complex,
        }
    }

    /// The logical bit width from the §6.1-0002 table (4 for `i4`/`u4`, 1 for `b1`,
    /// 8 for every FP8/MX-scale byte, 64 for `c64`, 128 for `c128`). This is the
    /// logical width, not the container/storage width (which differs for the packed
    /// sub-byte types). A scale's width self-check is `exp + mantissa` (§6.1-0013).
    pub const fn bits(self) -> u16 {
        match self {
            Dtype::F16 | Dtype::Bf16 | Dtype::I16 | Dtype::U16 | Dtype::S1z4m11 => 16,
            Dtype::F32 | Dtype::I32 | Dtype::U32 => 32,
            Dtype::F64 | Dtype::I64 | Dtype::U64 => 64,
            Dtype::I8
            | Dtype::U8
            | Dtype::Bool
            | Dtype::F8e4m3fn
            | Dtype::F8e4m3fnuz
            | Dtype::F8e5m2
            | Dtype::F8e5m2fnuz
            | Dtype::F8e8m0
            | Dtype::F8e6m2
            | Dtype::F8e3m4
            | Dtype::F8ue4m3
            | Dtype::F8e4m3b15
            | Dtype::F8ue5m3 => 8,
            Dtype::I4 | Dtype::U4 | Dtype::F4e2m1 => 4,
            Dtype::I2 | Dtype::U2 => 2,
            Dtype::F6e2m3 | Dtype::F6e3m2 => 6,
            Dtype::B1 => 1,
            Dtype::C64 => 64,
            Dtype::C128 | Dtype::F128 | Dtype::I128 | Dtype::U128 => 128,
            Dtype::I256 | Dtype::U256 => 256,
        }
    }

    /// True for the floating-point kinds (`Float`) — the dtypes IEEE-754 (and
    /// the pinned non-IEEE `bf16`/FP8/MX-scale forms) arithmetic applies to. Note
    /// the reserved and MX-scale floats are `Float` by kind but decline compute in
    /// a value position ([`Dtype::declines_compute`]).
    pub const fn is_float(self) -> bool {
        matches!(self.numeric_kind(), NumericKind::Float)
    }

    /// True for the signed/unsigned integer kinds — the dtypes the bitwise
    /// atoms (KISS-OPS-6.10) and wrapping integer arithmetic accept.
    pub const fn is_integer(self) -> bool {
        matches!(self.numeric_kind(), NumericKind::Int | NumericKind::Uint)
    }

    /// True for the complex kinds (`c64`/`c128`) — the §6.18 complex family.
    pub const fn is_complex(self) -> bool {
        matches!(self.numeric_kind(), NumericKind::Complex)
    }

    /// True for the **reserved** dtypes (`f8e4m3fnuz`/`f8e5m2fnuz`/`f8e6m2`/`f8e4m3b15`): part of the
    /// closed sk4 vocabulary (recognized on parse) but with **no computation semantics at this
    /// schema version** (§6.1-0001, §6.1-0013). Activating a reserved spelling is a future
    /// additive schema event. Agrees with KISS's `dtype_manifest.json` `reserved` column.
    pub const fn is_reserved(self) -> bool {
        matches!(
            self,
            Dtype::F8e4m3fnuz | Dtype::F8e5m2fnuz | Dtype::F8e6m2 | Dtype::F8e4m3b15
        )
    }

    /// True for the one OCP-Microscaling **scale** dtype with a pinned encoding, `f8e8m0`: a
    /// per-block shared scale carried as a *sibling operand* (§6.1-0013), **never** an
    /// element-value dtype — so it declines compute in a value position. (`f8e6m2` was an MX
    /// scale in the 0.3.x line; KISS #517 made it reserved, see [`Dtype::is_reserved`].)
    pub const fn is_mx_scale(self) -> bool {
        // `f8ue4m3` and `f8ue5m3` (the NVFP4 scales, §6.1-0020/-0022) are scale types on the same footing (§6.6-0021).
        matches!(self, Dtype::F8e8m0 | Dtype::F8ue4m3 | Dtype::F8ue5m3)
    }

    /// True for a dtype that is a **recognized** token of the closed sk4 vocabulary
    /// but has **no element-value compute semantics** at this schema version: the
    /// reserved dtypes and the MX scale. A compute cell over such a dtype is
    /// a *typed decline* distinct from the unknown-token verdict — the distinction
    /// [`Dtype::from_token`] preserves (`Some` here, `None` for unknown).
    pub const fn declines_compute(self) -> bool {
        self.is_reserved() || self.is_mx_scale()
    }

    /// The real component-lane dtype of a complex dtype — `c64 → f32`, `c128 → f64`
    /// — i.e. the `f32`/`f64` element of the interleaved (re,im) storage that a
    /// §6.18 complex op evaluates its real-atom decomposition in (§6.18-0015, and
    /// MUST NOT be promoted/demoted across the family's atoms). `None` for a
    /// non-complex dtype.
    pub const fn component_dtype(self) -> Option<Dtype> {
        match self {
            Dtype::C64 => Some(Dtype::F32),
            Dtype::C128 => Some(Dtype::F64),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_dtype_set_has_exactly_thirty_nine() {
        // KISS-CLASSIFY-6.1-0001: the scalar dtype set is exactly 39 tokens (24 at sk4, +3 MX element formats at sk6,
        // +7 union-batch-1 tokens at kiss-conformance 0.24.0; +1 reserved at 0.25.0; +1 scale at 0.35.0; +2 2-bit at 0.36.0; +1 at 0.38.1).
        assert_eq!(Dtype::ALL.len(), 39);
    }

    #[test]
    fn classify_five_numeric_kinds_present() {
        use NumericKind::*;
        for k in [Float, Int, Uint, Bool, Complex] {
            assert!(
                Dtype::ALL.iter().any(|d| d.numeric_kind() == k),
                "numeric kind {k:?} must be represented"
            );
        }
    }

    #[test]
    fn classify_tokens_round_trip_and_are_unique() {
        for d in Dtype::ALL {
            assert_eq!(Dtype::from_token(d.token()), Some(d), "round-trip {d:?}");
        }
        // Uniqueness: 39 distinct tokens.
        let mut toks: Vec<&str> = Dtype::ALL.iter().map(|d| d.token()).collect();
        toks.sort_unstable();
        toks.dedup();
        assert_eq!(toks.len(), 39, "all 39 tokens must be distinct");
    }

    #[test]
    fn classify_integer_prefixes_uniform_i_at_sk4() {
        // sk4 §3.1.1: the sk3 mixed s/i prefixes become a uniform i-prefix.
        assert_eq!(Dtype::I8.token(), "i8");
        assert_eq!(Dtype::I16.token(), "i16");
        assert_eq!(Dtype::I4.token(), "i4");
        assert_eq!(Dtype::I32.token(), "i32");
        assert_eq!(Dtype::I64.token(), "i64");
    }

    #[test]
    fn classify_fp8_and_complex_sk4_spellings() {
        // FP8 width-prefixed + variant-explicit (§3.1.2/§3.1.5); complex by total
        // width (§3.1.4).
        assert_eq!(Dtype::F8e4m3fn.token(), "f8e4m3fn");
        assert_eq!(Dtype::F8e4m3fnuz.token(), "f8e4m3fnuz");
        assert_eq!(Dtype::F8e5m2.token(), "f8e5m2");
        assert_eq!(Dtype::F8e5m2fnuz.token(), "f8e5m2fnuz");
        assert_eq!(Dtype::F8e8m0.token(), "f8e8m0");
        assert_eq!(Dtype::F8e6m2.token(), "f8e6m2");
        assert_eq!(Dtype::C64.token(), "c64");
        assert_eq!(Dtype::C128.token(), "c128");
    }

    #[test]
    fn classify_union_batch1_tokens_widths_kinds_and_scale() {
        // KISS-CLASSIFY-6.1-0017..-0020 (kiss-conformance 0.24.0, union batch 1). Literals transcribed from
        // the KISS clauses, not derived from the code under test.
        use NumericKind::*;
        for (tok, bits, kind) in [
            ("f128", 128, Float),
            ("i128", 128, Int),
            ("u128", 128, Uint),
            ("i256", 256, Int),
            ("u256", 256, Uint),
            ("f8e3m4", 8, Float),
            ("f8ue4m3", 8, Float),
        ] {
            let d = Dtype::from_token(tok).unwrap_or_else(|| panic!("{tok} must parse"));
            assert_eq!(
                (d.token(), d.bits(), d.numeric_kind()),
                (tok, bits, kind),
                "{tok}"
            );
            assert!(!d.is_reserved(), "{tok} is usable, not reserved");
        }
        // f8ue4m3 is a scale type (6.1-0020, 6.6-0021): it declines compute in a value position; f8e3m4 does not.
        assert!(Dtype::F8ue4m3.is_mx_scale() && Dtype::F8ue4m3.declines_compute());
        assert!(!Dtype::F8e3m4.declines_compute());
        // the earlier 27 tokens keep their position (no accumulator ordinal moves)
        assert_eq!(Dtype::ALL[26], Dtype::F6e3m2);
        assert_eq!(Dtype::ALL[27], Dtype::F128);
        assert_eq!(Dtype::ALL[33], Dtype::F8ue4m3);
    }

    #[test]
    fn classify_f8e4m3b15_is_reserved_8_bit_float() {
        // KISS-CLASSIFY-6.1-0021 (kiss-conformance 0.25.0); literals from the clause.
        let d = Dtype::from_token("f8e4m3b15").expect("recognized, not unknown");
        assert_eq!((d.bits(), d.numeric_kind()), (8, NumericKind::Float));
        assert!(d.is_reserved() && d.declines_compute() && !d.is_mx_scale());
        assert_eq!(Dtype::ALL[34], d, "appended: no earlier ordinal moves");
    }

    #[test]
    fn classify_f8ue5m3_is_an_8_bit_float_scale() {
        // KISS-CLASSIFY-6.1-0022 (kiss-conformance 0.35.0); literals from the clause.
        let d = Dtype::from_token("f8ue5m3").expect("recognized, not unknown");
        assert_eq!((d.bits(), d.numeric_kind()), (8, NumericKind::Float));
        assert!(d.is_mx_scale() && d.declines_compute() && !d.is_reserved());
        assert_eq!(Dtype::ALL[35], d, "appended: no earlier ordinal moves");
    }

    #[test]
    fn classify_i2_u2_are_2_bit_integers() {
        // KISS-CLASSIFY-6.1-0023 (kiss-conformance 0.36.0); literals from the clause.
        for (token, kind, ordinal) in [("i2", NumericKind::Int, 36), ("u2", NumericKind::Uint, 37)]
        {
            let d = Dtype::from_token(token).expect("recognized");
            assert_eq!((d.bits(), d.numeric_kind()), (2, kind), "{token}");
            assert!(
                !d.declines_compute() && !d.is_reserved(),
                "{token} is usable"
            );
            assert_eq!(Dtype::ALL[ordinal], d, "appended: no earlier ordinal moves");
        }
    }

    #[test]
    fn classify_s1z4m11_is_a_16_bit_signed_storage_dtype() {
        // KISS-CLASSIFY-6.1-0024 (kiss-conformance 0.38.1); literals from the clause.
        let d = Dtype::from_token("s1z4m11").expect("recognized");
        assert_eq!((d.bits(), d.numeric_kind()), (16, NumericKind::Int));
        assert!(!d.declines_compute() && !d.is_reserved(), "usable");
        assert_ne!(d, Dtype::I16, "a distinct dtype from i16");
        assert_eq!(Dtype::ALL[38], d, "appended: no earlier ordinal moves");
    }

    #[test]
    fn classify_sk3_spellings_are_no_longer_dtypes() {
        // The sk3 spellings (and never-valid tokens) must not parse at sk4.
        for bad in [
            "s8", "s16", "s4", "e4m3", "e5m2", "c32", // sk3 spellings, retired
            "s32", "s64", "f8", "int32", "F32", "", "u512", "f256", // never valid
        ] {
            assert_eq!(
                Dtype::from_token(bad),
                None,
                "{bad:?} must not parse at sk4"
            );
        }
    }

    #[test]
    fn classify_reserved_and_mx_recognized_but_decline_compute() {
        // §6.1-0001: reserved FP8 variants and MX scales are RECOGNIZED members of
        // the closed vocabulary (from_token is Some — distinct from unknown-token)
        // but carry no element-value compute semantics (declines_compute).
        let declining = [
            Dtype::F8e4m3fnuz,
            Dtype::F8e5m2fnuz,
            Dtype::F8e8m0,
            Dtype::F8e6m2,
            Dtype::F8e4m3b15,
            Dtype::F8ue4m3,
            Dtype::F8ue5m3,
        ];
        for d in declining {
            assert_eq!(Dtype::from_token(d.token()), Some(d), "recognized {d:?}");
            assert!(d.declines_compute(), "{d:?} declines compute");
        }
        assert!(Dtype::F8e4m3fnuz.is_reserved() && Dtype::F8e5m2fnuz.is_reserved());
        assert!(Dtype::F8e6m2.is_reserved(), "reserved by KISS #517");
        assert!(Dtype::F8e8m0.is_mx_scale() && !Dtype::F8e6m2.is_mx_scale());
        // reserved and MX-scale partition the declining set (no overlap).
        for d in declining {
            assert_ne!(d.is_reserved(), d.is_mx_scale(), "{d:?} in exactly one");
        }
        // Ordinary compute dtypes do NOT decline.
        for d in [
            Dtype::F32,
            Dtype::I8,
            Dtype::F8e4m3fn,
            Dtype::F8e5m2,
            Dtype::C64,
        ] {
            assert!(!d.declines_compute(), "{d:?} is an ordinary compute dtype");
        }
    }

    #[test]
    fn classify_mx_scales_are_float_kind_8_bit() {
        for d in [Dtype::F8e8m0, Dtype::F8e6m2] {
            assert_eq!(d.numeric_kind(), NumericKind::Float, "{d:?} kind");
            assert_eq!(d.bits(), 8, "{d:?} width (exp+mantissa self-check)");
        }
    }

    #[test]
    fn classify_mx_element_dtypes_are_float_compute_dtypes() {
        // §6.1-0014/-0015: the three MX element formats are ordinary (non-reserved) float dtypes.
        for (d, tok, bits) in [
            (Dtype::F4e2m1, "f4e2m1", 4),
            (Dtype::F6e2m3, "f6e2m3", 6),
            (Dtype::F6e3m2, "f6e3m2", 6),
        ] {
            assert_eq!(d.token(), tok);
            assert_eq!(Dtype::from_token(tok), Some(d));
            assert_eq!(d.numeric_kind(), NumericKind::Float, "{d:?} kind");
            assert_eq!(d.bits(), bits, "{d:?} logical width");
            assert!(
                !d.is_reserved() && !d.is_mx_scale() && !d.declines_compute(),
                "{d:?}"
            );
        }
    }

    #[test]
    fn classify_complex_component_dtype() {
        // §6.18-0015 (sk4 names): c64's component lane is f32, c128's is f64;
        // every non-complex dtype has no component lane.
        assert_eq!(Dtype::C64.component_dtype(), Some(Dtype::F32));
        assert_eq!(Dtype::C128.component_dtype(), Some(Dtype::F64));
        for d in Dtype::ALL {
            assert_eq!(
                d.component_dtype().is_some(),
                d.is_complex(),
                "{d:?}: component_dtype is Some iff complex"
            );
        }
    }

    #[test]
    fn classify_bit_widths_match_table() {
        assert_eq!(Dtype::B1.bits(), 1);
        assert_eq!(Dtype::I4.bits(), 4);
        assert_eq!(Dtype::U4.bits(), 4);
        assert_eq!(Dtype::F8e4m3fn.bits(), 8);
        assert_eq!(Dtype::C64.bits(), 64);
        assert_eq!(Dtype::C128.bits(), 128);
    }
}
