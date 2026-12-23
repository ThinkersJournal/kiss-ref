# Changelog

All notable changes to the published crates (`kiss-classify-vocab`, `kiss-ops-vocab`,
`kiss-ref-core`) are recorded here. The three versions move in lockstep; the
conformance crate is unpublished. Format follows [Keep a Changelog]; versions are
[SemVer].

## [0.10.0] — 2026-12-23

**BREAKING.** `Dtype::ALL` is now `[Dtype; 39]`, so code that names its length no longer compiles. Number proposed, the PM allocates.

- `kiss-classify-vocab::Dtype` gains `S1z4m11` (KISS union batch 5, kiss-conformance 0.38.1, KISS-CLASSIFY-6.1-0024), appended after `U2`. It is a signed 16-bit integer with range `[-2047, 2047]`, distinct from `i16`. The standard states no in-memory encoding, so no evaluator here assumes one.
- Vendored `dtype_manifest.json` re-vendored from KISS `8c0b63d` (39 rows; blob `79ecba89`).

## [0.9.2] — 2026-12-17

- Docs only: `DESIGN.md` spec pin now reads the 0.9.x line binds KISS `870eb2b` (`sk8`, conformance 0.36.0); the 16 vendored fixtures are blob-identical to KISS `origin/main` `9db3eab1` (R3.17). No code change; not breaking.

## [0.9.1] — 2026-12-17

- CI only: the licence check is now coderipper SUP-016 alone (repinned to 0.52.4); `.github/spdx_gate.py` is removed. Before removal a committed header-less `.rs` and a committed `.js` (unlisted extension) were both flagged by `coderipper check SUP-016 --deny medium` and then removed. No code change; not breaking.

## [0.9.0] — 2026-12-14

**BREAKING.** `Dtype::ALL` is now `[Dtype; 38]`, so code that names its length no longer compiles. Number proposed, the PM allocates.

- `kiss-classify-vocab::Dtype` gains `I2` and `U2` (KISS union batch 4, kiss-conformance 0.36.0, KISS-CLASSIFY-6.1-0023), appended after `F8ue5m3`. They are usable 2-bit integers: the integer evaluators wrap them at 2 bits, like `i4`/`u4`.
- Vendored `dtype_manifest.json` re-vendored from KISS `a27d5b3` (38 rows; blob `e13700c3`).

## [0.8.0] — 2026-12-12

**BREAKING.** `Dtype::ALL` is now `[Dtype; 36]`, so code that names its length no longer compiles. Number proposed, the PM allocates.

- `kiss-classify-vocab::Dtype` gains `F8ue5m3` (KISS union batch 3, kiss-conformance 0.35.0, KISS-CLASSIFY-6.1-0022), appended after `F8e4m3b15`. It is a scale type like `F8ue4m3`: `is_mx_scale()` and `declines_compute()` are true, it is not reserved, and evaluators decline it by name.
- Vendored `dtype_manifest.json` re-vendored from KISS `6eb6cc6` (36 rows; blob `2d31ca73`).

## [0.7.1] — 2026-12-10

Number proposed, the PM allocates.

- `cdiv`: a nonzero denominator whose `c² + d²` underflows to zero now takes the real decomposition, as KISS-OPS-6.18-0006 requires; it was treated as a complex zero.
- Tests pin the zero signs of KISS-OPS-6.18-0006 as amended in kiss-conformance 0.33.0 (the sign of a zero in the denominator counts). `cdiv` already produced them.

## [0.7.0] — 2026-12-09

**BREAKING.** `Dtype::ALL` is now `[Dtype; 35]`, so code that names its length no longer compiles. Number proposed, the PM allocates.

- `kiss-classify-vocab::Dtype` gains `F8e4m3b15` (KISS union batch 2, kiss-conformance 0.25.0, KISS-CLASSIFY-6.1-0021), appended after `F8ue4m3`. It is **reserved**: `from_token` recognizes it, `is_reserved()` and `declines_compute()` are true, and evaluators decline it by name.
- Vendored `dtype_manifest.json` re-vendored from KISS `cc436a2` (35 rows; blob `f9d32367`).

## [0.6.2] — 2026-11-26

- `kiss-classify-vocab::Dtype` gains the seven tokens of KISS union batch 1 (kiss-conformance 0.24.0, KISS-CLASSIFY-6.1-0017..-0020; CireSnave board 501 "A", board 515): `F128` (IEEE binary128), `I128`, `U128`, `I256`, `U256`, `F8e3m4` (IEEE-style FP8 E3M4) and `F8ue4m3` (the unsigned NVFP4 scale), appended after `F6e3m2` so `Dtype::ALL` (now 34) keeps the first 27 in place. `F8ue4m3` is a scale type (`is_mx_scale()` and `declines_compute()` are true, as for `F8e8m0`). Additive: `Dtype` is `#[non_exhaustive]`; number proposed 0.6.2, the PM allocates.
- No evaluation yet: `kiss-ref-core` declines the seven by name until each is implemented (`Error::UnsupportedDtype` for the six element tokens, `ReservedOrScaleDtype` for `f8ue4m3`); `cast_bits` on a 128/256-bit or `f8e3m4` dtype used to mask an identity cast to a wrong 8-bit width and now declines, and `cast`/`concat`/`squeeze`/`unsqueeze` are Pending, not Done, for them (`cast::cast_supported_dtype`). Test: `tests/union_batch1_decline.rs`.
- Vendored `dtype_manifest.json` re-vendored from KISS `a9ad8cf5` (34 rows; blob `44731168`); `tests/dtype_manifest_agreement.rs` pins 34. The `f8e3m4` constants follow LLVM `APFloat` and ml_dtypes; Mojo's docstring disagrees (finite-only), see KISS-CLASSIFY-6.1-0019.
- Verification: `cargo test --workspace`, 37 test binaries, 0 failed; new test `classify_union_batch1_tokens_widths_kinds_and_scale` uses literals from the KISS clauses.

## [0.6.1] — 2026-11-26

- CI only: licence gate (`.github/spdx_gate.py`, `.coderipper.toml`, SUP-016). No code change; not breaking.

## [0.6.0] — 2026-11-15

**BREAKING (behaviour).** The window family declines a view in which some output window has **no in-bounds tap** (KISS-Ops §6.13-0011, KISS 0.17.x; the rule the 0.5.0 entry listed as not yet done). Number proposed, the PM allocates; pre-1.0 a break moves the second number.

- `kiss-ref-core::Error::NoRealTap { axis, window }` (the enum is `#[non_exhaustive]`): `avg_pool`, `max_pool`, `im2col` and `tensor_int::{max_pool, im2col}` return it from `window_out_shape`, before any allocation, naming the spatial `axis` and the **first** output window with no tap in `[0, n)`. Output extent `0` (no window fits) stays `Ok`: it has no window to violate the rule.
- What changed for callers: views that returned a result now decline. A `max_pool` window with no tap used to yield `-inf` (the dtype minimum for integers), an `avg_pool` with `count_include_pad = false` a `0/0` NaN, an `im2col` patch an all-zero row. None of these can be written now. Example: `n = 1, k = 2, p_lo = p_hi = 2` (window 0 on taps -2, -1), and the clause's own `n = 1, k = 2, d = 2, p_lo = p_hi = 1`, which satisfies `p_lo + p_hi <= k` and still has no real tap.
- No byte moves: OpAttrs encoding is unchanged, only which values are accepted.
- Cost: constant time per axis except where a dilation wider than the operand lets taps straddle it (`k >= 2`, `dilation > n`), where at most `2n + 4` windows are scanned.
- Verification: `window_asymmetric_padding.rs` now replays its grid against an enumeration of the windows and asserts every op declines exactly the views the enumeration shows to be tap-less, naming a tap-less window; `window_fuzz.rs`' independent model enumerates windows (taps directly for `k <= 64`) and pins the exact `NoRealTap` value, including the first-window index; new anchors cover the clause's `n = 1, d = 2` example and a prefix and suffix case. Three older tests that asserted the identity and `0/0` results now assert the decline.
- Not published: crates.io has `0.4.0` only.

## [0.5.3] — 2026-11-14

Evaluates the **integer `matmul` accumulator** of KISS-Ops §6.17-0010 (KISS 0.16.0, board 426 6 "A"). Additive: `Error` is `#[non_exhaustive]`; number proposed, the PM allocates.

- `kiss-ref-core::tensor_int::matmul_acc(a, b, compute, accumulator)` and `int_matmul_accumulator_ok`: the accumulator is the compute dtype (`None`, the `0x00` default, wrapping, exactly what `matmul` did) or a **signed** 32- or 64-bit integer at least as wide; an unsigned compute dtype of the accumulator's own width, a sub-32-bit or unsigned accumulator, a float one, or one narrower than the compute dtype is `Error::MatmulAccumulator`. Products and sums are taken in the accumulator dtype with two's-complement wrap, so the bits are the same for every reduction order. The result is in the accumulator dtype (converting it is a `cast`).
- Tests: `tests/matmul_int_accumulator.rs` replays KISS's `test_ops_matmul_integer_accumulator` (legality table, typed declines, exactness against an independent `i128` sum wrapped to the width, order independence, wrap at 32 bits and not at 64).

## [0.5.2] — 2026-11-14

Evaluates the three **tuple-state `reduce` monoids** `welford`, `online_softmax` and `argmax` (KISS-Ops §6.11-0026 to §6.11-0029, KISS 0.17.0, board 427 "2) d)"). Additive: `Error` is `#[non_exhaustive]`; number proposed, the PM allocates.

- `kiss-ref-core::packed`: `reduce_packed(kind, compute, x, axes, keepdim)` returns one packed tensor (the `keepdim` result plus a trailing state axis of extent 3 for `welford`, 2 for the others), lanes as bit patterns of the state dtype; `state_dtype` (`f32`/`f64` as is, `f32` for a narrower float, a typed decline otherwise), `packed_shape`, `welford_finalise` (population or Bessel) and `online_softmax_finalise`. Count and index lanes are `u32` beside `f32` and `u64` beside `f64`; a count or index past the lane is `Error::PackedLaneOverflow`, never a wrap; `argmax` over other than one axis is `Error::ArgmaxAxisCount`; a packed rank above `MAX_RANK` is `RankExceeded`.
- Fixture: `packed_reduction_vectors.json` vendored from KISS `b264d4c` (blob `d231c2b`); `tests/packed_reductions.rs` replays its 19 value cases and 8 shape cases, plus the f64 lane width, the narrow-float state and the finalisers.
- Not published: crates.io has `0.4.0` only.

## [0.5.0] — 2026-11-14

**BREAKING (API).** The window family takes **independent low- and high-side padding**, `padding_lo` and `padding_hi`, in place of one symmetric `padding` (KISS-Ops §6.13-0010, §6.19-0023, board 426 5 "A", KISS 0.16.0). The PM allocated `0.5.0`: pre-1.0 the second number is the major, so a breaking API change is `0.4.x -> 0.5.0`.

- `kiss-ref-core::window::{avg_pool, max_pool, im2col}` and `tensor_int::{max_pool, im2col}`: the one `padding: &[usize]` parameter is now `padding_lo, padding_hi`, in that order, before `dilation`. Window `o` tap `j` reads `o*stride - padding_lo + j*dilation`; the output extent is `floor((n + padding_lo + padding_hi - D) / stride) + 1`, `0` when `n + padding_lo + padding_hi < D`. A symmetric `p` is `padding_lo = padding_hi = p`.
  **Migration:** replace `&padding` by `&padding_lo, &padding_hi` (pass the same slice twice to keep today's symmetric behaviour), e.g. `max_pool(&x, &axes, &k, &s, &p, &d)` becomes `max_pool(&x, &axes, &k, &s, &p, &p, &d)`. The sum is checked: an overflowing pair is `ShapeOverflow`, never a wrap.
- §6.13-0011 (a window with no in-bounds tap is a typed decline) landed in 0.6.0.
- Tests: new `tests/window_asymmetric_padding.rs` compares `im2col`, `max_pool` and `avg_pool` against an enumeration of the windows over a grid with `padding_lo != padding_hi` (4032 cells, 3 ops each) and shows the two sides are not interchangeable; the window fuzz suite passes the symmetric pair, so its model is unchanged.

## [0.4.14] — 2026-11-14

Evaluates the KISS same-width bit reinterpretation **`bitcast`** (§6.21-0005, OpAttrs §6.19-0048, board 427 "B") and binds KISS `6fb1c35` for the **op set** (128 ops; number proposed, the PM allocates). Additive: `Op` and `Error` are `#[non_exhaustive]`. Second of the op-parity PRs; the 0.16-0.17 attribute changes follow.

- `kiss-ops-vocab`: `bitcast`, family `Conversion`, a floor atom (floor 48→49, vocabulary 127→128).
- `kiss-ref-core::bitcast`: `bitcast(src, dst, tensor)`, `bitcast_bits` and `bitcast_dtype_ok`. Every bit is preserved (NaN payload, quiet/signalling bit, signed zero, subnormals); a round trip is the identity. Typed declines: `bool`, a sub-byte, an MX element or a complex dtype (`UnsupportedDtype`), `f8e8m0` and the reserved floats (`ReservedOrScaleDtype`), and a destination of a different width (`BitcastWidth`).
- Coverage: `bitcast` is `Done` on exactly the 14 legal dtypes (`i8..i64`, `u8..u64`, `f16`, `bf16`, `f32`, `f64`, `f8e4m3fn`, `f8e5m2`) and `NotApplicable` on every other; the gate is not relaxed.
- Fixture: `op_manifest.json` re-vendored verbatim (blob `21643da`); `op_manifest_agreement` compares 128 ops. New `tests/bitcast.rs` replays KISS's `test_ops_bitcast_semantics` vectors.
- Not published: crates.io has `0.4.0` only; `0.4.1` to `0.4.14` were proposed here and never shipped.

## [0.4.13] — 2026-11-14

Evaluates the KISS zero-operand counting source **`iota`** (§6.11-0025, OpAttrs §6.19-0047, board 422 "A") and binds KISS `0c74693` for the **op set** (127 ops; number proposed, the PM allocates). Additive: `Op` and `Error` are `#[non_exhaustive]`. First of the op-parity PRs after the sk8 re-vendor (0.4.12); `bitcast` and the 0.16-0.17 attribute changes follow.

- `kiss-ops-vocab`: `iota`, family `Structural`, a floor atom (floor 47→48, vocabulary 126→127).
- `kiss-ref-core::iota`: `iota(dtype, extents, axis)` returns the count along one axis as `dtype` bit patterns (exact; no floating-point arithmetic), plus `iota_max_exact`. Typed declines: a dtype other than `i8..i64`, `u8..u64`, `f16`, `bf16`, `f32`, `f64` (`UnsupportedDtype` / `ReservedOrScaleDtype`), rank 0 or above `MAX_RANK`, an extent of 0 (`IotaZeroExtent`), an axis at or above the rank, and a last count the dtype cannot hold exactly (`IotaUnrepresentable`).
- Coverage: `iota` is `Done` on exactly those 12 dtypes and `NotApplicable` on every other; the gate is not relaxed.
- Fixture: `op_manifest.json` re-vendored verbatim (blob `34deccb`); `op_manifest_agreement` compares 127 ops. New `tests/iota.rs` replays KISS's `test_ops_iota_semantics` vectors (counts, exactness boundaries, declines, the arange / triangular-mask / one-hot compositions).
- Not published: crates.io has `0.4.0` only; `0.4.1` to `0.4.13` were proposed here and never shipped.

## [0.4.12] — 2026-11-14

Binds KISS `11407f72` (0.18.0, `sk8`) for the **dtype manifest** (number proposed, the PM allocates). No code change; the reference evaluator has no `structure_key`, OpAttrs blob or Contract codec, so the sk8 key change reaches it only through the vendored corpus.

- Fixture: `dtype_manifest.json` re-vendored verbatim (blob `195db1a`): `structure_key_schema_version` 7→8 and `token_prefix` `sk7`→`sk8`; the 27 dtype rows are byte-identical, so `dtype_manifest_agreement` is unchanged.
- **Publication honesty:** crates.io carries `0.4.0` only (2026-10-11). Versions `0.4.1` to `0.4.12` were proposed in this file and **never published**; a consumer that pins `"0.4.0"` (lightbulb, Unpopped) gets none of them.
- Not done here: the op set is still 126 ops against KISS's 128 (`bitcast`, `iota` missing) and the 0.16-0.17 attribute changes are not evaluated; those are the next PRs.

## [0.4.11] — 2026-11-10

Evaluates the KISS `gather` **`reject`** out-of-bounds policy (`oob_policy = 4`, KISS 0.14.0, board 404 "2: A"; number proposed, the PM allocates).

- `OobPolicy::Reject` and `Error::GatherIndexOutOfBounds { position }`: under `Reject` every index must satisfy `0 <= i < extent` (a negative index is always out of bounds). The first bad index in row-major index order declines the whole `gather`, with no partial output, in both the float and the integer lane; it is checked over the whole index tensor, so an output with no cells still declines. No exemption value (a sentinel index is declined like any other); a `base` operand does not rescue it (it is not `Skip`).
- Additive: `OobPolicy` and `Error` are `#[non_exhaustive]`. The op set is unchanged (126 ops) and no vendored corpus file moves.

## [0.4.10] — 2026-11-07

Binds KISS `6780c09` (0.11.0) for the **op set** and evaluates `squeeze` and `unsqueeze` (KISS board 380; number proposed, the PM allocates). Additive.

- `kiss-ops-vocab`: `squeeze` (§6.11-0022) and `unsqueeze` (§6.11-0023), family `Structural`; floor 45→47, vocabulary 124→126.
- `kiss-ref-core::cast`: `squeeze`/`unsqueeze` (+ `squeeze_shape`/`unsqueeze_shape`). Pure shape: each element is copied bit for bit. `axes` is the plain `u8` mask of §6.19-0046 (no rank-aware sentinel). Typed declines: `AxesMaskEmpty` (`0x00`), `AxesMaskBitOutOfRange` (a bit at or above the operand rank for `squeeze`, the output rank for `unsqueeze`), `SqueezeExtentNotOne`, `RankExceeded` (`unsqueeze` output above `MAX_RANK`).
- Coverage: both ops `Done` on every non-reserved real dtype, `NotApplicable` on the complex and reserved dtypes (as `cast`/`concat`); the gate is not relaxed.
- Fixture: `op_manifest.json` re-vendored verbatim (blob `4660aa3`); `op_manifest_agreement` compares 126 ops.

## [0.4.9] — 2026-11-07

Binds KISS `d47b99e` (0.8.1, `sk7`) for the **op set** and evaluates the two new floor ops (kiss-ref#61; number proposed, the PM allocates). Additive: `Op`, `Family` and `Error` are `#[non_exhaustive]`.

- `kiss-ops-vocab`: `concat` (family `Structural`, KISS-Ops §6.11-0020) and `cast` (new family `Conversion`, §6.21); floor 43→45, vocabulary 122→124.
- `kiss-ref-core::cast` (new): `cast_bits`/`cast_tensor`/`check_cast` over bit patterns. Every source is decoded to an exact `±mant·2^exp` and rounded **once** (§6.21-0002; four rounding modes, `clamp`/`none` saturation per §6.21-0003) across the real dtypes: `f16`, `bf16`, `f32`, `f64`, `f8e4m3fn`, `f8e5m2`, the three MX element types, and the integers including `i4`/`u4`/`b1`. Typed declines: `CastRoundingNotDefined`, `CastSaturationRequired` (destinations that pin them), `UnsupportedDtype` (complex; `bool` as a destination, which no clause states), `ReservedOrScaleDtype`, and `CastUnpinned` for the Appendix D item 12 cases (§6.21-0004), never given a value. `concat`/`concat_dtype`: pure data movement, bits preserved, declines for arity (`2 <= n`, `n + 1 <= MAX_OPERANDS`), rank/extent, axis and dtype disagreement (`DtypeMismatch`).
- Coverage: `cast` and `concat` are `Done` on every non-reserved real dtype (the MX element dtypes included, which no other op is yet); `NotApplicable` on the complex and reserved dtypes. The coverage gate is not relaxed: every op is evaluable.
- Fixtures: `op_manifest.json` re-vendored verbatim (blob `1e9f8b8`); `op_manifest_agreement` compares 124 ops.
- Tests (`cast_concat.rs`): the vectors of KISS's `cast_atom.rs`, plus 400k differential cases against Rust's own casts (`f64→f32`, integers→floats, floats→integers) and an exact power-of-two-scaling oracle for `f16`/`bf16`. The `half` crate (2.7.1, `default-features = false`, i.e. its software path) is not an oracle: `f16::from_f64` rounds `0xbf235a0069b85960` to `0x88d6` where the exact value (1238.5004 quanta) gives `0x88d7`; with default features it returns `0x88d7`. Known upstream as VoidStarKat/half-rs#151 (software f64 conversions misround inputs just above ties).
- Not done: the squeeze/unsqueeze evaluators (KISS board 380) wait for their clauses.

## [0.4.8] — 2026-11-06

Binds KISS `d47b99e` (0.8.1, `sk7`) for the **dtype set** (R3.17, `docs/kiss-ref-v4-delta.md`). Additive: `Dtype` is `#[non_exhaustive]`.

- `kiss-classify-vocab`: three MX element dtypes, `f4e2m1` (4 bits), `f6e2m3` and `f6e3m2` (6 bits), kind `float`, not reserved (KISS-Classify §6.1-0014..-0016); `Dtype::ALL` 24→27.
- Fixture: `dtype_manifest.json` re-vendored verbatim (blob `5bd3a9a`); `dtype_manifest_agreement` now compares 27 dtypes.
- **Not in this release:** the op set stays at 122 ops (`op_manifest.json` `ccaa50a`). KISS `d47b99e` adds `cast` and `concat`; kiss-ref's coverage gate requires every op to be evaluable, so they follow with evaluators, not as bare tokens.

## [0.4.7] — 2026-11-05

Corpus fixture only; no change to the published crates' code. `op_manifest.json` re-vendored verbatim from KISS `e786097` (KISS 0.7.11, #772; blob `ccaa50a6bdeeacc19ed40018cc1730573df48cfe`): the only change against the previous pin is its `generated_from` provenance member, which now names `tools/kiss_ops.py` instead of `spec/ops.md`. `dtype_manifest.json` is deliberately NOT re-vendored here and stays at the `9ea8c05` pin (sk5, 24 dtypes): KISS `e786097` carries sk6 and 27 dtypes, which needs the `kiss-classify-vocab` change in its own PR.

## [0.4.6] — 2026-10-25

Added `.github/CODEOWNERS` (`* @ciresnave`); no change to the published crates' code.

## [0.4.5] — 2026-10-14

Tests and fixtures only; no change to the published crates' code.

- Vendored KISS corpus gains `ops-nextafter` (40 exact-byte vectors, f32 and f64, KISS-OPS-6.9-0003 value half, KISS #562): up/down, equal operands (return `b`), zero crossing to the smallest subnormal, `+-inf`, max finite <-> inf, the subnormal/normal boundary. Run by `kiss_corpus_vectors` through `eval_op`. KISS counts 6.9-0003 as PARTIAL (the typed decline for the narrow floats has no vector form).

## [0.4.4] — 2026-10-14

Tests and fixtures only; no change to the published crates' code.

- Vendored KISS corpus gains `ops-sqrt-rounding` (24 f32 vectors, class ULP with `ulp_bound` 0, KISS-OPS-6.8-0003 first arm, KISS #559): exact squares, one-ulp neighbours, irrational results, subnormals, `+-0`, `+inf`. Run by `kiss_corpus_vectors` through `eval_op`; bound 0 means the result must be the correctly rounded one. The sign of a zero result is not discriminated by the totalOrder ULP comparator.

## [0.4.3] — 2026-10-14

Tests and fixtures only; no change to the published crates' code.

- Vendored KISS corpus gains `ops-atan2-quadrants` (28 f32 class-ULP vectors, KISS-OPS-6.9-0001, KISS #558 at `d83d3c0`): the four quadrants, the signed-zero matrix and the infinity matrix. Run by `kiss_corpus_vectors` through `eval_op`; the oracle value is f64 libm `atan2` rounded once to f32, so the ULP bound (4) is the comparison, not exact-byte.

## [0.4.2] — 2026-10-14

Tests and fixtures only; no change to the published crates' code.

- Vendored KISS corpus gains `ops-int-wrap` (440 vectors, KISS-OPS-6.2-0002) and `ops-compare-bool` (181, KISS-OPS-6.2-0005/-0006) from KISS `034a4b1`; the first vectors in the corpus that kiss-ref's **integer** (`eval_int_op`) and **`bool`** (`eval_bool_op`) lanes are run against. `kiss_corpus_vectors` routes by operand dtype: integer kinds and `bool` through those lanes (low-`width` bit pattern compared), float comparisons through `eval_op` with the 1.0/0.0 mask read as the one-byte `bool`. **kiss-ref reproduces 621 of 621** (all 8 integer dtypes x add/sub/mul at the wrap boundaries; 181 comparison/logical cells including NaN operands and non-0/1 `bool` bytes). New negative controls prove the int and bool routes can fail. No crate code change; no native `Bool` lane was needed (the mask is read at the wire byte).

## [0.4.1] — 2026-10-14

Tests, fixtures and CI only; no change to the published crates' code. Covers #53 (Actions pinned to SHAs) and #54.

- Vendored KISS corpus re-pinned at KISS `9ea8c05`: `ops-transcendental-nan` 12 → 13 vectors (f64 `log` of an sNaN), plus the two new files `ops-minmax-nan` (44) and `ops-rounding` (72), now run by `kiss_corpus_vectors` (kiss-ref reproduces all of them exact-byte; see the test's `FILES`). Tests/fixtures only; no crate code change.

- CI: GitHub Actions in `ci.yml` pinned to commit SHAs (4 lines; tag kept in a trailing comment), node24 runtimes. No code change.

> The workspace version is already **0.4.0** (allocated by the portfolio PM; `cargo package --workspace` cannot
> verify a vocab change against the published 0.3.4) but nothing is published. The next release is a **breaking** one: it rebinds the
> crates from the KISS spec commit `19c3ad7` to current KISS `main` in slices. This section lists
> what is on `main` and unreleased; entries are added slice by slice, not at release time.
>
> **Re-bound 2026-10-11 to KISS `a33282c` (`sk5`).** The earlier slices were bound to `904a4b4` (`sk4`), which this
> release no longer is; no crate was published at that pin. This is the **sk5 break**: see "Changed — breaking" below.

### What 0.4.0 does NOT model (so nobody reads it as full coverage of KISS main)

- **OpAttrs bytes** (KISS-OPS §6.19): kiss-ref evaluates ops, it does not encode or decode their attribute
  records. `bessel_correction` exists as `reduce_var_bessel`, not as a wire attribute.
- **The `MathFidelity` attribute type** (§6.17): neither that name nor the old `MathPrecision` is modelled
  by kiss-ref; only the precision-class vocabulary (§6.8-0007..0009) was added.
- **A native `Bool` tensor lane**: a comparison's `bool` result dtype is exposed additively (`result_dtype`,
  `FlatDag::output_dtypes`, `mask_bytes`); values are still held in the compute lane as exactly `1`/`0`.
- **Any KISS-Contract document, the `structure_key`, or the Announce/Synth/Consume/Emit wire formats.**
- It binds KISS `a33282c` for the surfaces it does model (see `DESIGN.md` "Spec pin"). It models no `structure_key`,
  so the `sk5` schema change (derived `cell_class`, keyed `dequant_form`) and `contract_version` 3 do not touch it; the
  vendored `dtype_manifest.json` is re-vendored (`token_prefix` `sk5`), its 24 dtype rows unchanged.

### Changed — breaking (the sk5 break)

- **`#[non_exhaustive]` on the eight schema-growable public enums** that were reserved for this release:
  `NumericKind` (`kiss-classify-vocab`), `Family` (`kiss-ops-vocab`), `Monoid`, `OobPolicy`, `Combine`,
  `Direction`, `Node`, `IndexRef` (`kiss-ref-core`). A downstream exhaustive `match` on any of them needs a
  wildcard arm. `Dtype`, `Op` and `Error` were already reserved.

### Changed — behaviour that can turn a passing comparison into a failing one

- **`diff`: a computed NaN's QUIETNESS is now compared at `Tolerance::Exact`** (#39, KISS #352,
  KISS-CONFORM-6.8-0010). Before, the computed-NaN arm was `distance == 0`, and the ULP distance
  between ANY two NaNs is `0`, so a candidate that returned a *signaling* NaN where a quiet one
  is required was silently accepted. Now such a candidate is rejected. Payload and sign remain
  uncompared; `f8e4m3fn` (single NaN, no quiet bit) is vacuous. **A consumer whose differential
  passed on 0.3.x with a signaling NaN in a computed result will fail on this release.** This is
  the main reason the next release is not a patch.
- **`eval_op`: the computing atoms deliver a QUIET NaN for a signaling-NaN operand**
  (KISS-OPS-6.16-0010). `libm` returns a NaN argument unchanged, so `exp`/`log` of a signaling
  `f32`/`f64` NaN used to return that signaling NaN; they now return the quiet one (found by
  running the KISS `ops-transcendental-nan` vectors, 3 of 12 failed). The move ops (`neg`, `abs`,
  `copysign`, `select`, minmax) are unchanged, and so are the rounding atoms, whose NaN KISS has not
  pinned (KISS #396).

- **`f8e6m2` is now RESERVED** (KISS #517, KISS-CLASSIFY-6.1-0013): `Dtype::is_reserved()` is true for it
  and `Dtype::is_mx_scale()` is no longer. Until now kiss-ref described it as an MX scale; KISS made it
  a reserved spelling (recognized on parse, no pinned encoding, no compute). Behaviour for callers that
  only use `declines_compute()` is unchanged; callers that branch on `is_mx_scale()` for `f8e6m2` change.

- **`reduce_var` / `reduce_std` now use the deviations-about-the-mean form** (KISS #516, §6.13-0004).
  They used to transcribe `E[x²] − E[x]²`, which the standard now FORBIDS: it cancels catastrophically
  (2.0 against a true 1.25 at a 1e8 offset) and can go negative, making `reduce_std` NaN. The result is now
  `mean(sqr(x − mean(x)))`, exact at that offset and `>= +0`. **Numbers change for any consumer that
  compared against the old one-pass values**; `layer_norm` inherits the change. The previous behaviour was
  pinned by a test as "the honest limit of the §6.13 form"; that test is reversed.
- **A comparison's result dtype is `bool`** (KISS #516, KISS-OPS-6.2-0005): one byte per element, not the
  compute dtype. `eval_op` and the recipe evaluator still carry the mask as a compute-lane value holding exactly
  `1`/`0` (so it can compose into `select`/`mul`); what changed is the documented observable dtype, exposed by
  the new `result_dtype`, `FlatDag::output_dtypes` and `mask_bytes`. A consumer comparing a kernel's one-byte
  mask against kiss-ref's output should compare `mask_bytes`, not a `T`-width value.

### Added

- `tensor_ops::reduce_var_bessel`: `reduce_var` with the `bessel_correction` attribute (§6.19-0030); divisor
  `reduced_count − 1`, plain IEEE division (a count of 1 yields NaN).
- `result_dtype`, `FlatDag::output_dtypes`, `mask_bytes` (see above).
- `kiss-ref-conformance`: `pow` checked rule by rule against the IEEE 754 9.2.1 table of KISS-OPS-6.13-0005
  on four lanes (`tests/pow_full_domain.rs`). `libm::pow` already conformed; no code change was needed.
- `Op::Argmin` (KISS #516): `argmin` joins the closed op set (122 ops, was 121), with `tensor_ops::argmin`
  and the integer-lane `tensor_int::argmin`. NaN orders greatest, so `argmin` skips a NaN unless every
  element is NaN (then index 0), whereas `argmax` returns the first NaN; ties go to the lower original
  index. This differs from NumPy/PyTorch, which return the NaN index for both.
- `kiss-ref-conformance`: `kiss-classify-vocab`'s dtype set and `kiss-ops-vocab`'s op set are now checked
  against KISS's `dtype_manifest.json` / `op_manifest.json` in both directions
  (`tests/dtype_manifest_agreement.rs`, `tests/op_manifest_agreement.rs`).
- `kiss-ops-vocab::precision` (KISS #518, KISS-OPS-6.8-0007..0009): the closed five-token `PrecisionClass`
  set (`strict`, `correctly-rounded`, `bounded-ulp`, `bounded-tolerance`, `unbounded`), `TierKind`,
  `BitStability`, and `derive_precision_class` (all 12 cells of the derivation table). Vocabulary and rule
  only; kiss-ref reads and writes no KISS-Contract document.
- `kiss-ref-conformance`: where the move obligation attaches (KISS-OPS-6.16-0009/-0010/-0011) is checked on the
  recipe path on four lanes (`tests/move_attaches_to_output.rs`): a max-reduction preserves a signaling NaN
  bit-for-bit, a sum-reduction quiets it, a max-reduction under an arithmetic epilogue quiets it, and a
  sum-reduction under a pure-move epilogue still quiets it. kiss-ref already conformed; no code change.
- `ScalarFloat::quiet_nan`.
- `kiss-ref-conformance`: the KISS oracle-vector corpus (six files, 159 vectors, KISS `a33282c`,
  vendored under `fixtures/kiss-corpus/`) is now run against kiss-ref (`tests/kiss_corpus_vectors.rs`).

### Changed

- **MIT copyright holder is now `Thinker's Journal`** (was `Eric Evans`), in the root
  `LICENSE-MIT` and the three published crate copies. Ruled by the copyright owner:
  Thinker's Journal is the non-profit that should hold the rights to code written for
  it, and it is expected to gain members beyond its current sole member.

  - **Not a licence change.** The licence remains `MIT OR Apache-2.0` — a dual licence
    under which a consumer may take *either*. No manifest, no SPDX header, and no
    `LICENSE-APACHE` file changes; only the MIT holder line moves.
  - **No consumer action.** Both attributions were authorized by the same owner, so
    the already-published 0.3.4 (which carries `Eric Evans`) is valid as shipped. This
    is a go-forward convention, not a defect fix, and rides the next release rather
    than triggering one.

## [0.3.4] — 2026-09-05

### Fixed

- **Narrow-float `neg` / `abs` / `copysign` now preserve a signaling NaN's payload
  bit-for-bit** (`kiss-ref-core`). These three raw-bit sign operations were computed
  by promoting to `f32` and back; for `bf16` / `f16` / `f8e5m2` that promotion runs
  through `half`'s widening conversion, which **quiets a signaling NaN** — so a
  signaling NaN's payload was silently altered.

  - **Affected (incorrect before 0.3.4):** `neg`, `abs`, `copysign` on `bf16`,
    `f16`, and `f8e5m2` when the operand is a **signaling NaN**. Example: `bf16`
    `neg(0x7F81)` returned `0xFFC1` (quieted; payload `0x01` → `0x41`) instead of
    `0xFF81` (sign bit flipped, payload preserved).
  - **Not affected:** the same ops on `f32` / `f64` (already raw-bit); the same ops
    on any non-NaN or quiet-NaN operand; `f8e4m3fn` (single NaN encoding — no
    signaling/quiet distinction to lose); every other operation.
  - **Spec basis:** KISS-OPS-6.4-0003 (`neg`), -6.4-0004 (`abs`), -6.9-0002
    (`copysign`) pin these as raw-bit sign transforms that preserve a NaN operand's
    payload; for the narrow dtypes KISS-OPS-6.2-0001 routes to §6.16, where
    KISS-OPS-6.16-0009 names a promote-and-round-back implementation
    non-conforming. (The §6.4-vs-§6.16 scope citation is tracked as KISS #399; the
    obligation holds under either reading.)

`kiss-classify-vocab` and `kiss-ops-vocab` are unchanged from 0.3.3 apart from the
lockstep version bump.

[Keep a Changelog]: https://keepachangelog.com/en/1.1.0/
[SemVer]: https://semver.org/spec/v2.0.0.html
[0.3.4]: https://github.com/ThinkersJournal/kiss-ref/releases/tag/v0.3.4
