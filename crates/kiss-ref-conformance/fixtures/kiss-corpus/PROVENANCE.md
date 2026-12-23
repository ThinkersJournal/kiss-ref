# Vendored KISS conformance corpus — provenance

Source: ThinkersJournal/KISS `conformance/corpus/` at `origin/main` `9ea8c05` (2026-10-14; KISS 0.2.14; the two integer/bool files below are from `034a4b1`, KISS 0.2.20; `sk5` / `contract_version` 3). The two manifests below are newer: KISS `250663c` (0.8.0, `sk7`), see their rows. Copied verbatim; do not edit. Re-vendor by copying again and updating this table.

| file | KISS blob (`git rev-parse 9ea8c05:conformance/corpus/<file>`) |
|---|---|
| `dtype_manifest.json` | `79ecba898619c3e1fc3b72a86bfab559aac39d1d` (re-vendored from KISS `8c0b63d`, kiss-conformance 0.39.0 / `sk8`: 39 rows, adds `s1z4m11`, KISS-CLASSIFY-6.1-0024; was `e13700c3` (`a27d5b3`: 38 rows, adds `i2` and `u2`, KISS-CLASSIFY-6.1-0023); before that `2d31ca73` from KISS `6eb6cc6`, kiss-conformance 0.35.0 / `sk8`: 36 rows, adds the scale type `f8ue5m3`, KISS-CLASSIFY-6.1-0022; was `f9d32367` from KISS `cc436a2`, kiss-conformance 0.25.0 / `sk8`: 35 rows, adds the reserved `f8e4m3b15`, KISS-CLASSIFY-6.1-0021; was `44731168` from KISS `a9ad8cf5`, kiss-conformance 0.24.0 / `sk8`, union batch 1: 34 dtype rows, the seven added after `f6e3m2` are `f128 i128 u128 i256 u256 f8e3m4 f8ue4m3`, KISS-CLASSIFY-6.1-0017..-0020; was `195db1a2` with 27 rows from KISS `11407f72`) |
| `op_manifest.json` | `21643da3c557b5a97788d8ba98745a9723cd5ef1` (re-vendored from KISS `6fb1c35`, 128 ops: adds `bitcast` (§6.21-0005, KISS #814); was `34deccb` (`0c74693`, 127 ops: adds `iota` (§6.11-0025, KISS #808); was `4660aa3` (`6780c09`, 126 ops); re-vendored from KISS `6780c09`, 0.11.0; was `1e9f8b8` (`d47b99e`, 124 ops); adds `squeeze` (§6.11-0022) and `unsqueeze` (§6.11-0023), 124→126 ops; earlier `ccaa50a` (0.7.11, `generated_from` only) and `f656b62` before; adds `cast` (§6.21) and `concat` (§6.11-0020), 122→124 ops; the 13 `ops-*.json` vector files are byte-identical to KISS `d47b99e`) |
| `packed_reduction_vectors.json` | `d231c2b6ed4a073840dc8446adb7c6e3076ec5e0` (vendored from KISS `b264d4c`, `conformance/corpus/`; the §6.11-0026..-0029 tuple-state reduction vectors, replayed by `tests/packed_reductions.rs`) |
| `ops-arith.json` | `aee2de79a709e722f3c439047bf90c638aec9b24` |
| `ops-minmax-ordinary.json` | `7bd6cc394bd247f9ca34edfc957d70a37432af97` |
| `ops-minmax-signed-zero.json` | `d06bdb85c8e626750318b61585b4af3ea5c8d4b4` |
| `ops-narrow-move-nan.json` | `c108226af556aa1c6a45e8e43b85ab29b96dec2d` |
| `ops-narrow-select-nan.json` | `2efbfd259c43936d8cf6dc24b1375f6c9b5ae81b` |
| `ops-transcendental-nan.json` | `d4f8b7486ca2b082252f4d305dff8edff2db5672` (13 vectors: +f64 `log` of an sNaN, tcId 13, KISS #550; was `7e46250` / 12; also gains a `harness_rule` header key) |
| `ops-minmax-nan.json` | `576d69ab693f6acb835c1c91307dba26bb0390d3` (new at KISS #540: 44 f32/f64 NaN cells for max_prop/min_prop/fmax_ieee/fmin_ieee) |
| `ops-rounding.json` | `f8f84610bc59bffe4e77c1ea2546482668fe5d77` (new at KISS #539: 72 f32 floor/ceil/trunc/round_even cells) |
| `ops-int-wrap.json` | `00d16c351833e404bf8ffd80a4b62d778e0f0b84` (new at KISS 0.2.19, vendored from `origin/main` `034a4b1`: 440 exact-byte i8..u64 add/sub/mul wrap cells, KISS-OPS-6.2-0002) |
| `ops-compare-bool.json` | `761bee795394b60936781a0a569bac0c50f47f2c` (new at KISS 0.2.20, vendored from `origin/main` `034a4b1`: 181 exact-byte cells, `cmp_*` over f32/i32/u32 and `logical_*` over `bool`, expected dtype `bool`, KISS-OPS-6.2-0005/-0006) |
| `ops-atan2-quadrants.json` | `0c851c27b1702d46b6147a0b0c5b86893a9da95b` (new at KISS 0.2.22 / #558, vendored from `origin/main` `d83d3c0`: 28 f32 class-ULP `atan2` cells, KISS-OPS-6.9-0001; expected is f64 libm `atan2` rounded to f32, not correctly rounded) |
| `ops-sqrt-rounding.json` | `14669a5c0551bc1ee73062f35ecc9cda8ec4b410` (new at KISS 0.2.23 / #559, vendored from `origin/main` `6aeb9b6`: 24 f32 class-ULP `sqrt` cells with `ulp_bound` 0, KISS-OPS-6.8-0003 first arm only; expected is `f32::sqrt`, IEEE correctly rounded) |
| `ops-nextafter.json` | `f0f538e37974a488d5dfaa23eff680d6ceac2d82` (new at KISS 0.2.26 / #562, vendored from `origin/main` `e317315`: 40 exact-byte f32/f64 `nextafter` cells, KISS-OPS-6.9-0003 value half only; expected from KISS's sign-magnitude stepping, cross-checked there by an independent monotone-key model) |
