# C and C++ source import

The optional native importer translates a source translation unit into a
verified Loom module. It uses the standalone cxx parser and semantic frontend;
the importer has no LLVM or Python runtime dependency. The result is ordinary
editable High IR, retaining source names, locations, structured loops, shared
helpers, and concrete template instances.

Enable `--config=loom-importer-cxx` with Bazel or `-DLOOM_IMPORT_CXX=ON` with
CMake. The importer is disabled by default. Its C++23 and exception requirements
are confined to the frontend implementation.

```sh
iree-bazel-run --config=loom-importer-cxx \
  //loom/src/loom/tools/loom-import-cxx -- \
  --I=include --std=c++26 --root=attention attention.cxx
```

`loom-import-cxx` imports one translation unit, runs canonicalization, common
subexpression elimination and dead-code elimination, and prints Loom text.
`--cleanup=false` exposes the direct import. `--to=bc --output=module.loombc`
produces normal Loom bytecode for the existing compilation and linking tools.

For reproducible library artifacts, add `--module-name=component` and
`--strip-debug` to bytecode output. The logical module name is independent of
the input path; quoted includes and import diagnostics still use that path.
Stripping omits diagnostic source tables and presentation without changing
program values such as `__FILE__`, `__LINE__`, or explicit source captures.
Omitting the flag retains source diagnostics in bytecode for later compilation.
The public API exposes the same controls through
`loomc_cxx_import_options_t::module_name` and
`loomc_module_serialize_options_t::bytecode_flags`.

## Exporting High IR as C++

`loom-export-cxx` presents a cleaned or specialized High module through the
same C++ authoring API. The exporter is always available because it consumes
the Python IR model and does not link the optional C++ frontend. Reimporting
its output requires the importer.

```sh
loom-export-cxx specialized.loombc --output=specialized.cxx
loom-export-cxx mixed.loombc --root=@attention --output=attention.cxx
loom-import-cxx specialized.cxx --to=bc --output=edited.loombc
```

Without `--root`, every top-level definition must have a C++ projection so the
tool cannot silently omit program semantics. Repeated `--root=@symbol` options
select callable definitions from a mixed module and retain their referenced
helpers and target definitions. Selected definitions remain in module order.

The projection reconstructs ordinary C++ expressions, mutable loop-carried
state, views, launch contracts, target records, and Loom scheduling attributes.
For example, an SSA chain containing hardware IDs, integer casts, and a dynamic
subview renders as:

```cpp
constexpr loom::amdgpu::target rendered_target{.kind = "gfx942"};

[[loom::kernel, loom::target(rendered_target), loom::workgroup_count(1, 1, 1), loom::workgroup_size(64, 1, 1)]]
void copy_one(const float* input, float* output) {
  auto input_view = loom::buffer::view<64>(input, {}, loom::encoding::layout::dense<1>());
  unsigned workitem = static_cast<unsigned>(loom::kernel::workitem::id.x);
  auto slice = loom::view::subview<1>(input_view, {workitem}, {});
  float value = loom::view::load(slice, 0);
  auto output_view = loom::buffer::view<64>(output, {}, loom::encoding::layout::dense<1>());
  loom::view::store(value, output_view, workitem);
}
```

This is a readable semantic projection rather than an archival source form.
It preserves represented program and scheduling contracts while omitting
incidental SSA temporaries and redundant range facts. Loom text and bytecode
remain the lossless forms. An operation without a validated C++ spelling stops
rendering with the operation name and the unsupported semantic boundary; the
tool never emits a partial approximation.

Callable contracts appear in a trailing `[[loom::where(...)]]`. A predicate
on a parameter names that parameter. A predicate on a return value uses
`loom::predicate::result<T>()`, with a member selection for a multi-result
record. A dynamic view dimension uses its source axis, for example
`loom::predicate::multiple_of(loom::view::dim<1>(matrix), 4)` for a matrix
whose column count must be divisible by four. The selector addresses the
captured dimension on a parameter or returned view, including record fields.
The same named helpers appear in body assumptions. For example,
`loom::predicate::lt(left, right)` preserves signed ordering even when both
`i32` parameters use C++ `unsigned` storage.

External function declarations preserve their `loom::import` module and optional
symbol names. A separate `loom::symbol` attribute preserves the Loom callable
identity when its C++ identifier needs a different spelling. Reimport therefore
keeps both the external binding and calls to that declaration. Opaque signature
types without a validated C++ carrier produce a diagnostic; they are never
replaced with `auto`, which would change the function's type and template status.

Ordinary function buffers use `loom::type::buffer<T>` to transport one storage
root. Immutable storage retains `const` through helper arguments, returned
roots, selections, and loop-carried values. A helper called with both immutable
and writable storage can produce separate concrete C++ signatures. Only the
qualifier combinations reached by calls are emitted, while public linkage
entries retain their original externally callable signature. Multiple results
keep each root's qualification independently:

```cpp
struct pair_result {
  loom::type::buffer<const unsigned char> value0;
  loom::type::buffer<unsigned char> value1;
};
```

A result selecting between immutable and writable storage is const; the
original writable input remains writable. These source types neither copy the
storage nor add a pointer offset to the IR buffer value. Writes through an
immutable result and immutable arguments to an opaque external declaration
without a compatible access contract produce diagnostics.

Branch results use typed declarations, with each continuing arm supplying the
value. Resource declarations create no placeholder allocation or null payload:

```cpp
loom::type::buffer<const unsigned char> selected;
if (condition) {
  selected = first;
} else {
  selected = second;
}
```

Reimport reconstructs an immutable SSA result. Numeric result declarations use
explicit zero initialization, which becomes dead when the arms assign their
values. Loops can also construct results whose types or count differ from their
incoming state. The general condition-loop projection uses a `do` loop for its
mandatory first phase and guards the repeating body with the computed condition.
This preserves a result produced before the first condition check, including
when the repeating body never executes. Branch effects, returns, and cleanup
remain in their original callable scope.

## Resident pipelines and ordered phases

`[[loom::pipeline]]` declares a composable child graph. Adding the `"kernel"`
argument requires one directly loadable executable and permits
`loom::kernel::launch`. A child without that artifact boundary is composed
through `loom::pipeline::compose`; it cannot be launched independently.
Declarations and definitions share the same scope and specialization boundary.

A namespace-scope function template can describe a family of pipelines.
For example, `loom::pipeline::compose<project<32>>(column, input, result)`
composes the 32-position instance. Implicit instantiations share the
primary template's pipeline scope and `[[loom::launch]]` boundary. Each
instantiation uses its own concrete channel, view, and value types. An
explicit specialization declares its own scope and boundary. The function's
parameter list has fixed arity.

Inside a pipeline, `[[loom::serial]]` joins each composed child's strands and
transfers before starting the next child. Repeated compositions execute inside
the same resident invocation. Storage owned outside the serial region persists
across phases, while child-owned storage has the child's lifetime.

```cpp
#include <loomcxx/pipeline.h>

using Bytes = loom::type::buffer<unsigned char>;

[[loom::pipeline]] void prepare([[loom::launch]] Bytes state, unsigned layer);
[[loom::pipeline]] void consume([[loom::launch]] Bytes state, unsigned layer);

[[loom::pipeline("kernel")]] void resident([[loom::launch]] Bytes state) {
  [[loom::serial]] {
    for (unsigned layer = 0; layer < 28; ++layer) {
      loom::pipeline::compose<prepare>(state, layer);
      loom::pipeline::compose<consume>(state, layer);
    }
  }
}
```

Compositions outside a serial region remain concurrent. Serial regions belong
to pipeline construction, outside strand bodies. Their braces establish a
lexical scope with no results, so they cannot update enclosing automatic values,
return from the function, or exit an enclosing loop. The same attribute in a
command program retains its command dependency semantics.

## Floating constants

`__builtin_inf()` and `__builtin_huge_val()` produce positive `f64` infinity;
their `f` forms produce `f32` infinity. They work in ordinary expressions,
templates, and constant evaluation, with or without the HIP facade:

```cpp
double infinity() { return __builtin_inf(); }
float negative_infinity() { return -__builtin_inff(); }
```

`__builtin_nan()` and `__builtin_nanf()` preserve quiet-NaN payload bits from a
constant integer string, including a string reached through a constexpr array
or pointer. Runtime or side-effecting payload expressions receive a source
diagnostic. Signaling-NaN builtin evaluation is not implemented by the frontend;
an explicit `__builtin_bit_cast` can express those representation bits.

The `l` forms participate in frontend constant evaluation. Runtime `long double`
values have no High scalar representation and receive the same unsupported-type
diagnostic as other uses of `long double`. A constexpr conversion to `float` or
`double` produces a supported runtime constant.

## Standard-library math

Standard math declarations and compiler builtins lower directly to typed scalar operations. With standard-library headers on the configured include paths, ordinary `<cmath>` calls need no wrapper header:

```cpp
#include <cmath>

double norm(double x, double y) {
  return std::sqrt(std::fma(x, x, y * y));
}
```

The imported body retains double precision throughout:

```loom
%yy = scalar.mulf %y, %y : f64
%squared = scalar.fmaf %x, %x, %yy : f64
%result = scalar.sqrtf %squared : f64
```

The float and double families include `acos`, `acosh`, `asin`, `asinh`, `atan`, `atan2`, `atanh`, `cbrt`, `ceil`, `copysign`, `cos`, `cosh`, `erf`, `erfc`, `exp`, `exp2`, `expm1`, `fabs`, `floor`, `fma`, `fmax`, `fmin`, `fmod`, `log`, `log10`, `log1p`, `log2`, `pow`, `round`, `roundeven`, `sin`, `sinh`, `sqrt`, `tan`, `tanh`, and `trunc`. The C spelling's trailing `f` selects float; prefixing it with `__builtin_` selects the compiler builtin. `ldexp` and `scalbn` take an integer exponent, and `frexp` writes its exponent through the supplied `int*`. Integer `abs`, `labs`, and `llabs` preserve the selected source data model's widths.

The HIP device declarations `float rsqrtf(float)` and `double rsqrt(double)` both import as `scalar.rsqrtf`. Ordinary reciprocal square root rounds once at the square root and again at the reciprocal. A calling scope with `[[loom::fastmath("afn")]]` permits the target's native estimate.

The HIP `sinpi`, `cospi`, and `sincospi` families take a phase in half-turns. For example, `sinpi(0.5)` is exactly one and `cospi(1.5)` is positive zero. The importer keeps the phase in its original units. The paired functions write sine and then cosine through their output pointers and inherit the same math permissions as separate calls. The float forms are `sinpif`, `cospif`, and `sincospif`.

Library recognition requires a bodyless C-linkage declaration with the library function's exact signature. A source definition or explicit `loom::import`/`loom::symbol` binding keeps its authored meaning, as do C++ overloads and nonstandard signatures. Once recognized, a call becomes a Loom operation and does not require a linked C math library.

Calls use the same operation semantics and floating-point permissions as the corresponding `loom::scalar` functions. They do not maintain `errno` or a host floating-point environment. Recognized unsupported math receives a source diagnostic naming the function; runtime long-double math is rejected instead of narrowed. Exported C++ uses the explicit scalar projections, including `loom::scalar::absi` for integer absolute value and `loom::scalar::frexpf` plus an explicit exponent store.

## Explicit 16-bit floating-point types

`<stdfloat>` provides `std::float16_t` (IEEE FP16) and `std::bfloat16_t` (BF16).
These are numeric types: initializers, arithmetic, helper arguments, record
fields, vector elements, and pointed-to storage retain the selected format.

```cpp
#include <stdfloat>
using std::bfloat16_t;

bfloat16_t scale(bfloat16_t value) {
  bfloat16_t factor = 5.0f;
  return value * factor;
}

void convert(const float* input, bfloat16_t* output) {
  output[0] = input[0];
}
```

The multiplication imports as `scalar.mulf ... : bf16`; the assignment from
`float` imports as `scalar.fptrunc ... : f32 to bf16`. The same types can be
elements of explicit vectors or `loom::type::view` values. Target compilation
selects native instructions or legalization appropriate to that format.

The underlying spellings `_Float16` and `__bf16` also work directly in C and
C++. Both occupy two bytes with two-byte scalar alignment. Literal suffixes
`f16`/`F16` and `bf16`/`BF16` select the corresponding type. The C++ feature
macros `__STDCPP_FLOAT16_T__` and `__STDCPP_BFLOAT16_T__` are defined.
Narrow constant conversions and arithmetic round to nearest with ties to even,
including subnormal values. Floating-point operation flags and the selected
target's math policy still govern compiled arithmetic.

FP16 and BF16 have different ranges and precision. Mixed arithmetic requires
an explicit cast; conversion preserves the numeric value subject to destination
rounding. For example, `static_cast<std::float16_t>(value)` on a BF16 value
imports an exact extension to F32 followed by truncation to FP16. Bit
reinterpretation remains an explicit `__builtin_bit_cast` operation.

The header contains only the two aliases and include guards, with no transitive
includes. Embedded lookup and explicit include directories expose the same
header. Mathematical operations remain in the separately included
`<loomcxx/scalar.h>`.

## Explicit 8-bit floating-point types

`<loomcxx/numeric.h>` provides `loom::type::float8_e4m3fn_t` and
`loom::type::float8_e5m2_t`. Both occupy one byte with one-byte scalar alignment.
They are numeric types for typed storage, explicit vectors, record fields and
ordinary C++ conversions:

```cpp
#include <loomcxx/numeric.h>
#include <stdfloat>
namespace loomt = loom::type;

void quantize(const float* input, loomt::float8_e4m3fn_t* output,
              unsigned index) {
  output[index] = input[index];
}

std::bfloat16_t dequantize(loomt::float8_e4m3fn_t value) {
  return value;
}
```

The store retains an `f8E4M3` element type and one-byte stride. Quantization
imports as `scalar.fptrunc`; dequantization imports as `scalar.extf` to BF16.
The source types expose Loom's existing format contracts:

| C++ type | High element | Conversion policy |
| --- | --- | --- |
| `float8_e4m3fn_t` | `f8E4M3` | Ties to even; finite overflow and infinities saturate to ±448; NaNs remain NaNs. |
| `float8_e5m2_t` | `f8E5M2` | IEEE ties to even, including infinity and NaN; largest finite magnitude is 57344. |

Both preserve signed zero and subnormals. Same-format arithmetic retains the
format. Mixing the two FP8 types requires an explicit numeric cast, which
extends exactly to F32 and then rounds to the destination. Wider FP16, BF16,
F32 or F64 operands select that wider type. List initialization rejects
narrowing conversions.

The fundamental spellings `__float8_e4m3fn` and `__float8_e5m2` also work in C.
Ordinary floating literals initialize them; no FP8 literal suffix is required.
These spellings identify signed-zero formats, not the distinct FNUZ encodings.
The optional header has no transitive includes. It contains the aliases and the
small numeric-conversion facade described below; scalar math templates admit
these types without adding per-format declarations to every import.

## Numeric conversion

`loom::convert<DestinationType>(value)` converts a scalar or each vector lane
numerically. Native vectors preserve their lane count, and semantic
`loom::type::vector` values preserve their complete logical shape. The same
spelling accepts template-dependent destination types and remains a constant
expression for scalars and native vectors.

For example, load packed FP8 values, compute in F32, and round back to FP8:

```cpp
#include <loomcxx/numeric.h>
using Float8x4 =
    loom::type::float8_e4m3fn_t __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));

Float8x4 scale(Float8x4 value, float factor) {
  auto wide = loom::convert<Float4>(value);
  return loom::convert<Float8x4>(wide * factor);
}
```

The imported computation retains vector operations throughout:

```loom
func.def public @scale(%value: vector<4xf8E4M3>, %factor: f32) -> (vector<4xf8E4M3>) {
  %wide = vector.extf %value : vector<4xf8E4M3> to vector<4xf32>
  %factors = vector.splat %factor : vector<4xf32>
  %scaled = vector.mulf %wide, %factors : vector<4xf32>
  %result = vector.fptrunc %scaled : vector<4xf32> to vector<4xf8E4M3>
  func.return %result : vector<4xf8E4M3>
}
```

Integer conversions retain source signedness: widening `unsigned char` lanes
uses `vector.extui`, widening `signed char` uses `vector.extsi`, and conversion
to floating point selects `vector.uitofp` or `vector.sitofp`. Float-to-integer
conversion truncates toward zero; the input must be finite and its truncated
value representable in the destination integer type. Constant evaluation
rejects values outside that domain.

Distinct floating formats with equal storage widths, such as FP16 and BF16 or
the two FP8 types, convert through an exact F32 vector intermediate. Numeric
conversion keeps every lane and rounds to the destination format. C-style
vector casts and `__builtin_bit_cast` continue to reinterpret equal-sized
objects. The importer leaves vector legalization and instruction selection to
the target compiler.

## Floating-point permissions

Ordinary C++ arithmetic inherits the invocation's floating-point model.
`fp-model=precise` is the default and grants no Loom fast-math permissions;
`fp-model=fast` grants the complete `fast` contract across the translation
unit. Every permission is recorded on the imported High IR operations, so no
hidden module-wide policy survives import.

The standalone importer and public C API select the same policy:

```shell
loom-import-cxx --fp-model=fast kernel.cxx
```

```c
loomc_cxx_import_options_t options = {
    .fp_model = LOOMC_CXX_FP_MODEL_FAST,
};
```

Source attributes replace that inherited policy for one function or statement.
The no-argument shorthand grants the complete `fast` contract without
replacing natural operators:

```cpp
[[loom::fastmath]]
float accumulate(float sum, float value, float scale) {
  return sum + value * scale;
}
```

The permissions become ordinary High IR attributes:

```loom
%scaled = scalar.mulf<reassoc|nnan|ninf|nsz|arcp|contract|afn> %value, %scale : f32
%result = scalar.addf<reassoc|nnan|ninf|nsz|arcp|contract|afn> %sum, %scaled : f32
```

An argument list establishes exactly its named permissions. Function
attributes may precede the declaration or follow its parameter list. A leading
statement attribute replaces the enclosing policy within that statement and
its nested control flow, allowing a numerically relaxed accumulation to remain
local inside an otherwise precise helper:

```cpp
float update(float sum, float value, float scale) {
  [[loom::fastmath("reassoc", "nsz")]] {
    sum += value * scale;
  }
  return sum;
}
```

`[[loom::fastmath(false)]]` establishes a precise island inside a globally fast
invocation:

```cpp
[[loom::fastmath(false)]]
float sensitive(float numerator, float denominator) {
  return numerator / denominator;
}
```

Nested scopes replace the active permissions and restore them on exit. A called
helper keeps the contract on its own definition; a caller's contract does not
silently change separately emitted function bodies. Concrete template
specializations retain the contract on their source definition. Repeated
declarations may carry the same contract, while conflicting contracts are
rejected.

The selective argument strings exactly match Loom's `reassoc`, `nnan`, `ninf`,
`nsz`, `arcp`, `contract`, `afn`, and `fast` IR flags. Natural scalar and
vector arithmetic, negation, comparisons, and floating truth conversion receive
the active permissions. Explicit scalar, floating dot, and floating reduction
intrinsics combine their declared flags with the lexical contract. Float
precision conversions continue to use their independent `daz` and `ftz`
subnormal contract.

## Vector dots and reductions

`<loomcxx/vector.h>` exposes seeded dots and reductions without including other
facades. Argument deduction retains the source formats, lane counts and
accumulator type:

```cpp
#include <loomcxx/vector.h>
#include <stdfloat>

using BFloat16 = std::bfloat16_t __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

float weighted_sum(BFloat16 weights, BFloat16 activations, float seed) {
  Float8 partial = {};
  partial = loom::vector::dot2f(weights, activations, partial);
  return loom::vector::reduce::addf(partial, seed);
}
```

After ordinary cleanup, the computation is:

```loom
func.def public @weighted_sum(%weights: vector<16xbf16>, %activations: vector<16xbf16>, %seed: f32) -> (f32) {
  %zero = vector.splatf 0.0 : vector<8xf32>
  %partial = vector.dot2f %weights, %activations, %zero : vector<16xbf16>, vector<16xbf16>, vector<8xf32>
  %sum = vector.reduce<addf> %partial, %seed : vector<8xf32>, f32
  func.return %sum : f32
}
```

`dot2f` accepts equal FP16 or BF16 vectors and an F32 accumulator with half as
many lanes. Each adjacent pair contributes to one accumulator lane using the
target's native grouped arithmetic. Intermediate precision, rounding and
subnormal handling can differ from two ordered F32 fused multiply-adds.
Target-independent folding, facts and scalar expansion use the ordered F32
reference, so compile-time evaluation remains predictable before a target is
selected; folded and native results need not have identical bits.

`dotf(lhs, rhs, seed)` produces a scalar, accumulating fused products in logical
lane order with the input vector's element type. Explicitly widening the inputs
selects ordered F32 accumulation:

```cpp
using Float16 = float __attribute__((ext_vector_type(16)));

float ordered_weighted_sum(BFloat16 weights, BFloat16 activations, float seed) {
  return loom::vector::dotf(loom::convert<Float16>(weights),
                            loom::convert<Float16>(activations), seed);
}
```

Multiplying vectors first and then reducing expresses separately rounded
products. These distinct source forms preserve the chosen arithmetic in High IR.

The `loom::vector::reduce` namespace provides `addi`, `muli`, `minsi`, `maxsi`,
`minui`, `maxui`, `andi`, `ori`, `xori`, `addf`, `mulf`, `minimumf`, `maximumf`,
`minnumf` and `maxnumf`. The vector element, scalar seed and result types must
match, including integer signedness. Integer arithmetic wraps at the element
width. Signed and unsigned extrema match their source element interpretation;
IEEE minimum/maximum propagate NaNs, while the C99-style minnum/maxnum select
the numeric operand when only one operand is NaN.

Floating reductions preserve logical lane order by default. A lexical contract
can relax both the reduction and surrounding arithmetic. A custom operation
declaration remains useful when one call requires permissions that differ from
its enclosing source scope:

```cpp
template <class Vector, class Scalar>
[[loom::op("vector.reduce", "addf", "reassoc")]]
Scalar reassociated_sum(Vector values, Scalar seed);
```

`vector.dotf` accepts the same fast-math flag spellings. These permissions
survive template specialization and combine with explicit importer-wide
permissions. Integer reductions and `dot2f` have no fast-math arguments.
Signatures are checked only for concrete specializations that are used; the
operation and its semantic arguments are checked when declared.

The [packed group example](test/packed_group_dot.cxx) combines ordinary nibble
indexing, signed codebook lookup, exact byte-to-BF16 conversion, two pair dots,
a reduction and a scaled epilogue. Its executable checks supply runtime buffers
and compare against independently calculated results. These source operations
use the same target lowering as authored Loom; importing them does not select
an instruction set or alter the target's numerical contracts.

## MXFP4 and MXFP8 groups

`<loomcxx/encoding.h>` describes block formats independently of their runtime
payloads and scales. A constant parameter aggregate defines an ordinary
`encoding<schema>` value; `vector::decode` receives the payload and a record of
named vector operands:

```cpp
#include <loomcxx/encoding.h>
#include <loomcxx/vector.h>
#include <stdfloat>

using Words4 = unsigned __attribute__((ext_vector_type(4)));
using ScaleWord = unsigned __attribute__((ext_vector_type(1)));
using BFloat32 = std::bfloat16_t __attribute__((ext_vector_type(32)));
using Float16 = float __attribute__((ext_vector_type(16)));

struct Scales { ScaleWord scale; };

float mxfp4_group_dot(Words4 payload, ScaleWord scale, BFloat32 activations) {
  auto schema = loom::encoding::define<loom::encoding::f4e2m1{}>();
  auto weights = loom::vector::decode<BFloat32>(payload, schema, Scales{scale});
  Float16 partial = {};
  partial = loom::vector::dot2f(weights, activations, partial);
  return loom::vector::reduce::addf(partial, 0.0f);
}
```

The default E2M1 schema describes 32 values in four packed words, with
little-endian nibble order and one E8M0 scale per group of 32. The low byte of
`scale` supplies that group's exponent; code 127 is identity and code 128 doubles
the weights. The scale remains a runtime SSA operand. After ordinary cleanup,
the computation has the same operations as authored Loom:

```loom
%schema = encoding.define #encoding.f4e2m1<affine=scale_only, payload_elements=32, payload_packing=little_endian_nibbles, payload_registers=4, scale_format=e8m0, scale_group_elements=32, scale_operands=1, scale_topology=block_1d, zero_scale_fallback=true> : encoding<schema>
%weights = vector.decode %payload using %schema {scale = %scale : vector<1xi32>} : vector<4xi32>, encoding<schema> -> vector<32xbf16>
%zero = vector.splatf 0.0 : vector<16xf32>
%partial = vector.dot2f %weights, %activations, %zero : vector<32xbf16>, vector<32xbf16>, vector<16xf32>
%seed = scalar.constant 0.0 : f32
%sum = vector.reduce<addf> %partial, %seed : vector<16xf32>, f32
```

MXFP8 uses the same sequence with a vector of
`loom::type::float8_e4m3fn_t` from `<loomcxx/numeric.h>` and
`encoding::define<encoding::f8e4m3fn{}>()`. Both default schemas describe one
32-value group. Result types are explicit, while payload, schema and auxiliary
types are deduced. On gfx1250 these examples select four native eight-value
scaled conversions and sixteen BF16 pair dots before the F32 reduction.

Designated initializers select other group shapes. Two consecutive MXFP4
groups use `f4e2m1{.payload_elements = 64}` and two MXFP8 groups use
`f8e4m3fn{.payload_elements = 64}`. Both consume the low two bytes of the packed
scale word, one per group. The E2M1 schema derives its packed 32-bit word count
from the logical payload size, rounding up to cover a partial word. An explicit
`payload_registers` initializer overrides that default; changing the payload
size keeps the scale groups at 32 elements unless separately specified.

The [complete MX example](test/mxfp_group_dot.cxx) contains both kernels,
runtime-scale dot checks, exact adjacent-group decode checks, and their
independent expected results. Group arithmetic follows the native `dot2f`
contract above. Decode checks compare BF16 bits, including minimum E8M0 scales
and the NaN scale code, independently of accumulation tolerance.

Schemas can pass through ordinary helpers and records as
`loom::type::encoding<loom::encoding::role::schema>`. The small
`<loomcxx/encoding_type.h>` header provides that type without the format facade;
layout encodings retain their distinct role. Custom schema factories use
`[[loom::op("encoding.define", "encoding.family")]]` on a zero-argument function
template with one constant aggregate argument. Field names match the registered
family's parameters; integer and boolean fields remain typed, and enum members
map by spelling rather than C++ numeric ordinal. An alias's fixed parameters
cannot be overridden. This binding accepts scalar static parameters; array and
object parameters receive a source diagnostic.

Auxiliary records are flat aggregates of vectors whose field names match the
encoding vocabulary, such as `scale`, `zero_point`, or `codebook`. Field order
does not change the key/value association. Schemas that need no auxiliary values
use `decode<Result>(payload, schema)`. Core verification owns the schema's
required keys, operand shapes and numerical rules. The headers select neither
a target nor a decoding instruction.

## Packed scalar and vector bit casts

`__builtin_bit_cast(DestinationType, value)` reinterprets equal-width scalar
and vector payloads. A packed word can become byte, FP8, or FP16 lanes for
vector computation, then return to a scalar word for storage:

```cpp
using Bytes4 = unsigned char __attribute__((ext_vector_type(4)));

unsigned increment_bytes(unsigned word) {
  auto bytes = __builtin_bit_cast(Bytes4, word);
  return __builtin_bit_cast(unsigned, bytes + Bytes4{1, 2, 3, 4});
}
```

Lane zero occupies the least-significant bits. Each byte addition wraps in its
own lane. The imported value stays in SSA: a scalar endpoint uses a one-lane
`vector.from_elements` or `vector.extract` around `vector.bitcast`. The target
compiler can realize those representation changes as register aliases. Floating
bit casts preserve the payload, including signed zero and NaN encodings; use
`loom::convert` for numeric conversion.

The same operation supports scalar-to-scalar and vector-to-vector values.
Pointers, aggregates and padded vectors produce source diagnostics. Runtime
casts between `bool` and byte-sized values are also rejected: Loom represents
`bool` as an `i1` predicate rather than its C++ object byte.

### Fixed-width integer fields

Use `loom::vector::bitpack<Width, Result>` to concatenate the low `Width`
bits of each lane in row-major order. The first lane starts at the low bit
of the first storage word. Fields can cross word boundaries. The source
and result are static integer vectors, and the fields fill the storage
exactly.

```cpp
using Codes = unsigned char __attribute__((ext_vector_type(64)));
using Deltas = signed char __attribute__((ext_vector_type(128)));

Deltas expand(Codes packed) {
  return loom::vector::bitunpacks<4, Deltas>(packed);
}
```

`bitunpacks` sign-extends each field and `bitunpacku` zero-extends it.
For example, the byte `0x8f` supplies the first two signed deltas
`-1, -8` or the unsigned codes `15, 8`. The C++ type of a storage
word does not affect the interpretation.

### Constant bit casts

Bit casts also work in `constexpr` initializers and `static_assert`. Packed
weights, scales and codebooks can retain their published object encodings in
source while supplying typed values to ordinary arithmetic:

```cpp
using Fp8x4 = __float8_e4m3fn __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));
constexpr Fp8x4 kScale = __builtin_bit_cast(Fp8x4, 0x403c3830u);
static_assert(kScale[0] == 0.5f && kScale[3] == 2.0f);

void apply_scale(const Float4* input, Float4* output) {
  *output = *input * loom::convert<Float4>(kScale);
}
```

The direct import retains typed FP8 constants, a vector extension and a vector
multiply. Ordinary cleanup folds the extension to F32 constants; there is no
runtime decoding of the packed word. Fixed unpadded vectors can also regroup
larger constant vectors, such as four integer words into a sixteen-element FP8
table.

Constant evaluation retains object bits for FP16, BF16, both FP8 formats, F32
and F64. Copies, same-type conversions, unary sign changes and template
arguments preserve signed zero and NaN payloads. Numeric arithmetic and
conversion apply the destination format's rounding rules.

```cpp
constexpr float kPayload = __builtin_bit_cast(float, 0x7f812345u);
static_assert(__builtin_bit_cast(unsigned, +kPayload) == 0x7f812345u);
static_assert(__builtin_bit_cast(unsigned, -kPayload) == 0xff812345u);
float payload() { return kPayload; }
```

Finite values import as ordinary numeric constants. Exact NaN values import as
integer constants followed by `scalar.bitcast`, retaining their representation
through Loom transformations. Numeric-only config and check metadata cannot
carry NaN payloads and diagnose such values; an integer configuration value
can carry the encoding for a bit cast in the function body.

The constant evaluator admits integral and enum scalars up to 64 bits and
unpadded vectors of those integers or supported floats. Scalar `bool` object
bytes must encode zero or one. Pointer, aggregate, long-double, padded-vector
and packed-Boolean-vector representations are rejected during constant
evaluation because their object layout is outside this encoding contract.

## Compiler tests

When the importer is enabled, `loom-check` accepts `.cxx-test` files through the
same case, diagnostic, comparison, and update machinery as `.loom-test` files.
Each case is an independent translation unit. Roundtrip imports C++ and checks
canonical Loom output; pass, verify, format, emit, and report modes consume that
same module.

`emit cxx` instead compares the readable C++ projection of the admitted module.
It uses the public `loom-export-cxx` tool, so the golden covers the same bytecode
boundary and renderer as the command-line workflow. Declare the tool requirement
in files using the mode. `emit cxx @kernel` selects one kernel from a mixed
module:

```cpp
// RUN: emit cxx @copy_one
// REQUIRES: loom-export-cxx
#include <loomcxx/kernel.h>

[[loom::kernel, loom::workgroup_count(1, 1, 1), loom::workgroup_size(1, 1, 1)]]
void copy_one(const float* input, float* output) {
  // ...
}
// ----
// Canonical exported C++ maintained by loom-check --update.
```

`emit cxx roundtrip` also sends the rendered source back through the C++
importer and verifies the resulting High module. This is useful when a source
feature lowers to a different but equivalent C++ spelling, such as RAII objects
becoming explicit cleanup calls.

Additional `// ====` cases exercise independent source programs in the same
file. This keeps feature-scale C++ import/export coverage in ordinary
source-shaped fixtures; the CLI JSON smoke remains responsible for process and
option behavior.

Files group cases with one shared `RUN` mode declared at the top.

```cpp
// RUN: with-checks pass canonicalize,cse,dce
// INPUT: cxx root=twice std=c++23
int twice(int value) { return value * 2; }
// ----
// CHECK: func.def public @twice*
// CHECK: *scalar.shli*
// CHECK-NOT: *scalar.muli*
```

Diagnostic fixtures use `verify`:

```cpp
// RUN: verify
// INPUT: cxx
long distance(int* left, int* right) {
  // ERROR@+1: LOWERING/059 "pointer arithmetic"
  return left - right;
}
```

Exact goldens occupy the `// ----` section without `with-checks`. `loom-check --update file.cxx-test`
writes that section, inserting it when absent, and preserves the source. A subsequent run checks the updated output. Hand-authored
CHECK patterns are preserved by updates. Diagnostic annotations use the normal
structured ERROR/WARNING/REMARK syntax; the JSON report includes suggested
annotation edits when expectations differ.

The first case's `RUN` and `INPUT` establish file defaults. `INPUT` selects the
source format and options independently of `RUN`; a later `INPUT` overrides
the default for that case. With no `INPUT`, the filename selects C++ with the
importer's normal C++26/LP64 defaults. `--input-format=cxx` selects C++ for
stdin or another filename. `--list-input-formats` reports the formats linked
into that binary. An importer-disabled binary rejects `.cxx-test` and explicit
`cxx` input.

Options use whitespace-separated `key=value` tokens. Single or double quotes
preserve spaces within a token, and quotes/backslashes can be escaped inside
quotes. The C++ provider accepts:

| Option | Meaning |
| --- | --- |
| `std=c++23` | Source language standard, including supported C spellings. |
| `triple=...` | Source ABI triple. |
| `data-model=lp64` | `lp64`, `llp64`, or `ilp32` integer and pointer widths. |
| `fp-model=precise` | `precise` or `fast` translation-unit floating-point policy. |
| `root=entry` | Exported source function; repeat for multiple roots. |
| `I=include` | User include directory, relative to the test file; repeatable. |
| `isystem=include` | System include directory, relative to the test file; repeatable. |
| `D=COUNT=8` | Macro definition; repeatable. `D=ENABLED` defines it to `1`. |
| `builtin-includes=false` | Use explicit include paths without embedded headers. |

Source locations use physical, case-relative lines. `#line` controls the presumed
values of `__LINE__` and `__FILE__`; locations and diagnostics still refer to the
admitted source bytes. Builtin macro replacements retain the range of the macro
use, independently of the replacement spelling: the value `100` from `__LINE__`
points at the eight characters of `__LINE__`. Nested expansions retain the
frontend's macro-body use site or argument-token range.
Stringized and pasted tokens use the macro invocation's range; their generated
spelling need not occur contiguously in the source.

Header locations retain their own filenames and coordinates; an ERROR in the
main test cannot match a header diagnostic at a coincident line. Source snapshots
remain available after import for pass diagnostics, including headers.
`--source-prefix-map` changes displayed
names without changing relative include lookup; mappings that merge distinct
admitted source identities are rejected. Full-line test separators and
directives are reserved by the shared envelope, including inside multiline
source constructs. Other C++ comments, macro continuations, and raw strings
remain untouched.

The importer-owned tooling suite is
`//loom/src/loom/import/cxx/tooling/test:test`. Source semantics, diagnostics,
and source projections live in focused packages beside their owning components;
the [test guide](test/README.md) indexes those packages and their updater
workflow. Native API tests cover ownership, source providers, and failure
propagation. Backend lowering, numerical execution, and target qualification
have separate owners and do not add runtime dependencies to importer tests.

## Callable symbol names

Public functions use readable Loom names: `ticks32` becomes `@ticks32`, and
`device::ticks32` becomes `@device.ticks32`. C-linkage functions keep their
unqualified C name. Private helpers have module-local names that can be
disambiguated as functions become reachable.

The leading `loom::symbol` attribute chooses an exact name independently of
the C++ spelling:

```cpp
namespace arithmetic {
[[loom::symbol("math.square.u32")]] unsigned square(unsigned);
unsigned square(unsigned value) { return value * value; }

[[loom::symbol("math.square.f32")]] float square(float value) {
  return value * value;
}
}

[[loom::kernel, loom::symbol("kernels.square"),
  loom::workgroup_size(1, 1, 1)]]
void square_kernel(unsigned* output, const unsigned* input) {
  output[0u] = arithmetic::square(input[0u]);
}
```

This exports `@math.square.u32`, `@math.square.f32` and `@kernels.square`.
Authored Loom can declare and call the typed exported functions and resolve
them against the imported library. The linker still checks argument and result
types. Generated kernel configuration keys use the chosen name, such as
`@kernels.square.workgroup_count.x`.

The same attribute applies to declarations, definitions, kernels, check cases
and benchmarks. One annotation on any canonical redeclaration supplies the
name; repeated identical redeclarations agree, and conflicting names diagnose.
Source calls and `--root` selection still use C++ names. The attribute changes
neither visibility nor reachability: a selected root remains public, a reached
helper remains private, and an unused helper or bodyless declaration is omitted.

Public overloads, operator functions and concrete template specializations
require explicit names. An attribute on a primary template, member, local or
parameter is rejected. Intrinsic bindings (`loom::op` and `loom::assume`) have
no function symbol to rename. Names contain ASCII letters, digits, `_`, `$`, `.`
or `-`, with no leading `@`. Functions and configuration values share one Loom
namespace; conflicting exact names diagnose instead of receiving an automatic
suffix.

## Callable placement policy

Callable policy uses the same vocabulary in C++ and Loom IR. `loom::inline`
requires expansion at the current IR stage, while `loom::noinline` requires a
real callable boundary. A target that cannot represent an authored retained
boundary diagnoses `noinline` instead of silently discarding it. The ordinary
C++ `inline` keyword retains its language linkage meaning and does not imply
Loom's placement policy.

`loom::hot` and `loom::cold` carry execution-temperature hints independently
of that binding decision. A hot function may spend more code size to remove
call overhead; a cold function retains its boundary unless another explicit or
target requirement forces expansion. Each policy pair is mutually exclusive:

```cpp
[[loom::inline, loom::hot]] unsigned clamp_lane(unsigned value) {
  return value < 64u ? value : 63u;
}

[[loom::noinline, loom::cold]] unsigned report_invalid_lane(unsigned value) {
  return value;
}
```

On a lambda the same attributes go after the capture list and before the
parameters. For a generic lambda with explicit template parameters they go
after the template parameter list. They govern the closure's call operator at
each call site, including calls through a function template.

```cpp
auto update = [scale] [[loom::inline]] (float value) { return value * scale; };
auto rare = []<class T> [[loom::noinline, loom::cold]] (T value) { return value + T{1}; };
```

The `LOOM_INLINE` facade macro combines `[[loom::inline]]` with the ordinary
C++ `inline` keyword for header helpers. Direct attributes remain available
when linkage and placement need separate control.

For a large helper called from several places, `loom::noinline` preserves a
callable boundary instead of copying its loops into every caller:

```cpp
[[loom::noinline]] static float advance(float value, unsigned count) {
  for (unsigned iteration = 0; iteration < count; ++iteration) {
    value = value * 1.001f + 0.5f;
  }
  return value;
}

float integrate(float value, const int* counts) {
  value = advance(value, counts[0]);
  return advance(value, counts[1]);
}
```

Unannotated helpers participate in the shared size budget, including on AMDGPU
and AIE2P cores. Large or frequently called helpers can remain shared without
annotations. The compiler keeps those decisions compatible with the target:
oversized physical argument lists and unsupported helper storage force
expansion. `loom::noinline` instead diagnoses an incompatible boundary.

Stable kernel coordinates and dimensions also work inside ordinary helpers:

```cpp
#include <loomcxx/kernel.h>

[[loom::noinline]] static unsigned position(unsigned bias) {
  return bias + static_cast<unsigned>(loom::kernel::workitem::id.x);
}

[[loom::kernel, loom::workgroup_size(64, 1, 1), loom::workgroup_count(1, 1, 1)]]
void shifted(unsigned* output, unsigned bias) {
  output[loom::kernel::workitem::id.x] = position(bias);
}
```

The shared compiler passes the workitem ID as an ordinary argument to
`position`, preserving a callable body without adding an argument to `shifted`.
Wrappers forward the same value, and independent workers supply their own
coordinates. Known launch dimensions can specialize away. Public host entries,
fixed native signatures, and launch-configuration regions diagnose a missing
invocation rather than inventing a runtime context. Active masks, votes,
shuffles, and barriers retain their participation and placement requirements.

SPIR-V retains ordinary scalar and static-vector helpers, including nested
calls. Buffer/view signatures and helpers that may create storage still expand
so storage planning sees their accesses in the caller. Cooperative-matrix
fragments must stay within one callable body: Loom template expansion and
`[[loom::inline]]` helpers preserve their matrix roles and shapes. A fragment
crossing a remaining call or return produces a diagnostic instead of being
treated as an ordinary vector argument or result.

AMDGPU and AIE2P native helpers may contain loops and branches, but must be
leaves after inlining. In a chain `kernel → outer → inner`, the compiler can
expand `outer` and retain `inner`, or expand `inner` and retain `outer`.
`loom::noinline` on `outer` selects the second choice; another `loom::noinline`
on `inner` makes that graph invalid. No subordinate annotation is needed for
ordinary helpers. AIE2P array construction and configuration still expand
calls where realization needs their effects in the enclosing program.

The shared inlining budgets apply where the selected target permits optional
inlining. They do not override a target's required expansion or an authored
`loom::inline` / `loom::noinline` contract. The
[function guide](../../../../docs/src/guide/functions-and-control.md#function-modifiers-state-contracts)
describes those budgets and custom pass options.

## Translation-unit and runtime imports

A called namespace-scope prototype becomes an ordinary High `func.decl` when
the translation unit does not provide its definition. This is the C++ surface
for Loom's existing module boundary: compile each `.cxx` file to `.loombc`, then
let `loom-link` resolve declarations against definitions from the other input
modules.

For example, a provider can export an exact Loom identity:

```cpp
[[loom::symbol("library.adjust")]]
unsigned adjust(unsigned value) { return value * 3u + 1u; }
```

A separately imported consumer uses an ordinary C++ declaration and call:

```cpp
[[loom::symbol("library.adjust")]] unsigned adjust(unsigned value);

unsigned apply_adjustment(unsigned value) {
  return adjust(value);
}
```

The consumer contains `func.call @library.adjust` and
`func.decl @library.adjust`; linking replaces the declaration with the provider
definition. Non-overloaded external names derive from their qualified C++ names.
Overloads, operators and template specializations need `loom::symbol` because a
stable cross-module identity cannot depend on reachability or declaration order.

An ordinary function can own an explicit execution target just like a kernel or
template provider. The target object uses the registered dialect schema, and the
function attribute projects directly to `func.def target(...)`:

```cpp
#include <loomcxx/buffer.h>
#include <loomcxx/target/aie2p.h>

constexpr loom::aie2p::target core{.kind = "core"};

[[loom::target(core)]] void multiply_record(loom::type::buffer<const int> lhs, loom::type::buffer<const int> rhs, loom::type::buffer<int> output) {
  // Core program body.
}
```

A separately imported caller repeats `[[loom::target(core)]]` on its bodyless
declaration when that target is part of the callable contract. The resulting
`func.decl target(@core)` links against the definition with the ordinary Loom
function-contract checks; conflicting source redeclarations diagnose during
import. Targetless reached helpers inherit the caller's selected target through
the normal callable graph.

This is the explicit partitioning boundary for mixed host and device libraries.
One C++ translation unit still has one preprocessed language and data model.
Sources requiring different host and device data models import separately, then
link as ordinary `.loombc` modules. The importer does not infer a partition or
introduce an offload driver.

Namespace-scope immutable object storage uses the same module boundary. A
header can declare externally supplied data and define an inline table:

```cpp
namespace coefficients {
inline constexpr unsigned bias[2] = {3, 5};
extern const unsigned weights[2];
}
```

One translation unit supplies the strong definition:

```cpp
#include "coefficients.h"

namespace coefficients {
extern const unsigned weights[2] = {10, 20};
}
```

Another translation unit reads both objects through ordinary C++ indexing:

```cpp
#include "coefficients.h"

unsigned coefficient(unsigned index) {
  const unsigned lane = index & 1u;
  return coefficients::weights[lane] + coefficients::bias[lane];
}
```

The consumer emits `global.rodata.decl @coefficients.weights`; the provider
emits `global.rodata.def public @coefficients.weights`. Every translation unit
that reaches `bias` emits an equivalent
`global.rodata.def public linkonce @coefficients.bias`, and the Loom linker
coalesces those definitions. Internal-linkage `static const` and ordinary
namespace `constexpr` objects remain private to their source module.

Strong external definitions are published even when no function in their own
translation unit reads them. Declarations, inline definitions and private
definitions remain lazy and appear only when reached. As in C++, matching
external declarations and definitions are an ODR promise from the source;
read-only data symbols do not add a second type system or compare inline
payload bodies while linking. Linkable object template specializations remain
unsupported because their readable source name does not identify a concrete
specialization.

Function-local `static constexpr` and constant-initialized `static const`
objects use the same immutable storage:

```cpp
template <unsigned Bias>
unsigned coefficient(unsigned index) {
  alignas(64) static constexpr unsigned table[4] = {
      Bias, Bias + 1, Bias + 2, Bias + 3};
  return table[index & 3u];
}
```

Each specialization owns one table, with no per-call allocation or copying.
Matching inline/template definitions share their local objects across linked
modules. Internal functions and specializations on translation-unit-local
objects keep their storage private. Separate lexical scopes retain separate
objects even when their declarations use the same name. Folded scalar constants
and unused tables do not emit storage.

Local static storage must be nonvolatile, deeply const, constant-initialized,
and trivially copyable. Thread-local storage, dynamic initialization,
destructor registration, and embedded object addresses are rejected; a static
immutable object also cannot have workgroup scope.

Character arrays initialized by narrow or `u8` string literals retain readable
UTF-8 payloads when their bytes form valid UTF-8:

```cpp
extern const char message[] = "ready";
```

```loom
global.rodata.def public @message = utf8("ready\u0000")
```

The payload includes the C++ terminator, embedded NULs, and any zero padding
from a larger declared array. Numeric escapes can produce non-UTF-8 bytes even
inside a `u8` literal; those objects use `bytes("hex")`. Wide, UTF-16, and UTF-32
arrays also retain their source ABI object bytes in the raw form.

`loom::import` binds a bodyless function to a runtime module or service instead
of another Loom definition. The first string names the service. An optional
second string names its external function; omitting it reuses the local Loom
symbol name.

```cpp
#include <loomcxx/index.h>

class [[loom::type("hal.buffer")]] Buffer {};

[[loom::import("hal", "buffer.length")]]
loom::type::index length(Buffer buffer);

[[loom::import("trace")]] void consume_length(loom::type::index value);

loom::type::index inspect(Buffer buffer) {
  auto value = length(buffer);
  consume_length(value);
  return value;
}
```

This imports through the same typed call path:

```loom
func.def public @inspect(%buffer: hal.buffer) -> (index) {
  %value = func.call @length(%buffer) : (hal.buffer) -> (index)
  func.call @consume_length(%value) : (index)
  func.return %value : index
}

func.decl import("hal", "buffer.length") @length(%buffer: hal.buffer) -> (index)
func.decl import("trace") @consume_length(%value: index)
```

The C++ importer does not know what `hal`, `trace` or any other service means.
It preserves generic function import metadata, scalar and opaque dialect types,
flattened records, and dependent view shapes. Linking and target lowering own
resolution and the physical ABI. Import annotations require nonempty string
literals on bodyless functions with external linkage; conflicting
redeclarations diagnose during source admission.

## Kernel record values

Kernel parameters can group values in records and by-value lambda captures. A
record is decomposed into ordinary kernel arguments in base/member order; fixed
arrays contribute their elements in order, and empty subobjects contribute no
arguments. The kernel body receives an SSA record, so reading members does not
allocate or load an object from memory.

```cpp
#include <loomcxx/kernel.h>

struct Saxpy {
  float scale;
  const float* input;
  float* output;
  void operator()(unsigned i) const { output[i] += scale * input[i]; }
};

[[loom::kernel, loom::workgroup_count(1, 1, 1), loom::workgroup_size(64, 1, 1)]]
void saxpy(unsigned count, Saxpy body) {
  unsigned i = static_cast<unsigned>(loom::kernel::workitem::id.x);
  if (i < count) body(i);
}
```

The launch signature is `(count: i32, body_scale: f32, body_input: buffer,
body_output: buffer)`. Each resource remains an explicit buffer argument. Each
pointer's signed `index` displacement starts at zero relative to the supplied
buffer origin, just as for a direct pointer parameter. An external custom-dispatch
caller can supply interior native addresses; backward indexing within their
allocation retains signed arithmetic. Native argument offsets come from the
compiled executable's reflection, not the host layout of `Saxpy`. That caller
owns resource accessibility and lifetime through completion.

Source launches through `loom::kernel::launch`, `loom::check::launch`, and check
actions accept records containing scalars, static vectors, `index`/`offset`
values, and typed buffers. For example, a command program can capture its input
binding and a scalar in a closure:

```cpp
#include <loomcxx/command.h>
#include <loomcxx/kernel.h>
#include <loomcxx/view.h>

using Input = loom::type::buffer<const float>;
using Output = loom::type::buffer<float>;

template <class F>
[[loom::kernel, loom::workgroup_count(1, 1, 1), loom::workgroup_size(1, 1, 1)]]
void apply(Output output, F body) { body(output); }

[[loom::command_program]]
void scale(float factor, [[loom::launch]] Input input, Output output) {
  auto body = [input, factor](Output output) {
    auto source = loom::buffer::view<1>(input, {});
    auto target = loom::buffer::view<1>(output, {});
    loom::view::store(loom::view::load(source, 0) * factor, target, 0);
  };
  loom::kernel::launch<apply<decltype(body)>>(output, body);
}
```

The launch passes `(output: buffer, body_input: buffer, body_factor: f32)`.
Source launches require typed buffer members instead of native pointer members.
External callers can supply the flattened arguments through ordinary buffer
bindings or the explicit custom-dispatch ABI. Record argument types must match
their kernel parameters. Reference members, by-reference captures, and dependent
shaped members diagnose at the kernel boundary. Passing a record by value does
not enable loads of pointer-bearing objects from memory.

This is a value boundary: unions, bitfields, virtual bases, and polymorphic
objects have no admitted record-value representation. Views and encoding handles
also cannot cross this kernel argument boundary, even with static shapes;
construct them inside the kernel from explicit buffer and scalar arguments.
A local or by-value record can supply an address for a numeric member even
when another field is a pointer. For example, a helper can borrow the bounds
array and the enclosing record in the same call:

```cpp
struct View { float* data; int lo[3]; };

static int update(const int* bounds, View& view) {
  view.lo[1] += 7;
  return bounds[1];  // Reads the updated coordinate.
}
int adjust(View view) { return update(view.lo, view); }
```

The importer gives the borrowed array one address. The sibling `data` field
keeps its buffer identity and signed displacement. Copying the record copies
its coordinates. Assigning to the record updates the coordinates seen through
a pointer taken before the assignment. Inlining and private-storage promotion
can eliminate the array storage when the pointer stays within the function.
Binding a returned record to `const auto&` or `auto&&` extends the same member
storage through the reference's scope. A destructor that reads the coordinates
observes writes made through the borrowed pointer.
Passing `first(make_view().lo)` directly keeps that array addressable until
the end of the full expression. Two calls to `make_view()` in the same
expression give their arrays distinct addresses.

Export emits the explicit leaf signature as ordinary C++ parameters. The
grouping into the original record or lambda is not required to reimport the
program, and vector fields retain their vector types.

## Kernel pointer contracts

Kernel pointer parameters can state the byte alignment supplied by their caller:

```cpp
using Words = unsigned __attribute__((vector_size(64)));

[[loom::kernel, loom::workgroup_size(1, 1, 1), loom::workgroup_count(1, 1, 1)]]
void copy_block([[loom::assume_aligned(64)]] const unsigned* input,
                [[loom::assume_aligned(64)]] unsigned* output) {
  *reinterpret_cast<Words*>(output) =
      *reinterpret_cast<const Words*>(input + 16);
}
```

The annotation promises alignment of the incoming pointer's address. Its
argument is a positive power-of-two integer constant, and the attribute goes
before the parameter type. Consistent declarations may repeat the contract;
the definition inherits it even when parameter names differ. The importer
emits `buffer.assume.alignment` at kernel entry, where the pointer has zero
byte offset into its buffer binding.

The sixteen-word displacement above preserves 64-byte alignment. Advancing one
word instead guarantees only four-byte alignment, and assigning a different
pointer to the parameter does not transfer the entry promise to that value.
The annotation performs no allocation, realignment, or runtime check. Its
guarantee must match the caller's buffers; the
[memory guide](../../../../docs/src/guide/buffers-views-memory.md#aligned-bases-enable-wide-transfers)
shows the corresponding High IR contract.

Ordinary helper pointers carry an additional byte origin. Their parameter
annotations currently diagnose because alignment of the combined address
requires an origin-aware contract; strengthening the backing buffer alone would
be incorrect for an aligned interior pointer.

Kernel pointers can also mark their incoming buffer roots as mutually
non-overlapping with `[[loom::noalias]]`:

```cpp
#include <loomcxx/kernel.h>

[[loom::kernel, loom::workgroup_size(256, 1, 1),
  loom::workgroup_count(3, 64, 1)]]
void gather_rows([[loom::noalias]] const float* weights,
                 [[loom::noalias]] const unsigned* row_ids,
                 [[loom::noalias]] float* output) {
  unsigned row = loom::kernel::workgroup::id.y;
  unsigned column =
      loom::kernel::workgroup::id.x * 256u + loom::kernel::workitem::id.x;
  unsigned source_row = row_ids[row];
  loom::assume(source_row < 65536u);
  output[row * 768u + column] = weights[source_row * 768u + column];
}
```

Each marked parameter produces `buffer.assume.noalias` at kernel entry. Distinct
marked roots promise disjoint storage; unmarked parameters can still alias
them. Aliases and interior pointers derived from a root retain its identity.
Reassigning a parameter does not attach the entry promise to its replacement.
This enables existing memory-dependence analysis and, when the address and
memory-stability facts permit it, uniform loads such as the row-ID read above.

The attribute has no arguments and composes with alignment, for example
`[[loom::noalias, loom::assume_aligned(64)]] const float* input`. It introduces
no runtime check, allocation, alignment or nonnull guarantee. Declarations and
definitions reconcile contracts by parameter position, including concrete
kernel template instances.

This is Loom's buffer-root contract. C `restrict` and C++ `__restrict__` describe
accesses during a lexical scope and can permit two read-only pointers to share
storage. Restricted pointer and reference parameters, and a restricted `this`
pointer, introduce an invocation-scoped `buffer.restrict.begin` domain. Derived
paths retain their association; returned paths leave that domain through
`buffer.restrict.end`. These contracts also apply to ordinary helper calls.

Restrict-qualified pointers in fields, local bindings, and immutable globals
retain their ordinary source representation. They do not introduce additional
alias promises. For example, this array-view value can be copied, captured, or
passed to a helper:

```cpp
struct View { double* __restrict__ data; long stride; };
double load(View view, long index) { return view.data[index * view.stride]; }
```

The field qualifier does not create independent noalias roots for each copy.
Direct restricted parameters keep their invocation scope even when a value
derived from one is placed in such a record. Applying `loom::noalias` to ordinary
helper parameters diagnoses; use `restrict` for an invocation-scoped promise.
Initializing a restrict-qualified reference local, field, or global diagnoses:
the frontend does not yet preserve its alias binding. Ordinary references and
restricted reference parameters retain their supported behavior.

## Named configuration values

An attributed `extern const` scalar declares a Loom specialization input:

```cpp
[[loom::config("tuning.factor")]] extern const unsigned factor;

unsigned scale(unsigned value) { return value * factor; }
```

The declaration imports as `config.decl @tuning.factor : i32`, and each read
becomes `config.get @tuning.factor : i32`. Unresolved reads survive ordinary
cleanup and bytecode serialization. Import once, then specialize fresh copies
of that module with different settings through the existing Loom config API
or command-line inputs. `loom-test` and `loom-benchmark` both apply
`--config=tuning.factor=5` when compiling called functions as well as kernels.

Config values work in ordinary arithmetic, branches, loop bounds and scheduling
attributes. Native index configs keep shape and schedule values in Loom's index
domain without integer widening or `index.cast` noise:

```cpp
#include <loomcxx/index.h>

[[loom::config("tuning.unroll")]] extern const loom::type::index unroll;
[[loom::config("tuning.depth")]] extern const loom::type::index depth;

unsigned sum(const unsigned* input, unsigned count) {
  unsigned total = 0;
  [[loom::unroll(unroll), loom::pipeline(depth)]]
  for (unsigned index = 0; index < count; ++index) {
    total += input[index];
  }
  return total;
}
```

These declarations become `config.decl ... : index`, and the resulting
`config.get` values feed `scf.for` scheduling operands directly. Predicate
arguments on an index config accept ordinary integral or enum constants.

An attributed constant definition supplies an exact value:

```cpp
[[loom::config("tuning.factor")]] const unsigned factor = 5;
```

This imports as `config.def @tuning.factor = 5 : i32`. A provider translation
unit can contain only definitions, with no functions. Embedders import it with
`loomc_module_import_cxx` and pass the resulting module as
`loomc_compile_options_t::config_module`; that provider is borrowed and remains
immutable. `loom-link --mode=merge` also combines declarations and definitions.
Supplying a provider as an ordinary rooted-link library does not bind configs.

A source definition fixes that setting throughout its translation unit,
including earlier reads and other source names using the same key. It can also
participate in C++ constant evaluation. The initializer is an exact definition,
not an overridable default: derived constants may already be folded during
parsing. Reusable kernels include declaration-only headers and receive their
config definitions at Loom compilation. Each specialization starts from the
unresolved module again.

Bindings require a leading `[[loom::config("key")]]` attribute on every
declaration and definition, including redeclarations. Keys are explicit,
nonempty Loom symbol spellings without `@`. Different source names with the same
key share one binding; their source types and any exact definitions must agree.
Boolean, integer, floating-point and enum scalars retain their source
representations; `loom::type::index` retains the native index representation.
An exact index definition uses explicit constant construction, such as
`const loom::type::index tile{64}`. Mutable, volatile, thread-local, local,
member, pointer and aggregate bindings produce source diagnostics. Configs are
values without addressable storage.

An unresolved setting is not a C++ constant expression. Template arguments,
`constexpr` initializers, `static_assert` and fixed type extents still require
source-known values; use source definitions and reimport when changing C++
types or template instantiations. Ordinary `if` remains available for Loom
specialization. `if constexpr` selects from source-known constants, including
template arguments and exact config definitions; unresolved config declarations
cannot select a C++ branch.

## Required compile-time specialization

A leading `[[loom::constexpr]]` attribute preserves the requirement that an
automatic `const` scalar become exact during Loom specialization:

```cpp
[[loom::config("tuning.tile")]] extern const unsigned tile;

unsigned tile_width() {
  [[loom::constexpr]] const unsigned width = tile + 1u;
  return width;
}
```

The local imports as an ordinary named SSA value behind a compile-time query:

```loom
%tile = config.get @tuning.tile : i32
%c1 = scalar.constant 1 : i32
%sum = scalar.addi %tile, %c1 : i32
%width = scalar.constexpr %sum : i32
```

Supplying `tuning.tile` makes configured canonicalization replace `%width` with
an ordinary constant. An unresolved query reaching target lowering produces a
source diagnostic at the attribute. This makes a scheduling, layout, storage,
or target-selection assumption explicit at its C or C++ binding without fixing
the value in the imported library.

C++ `constexpr` has a different boundary: the source frontend must resolve it
while checking template arguments, types, `static_assert`, and `if constexpr`.
`[[loom::constexpr]]` accepts unresolved Loom values and records when the Loom
compiler must finish specialization. Ordinary `const` locals carry no such
requirement.

Boolean, integer, floating-point, enum, and Loom index bindings use their native
scalar or address-domain query. The attribute also applies to
condition declarations; `while` and general `for` loops preserve it each time
they recreate the decision value. The declaration must have automatic storage,
remain non-volatile and non-addressable, and place the attribute before the
declaration specifiers. Pointer, vector, array, and record bindings are not
scalar specialization contracts. No facade header is required.

## Compile-time branches

`if constexpr (expression)` imports only the source-selected arm. Template
specializations can choose different operations, helper calls, and return types
without emitting a runtime condition. A discarded arm contributes no writes,
returns or continues to Loom control analysis, so it cannot prevent a counted
loop from retaining its schedule.

```cpp
template <bool Filter>
unsigned sum(unsigned count) {
  unsigned total = 0;
  [[loom::unroll(2)]]
  for (unsigned index = 0; index < count; ++index) {
    if constexpr (Filter) {
      if (index & 1u) continue;
    }
    total += index;
  }
  return total;
}
```

`sum<false>` imports as an unconditional scheduled loop. `sum<true>` retains
the per-iteration filter. CXX performs required-constant checking when parsing
or instantiating the source, and the importer consumes that selection directly.
A nonconstant condition produces a source diagnostic, including an
instantiation location when the failure occurs in a template.

Both ordinary `if` and `if constexpr` support an initializer before the
semicolon. It executes once before the selected path, including when a false
constexpr condition has no `else`:

```cpp
if (unsigned original = value++; selected) return value + original;
if constexpr (++visits; false) { /* Discarded. */ }
```

The condition itself can declare its scalar decision variable. Its name remains
available in both arms; `if constexpr` requires the variable read to be a
constant expression:

```cpp
if (unsigned remaining = count - offset) return remaining;
if constexpr (const unsigned width = 4) return width;
```

`while` and `for` also admit scalar decision declarations. Each check creates
a new value, including the final false check. The body and the `for` increment
can read or update it:

```cpp
unsigned total = 0;
for (unsigned remaining = count; unsigned chunk = remaining;
     remaining -= chunk) {
  if (chunk > 4) chunk = 4;
  total += chunk;
}
```

These loops lower to `scf.while` with named decision values. Initializers run
in the preheader and after each body/increment, preserving side effects and
`continue` sequencing.

Discarded template arms are not instantiated. Outside templates, both arms
remain subject to C++ source checking even though only one is imported.

## Host and device branches

Single-source code that a host compiler also builds branches on
`loom::target::is_device()` from `<loomcxx/target.h>`. The host compiler sees
a definition whose run-time value is `false` and emits only the host arm. The
importer folds every call to a function annotated `[[loom::is_device]]` to
`true`. When an ordinary `if` condition is then constant, the importer selects
its arm exactly as it selects an `if constexpr` arm: the discarded arm is
neither analyzed nor translated, so it may hold host-only code such as I/O,
variadic calls or host runtime APIs.

```cpp
#include <loomcxx/target.h>

float scale(float value) {
  if (loom::target::is_device()) {
    return value * 2.0f;
  } else {
    std::printf("host\n");
    return value;
  }
}
```

Negation and the built-in `&&`, `||` and `?:` operators fold with C++
short-circuit rules, so `!is_device()` selects the other arm and
`is_device() || runtime()` never evaluates `runtime()`. A condition that keeps
a run-time operand imports both arms. Other uses of the call import as the
constant `true`.

The call is not a constant expression. A unit is analyzed once, for the host,
so `if constexpr`, a template argument, `static_assert` or a constexpr variable
could only hold the host value in device code too. Using the query there,
directly or through a constexpr function, is a compile error.

## Kernels launched from host code

An offload driver that compiles one translation unit for both host and device
names the kernels host code launches with a variable template of its own,
annotated `[[loom::kernel_ref]]`:

```cpp
namespace my_runtime {
struct launch_info;  // The driver's own launch record.
template <auto Kernel>
[[loom::kernel_ref]] extern const launch_info kernel_ref;
}  // namespace my_runtime

// Host code odr-uses the specialization of the kernel it launches.
const my_runtime::launch_info* info = &my_runtime::kernel_ref<&my_kernel>;
```

The host compile only references each specialization's linkage name. The
driver reads those names from the host module it generated and passes them as
the import's kernel_ref roots (`loomc_cxx_import_options_t::kernel_refs`). The
importer resolves each name to the specialization that semantic analysis
instantiated and exports exactly the kernels named by their leading template
argument; it reads no host body and nothing of the variable's type, which the
driver defines. A name that is not a specialization of an annotated template
naming a kernel is rejected. Ordinary source roots may accompany kernel_ref
roots; the import exports both.

After an import of a parsed unit, `loom::cxx_import::unit_kernel_launches()`
reports for each root what only the importer knows: the kernel's export name,
its exact workgroup size, and how its arguments flatten from the host
parameter objects (one leaf per kernel argument, with its parameter, kind, and
byte offset and size in the host object; a host subobject that flattens to
several arguments gives one leaf per argument, each naming it). The native
argument layout comes from target lowering and is reported by the compiled
artifact's manifest, so a driver combines the two to pack kernel arguments.
A kernel named by a kernel_ref root exports under its explicit `loom::symbol`
name or, since such kernels are usually template specializations or lambdas,
its Itanium symbol; drivers take the name from the report rather than
recomputing it.

## Borrowed storage domains

The `loom::buffer::assume` functions `noalias(source)`,
`alignment<Bytes>(source)`, and `memory_space<Space>(source)` mirror the
`buffer.assume.*` IR family.

`loom::buffer::assume::alignment<Bytes>(source)` describes the base of a
borrowed buffer or a zero-origin pointer. To describe a slice, use
`loom::view::assume::alignment<16>(slice)`. This promises that the slice
starts at a 16-byte boundary. Further indexing may weaken that guarantee.
For a record view, each physical column must satisfy the promise. The result
retains the original shape, encoding, and qualifiers.

`loom::buffer::assume::memory_space<Space>(source)` publishes an existing
storage-domain contract to Loom. It accepts a pointer or `loom::type::buffer<T>`
and returns the same source type, preserving element qualifiers, storage
identity, and pointer byte origin. The operation neither allocates nor copies
storage. All `loom::memory_space` values are admitted: `global`, `workgroup`,
`private_`, `constant`, `host`, `descriptor`, and `generic`. Target lowering
determines which domains are legal for the program.

```cpp
#include <loomcxx/buffer.h>

unsigned read_immutable(const unsigned* input, unsigned index) {
  // The caller keeps this input immutable through completion of every access.
  auto* values = loom::buffer::assume::memory_space<loom::memory_space::constant>(input);
  return values[index];
}
```

The `constant` promise applies to the storage, including other aliases, rather
than merely preventing writes through this C++ pointer. This lets target
lowering keep immutable input reads separate from synchronized mutable
publication buffers. Conflicting known storage domains are rejected. The
promise preserves the original extent, alignment, and nullability facts; it
does not establish any of them independently.

`noalias(source)` and `alignment<Bytes>(source)` also accept pointers or typed
buffers and return the same source type. A typed buffer is already a zero-origin
root. A pointer alignment promise therefore requires the pointer to retain its
root origin; applying it after pointer arithmetic is rejected instead of
overstating the root's alignment.

## Typed views and layouts

`<loomcxx/view.h>` exposes Loom views without hiding their shape and encoding
behind a pointer intrinsic. `view<shape<...>, element, encoding>` follows the
same left-to-right order as a Loom IR shaped type. Ranks one through fifteen
are supported. Static extents remain template arguments;
`loom::type::dynamic` marks each extent supplied when the view is formed.
Encoding types name the role and rank of the transported encoding value.
Layout values live in the matching `loom::encoding` namespace and can be dense
or use runtime element strides.

```cpp
#include <loomcxx/view.h>

namespace loomt = loom::type;
using layout2 =
    loomt::encoding<loom::encoding::role::layout, 2>;
using rows32 = loomt::view<loomt::shape<loomt::dynamic, 32>, const float,
                           layout2>;

rows32 suffix(rows32 source, unsigned first, unsigned remaining) {
  return loom::view::subview(source, {first, 0}, {remaining});
}

void copy_element(const float* input, float* output, unsigned rows,
                  unsigned input_stride, unsigned row, unsigned column) {
  auto input_layout = loom::encoding::layout::strided(input_stride, 1u);
  auto output_layout = loom::encoding::layout::dense<2>();
  auto source = loom::buffer::view<loomt::dynamic, 32>(
      input, {rows}, input_layout);
  auto destination = loom::buffer::view<loomt::dynamic, 32>(
      output, {rows}, output_layout);
  auto tail = suffix(source, row, rows - row);
  loom::view::store(loom::view::load(tail, 0, column), destination, row,
                    column);
}
```

Omitting the encoding type denotes an ordinary unencoded view; it does not
infer a dense layout. `loom::buffer::view(data, dimensions)` forms that plain
view, while passing a layout or storage value forms a view carrying the
matching encoding type.

The deduced `subview` overload retains the source's static/dynamic extent
pattern. An explicit `subview<loom::type::dynamic, 16>(...)` selects a different
result pattern while still deducing the element and source shape. Dimensions
are supplied in source-axis order, with no slot for an axis already fixed by
the type. A `view<shape<...>, const T>` supports loads; ordinary C++ template
deduction rejects attempts to store through it.

The facade types have real, trivially copyable C++ object representations, so
copies, overload resolution, `sizeof`, and data-model-dependent layout remain
source-language facts. Import projects each value into the facts Loom needs:
dynamic extents, one first-class layout, and the dependent view. Calls and
structured branches reserve all destination identities before constructing the
dependent view type. A helper returning `rows32` therefore has the shape:

```loom
func.def @suffix(...) -> (%dim0: index, %layout: encoding<layout>,
                          view<[%dim0]x32xf32, %layout>)
```

Every call result and control-flow join names its own extent and layout instead
of retaining references to values inside the callee or one incoming branch.

Record elements use the same view operations. A view of records projects to
one primitive view per field, with one shared set of extents. Nested records
and fixed arrays follow ordinary value field order. For example:

```cpp
#include <loomcxx/object.h>
#include <loomcxx/view.h>

struct [[loom::import("resources", "buffer")]] Buffer;
struct Binding {
  loom::ptr<Buffer> buffer;
  unsigned long long offset;
  unsigned long long length;
};
using Bindings = loom::type::view<
    loom::type::shape<loom::type::dynamic>, Binding>;

[[loom::import("resources", "consume")]]
void consume([[loom::access("read")]] Bindings bindings);
```

The imported declaration carries the count once:

```loom
type.decl import("resources", "buffer") @Buffer
func.decl import("resources", "consume") @consume(
    %count: index,
    %buffers: view<[%count]xptr<@Buffer>> {access = read},
    %offsets: view<[%count]xi64> {access = read},
    %lengths: view<[%count]xi64> {access = read})
```

`view::alloca<view<shape<4>, Binding>>()` reserves the three columns through
ordinary view allocations. `view::store(Binding{buffer, offset, length}, rows,
index)` writes one element of each column; `view::load` reconstructs that
record. `view::subview` slices all columns with the same origin and extents,
without copying rows. A field's const and volatile qualifiers govern its
accesses, and an encoded view carries a separate encoding for each column.

These views describe separate columns. `buffer::view` and `view::bitcast`
cannot reinterpret a C++ array of records as column storage. Operations on one
primitive stream, such as vector loads or asynchronous memory transfers, also
require a primitive-element view. Borrowed view lifetime and access contracts
apply independently to each projected column.

Compile-time policies can choose the shape type itself:

```cpp
template <bool Strided>
auto make_view(const float* input) {
  if constexpr (Strided) {
    auto layout = loom::encoding::layout::strided(11u, 1u);
    return loom::buffer::view<loomt::dynamic, 8>(input, {3}, layout);
  } else {
    auto layout = loom::encoding::layout::dense<2>();
    return loom::buffer::view<3, 8>(input, {}, layout);
  }
}

template <class View>
float read_view(View source) {
  return loom::view::load(source, 2, 3);
}
```

`make_view<false>` returns a statically shaped `3x8` view with a dense layout;
`make_view<true>` returns a dynamic-row view with an explicit row stride. Each
specialization deduces its own return type. The generic reader accepts either
type, and Loom retains the shape and layout facts through the helper calls.

Physical storage uses the same view type with an explicit storage encoding
type. The actual encoding remains an ordinary SSA value composed from a layout
and schema; only its semantic role and rank are part of the C++ type. This
keeps helper signatures precise without trying to put a runtime value in a
template argument:

```cpp
#include <loomcxx/encoding.h>
#include <loomcxx/numeric.h>

using Weight = loom::type::float8_e4m3fn_t;
using Storage3 =
    loom::type::encoding<loom::encoding::role::storage, 3>;
using Weights = loom::type::view<
    loom::type::shape<loom::type::dynamic, loom::type::dynamic, 16>,
    const Weight, Storage3>;

Weights weights(const Weight* data, unsigned rows, unsigned tiles) {
  auto layout = loom::encoding::layout::dense<3>();
  auto schema = loom::encoding::define<loom::encoding::f8e4m3fn{
      .payload_elements = 16, .scale_group_elements = 16}>();
  auto storage = loom::encoding::define(layout, schema);
  return loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 16>(
      data, {rows, tiles}, storage);
}
```

The result imports as a
`view<[%rows]x[%tiles]x16xf8E4M3, %storage>`. Layout and storage encodings carry
the view rank. Schema and numeric-transform encodings have rank zero. A view
accepts only layout or storage because either must own its address mapping;
runtime scales, zero points and codebooks stay explicit operands of the decode
or matrix operation that consumes them.

## Explicit shape assertions

A helper that consumes a fixed packet can be called from shape-parameterized
code with an explicit assertion at the boundary:

```cpp
#include <loomcxx/vector.h>

using Packet = unsigned __attribute__((ext_vector_type(4)));
using Values = loom::type::vector<
    loom::type::shape<loom::type::dynamic>, unsigned>;

[[loom::inline]] unsigned sum_packet(Packet packet) {
  return packet[0] + packet[1] + packet[2] + packet[3];
}

// The caller guarantees that values contains exactly four lanes.
[[loom::inline]] unsigned sum_four(Values values) {
  return sum_packet(loom::vector::refine<Packet>(values));
}

[[loom::inline]] Values expose_packet(Packet packet, loom::type::index width) {
  return loom::vector::refine<Values>(packet, {width});
}
```

`refine<Result>` asserts a different shape description of the same value. It
preserves rank and the exact source element type; it does not change element
bits, reorder lanes, allocate storage, or insert a runtime check. Contradictory
static extents diagnose. A dynamic assertion is the caller's responsibility:
`sum_four` requires four lanes, and `expose_packet` requires `width == 4`.
An incorrect assertion makes the program invalid. Ordinary function calls
continue to require exact types; facts do not insert these assertions implicitly.

A dependent result supplies one `loom::type::index` per dynamic axis, in axis
order, with no entry for a static axis. Native rank-one vectors and rank-generic
semantic vectors can cross this boundary. Explicitly refining a dependent vector
to a static grid also permits the existing `loom::vector::bitcast<Result>` when
its source and result have equal total bit counts. Bitcasting remains a separate
operation with a separate representation contract.

Views expose the same assertion through `loom::view::refine<Result>`:

```cpp
using Layout = loom::type::encoding<loom::encoding::role::layout, 2>;
using Rows = loom::type::view<
    loom::type::shape<loom::type::dynamic, 32>, const float, Layout>;
using Block = loom::type::view<loom::type::shape<4, 32>, const float, Layout>;

Block four_rows(Rows source) {
  return loom::view::refine<Block>(source);
}
```

This preserves the borrowed allocation, byte origin, access qualifiers, and the
encoding already carried by `source`. An explicit final encoding argument
asserts a replacement encoding identity; it never repacks storage. An unencoded
result asserts the ordinary unencoded representation. Every asserted shape and
mapping must describe the same elements. Refinement cannot cast away `const`
or `volatile`.

`<loomcxx/pipeline.h>` exposes `loom::tile::refine<Result>` with the same explicit
dimensions and optional encoding argument for logical tiles. Layout/storage
encodings carry the tile rank; schema/transform encodings have rank zero.
Dependent vectors, views, and tiles keep their dimensions and attached encodings
through ordinary helpers and structured control flow. C++ export/reimport
preserves these explicit assertions and whole-value transport.

## Integer bit counts

`<loomcxx/scalar.h>` exposes `ctlzi`, `cttzi`, and `ctpopi` for non-boolean
integer types. These count leading zeros, trailing zeros, and set bits in the
source type's representation. The result keeps the input type; narrow operands
are not implicitly widened before counting. For zero input, the zero counts
return the type's bit width, and the population count returns zero.

```cpp
#include <loomcxx/scalar.h>

unsigned first_ready_lane(unsigned mask) {
  return loom::scalar::cttzi(mask);
}
```

This imports as `scalar.cttzi ... : i32`, using the same shared target lowering
as authored High. Signed values count representation bits. Floating-point math
permissions do not apply to these integer operations.

## Multiprecision integer arithmetic

The importer recognizes the Clang and GCC unsigned add-with-carry and
subtract-with-borrow builtin families:

```cpp
unsigned sum = __builtin_addc(lhs, rhs, carry_in, &carry_out);
unsigned difference = __builtin_subc(lhs, rhs, borrow_in, &borrow_out);
```

The `b`, `s`, unadorned, `l`, and `ll` suffixes select `unsigned char`,
`unsigned short`, `unsigned int`, `unsigned long`, and `unsigned long long`.
`unsigned long` follows the configured C++ data model, so the `l` forms use
i64 under LP64 and i32 under LLP64.

The carry or borrow input has the same full-width unsigned type as the other
operands; it is not restricted to zero or one. Loom preserves the builtin
contract by composing two `scalar.addcarryui` or `scalar.subborrowui`
operations and combining their flags. The result wraps to the source width,
and the output pointer receives zero or one in that same unsigned type. Each
argument is evaluated once before the arithmetic and output store.

## Integer atomics

`<loomcxx/atomic.h>` exposes scalar atomic observations and updates through typed
pointers and typed views. The kind, ordering, and scope use the same names as
High IR, with explicit template arguments. Pointer arithmetic and helper calls
preserve the original allocation and byte origin. View accesses retain their
rank, encoding, and logical coordinates directly.

```cpp
#include <loomcxx/atomic.h>
#include <loomcxx/kernel.h>

using loom::atomic::kind;
using loom::atomic::ordering;
using loom::atomic::scope;

[[loom::kernel, loom::workgroup_size(32, 1, 1),
  loom::workgroup_count(8, 1, 1)]]
void claim_slots(unsigned* counter, unsigned* slots) {
  // The caller initializes the counter to zero and provides 256 slots.
  unsigned ticket = loom::view::atomic::rmw<
      kind::addi, ordering::relaxed, scope::device>(1u, counter);
  slots[ticket] = 1;
}

unsigned replace(unsigned* pointer, unsigned expected, unsigned replacement) {
  return loom::view::atomic::cmpxchg<
      ordering::acq_rel, ordering::acquire, scope::device>(
      expected, replacement, pointer);
}
```

The atomic operations import directly as:

```loom
%cell = buffer.view %counter[%counter_byte_offset] : buffer -> view<1xi32>
%ticket = view.atomic.rmw<addi> %increment, %cell[0] {ordering = relaxed, scope = device} : i32, view<1xi32> -> i32
%old = view.atomic.cmpxchg %expected, %replacement, %cell[0] {failure_ordering = acquire, scope = device, success_ordering = acq_rel} : i32, view<1xi32> -> i32
```

An existing view is passed before one index per logical axis:

```cpp
auto counters = loom::buffer::view<4, 8>(
    storage, {}, loom::encoding::layout::dense<2>());
unsigned ticket = loom::view::atomic::rmw<
    kind::addi, ordering::relaxed, scope::device>(
    1u, counters, row, column);
```

This imports as one `view.atomic.rmw` on the original `view<4x8xi32>` instead
of projecting an interior pointer and rebuilding a one-element view.

`rmw<kind, ordering, scope>(value, storage, indices...)` returns the old memory
value. `reduce<kind, ordering, scope>(value, storage, indices...)` performs an
atomic update without a result. Pointer storage has no indices; view storage
has one per logical axis. Integer kinds include exchange, addition,
subtraction, bitwise AND/OR/XOR, and signed or unsigned minimum/maximum.
Minimum/maximum signedness
must agree with the source integer type; the High payload itself is signless.

`cmpxchg<success, failure, scope>(expected, replacement, storage, indices...)`
returns the old value on both success and failure. It writes exactly when the
old bits equal `expected`, without spurious failure or an output parameter.
Failure ordering cannot release or be stronger than success ordering. The
declaration binding validates this pair using the same contract as High IR.

`load<ordering, scope>(storage, indices...)` observes an object without changing
it; `store<ordering, scope>(value, storage, indices...)` publishes a value
without reading the old one. Loads accept relaxed, acquire, or sequentially
consistent ordering. Stores accept relaxed, release, or sequentially consistent
ordering.

```cpp
unsigned consume(const unsigned* ready, const unsigned* payload) {
  while (loom::view::atomic::load<ordering::relaxed, scope::system>(ready) == 0) {}
  loom::buffer::fence<ordering::acquire, scope::system>();
  return *payload;
}

void publish(unsigned* ready, unsigned* payload, unsigned value) {
  *payload = value;
  loom::view::atomic::store<ordering::release, scope::system>(1u, ready);
}
```

The caller supplies shared storage with the requested synchronization domain
and keeps the payload live and unchanged until the consumer finishes. The
consumer's load and fence become `view.atomic.load` and `buffer.fence`; using
an acquire load directly also orders the payload read. These operations work
in ordinary functions. A fence orders the executing thread's memory accesses;
it does not rendezvous with other invocations or complete asynchronous DMA.
Fence ordering is acquire, release, acquire-release, or sequentially consistent.

Pointers identify live, naturally aligned, non-boolean integer objects.
Loads accept const pointers, and updates require mutable storage. Volatile
pointers are accepted; every atomic load remains observable even when its
result is discarded. These bindings preserve the chosen scope; the target
diagnoses unsupported widths, memory spaces, and synchronization contracts.
Native support follows the corresponding High operation. The importer does not
choose cache policies, insert host locks, or replace observations with
read-modify-write operations.

GCC atomic builtins use the same High operations in C and C++ without a facade
header. The supported integer forms are `__atomic_load_n`, `__atomic_store_n`,
`__atomic_exchange_n`, `__atomic_compare_exchange_n`, and both
`__atomic_fetch_<op>` and `__atomic_<op>_fetch` for `add`, `sub`, `and`, `or`, and
`xor`. `__atomic_thread_fence` supplies a standalone fence. These calls preserve
system scope; the typed facade also offers explicit narrower scopes.

```c
unsigned reserve(unsigned* next, unsigned count) {
  return __atomic_fetch_add(next, count, __ATOMIC_RELAXED);
}

bool replace(unsigned* state, unsigned* expected, unsigned replacement) {
  return __atomic_compare_exchange_n(state, expected, replacement, false,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}
```

Fetch operations return either the observed value or the updated value computed
from it, without reloading storage. Signed integer atomic arithmetic wraps.
Compare-exchange returns success and writes the observed value to `*expected`
only on failure; success leaves expected storage untouched. All value arguments,
including `weak`, are evaluated once. High uses strong compare-exchange for
either weak value. The expected pointer uses ordinary addressable storage,
such as an incoming pointer or array element.

Ordering arguments must be pure integer constants; use the predefined
`__ATOMIC_*` values. `__ATOMIC_CONSUME` uses acquire semantics, and a relaxed
thread fence has no effect. Runtime orderings, target-specific modifier bits,
generic by-reference forms, NAND, and storage outside the non-boolean integer
subset diagnose at import. Native width, memory-space, and scope support follow
the corresponding High operation.

## Subgroup cooperation

`<loomcxx/kernel.h>` exposes subgroup topology, votes, broadcasts, and shuffles
as typed High operations. `loom::kernel::subgroup::{id,count,size,lane_id}()` return
unsigned coordinates. The execution width includes inactive lanes and can
exceed the number of invocations in a partial subgroup.

Votes observe the active invocations at the call.
`loom::kernel::subgroup::vote::{any,all}(predicate)` return booleans.
`loom::kernel::subgroup::vote::ballot(predicate)` returns a 64-bit mask, with
bit *i* identifying physical lane *i*; an explicit `unsigned` template argument
requests a 32-bit mask. `loom::kernel::subgroup::active_mask<Mask>()` uses the
same width contract without a predicate. The selected mask must cover the
target subgroup width.

Broadcasts preserve their scalar or explicit vector value type. A named source
lane must be active; the target determines its range and uniformity
requirements. `loom::kernel::subgroup::broadcast_first(value)` selects the
first active lane, including inside divergent control flow; that lane need not
be lane zero.

`shuffle_xor`, `shuffle_up`, `shuffle_down`, and `shuffle_index` preserve scalar
and explicit rank-one vector payloads, including their floating-point object
bits. Each takes a value, an unsigned lane selector or offset, and an unsigned
logical width, and returns `shuffle_result<T>{value, valid}`. The validity bit
reports whether the selected source is within the logical subgroup and
participated in the exchange. Callers consume `value` only when `valid` is true;
inactive lanes and partial subgroups do not supply an implicit identity.

```cpp
#include <loomcxx/kernel.h>
using UInt4 = unsigned __attribute__((ext_vector_type(4)));

[[loom::inline]] UInt4 exchange(UInt4 local, unsigned elected_lane) {
  return loom::kernel::subgroup::broadcast(local, elected_lane);
}

[[loom::inline]] unsigned long long ready_streams(bool ready) {
  return loom::kernel::subgroup::vote::ballot(ready);
}

[[loom::inline]] UInt4 predecessor_or(UInt4 local, UInt4 identity) {
  auto previous = loom::kernel::subgroup::shuffle_up(
      local, 1u, loom::kernel::subgroup::size());
  return previous.valid ? previous.value : identity;
}
```

These become `kernel.subgroup.broadcast ... : vector<4xi32>, i32`,
`kernel.subgroup.vote.ballot ... : i1 -> i64`, and
`kernel.subgroup.shuffle<up> ... : vector<4xi32>, i32, i32`. A shuffle binds
both High results directly to the source record. Declarations use ordinary
`[[loom::op("kernel.subgroup.broadcast")]]` bindings; custom names and concrete
template instances use the same admission path. Calls require a kernel body or
a `loom::inline` helper. Each argument is evaluated once, and the shared
compiler owns convergence, value facts, and target lowering.

Collectives do not imply memory synchronization. An execution rendezvous names
its memory space, participant scope, and ordering separately:

```cpp
using loom::atomic::ordering;
using loom::atomic::scope;

// After observing a system publication, acquire the payload and let the
// subgroup cooperate on it.
loom::buffer::fence<ordering::acquire, scope::system>();
loom::kernel::barrier<loom::memory_space::global, scope::subgroup,
                      ordering::acq_rel>();
```

The second call emits one `kernel.barrier<global> scope(subgroup)
ordering(acq_rel)`. Barriers accept subgroup or workgroup scope. Global memory
accepts acquire, release, or acquire-release ordering; workgroup memory requires
acquire-release. They can live in ordinary callable helpers and do not complete
independent asynchronous DMA. `loom::kernel::workgroup::barrier()` retains the
HIP-style global-and-workgroup-memory contract. Native payload widths and
synchronization support follow the corresponding High operations; source import
does not split values or insert target-specific instructions.

Subgroup and workgroup prefixes are available under
`loom::kernel::{subgroup,workgroup}::scan`. Their combining names match High
(`addi`, `addf`, `minsi`, `maxui`, and the other reduction kinds). The first
two template arguments select `scan_mode::{inclusive,exclusive}` and
`scan_direction::{forward,reverse}`; defaults are inclusive and forward.
Subgroup scans additionally accept cluster size and stride after those two
selectors. Workgroup reductions use `loom::kernel::workgroup::reduce`.

```cpp
using loom::kernel::scan_direction;
using loom::kernel::scan_mode;
auto offset = loom::kernel::workgroup::scan::addi<scan_mode::exclusive>(count);
auto suffix = loom::kernel::subgroup::scan::addf<
    scan_mode::inclusive, scan_direction::reverse>(value);
```

Each operation preserves its scalar or rank-one vector type; an explicit cast
before the collective selects a wider accumulator. Signed and unsigned minimum
and maximum kinds require matching source signedness. The compiler retains the
operation's native scope, inclusivity, direction, and cluster attributes in
ordinary bytecode. Target support and convergence follow the High collective
contract, including participation by a partially occupied final subgroup.

Floating sums and products default to native target arithmetic, independently of
the caller's lexical fast-math settings. This permits parallel association and
the target's intermediate precision, signed-zero, subnormal, and nonfinite
behavior. Floating extrema keep their selected kind's NaN and zero-ordering
rules. Integer arithmetic remains exact at the source width.

The optional final non-type template argument on floating collectives is
`collective_math::{native,preserve}`. Preservation requires a parallel tree of
source-format combines, including rounding and exceptional values. It preserves
each combine's arithmetic, not the reduction order: serial evaluation, a fixed
tree, and reproducibility are not promised. It does not enable the C++ dynamic
rounding environment or floating-point exception flags. An unsupported request
fails compilation instead of silently using weaker native arithmetic.

```cpp
using loom::kernel::collective_math;
auto native_sum = loom::kernel::workgroup::reduce::addf(value);
auto preserved_sum = loom::kernel::workgroup::reduce::addf<
    collective_math::preserve>(value);
auto preserved_cluster = loom::kernel::subgroup::reduce::mulf<
    8, 1, collective_math::preserve>(value);
```

## Target-selected template providers

`LOOM_TEMPLATE_DECL` declares a typed family whose call sites remain
`template.apply` operations until linking. `LOOM_TEMPLATE_DEF` supplies one
bodyful implementation. A provider can bind a source-owned target and priority,
so ordinary C++ templates express alternatives that CUDA and HIP source often
select with preprocessor branches:

```cpp
#include <loomcxx/kernel.h>
#include <loomcxx/target/amdgpu.h>

LOOM_TEMPLATE_DECL("guide.target_value") unsigned target_value();

constexpr loom::amdgpu::target gfx11{.kind = "gfx11-generic"};
constexpr loom::amdgpu::target gfx12{.kind = "gfx12-generic"};

struct Gfx11 {};
struct Gfx12 {};

template <class Target>
unsigned target_value_provider();

template <>
LOOM_TEMPLATE_DEF(target_value)
[[loom::target(gfx11), loom::priority(20)]]
unsigned target_value_provider<Gfx11>() {
  return 11;
}

template <>
LOOM_TEMPLATE_DEF(target_value)
[[loom::target(gfx12), loom::priority(20)]]
unsigned target_value_provider<Gfx12>() {
  return 12;
}
```

A call to `target_value()` uses normal C++ type checking and imports as
`template.apply<@guide.target_value>`. Linking for `gfx1100` retains the first
provider; linking for `gfx1200` retains the second. Providers are module-owned
definitions rather than ordinary C++ callees or roots. The importer retains
them even when an explicit root list does not reach their implementation
symbols, while unselected providers and their transitive helpers disappear
during linking.

`loom::template_apply<target_value>()` names the same family explicitly. This
allows a generic C++ helper to receive a family as a template argument without
forming a runtime function pointer:

```cpp
#include <loomcxx/template.h>

template <auto Family, class Value>
auto apply_family(Value value) {
  return loom::template_apply<Family>(value);
}
```

The family declaration determines the result type, including record components
and dependent view extents or encodings. Arguments retain their deduced source
types. Matching can use declared input dimensions and complete encodings; the
explicit helper does not perform ordinary C++ argument conversions. Arguments
are evaluated once. The template header also supplies `LOOM_TEMPLATE_DECL` and
`LOOM_TEMPLATE_DEF` independently of the kernel facade.

Shaped provider inputs keep the family's carrier kind, rank, element type,
qualifiers, and encoding role, while dimensions and complete encodings can add
applicability requirements. Results and other source types remain exact. For
example, a family with dynamic outer dimensions can select a fixed-shape body:

```cpp
#include <loomcxx/template.h>
#include <loomcxx/view.h>

namespace t = loom::type;
using Dynamic = t::view<t::shape<t::dynamic, 8, t::dynamic>, const float>;
using Fixed = t::view<t::shape<4, 8, 6>, const float>;

LOOM_TEMPLATE_DECL("guide.read_corner") float read_corner(Dynamic value);

LOOM_TEMPLATE_DEF(read_corner)
float read_fixed_corner(Fixed value) {
  return loom::view::load(value, 3u, 7u, 5u);
}

float entry(Fixed value) {
  return loom::template_apply<read_corner>(value);
}
```

The explicit application carries the actual view and its extents into Loom;
selection proves the provider's `4x8x6` requirement. The provider body receives
its declared fixed shape. Calling `read_corner(value)` directly still follows
ordinary C++ overload resolution, which can reject differing source types
before Loom template matching runs. `template_apply` is the explicit spelling
for that matching boundary. Its result type always comes from the family;
assignment context does not choose a provider.

The same transport supports tensors, tiles, semantic vectors, native C++
vectors, and encoding-bearing views/tiles. A plain view has native dense layout
and can satisfy a layout-bearing family; it cannot invent a missing storage
schema. Complete encoding identity is preserved even when two encodings expose
the same addresses. Dynamic extents and encoding components occupy the family's
stable argument coordinates, so scalar `where` clauses retain their meaning
when a provider has a more specific shape.

The family also owns the calling convention: a `LOOM_DEVICE LOOM_TEMPLATE_DECL`
declaration makes every provider device code without repeating `LOOM_DEVICE`.
Provider declarations and definitions may repeat the same family, target and
priority annotations; conflicting redeclarations diagnose at the source
attribute. Calling or selecting an implementation function directly is an
error because it would bypass late template selection.

Providers can depend on a normalized target fact without naming a backend or
processor. A trailing `loom::where` comparison against
`loom::target::subgroup::size()` becomes the template's parameterized target
condition, while ordinary value clauses remain value predicates:

```cpp
#include <loomcxx/kernel.h>
#include <loomcxx/predicate.h>
#include <loomcxx/target.h>

LOOM_TEMPLATE_DECL("guide.scale")
unsigned scale(unsigned value)
    [[loom::where(loom::predicate::multiple_of(value, 8u))]];

LOOM_TEMPLATE_DEF(scale)
[[loom::priority(20)]] unsigned scale_wave64(unsigned value)
    [[loom::where(loom::target::subgroup::size() == 64u && value > 0u)]] {
  return value + value;
}

LOOM_TEMPLATE_DEF(scale)
[[loom::priority(20)]] unsigned scale_wave32(unsigned value)
    [[loom::where(32u == loom::target::subgroup::size() && value > 0u)]] {
  return value << 1u;
}

LOOM_TEMPLATE_DEF(scale)
[[loom::priority(1)]] unsigned scale_fallback(unsigned value) {
  return value * 2u;
}
```

The specialized providers import with
`requires [#target.subgroup.size<64>]` and
`requires [#target.subgroup.size<32>]`; both independently retain
`where [ne(%value, 0)]`. The family retains its
`where [multiple_of(%value, 8)]` contract. Link-time template selection uses
the selected target facts and proven call-site value facts without a
preprocessor branch or runtime comparison. An exact subgroup condition can
also appear on the family declaration when every provider and application has
that requirement. Other comparisons diagnose because the current target
condition represents exact subgroup size, not a range or exclusion.

Providers compose across translation units. A header-only library can publish
them with its callers, while a provider-only `.cxx` file can import to its own
Loom module and link as a normal library dependency. The latter keeps target
recipes independent of kernel roots and lets several kernel modules reuse one
provider set.

## Embedded Low assembly

`loom::low::assembly` embeds a typed descriptor-backed instruction fragment in
an ordinary C++ function. A single template exposes the selected descriptor
vocabulary; instructions need no corresponding C++ intrinsic declaration.
Include `<loomcxx/low.h>` and name the representation contract on a tag type:

```cpp
struct [[loom::representation("amdgpu.gfx11.generic.core")]] Contract {};
using Word = float __attribute__((ext_vector_type(1)));

Word pack(Word even, Word odd) {
  return loom::low::assembly<Contract, Word>(R"loom(
      (%even: reg<amdgpu.vgpr>, %odd: reg<amdgpu.vgpr>) -> (reg<amdgpu.vgpr>) {
        %selector = s_mov_b32 0x05040100
        %packed = v_perm_b32 %odd, %even, %selector
        return %packed
      }
  )loom", even, odd);
}
```

The selector takes the low two bytes from each input word. The C++ inputs and
result retain their `vector<1xf32>` semantic types, while the literal describes
physical registers. The byte permutation does not convert floating-point
values to integers: it operates on their bits. Changing `Word` to a one-element
unsigned vector uses the same physical instructions. Source lowering checks
both the width and register class of every argument and result against the
selected target's mapping.

The same interface exposes XDNA's native saturating INT4 pack. This function
clamps 128 signed bytes to `[-8, 7]` and packs adjacent lanes into the low and
high nibbles of 64 output bytes:

```cpp
struct [[loom::representation("amd.xdna.aie2p.core")]] Aie2p {};
using SignedBytes = signed char __attribute__((ext_vector_type(128)));
using Packed = unsigned char __attribute__((ext_vector_type(64)));

Packed saturate_s4(SignedBytes values) {
  return loom::low::assembly<Aie2p, Packed>(R"loom(
      (%values: reg<aie2p.vec256 x4>) -> (reg<aie2p.vec256 x2>) {
        set.pack-size 0
        set.saturation 1
        %packed = vpack.x.signed %values
        return %packed
      }
  )loom", values);
}
```

High `vector.bitpack` packs low bits; this fragment also selects the hardware's
saturation behavior. Its control-register writes and the pack's state reads
are descriptor effects visible to optimization and scheduling. The native
[packing test](../../../../target/amd/xdna/test/cxx/assembly_pack.cxx)
alternates saturated and unsaturated fragments on the same inputs, within
ordinary C++ vector loads, stores, and loops.

`Contract` selects a representation vocabulary independently of the hardware
profile used for compilation. The first example can be imported with the AMDGPU
descriptors enabled, then specialized to a compatible profile such as `gfx1151`.
The `loomc` API uses the context's target environment; the native importer
accepts an optional `low_asm_environment` in its import options. Ordinary C++
import does not require that environment.

The imported module contains a private `low.func.def ... asm` with the readable
body and a source-typed `low.invoke inline` at the C++ callsite. Existing
inlining, scheduling, register allocation, verification, and emission handle
the fragment. For this function, source-to-Low produces just `s_mov_b32`,
`v_perm_b32`, and the return. Both text and bytecode preserve the descriptor
contract and can be reused after the C++ frontend and source invocation end.

The source argument is a narrow raw string literal. Its formal parameters bind
positionally to the remaining C++ arguments, which are evaluated once. Result
and argument types use the same component transport as ordinary Loom functions:
static scalars, vectors, typed buffers, and opaque dialect values, including
trivial records and arrays of those components. Record fields flatten in
declaration order. C++ pointers retain two components, the buffer root and its
byte offset, rather than becoming an implicit native address. `void` permits
no result. Views, tensors, encoding values, and dependent shapes have no
register ABI through this interface. Target lowering verifies each component's
physical representation against the literal's register signature.

The literal contains an argument list, optional result list, optional `where`
predicates, and a braced body using the normal Low assembly grammar. It can use
local SSA values and blocks. Surrounding C++ names and module symbols are not
implicit captures. Scheduling is free; the literal does not impose a locked
instruction order.

Malformed mnemonics and types diagnose inside the original C++ literal.
Physical signature mismatches diagnose at the callsite during target lowering.
The body is verified at import, before it becomes trusted compiler IR.

## Executable checks and benchmarks

Include `<loomcxx/check.h>` to author a correctness case beside its implementation:

```cpp
#include <loomcxx/check.h>

unsigned byte_increment(unsigned input) {
  unsigned char value = (unsigned char)input;
  ++value;
  return value;
}

LOOM_CHECK_CASE(wraps_byte) {
  const auto actual = byte_increment(255u);
  loom::check::expect_equal(actual, 0u);
}
LOOM_CHECK_BENCHMARK(wraps_byte_benchmark, wraps_byte);
```

Save this as `checks.cxx`. The existing test and benchmark tools accept it
directly when the C++ importer and VM target are enabled:

```sh
iree-bazel-run --config=loom-importer-cxx --config=loom-target-vm \
  //loom/src/loom/tools/loom-test -- checks.cxx

iree-bazel-run --config=loom-importer-cxx --config=loom-target-vm \
  //loom/src/loom/tools/loom-benchmark -- checks.cxx \
  --iterations=10 --warmup-iterations=1 --output-format=jsonl
```

The importer emits an ordinary function, a `check.case`, and a benchmark
reference. The case's IR is:

```loom
check.case public @wraps_byte {
  %input = check.literal value(255) : i32
  %actual = func.call @byte_increment(%input) : (i32) -> (i32)
  %expected = check.literal value(0) : i32
  check.expect.equal actual(%actual) expected(%expected) : i32
  check.return
}

check.benchmark<@wraps_byte> @wraps_byte_benchmark
```

`LOOM_CHECK_CASE(name)` expands to `[[loom::check_case]] void name()`.
Cases are concrete namespace-scope functions with no parameters and a `void`
result. Namespace qualification and static helper functions work normally.
`LOOM_CHECK_BENCHMARK(name, case_name)` declares a benchmark referencing a case
in the same translation unit. The benchmark runner owns timing and iteration
policy and applies its existing correctness gate.

Case bodies admit scalar constants, initialized automatic `const` or `constexpr`
bindings, by-value lambda closures, direct calls to defined ordinary functions,
and terminal `loom::check::expect_equal` observations. Ordinary calls can return
and accept plain records of scalars, including nested and empty records. Immutable copies
and member reads retain each field's source type and value; expectations compare
individual scalar fields:

```cpp
struct Observation {
  unsigned returned;
  unsigned updated;
  unsigned guard;
};

Observation observe_update();  // Defined in this source or an included header.

LOOM_CHECK_CASE(update_values) {
  const auto actual = observe_update();
  loom::check::expect_equal(actual.returned, 37u);
  loom::check::expect_equal(actual.updated, 13u);
  loom::check::expect_equal(actual.guard, 37u);
}
```

Native kernel checks can generate inputs, launch the kernel, and compare its
storage in the same file:

```cpp
#include <loomcxx/check.h>
#include <loomcxx/kernel.h>

[[loom::kernel, loom::workgroup_size(1, 1, 1),
  loom::workgroup_count(1, 1, 1)]]
void update(unsigned* output, unsigned value) {
  output[0] = value;
}

LOOM_CHECK_CASE(update_values) {
  const auto storage = loom::check::fill<3, unsigned>(37u);
  const auto middle = loom::check::slice<1>(storage, 1);
  loom::check::launch<update>(middle, 13u);
  loom::check::expect_bitwise(middle, loom::check::fill<1, unsigned>(13u));
  loom::check::expect_bitwise(loom::check::slice<1>(storage, 0),
                            loom::check::fill<1, unsigned>(37u));
  loom::check::expect_bitwise(loom::check::slice<1>(storage, 2),
                            loom::check::fill<1, unsigned>(37u));
}
LOOM_CHECK_BENCHMARK(update_benchmark, update_values);
```

For an AMDGPU-enabled build, run this file with
`loom-test native_checks.cxx --device=amdgpu`. The benchmark tool accepts
that same file and device selection. Build-integrated native tests select
`AMD_GPU_HARDWARE_PROFILE` or `AMD_GPU_ACCESS_PROFILE` from
`//loom/target/amdgpu:execution_profiles.bzl`.

`fill<T, Count>(value)` produces a dense rank-one `tensor<T, Count>` using a
constant payload. Copies of the handle retain the same storage. `const` applies
to the handle; the kernel can update its contents. `slice<Count>(source, offset)`
creates an alias at a constant **element** offset and diagnoses a range outside
its source. Slicing a slice preserves the original storage and accumulated
origin. Tensor element types are unqualified, non-boolean scalars.

`launch<Kernel>(arguments...)` names a kernel declaration directly. Tensor
arguments bind its buffer parameters, including each slice's origin; scalar
arguments match its scalar ABI types. The kernel retains its declared launch
geometry and configurations. Tensors are test data handles, not C++ pointers
that can be passed to ordinary functions. `expect_bitwise` compares equal-typed
tensors exactly, including floating-point payload bits.

`expect_approximate(actual, expected, absolute_tolerance,
relative_tolerance)` compares independently typed floating scalars or tensors
with the same shape. Finite elements must satisfy `abs(actual - expected) <=
absolute_tolerance + relative_tolerance * abs(expected)`. Each operand is
decoded in its authored type, so a narrow actual value can be checked directly
against an f64 reference without narrowing the reference first. Both tolerances
are explicit, finite, non-negative compile-time constants. The optional scoped
NaN policy defaults to accepting two NaNs; infinities compare only when they
have the same sign. For example:

```cpp
loom::check::expect_approximate(
    actual_bf16, expected_f64, 1e-5, 1e-4,
    loom::check::nan_policy::different);
```

Integer error budgets remain exact. `expect_close_signed` sign-extends each
fixed-width integer operand before measuring absolute distance;
`expect_close_unsigned` zero-extends the same bit patterns. Both admit mixed
i8/i16/i32/i64 widths and take an inclusive non-negative maximum distance. The
unsigned form is suitable for image and codec channels where a one- or two-unit
error is meaningful:

```cpp
loom::check::expect_close_unsigned(actual_rgb8, reference_rgb16, 2);
```

These emit `check.expect.approximate`, `check.expect.close.signed`, and
`check.expect.close.unsigned`, respectively. The source chooses an accuracy
requirement independently of the kernel's instruction selection; exact storage
and guard checks can still use `expect_bitwise` in the same case.

These calls produce the same IR as authored Loom checks:

```loom
%storage = check.generate.fill value(37) : tensor<3xi32>
%middle = check.tensor.view %storage offset(4) : tensor<3xi32> -> tensor<1xi32>
%value = check.literal value(13) : i32
kernel.launch @update(%middle, %value) : (tensor<1xi32>, i32)
%expected = check.generate.fill value(13) : tensor<1xi32>
check.expect.bitwise actual(%middle) expected(%expected) : tensor<1xi32>
```

Provider requirements use literal names followed by name/value pairs, for example
`loom::check::require("hal.amdgpu.descriptor_set", "descriptor_set",
"amdgpu.rdna3_5.core")`. Attribute values are literal strings or scalar constant
expressions. `require` emits `check.requires`; `expect_event` uses the same
spelling for `check.expect.event`. The existing requirement and event providers
interpret these attributes, including device selection and sanitizer reports.

Constant expressions are evaluated by the frontend; runtime conversions and
arithmetic belong inside ordinary called functions. After the first expectation,
a case can contain further expectations, inline `fill` and `slice` calls, and an
optional final bare `return`, but no further ordinary calls, launches or bindings.
Mutable locals, branches, loops and pointer operations in the case body produce
source diagnostics during import.

Check values require trivial destruction because a check recipe has no C++
cleanup scope. Constructors and destructors with observable work belong inside
ordinary called functions; their results can expose plain value records to the
recipe. Direct closure construction accepts empty, simple, and initialized
by-value captures, including nested closures. Reference captures belong only to
the inline regions of `check::trial` and `check::compare`, where the enclosing
check bindings remain available; they cannot become standalone closure values
or cross a kernel launch.

These restrictions describe the harness body. The implementation under test
can use the importer's ordinary control flow, helpers, templates and vector
operations wherever the selected target supports them. Ordinary function subjects
can be declared in a shared header and defined in a separate library. Kernel
subjects still require their definitions in the translation unit. The shared
testbench materializes case inputs, executes ordinary calls through the IREE VM
function provider and native launches through the HAL provider, then checks
observations. Executing control flow inside the harness itself requires a
shared executor for complete `check.case` bodies; no C++-specific interpreter is
involved.

Build-integrated C++ checks use the same source and dependency declarations as libraries:

```python
load("//loom/build_tools/bazel:defs.bzl", "loom_cxx_library", "loom_cxx_test")
load("//loom/target/vm:execution_profiles.bzl", "VM_REFERENCE_PROFILE")

loom_cxx_library(
    name = "arithmetic",
    srcs = ["arithmetic.cxx", "private.h"],
    hdrs = ["arithmetic.h"],
    copts = ["std=c++23"],
    defines = ["COUNT=8"],
    includes = ["include"],
)

loom_cxx_test(
    name = "arithmetic_test",
    srcs = ["scalar_checks.cxx", "vector_checks.cxx", "test_support.h"],
    deps = [":arithmetic"],
    execution_profiles = [VM_REFERENCE_PROFILE],
)
```

`loom_cxx_library` imports each translation unit once and merges its own units
into a relocatable `.loombc`. Its `deps` remain independent link inputs. Public
`hdrs`, `defines`, and package-relative `includes` propagate to C++ dependents;
headers in `srcs`, `local_defines`, and `copts` stay local. Header-only components
forward that interface without emitting a module. `copts` uses the importer's
`key=value` options, such as `std=c++23` or `fp-model=fast`, rather than host
compiler flags. Generated headers and configurable source lists follow the
same declared-input contract. Runtime fixtures belong in `data` and do not
become importer inputs.

The rule label supplies the logical module name. Normal builds strip diagnostic
locations and source presentation; `-c dbg` retains them. A comment-only header
edit reruns import, but unchanged bytecode does not invalidate downstream
execution tests. The same distinction holds between private header edits, which
reimport their owner, and public header edits, which also reimport consumers.

`loom_library` accepts Loom text and bytecode. Loom-authored checks can consume a
C++ implementation through `loom_test(srcs = ["checks.loom"], deps = [":cpp"],
execution_profiles = [...])`. A test selects every check and benchmark from its
sources and directly listed dependencies. Transitive dependencies resolve code
without adding their independent checks. Header-only components own no checks;
forwarding a library through them does not select that library's tests.

`loom_test(deps = [":scalar_checks", ":vector_checks"], execution_profiles = [...])`
combines existing check libraries without source boilerplate. Libraries retain
their private symbol boundaries, and shared dependencies are linked once. The
selected checks are linked once before expansion across workloads and execution
profiles. `loom_test_module(srcs = [...], deps = [...])` is available when several
independent consumers need the same linked artifact; ordinary tests need no
separate module declaration. A Bazel `test_suite` groups separate execution tests.

## Source input and diagnostic ownership

Repository-authored C++ programs use `.cxx`; compiler expectation fixtures use
`.cxx-test`. Kernels, helpers, check cases and benchmarks can share one `.cxx`
translation unit.

`loom-import-cxx`, `loom-test`, `loom-benchmark`, and `loom-run` share the
optional input provider used by `loom-check`. Enabled source-consuming binaries
recognize `.c`, `.cc`, `.cpp`, and `.cxx`; explicit `--input-format=cxx`
handles another filename or stdin. Multi-input tools accept
`--input-options='cxx:std=c++23 D=COUNT=8 I=include'`. Include directories are
relative to the source file. A `.c` suffix selects the provider; use `std=c11`
or another supported C standard to select C language semantics.

`loom-link` consumes only Loom text and bytecode modules. Bazel and CMake source
rules run `loom-import-cxx` for each C/C++ translation unit, then pass those
modules and any authored Loom inputs to the single linker action. Importer
options belong to that frontend action and never expand the linker's dependency
graph.

Source inputs can also be linked once and executed as bytecode:

```sh
loom-import-cxx checks.cxx --to=bc --output=checks.imported.loombc
loom-link checks.imported.loombc --mode=link --include-input-tests \
  --to=bc --output=checks.loombc
loom-test checks.loombc
```

Source diagnostics retain the admitted main file and headers through linking
and target compilation. Module source identities are remapped by the linker;
execution reports attribute failed expectations to the original source range,
including assertions authored in headers. Bytecode retains those locations.
`--source-prefix-map=old=new` changes displayed filenames without changing
include resolution.

The input provider changes admission, not execution semantics. `loom-run`
accepts C++ kernel programs for its HAL workflow; scalar check cases use
`loom-test`. Building without the C++ importer removes C++ input support from
source-consuming tools and rules. Other frontends can produce Loom modules at
the same boundary without becoming linker dependencies.

## Source constructs

Multiple kernels and ordinary functions can coexist. By default, concrete
definitions with external visibility are exported. Repeated `--root` options
select qualified source function names; their reachable helpers remain private.
Kernel entries export by their symbol name, so a separate Loom module can
resolve its `kernel.decl` through normal library dependencies. An explicit
`export("name")` is needed only when the artifact export name differs.
Overloaded root names require disambiguation in the source. Template helpers
are instantiated by cxx before import. This interface does not yet define an
external C++ ABI for arbitrary source entities; supported callable and
immutable-object identities project directly onto Loom symbols instead.

Scoped and unscoped enums preserve their resolved integer representation:

```cpp
enum class Kind : unsigned { solid, water, sky };
unsigned opacity(Kind kind) { return kind == Kind::water ? 128u : 255u; }

enum class Byte : unsigned char { low, high = 255 };
unsigned widen(Byte value) { return static_cast<unsigned>(value); }
```

`Kind` arguments use `i32`, and `Kind::water` becomes a named `%water` constant.
`Byte` uses `i8`; widening it emits `scalar.extui`, while a signed byte enum uses
`scalar.extsi`. Enum pointers retain that element width and its storage stride.
C++ nominal type checking happens before projection, so distinct enum classes
do not become interchangeable simply because they share an IR carrier.

Fixed underlying types are checked for representability, including implicit
enumerator increments. Inferred enums select the first type in the integer
promotion order that contains their complete value range; values above 32 bits
and the full unsigned 64-bit range remain intact. Template-dependent definitions
are resolved when instantiated. Boolean enums use `i1` values and one-byte
objects, with the same load/store conversion as `bool`.

GNU `packed` enums select their smallest signed or unsigned storage while
retaining the promotion selected from their enumerator range. An enum containing
`255` uses `i8` storage and one-byte pointer stride, but promotes to `int` for
arithmetic and overload resolution. Fixed underlying types and scoped enums keep
their declared representation.

```cpp
enum __attribute__((packed)) Byte { last = 255 };
int next(Byte value) { return value + 1; }
```

`next` zero-extends its `i8` argument before the `i32` addition, so `next(last)`
returns `256`.

Ordinary helpers can accept and return aggregate records by value, including
nested records, explicit vectors, interior pointers, and empty records:

```cpp
typedef unsigned u32x4 __attribute__((vector_size(16)));
struct Result {
  u32x4 lanes;
  const unsigned* cursor;
  bool valid;
};

Result advance(Result previous, unsigned count) {
  Result next = previous;
  for (unsigned i = 0; i < count; ++i) {
    next.cursor++;
    next.lanes += u32x4{1u, 2u, 3u, 4u};
    next.valid = !next.valid;
  }
  return count ? next : previous;
}
```

Copies are independent values. Assigning a nested member changes only that
member of the destination; the source copy and untouched siblings retain their
values. Helper and region boundaries transport members in declaration order,
with each pointer retaining both its buffer root and byte origin. C++ padding
is absent from these signatures. Empty records retain source identity and layout
while transporting zero values; a two-scalar record remains distinct from a
pointer. Kernel parameters continue to use the ordinary launch binding ABI and
reject record parameters.

Admitted records are complete, non-union types with nonvirtual bases and no
virtual members. Copy, move, and destruction may execute ordinary source bodies. Fields
recursively admit scalar, vector, pointer, record, and fixed-array values. Braced
and parenthesized aggregate construction preserve positional, designated, and
omitted-field initialization. Implicit default
construction such as `Result()` executes the frontend's declaration-order
member-initialization plan, including nested records and arrays. Bitfields
require an additional object representation and receive source diagnostics.

Fixed-array members also remain values when selected through `*array`,
`*(array + index)`, `*(index + array)`, or `*(array - index)`. These builtin
forms use the same element projection as subscripts, including mutation and
references to selected elements:

```cpp
struct Bounds {
  float* data;
  int lower[3];
  int* begin() { return lower; }
};

static int first(const Bounds& bounds) { return *bounds.lower; }
static int& lower(Bounds& bounds, unsigned axis) { return bounds.begin()[axis]; }

int update(float* data, int value, unsigned axis) {
  Bounds bounds{data, {value, value + 1, value + 2}};
  lower(bounds, axis) += 4;
  return first(bounds);
}
```

The pointer field remains a buffer and byte origin, while the array elements
remain scalar values. The `first` helper receives only the element it reads.
Selecting an element creates no allocation; observing an actual pointer address
still requires addressable storage. Accessor calls retain their side effects
and execute once before the selected element is read or written. Returning an
element reference through a helper preserves the selected caller-owned field,
including nested arrays and arrays of records containing vectors.

Nonvirtual inheritance uses the same value and storage model as composition.
Direct bases precede fields in aggregate initialization and callable signatures;
destruction visits fields and then bases in reverse order. Inherited fields,
methods, operators, and constructors retain the base selected by C++ lookup:

```cpp
struct Base { double a[3]; };
struct Grad : Base { double scale; };

double coefficient(double input) {
  Grad value{{{input, 2.0, 3.0}}, 4.0};
  return value.a[0] * value.scale + value.a[1];
}
```

Ordinary private-storage promotion reduces this example to a multiply and an
add, just as it does for a nested `Base` field. Multiple and repeated bases
retain separate identities, including empty bases. Access control, qualified
member selection, and template substitution follow the frontend's C++ rules.
Copies of a base subobject copy its represented fields; a derived field in
reused base tail padding remains untouched.

Derived-to-base references select the existing subobject. An explicit
base-to-derived reference cast retains the enclosing object's storage and
requires a live object of the requested derived type, as in C++. Inherited
access through a derived pointer is supported. Derived/base pointer conversions
preserve null and adjust only the byte origin of a nonnull pointer. Virtual bases
and virtual dispatch require a dynamic object representation and receive source
diagnostics.

A record can also define its own constructors. The selected constructor runs
its declaration-ordered member initializers and then its ordinary C++ body
against the exact destination object. Explicit and default arguments, nested
record and array construction, helper calls, and structured control flow use
the same callable machinery as ordinary functions:

```cpp
struct Coefficients {
  float values[2];

  Coefficients(float scale) : values{scale, scale + 1.0f} {
    if (scale < 0.0f) values[1] = -values[1];
  }
};

float coefficient(float scale, unsigned lane) {
  Coefficients coefficients(scale);
  return coefficients.values[lane & 1u];
}
```

Constructors are private inline callables with a storage receiver rather than
exported C ABI functions. Ordinary inlining and private-fragment promotion
return statically addressed objects to SSA values. A delegating constructor
invokes the frontend-selected target on that same storage receiver, completes
the target's initialization and body, and then executes its own body. Chained,
parenthesized, and braced delegation retain converted and default arguments
from the frontend's initialization plan.

Unions require an additional object representation and receive source diagnostics.
The receiver must also have a source-layout object representation: records
that store pointers, references, or semantic Loom values remain SSA aggregates
and cannot use this constructor form.

Automatic record objects become private storage when their identity is required.
Their field and array-element addresses share that storage, while unaddressed
records remain partitioned SSA values. Aggregate copies preserve value semantics
in either representation, and shared private-storage promotion can remove the
allocation after inlining.

### Private reference helpers and methods

Private helpers transport the fields they read and return the fields they
update. Other fields can remain uninitialized, including fields whose values
cannot be stored as raw bytes:

```cpp
struct Slice { float* data; unsigned length; };
[[loom::noinline]] static void initialize(Slice& slice, unsigned length) {
  slice.length = length;
}
[[loom::noinline]] static unsigned length(const Slice& slice) {
  return slice.length;
}
unsigned measured(unsigned count) {
  Slice slice;
  initialize(slice, count);
  return length(slice);
}
```

The private `initialize` takes one `i32` and returns the initialized `i32`;
`length` also takes and returns one `i32`. Neither reads `slice.data`, allocates
storage for `slice`, or requires inlining. Forwarding calls and control-flow
joins use the same field contracts. A conditional update takes the previous
field value when an untaken path must preserve it. Pointer buffer/index pairs
and views with their dimensions and encodings remain complete value groups.
Public signatures, source predicates, and reference-returning helpers preserve
their complete source contracts. Observable addresses and overlapping
arguments retain the shared storage needed to preserve object identity.

Methods and destructors use the same field contracts:

```cpp
struct Cursor {
  const float* data;
  unsigned position;
  unsigned* output;
  void reset() { position = 0; }
  ~Cursor() { *output = position; }
};
void initialize(unsigned* output) {
  Cursor cursor;
  cursor.output = output;
  cursor.reset();
}
```

`reset()` needs no receiver inputs and returns the new position. The destructor
takes that position and the output pointer's buffer/index pair. The unused
`data` field stays uninitialized, and `cursor` needs no allocation. Cleanup
reads the current fields at scope exit, including early returns, `break`, and
`continue`; nested members and bases retain their destruction order. Reading
an uninitialized field still produces a source diagnostic. Exported C++ uses
explicit helper calls and results to preserve this behavior.

### Selected references

A local reference can select an automatic object, a field, or a base subobject
at runtime. The selection is evaluated once. Later reads observe that object's
current contents, while an earlier value copy keeps its snapshot:

```cpp
struct Cell { unsigned payload; };

[[loom::noinline]] static void replace(Cell& cell, unsigned next) {
  cell.payload = next;
}

unsigned selected(bool choose_first) {
  Cell first{11u}, second{12u};
  Cell& cell = choose_first ? first : second;
  const unsigned& watched = cell.payload;
  unsigned snapshot = cell.payload;
  replace(cell, 33u);
  choose_first = !choose_first;
  return watched * 100u + snapshot;
}
```

`selected(true)` returns `3311`; `selected(false)` returns `3312`. Changing
the predicate afterward does not redirect `cell` or `watched`. The same
identity rules apply to records containing semantic Loom values such as
buffers and views. Those values keep their native component representation.

Nested conditionals execute only the selected arms. Member calls and overloaded
operators use the same reference handling as ordinary helpers. A helper that
returns its receiver or one exact reference argument preserves that evaluated
destination, including a later field projection. For example, an assignment
through `object.self().pair.second` updates the caller's `pair` field while
preserving the neighboring fields. A mutable reference parameter contributes
updated results only when its callable body can write through it.

Independent selections remain one ordinary helper call. The caller reads the
selected inputs and writes each returned field to its selected destination.
Untouched fields need no initialized value, and other aliases continue to name
their original objects. Source objects retain their own lifetimes throughout;
selection does not create another C++ object.
Exported C++ expresses these updates with ordinary values and results, preserving
the behavior when reimported.

Selection preserves the existing call admission rules. Potentially overlapping
reference arguments, escaping identities, and pointer access require an
addressable object representation; semantic Loom payloads cannot be stored as
raw C++ object bytes. Reference results that cannot be related to an admitted
source destination receive a diagnostic.

### Copy, move, and destruction

Copying and moving execute the constructor or assignment operator selected by
C++ overload resolution. Mutable, const, and rvalue sources retain their
selected overloads. An xvalue cast changes the source category; the move body
owns any transfer and source clearing:

```cpp
struct State {
  // Moving transfers this state and clears the source.
  unsigned value;

  explicit State(unsigned value) : value(value) {}
  State(const State&) = default;
  State(State&& other) : value(other.value) { other.value = 0; }
  State& operator=(const State&) = default;
  State& operator=(State&& other) {
    unsigned incoming = other.value;
    other.value = 0;
    value = incoming;
    return *this;
  }
};
```

Defaulted special members execute their frontend-selected member operations
in declaration order, including multidimensional arrays and captured objects.
Each array element evaluates its constructor's default arguments and retires
those temporaries before constructing the next element. Deleted or inaccessible
members remain source errors. Trivial record families keep direct component
transport; other records use ordinary callable bodies and the same reference
identity and alias handling as member functions.

Assignment notation evaluates the right operand before the destination. A
returned reference still names that destination, so `(left = right).value`
observes and can mutate the assigned object. Copy and move constructors use the
exact destination storage; ordinary inlining and promotion can eliminate that
storage when no identity escapes.

Automatic objects and by-value parameters run their destructors at normal
source lifetime boundaries. Full-expression temporaries retire after the
expression, and copied or moved closure captures belong to the resulting
closure. Guaranteed copy elision constructs directly in the result object
without an extra constructor or destructor. Exported C++ retains the
resulting calls, effects, and cleanup, independently of the original class
spelling.

An internal helper returning an object whose address is observed constructs it
directly in the caller's destination. Forwarding that result or selecting it
with a conditional preserves the same object. A by-value parameter is constructed
by the caller and destroyed by the callee. These rules hold across retained
calls as well as inlined calls:

```cpp
struct Identity {
  unsigned value;
  Identity(unsigned input, unsigned*& observed) : value(input) { observed = &value; }
  ~Identity() { value = 0; }
};
[[loom::noinline]] static Identity make(unsigned input, unsigned*& observed) {
  return Identity(input, observed);
}
bool same_object(unsigned input) {
  unsigned* observed = nullptr;
  Identity object = make(input, observed);
  return observed == &object.value;  // Always true.
}
```

The imported helper takes the destination buffer and byte offset. Its caller
owns the result's cleanup. Ordinary value-only records remain SSA values,
including records with destructors that do not observe identity. Actual lvalue
copies still create separate objects and execute their selected copy operations.
Identity-sensitive object signatures require internal ordinary function
definitions; exported or bodyless signatures receive a source diagnostic.
Export to C++ preserves destination-taking calls and explicit cleanup.

Each temporary has its own lifetime even when its initial value equals another
object's value. Calls that update a temporary through a reference preserve that
object's latest state for destruction, including references into a base class:

```cpp
void retire(unsigned value);

struct Sample {
  unsigned value;
  Sample& replace(unsigned next) {
    value = next;
    return *this;
  }
  ~Sample() { retire(value); }
};

void submit() {
  Sample{7}.replace(9);  // retire(9) runs at the end of this statement.
}
```

Direct reference binding can extend a temporary through the reference's scope.
A function returning a reference to that object does not extend its lifetime.
An immediately invoked lambda destroys its owned captures when the temporary
closure's full expression ends, after the invocation returns.

Braced aggregate initialization also extends temporaries bound to reference
members. That lifetime follows the containing object through nested records,
bases, and array fields, even when the containing type has a trivial destructor:

```cpp
struct BorrowedSample {
  // The aggregate initialization determines this referent's lifetime.
  const Sample& sample;
};

void consume(unsigned value);

void submit(bool first) {
  BorrowedSample selected{first ? Sample{1} : Sample{2}};
  consume(selected.sample.value);
}  // The selected Sample retires here, after consume.
```

A conditional prvalue constructs one selected result object; a conditional
glvalue selects an existing object's identity. Both preserve the source
destruction boundary. Copies of reference members remain aliases and do not
create another referent or transfer its cleanup. Side temporaries and temporary
arguments to a helper still end at their enclosing full expression.

Parenthesized aggregate initialization has C++'s shorter lifetime rule:
`BorrowedSample expired(Sample{9});` destroys the sample at the semicolon, so
its reference member cannot be used afterward. The frontend retains the
initialization form through normalization and template instantiation, allowing
cleanup analysis to preserve this distinction without inspecting source text.

Array initialization preserves the distinction between explicit element clauses
and omitted elements. A default argument used to construct an omitted element
is destroyed before the next element starts construction. The same rule applies
to default arguments of element copy constructors when copying a complete array.
Temporaries written in explicit element initializers retain their enclosing
full-expression lifetime. Binding a reference to an element of a temporary
array extends the lifetime of the complete array.

`std::initializer_list<T>` constructs a const backing array in source order.
Each element is initialized directly at its final address, including when its
constructor exposes `this`. A local list initialized from braces, or a local
reference bound to that temporary list, keeps the array through its scope. A
list used as a call argument keeps it through that full expression. Copying the
list copies its nonowning range without extending the array's lifetime.
Nontrivial elements are destroyed in reverse order:

```cpp
#include <initializer_list>

static long largest(std::initializer_list<long> values) {
  long result = *values.begin();
  for (long value : values) if (result < value) result = value;
  return result;
}

long select(long a, long b, long c) { return largest({a, b, c}); }
```

The list itself stays in SSA as a buffer identity, byte offset, and count (or
end pointer for caller-provided pointer-pair library layouts). Its elements use
ordinary private array storage, which standard inlining and promotion can
eliminate. Scalars, vectors, and records without pointer or reference fields
are addressable element types. Pointer-containing elements and nested lists
require reference-bearing object storage and receive a source diagnostic;
opaque references are never stored as readable pointer bytes.

### Ordinary overloaded operators

Admitted values can use ordinary member and free operator functions. The C++
frontend owns overload resolution, promotions, conversions, and cv qualification;
the selected function lowers through the same Loom callable contract as a named
helper. This makes small numeric wrappers and accumulator records natural kernel
source without hiding their operations behind an intrinsic:

```cpp
struct Pair {
  unsigned x;
  unsigned y;

  Pair operator+(const Pair& other) const {
    return {x + other.x, y + other.y};
  }
  Pair& operator+=(const Pair& other) {
    x += other.x;
    y += other.y;
    return *this;
  }
};

static Pair operator*(unsigned scale, Pair value) {
  return {scale * value.x, scale * value.y};
}

[[loom::kernel, loom::workgroup_size(64, 1, 1), loom::workgroup_count(1, 1, 1)]]
void accumulate_pairs(const unsigned* input, unsigned* output) {
  unsigned lane = loom::kernel::workitem::id.x;
  unsigned base = lane * 2u;
  Pair value{input[base], input[base + 1u]};
  Pair bias{1u, 2u};
  Pair result = 3u * (value + bias);
  output[base] = result.x;
  output[base + 1u] = result.y;
}
```

The record components remain explicit at the call boundary:

```loom
%sum_x, %sum_y = func.call pure @Pair__operator_add_value(%value_x, %value_y, %bias_x, %bias_y) : (i32, i32, i32, i32) -> (i32, i32)
%result_x, %result_y = func.call pure @operator_multiply(%scale, %sum_x, %sum_y) : (i32, i32, i32) -> (i32, i32)
```

Binary and unary operators, compound assignments, and prefix and postfix
increment or decrement support member and free definitions. Reference arguments
and receivers represented in SSA return ordinary results, so `value += bias`
updates the caller's source binding without consuming its earlier value. A
reference result that aliases `*this` reuses the updated binding. When every
return aliases one reference parameter, the result reuses the once-evaluated
argument; this includes move-shaped templates instantiated from lvalue
arguments. Using either form as an object identity materializes storage only
where the source semantics require it. Source evaluation order, including the
distinct compound-assignment and postfix rules, is retained.

Completed value evaluations keep their earlier value when a later operand
mutates the source object. For example, shift operands are evaluated left to
right:

```cpp
unsigned replace(unsigned& value) { value = 22; return 0; }
unsigned saved(unsigned value) { return value << replace(value); }
```

Calling `saved(11)` returns 11. The original value remains available to the
shift while `replace` returns the new source binding as another ordinary result:

```loom
%shift, %updated = func.call pure @replace(%original) : (i32) -> (i32, i32)
%result = scalar.shli %original, %shift : i32
```

The same rule covers earlier aggregate members, closure captures, and complete
pointer or shaped-value tuples. Dependent dimensions and layouts travel with
their returned values. A reference argument instead names its current object
and observes the completed argument updates. Ordinary SSA values require no
extra duplicate operations or liveness repair to preserve these completed
evaluations. Managed reference ownership continues to follow the native
operation and type contracts.

C++ export represents these internal helpers with value parameters and ordinary
returns, using a result record when needed. Reimport preserves their behavior
without reconstructing the original mutable reference signature. Authored
destructive function ties have no equivalent C++ reference spelling and produce
an export diagnostic instead of silently losing their contract.

Each returned or passed shaped value includes its ordered dimensions and layout.
An independently returned size remains a separate record field even when its
value is also a view's dimension. Reusing a view in several call arguments
preserves each argument position. Function parameters still represent complete
source values: an authored IR signature that shares one dimension between two
formal views cannot be exported as two independent C++ parameters, because that
would discard the equality required by the IR signature.

`[[loom::op]]` declarations continue to bind facade operations directly to a
specific High operation and take precedence over an ordinary function body.
Reachable private operators receive readable module-local names. A
namespace-scope linkable operator declaration or exported definition uses
`[[loom::symbol("name")]]`, just like any other overloaded function whose C++
spelling is not a stable cross-module identity.

Record pointers project named fields from existing storage using the C++ object
layout. Nested fields, field addresses, pointer arithmetic and scalar/vector
updates share the ordinary buffer plus byte-origin representation:

```cpp
struct Particle {
  float position;
  float velocity;
  unsigned flags;
};

void step(Particle* particles, unsigned index, float dt) {
  particles[index].position += particles[index].velocity * dt;
  particles[index].flags |= 1u;
}
```

Here the pointer advances by `sizeof(Particle)` (12 bytes), and the fields use
offsets 0, 4 and 8. Float accesses become `view<1xf32>` loads and stores; the
unsigned field uses `view<1xi32>` with unsigned arithmetic and conversion
operations when signedness matters. Each view retains the same allocation
identity. Natural padding, explicit alignment and concrete template layouts
come from the frontend's completed object layout; field stores leave padding
and neighboring fields untouched. `&particles[index].flags` can pass through an
ordinary helper as a typed pointer.

`bool` and enums with underlying type `bool` occupy one byte per object while
their computed values, parameters and results use `i1`. Loads read `i8` and
compare against zero; stores extend the predicate to the canonical byte value
zero or one. This applies to pointer accesses, record fields, fixed arrays,
addressed locals and workgroup storage. Const and volatile qualifiers retain
their normal meaning.

```cpp
bool exchange(bool* destination, const bool* source) {
  bool previous = *destination;
  *destination = *source;
  return previous;
}
```

Both pointers address `view<1xi8>` storage; `previous` and the function result
remain `i1`. Arrays advance by one byte and fields keep their source-layout
offsets. Shared private storage promotion can eliminate addressed objects, and
ordinary canonicalization folds direct predicate-to-byte-to-predicate conversions
back to the original value. Packed Boolean vectors, typed Loom views, and atomic
bindings have separate representation contracts; admitting Boolean objects does
not change their element-type requirements.

Memory records admit scalar, enum, vector and nested named fields,
including fixed arrays of those types and multidimensional arrays. Array
members decay to borrowed pointers, so ordinary helpers can consume them.
Indexing and pointer-to-array arithmetic preserve each source extent's stride.
The admitted object must be complete, without virtual bases, unions, virtual members,
bitfields, or `no_unique_address`. Selected copy/move bodies and source cleanup
apply to these objects as they do to other admitted records. Stored
pointers, references and Loom view/encoding objects require additional
memory representations and receive source diagnostics. Object copies execute
their selected special members; trivial component transport copies represented
fields, independently of padding bytes.
Volatile record pointers and volatile fields retain observable accesses through
nested members and array elements.

This allows a kernel to consume a block-quantized format directly from its
existing storage. For example, an IQ4_XS block holds 256 nonlinear four-bit
codes, one FP16 base scale, and eight six-bit group scales in 136 bytes:

```cpp
struct IQ4XSBlock {
  // Base multiplier shared by all eight groups.
  _Float16 scale;
  // Two high bits of each group scale code.
  unsigned short scales_high;
  // Two low four-bit scale codes per byte.
  unsigned char scales_low[4];
  // Sixteen packed bytes per 32-value group.
  unsigned char quants[128];
};
static_assert(sizeof(IQ4XSBlock) == 136);

float decode(const IQ4XSBlock* blocks, unsigned block_index, unsigned index,
             const signed char* codebook) {
  auto* block = &blocks[block_index];
  unsigned group = index / 32;
  unsigned lane = index % 32;
  unsigned low = (block->scales_low[group / 2] >> (4 * (group % 2))) & 15;
  unsigned high = (block->scales_high >> (2 * group)) & 3;
  float scale = float(block->scale) * (int(low | (high << 4)) - 32);
  unsigned packed = block->quants[group * 16 + lane % 16];
  unsigned code = (packed >> (4 * (lane / 16))) & 15;
  return scale * codebook[code];
}
```

The block pointer advances by 136 bytes; `scales_low` and `quants` start at
offsets 4 and 8. Their elements use byte loads, the base scale uses an FP16
load, and the codebook uses signed integer-to-float conversion. No record or
array is copied or allocated. By-value records flatten fixed arrays recursively;
addressed automatic records use the private-storage contract below.

Packed fields use the same typed memory operations, with their exact byte
origins and record strides:

```cpp
struct [[gnu::packed]] Sample {
  unsigned char tag;
  float value;
};

void scale(Sample* samples, unsigned index, float factor) {
  samples[index].value *= factor;
}
```

This advances by five bytes per sample, then loads and stores a `view<1xf32>`
at byte offset one within the record. The importer preserves the allocation
identity and does not assert natural alignment for the float. Shared target
lowering selects legal accesses from the retained alignment facts, including
bytewise accesses when needed. Class packing, member packing and pragma packing
compose with nested records and explicit alignment. A target without an
implementation for the requested memory operation reports that at compilation.

Record layout queries honor GNU `packed`, explicit `aligned(N)`, standard
`alignas`, and `#pragma pack`. Requests stay attached to their declarations
through template specialization. Nested records keep their own padding; packing
an outer record changes where its members begin.

```cpp
template<class Word>
struct Block {
  unsigned short scale;
  Word words[4];
} __attribute__((packed));

unsigned stride() { return sizeof(Block<unsigned>); }             // 18
unsigned payload() { return __builtin_offsetof(Block<unsigned>, words); } // 2
unsigned alignment() { return alignof(Block<unsigned>); }         // 1
```

The functions import as scalar constants. `__attribute__((packed))`,
`[[gnu::packed]]`, underscored spellings, record-level requests and member-level
requests share the same source layout owner. GNU `aligned(N)` raises a packed
member's alignment, while a pragma pack cap limits member alignment. Record
alignment can raise the final stride without changing internal member offsets.
Standard `alignas` retains its own validation rules. Explicit alignment on
shared scalar, vector, and fixed scalar-array objects reaches the workgroup
allocation's `align` operand.

A GNU alignment on a pointer declaration describes the pointer object.
For example, `typedef unsigned* __attribute__((aligned(16))) P;` puts a
member of type `P` at a 16-byte boundary. The pointer occupies the source
ABI's usual four or eight bytes, and its pointee keeps the alignment of
`unsigned`. On an LP64 target, `struct { char tag; P p; unsigned data; }`
therefore puts `p` at byte 16 and `data` at byte 24.

Compound `__builtin_offsetof` designators follow nested members and constant
array indices. For example, `__builtin_offsetof(Block<unsigned>, words[2])` is
`10`. Indices may become constant through template instantiation; the complete
offset retains the source `size_t` width.

Bitfield layouts retain actual bit positions, including fields crossing their
declared storage units and zero-width alignment boundaries. Layout queries are
independent of value admission; bitfield memory operations remain unsupported.
Packed bases retain their source offsets and alignment. Virtual members,
Microsoft bitfield ABI layouts, and GNU `aligned` without an explicit argument
produce source diagnostics.

Explicit fixed vectors retain their lanes and element widths in High IR:

```cpp
typedef unsigned u32x16 __attribute__((vector_size(64)));

u32x16 replace_depth(u32x16 previous, u32x16 depth) {
  return (previous & 65535u) | (depth & 0xffff0000u);
}
```

This imports as `vector<16xi32>` arguments, vector constants, `vector.andi` and
`vector.ori`. Vector pointers use contiguous `vector.load` and `vector.store`,
with source object sizes determining pointer strides. The
`value/test/vector/vector_spans.cxx-test` fixture combines a vector depth recurrence with a scalar
tail and ordinary pointer reinterpretation.

GNU `vector_size` and Clang `ext_vector_type` forms admit arithmetic, bitwise
operations, shifts, scalar splats, brace initialization, and indexed lane reads
and writes. In `using Words [[gnu::vector_size(16)]] = unsigned;`, the
attribute on the alias name makes `Words` a 16-byte vector. Writing
`[[gnu::vector_size(16)]]` after `unsigned` leaves the alias scalar and
produces a warning.
Named brace initializers and typed temporaries such as `u32x16{1u, 2u}` use
the same lane conversions and zero the remaining lanes. Typed temporaries can
appear in returns, call arguments and larger expressions. Vector comparisons
and logical negation produce source-width integer masks containing zero or all ones.
Narrow integer vector arithmetic wraps at its element width; it does not acquire
the scalar language's integer promotions. Equal-size vector casts and
`__builtin_bit_cast` reinterpret the bits. Whole vectors flow through local
values, helper calls, returns, branches and loops.

Lane assignment keeps an automatic vector in SSA. Plain assignment, compound
assignment, and integral pre/post increment and decrement emit
`vector.insert`; a surrounding structured region carries the updated vector:

```cpp
using u32x4 = unsigned __attribute__((ext_vector_type(4)));

u32x4 fill(u32x4 values, unsigned begin) {
  [[loom::unroll]] for (unsigned lane = 0; lane < 4; ++lane) {
    values[lane] = begin + lane;
  }
  return values;
}
```

An indexed lane of a vector stored in memory uses a scalar element access.
Nested record fields update only their vector component. The vector object and
lane selector are each evaluated once, so side effects retain the source
evaluation order for plain and compound updates. A saved lane reference retains
both its selected vector and its evaluated index, including a conditional
between different vector widths. Later changes to the index variable do not
redirect that reference. Native vectors are the register-resident spelling for
dynamically selected fixed lanes; C++ arrays retain their object-storage and
aliasing contract.

`loom::vector::slice<Result>(source, offsets)` extracts a register subvector
while preserving rank and element type. Native vectors and semantic
`loom::type::vector` values can be mixed at rank one. A scalar integer or
logical index selects a rank-one offset; a coordinate record supplies one
offset per axis for larger shapes. Dynamic result dimensions are explicit:

```cpp
using Values = loom::type::vector<
    loom::type::shape<loom::type::dynamic>, unsigned>;
using Pair = unsigned __attribute__((ext_vector_type(2)));

Pair record(Values values, unsigned position) {
  return loom::vector::slice<Pair>(values, position * 2);
}

Values prefix(Values values, loom::type::index count) {
  return loom::vector::slice<Values>(values, 0u, {count});
}
```

Source dimensions remain attached to `values`, while `count` describes the
result. Those identities survive import and ordinary bytecode linking, so
configuration can choose the register widths later. Each result extent must
fit within the source at its selected offset; slicing neither pads nor clamps.
For a two-dimensional source, `{row, column}` selects the origin and the result
type selects the rectangle, with one explicit index per dynamic result axis.

Native C++ vector admission requires non-boolean lanes and an object layout
with no padding beyond the lanes. Packed boolean vectors and padded three-lane
objects need separate storage projections. Lane addresses, swizzles, vector
`&&`/`||`, and vector-conditioned `?:` produce source diagnostics: they require
additional address or lane-selection projections. Target support remains a separate
compilation boundary. For example, the VM can execute extracted lane programs
but currently rejects vector aggregate transport across loop/branch arguments;
that requires a shared aggregate representation through control flow.

Kernel launch contracts are explicit source attributes:

```cpp
[[loom::kernel, loom::workgroup_count(2, 1, 1),
  loom::workgroup_size(64, 1, 1)]]
void fill(float* output) {
  output[0u] = 42.0f;
}
```

Each exact launch attribute accepts three positive i32 integer constant
expressions. `loom::workgroup_count_range(xmin, xmax, ymin, ymax, zmin, zmax)`
and `loom::workgroup_size_range(...)` instead constrain required config values
with inclusive bounds. For example:

```cpp
[[loom::kernel, loom::workgroup_count_range(1, 4, 1, 1, 1, 1),
  loom::workgroup_size(64, 1, 1)]]
void configured(float* output) { output[0u] = 42.0f; }
```

The importer emits `config.decl @configured.workgroup_count.x` with a
`range(%value, 1, 4)` predicate. Normal Loom config specialization supplies
the exact value and rejects values outside the contract. An absent annotation
also produces three required configs, with no additional range constraint.
Config names use the imported kernel symbol, so overloads remain distinct.
A header can declare a kernel and its launch geometry once, and the definition
can omit both annotations. This also applies to function templates. Each
declaration can specify a dimension group once. Across declarations, the exact
dimensions or range bounds must agree after substituting template arguments.
Repeated configuration-function annotations must select the same function. A
conflict reports both source declarations in either include order. An explicit
C++ specialization declares its own kernel role and geometry.

A kernel template can choose its workgroup size at instantiation and compute
its workgroup count from the launch workload. Here `configure_fill` is an
ordinary C++ function template defined alongside the kernel.

```cpp
template <unsigned WorkgroupSize>
static loom::kernel::configuration configure_fill(unsigned workgroup_count) {
  return {
      .workgroup_count = {workgroup_count, 1, 1},
      .workgroup_size = {WorkgroupSize, 1, 1},
  };
}

template <unsigned WorkgroupSize>
[[loom::kernel(configure_fill<WorkgroupSize>)]] void fill(float* output) {
  unsigned i = loom::kernel::workgroup::id.x * WorkgroupSize + loom::kernel::workitem::id.x;
  output[i] = 1.0f;
}
```

Launching `fill<64>` with `loom::kernel::workload(2u)` passes 2 to
`configure_fill<64>`. Its result launches two workgroups of 64 workitems, so
`fill` writes 128 elements. The selected configuration function has internal
linkage, and its body becomes the kernel's launch configuration region. An
ordinary kernel can also select `configure_fill<64>` directly.

`loom::assume`, also exposed as HIP's `__builtin_assume`, carries integer
contracts into Loom's value analysis:

```cpp
constexpr unsigned capacity = 28672;
loom::assume(count < ((capacity / sizeof(unsigned) - 16u - 320u) / 16u + 1u) &&
             channel < 256u);
```

Builtin `==`, `!=`, `<`, `<=`, `>`, and `>=` comparisons can relate scalar
integer bindings or pure integer constants and can be joined by `&&`. Bare
integer and Boolean bindings retain nonzero truth. Every constrained binding is
rebound through the identity results of `scalar.assume`, including both sides
of a value relation. Parentheses and repeated bindings preserve the same
refinements as separate calls. Named constants, concrete template arguments,
integral casts and `sizeof` retain normal C++ constant evaluation.

C++ integral promotions determine the comparison domain. Signed comparisons
use Loom's signed relations, while unsigned ordering uses `ult`, `ule`, `ugt`,
and `uge`. Equality is independent of signedness. Simple unsigned constant
bounds still normalize to range or nonzero facts when that gives downstream
analysis a stronger result. For example, both of these produce facts without
executable comparisons:

```cpp
loom::assume(tokens <= capacity);  // tokens and capacity are unsigned
loom::assume(hidden > 0);          // hidden is signed
```

Fixed-width Loom integers retain their bit pattern in a canonical sign-extended
64-bit carrier. Unsigned predicates compare those carrier bits as unsigned, so
they preserve ordering across the sign bit for every promoted integer width
without storing a separate source width. Calls, mutation, volatile reads,
overloaded operators, value-changing operand casts, derived runtime expressions
and disjunction produce source diagnostics. Source conditions generate no
runtime comparisons or branches. The program must satisfy every declared
predicate.

Counted `int` and `unsigned int` `for` loops accept explicit scheduling
attributes:

```cpp
[[loom::unroll(3), loom::pipeline(2), loom::schedule("linear")]]
for (unsigned column = 0; column < columns; ++column) {
  total += input[column];
}
```

Factors and depths can also be ordinary integer expressions: local values,
helper parameters, template arguments, arithmetic, and topology values such
as `loom::kernel::workgroup::size.x`. The importer reads them once after the
`for` initializer, before loop execution, and retains them as SSA index
operands of `scf.for`. Mutation of a binding inside the loop does not change
its schedule. Source widths, promotions, and signedness are preserved.

```cpp
LOOM_INLINE int sum(const int* input, unsigned columns,
                          unsigned factor, unsigned depth) {
  int total = 0;
  [[loom::unroll(factor), loom::pipeline(depth)]]
  for (unsigned column = 0; column < columns; ++column) {
    total += input[column];
  }
  return total;
}
```

A caller can supply values that become constant through Loom inlining or
target specialization. The consuming scheduling pass requires an exact value;
an unresolved factor or depth is a compilation error. Expressions inside the
annotations cannot call functions, mutate bindings, read volatile values, or
invoke overloaded operations. Ordinary statements can compute named values
before the annotation, and `sizeof` operands remain unevaluated.

Pipeline depth counts original iterations; unrolling follows pipelining.
`loom::unroll` without arguments requests full unrolling, and schedule ordering
is `linear`, `interleaved`, or `recurrence`. Unroll factors zero and one and
pipeline depth one keep that part serial. Negative factors and pipeline depths
outside `[1, 65535]` are compilation errors. An annotation on a loop that cannot
be represented as a nonwrapping counted loop is a source error. The cleaned
Loom can also use ordinary config values for schedule exploration without
reimporting C++.

Bounds such as `pixels / 16u` and steps such as `index += (1u << 2)` retain
`scf.for` when their integer expressions are constant. This includes macros,
constexpr bindings, concrete template parameters, integral casts, and `sizeof`.
Constant evaluation preserves source widths and defined unsigned wrapping;
unevaluated operands such as `sizeof(++value)` have no runtime effects.
Prefix and postfix increments have the same counted-loop behavior.

The induction and comparison use the same `int` or `unsigned int` width. Signed
loops use Loom's signed `index` domain; unsigned loops use the physical
`offset` domain. Unit steps may use a stable runtime scalar bound; larger steps
require a constant bound that leaves room for the final increment without
wrapping. Runtime starts preserve zero-trip and partial-tail behavior. Narrow
induction types governed by integer promotion and signed types wider than a
possibly 32-bit target index retain general-loop semantics. Mutable bounds,
effectful expressions, widened comparisons, and potentially wrapping
increments also retain general-loop semantics, and explicit scheduling on
those loops is diagnosed.

A reference bound uses the object it names. For example, with
`const unsigned& end = range.end`, changing `range.ticks` leaves the loop
over `end` schedulable. Changing `range.end` makes the loop reevaluate its
condition each iteration. A reference parameter that shares storage with a
writable argument also requires reevaluation.

Dynamic offset loops currently compile with linear body ordering. The core
interleaved/recurrence tail construction uses index-only division and
multiplication for those bounds and must preserve the offset domain before
these combinations can lower. Import preserves the requested policy and the
compiler reports the type mismatch; it does not substitute another schedule.

The native API in `import.h` accepts a finalized Loom context and arena block
pool and returns an owned module. Source rejection produces structured
diagnostics and a null module; infrastructure failures return status. The API
runs verification and leaves cleanup policy to its caller. Source buffers,
headers, and the frontend AST can be released as soon as import returns.

The optional public extension `loomc/import/cxx.h` exposes
`loomc_module_import_cxx` to C embedders. It takes an ordinary immutable source
with UNKNOWN format, context, workspace, source configuration and allocator.
The returned module uses the existing compile, emit, link, query and serialize
APIs. A failed source produces a failed result with retained diagnostics;
allocation, provider and API failures return status without partial outputs.
Diagnostics own their source contents, including included headers.

The `//loom/binding/c/example/cxx:jit_amdgpu` example imports two HIP-style
kernels, specializes them to a live AMDGPU profile, emits one HSACO and executes
both through IREE HAL. Its host driver is C; its input kernels are C++.

Includes follow ordinary quoted, user-directory, system-directory and
`include_next` ordering. A source provider can replace filesystem reads with
immutable caller-owned headers, including a shared source cache. Each invocation
owns its mutable preprocessing and semantic state. Header hits and misses are
reused within an invocation. Diagnostic sinks copy any bytes they retain.

The importer embeds `<initializer_list>`, `<stdfloat>`, `<type_traits>`,
`loomcxx/` and `hip/` source headers by default.
User and system include paths take precedence over the embedded system root. The HIP
facade maps topology, synchronization, scalar half conversions and math onto
the Loom vocabulary; it does not load the HIP runtime or a host SDK.

The embedded `<initializer_list>` provides the standard list type and its
`size`, `begin`, and `end` methods, plus free `std::begin` and `std::end`
overloads. It supports ordinary list deduction, braced range loops, and
constant evaluation without additional headers.

The embedded `<type_traits>` provides `std::enable_if` and `std::enable_if_t`,
including the default `void` result and substitution failure for false
conditions. The HIP facade includes it for device headers that use these
traits. These are ordinary source templates: return types, function parameters,
and template parameters all use the frontend's normal substitution rules.
Other standard-library facilities require caller-supplied headers.

`--builtin-includes=false --I=loom/src/loom/import/cxx/include` uses the external
headers. Building with `--//loom/config/import/cxx:embed_includes=false`, or
`-DLOOM_IMPORT_CXX_EMBED_INCLUDES=OFF` in CMake, also removes those header
contents from the library and its rebuild dependencies.

Canonical Python op declarations generate constrained function templates in
`loomcxx/scalar.h`, their documentation, and native binding entries. The header
declares each operation once; concrete signatures are admitted only when used,
so supporting another numeric format does not add eagerly parsed overloads.
For example, `loom::scalar::expf(x)` imports `scalar.expf`;
`loom::scalar::approximate::expf(x)` explicitly grants AFN. The HIP spelling
`__expf(x)` is an ordinary inline wrapper around that declaration. An explicit
`[[loom::op("scalar.expf", "afn")]] float custom_exp(float);` declaration uses
the same checked binding. Incorrect arity, types, flags, or attribute arguments
produce source diagnostics.

Approximate sine and cosine use the target's native zero-sign convention.
`loom::scalar::approximate::preserved::{sinf,cosf,sinturnsf,costurnsf}` adds an
explicit zero-sign requirement while keeping nonzero results approximate.
For example, native `sinturnsf(-1.0f)` may return positive zero; its preserved
form returns negative zero. This matters to sign-bit or reciprocal consumers.
The requirement survives lexical `fastmath`, including `nsz`, and is retained
when a separately defined helper is inlined. It is a positive operation
requirement, so it is absent from `fast` and cannot be named in `fastmath`.

```cpp
float twiddle(float turns) {
  return loom::scalar::approximate::sinturnsf(turns);
}

float signed_cardinal(float turns) {
  return loom::scalar::approximate::preserved::sinturnsf(turns);
}
```

The equivalent IR is `scalar.sinturnsf<afn>` and
`scalar.sinturnsf<afn|preserve>`. Scalar and vector sine/cosine share this
contract; other operations retain their own numerical permissions.

Deduced scalar calls accept `_Float16`, `__bf16`, `float`, or `double`, with
matching operand types. An explicit template argument requests conversion:
`loom::scalar::mulf<__bf16>(value, 5.0f)` converts the second operand to BF16
before emitting a BF16 multiply. Custom operation templates retain their
declared math permissions across every concrete specialization.

Register lookup and mixed-width integer dots use the same declaration binding,
with independently typed operands and explicit dot signedness:

```cpp
typedef unsigned u32x16 __attribute__((vector_size(64)));
typedef unsigned u32x4 __attribute__((vector_size(16)));
typedef signed char i8x16 __attribute__((vector_size(16)));
typedef int i32x4 __attribute__((vector_size(16)));

[[loom::op("vector.table.lookup")]]
u32x4 lookup(u32x16 table, u32x4 indices);
[[loom::op("vector.dot4i", "s8s8")]]
i32x4 dot(i8x16 coordinates, i8x16 rows, i32x4 translation);

i32x4 transform_points(i8x16 coordinates, i8x16 rows, i32x4 translation) {
  return dot(coordinates, rows, translation);
}
```

The dot imports directly as `vector.dot4i<s8s8>` with `vector<16xi8>` inputs
and a `vector<4xi32>` accumulator/result. Each result adds four adjacent byte
products to its accumulator, wrapping to 32 bits. The `s8s8`, `u8s8`, `s8u8`,
and `u8u8` kinds must match the declared byte signedness. Input vectors have
equal lane counts, with four input lanes per accumulator/result lane.

Ordinary vector subscripting can reach the same register-table operation through
the shared `combine` pass. For example, a four-byte code vector can select from a
16-byte codebook without an operation binding:

```cpp
using Bytes4 = unsigned char __attribute__((ext_vector_type(4)));
using Codes4 = signed char __attribute__((ext_vector_type(4)));
using Codebook16 = signed char __attribute__((ext_vector_type(16)));

Codes4 decode(Codebook16 table, Bytes4 packed) {
  Bytes4 indices = packed & 15;
  return {table[indices[0]], table[indices[1]], table[indices[2]],
          table[indices[3]]};
}
```

The importer CLI and source-lowering pipeline run `combine` before target
legalization. This pass includes ordinary canonicalization and source
representation combines; later `canonicalize` cleanup preserves the legalized
representation. After source cleanup, the body is a byte-vector mask and one
`vector.table.lookup` using that byte vector. On supported AMDGPU targets this
selects three byte permutes. The rewrite preserves C++ promotions when removing
them would change the numeric indices, and also applies to directly authored
Loom extracts and vector construction. Reordered and repeated selectors keep
their original lane mapping.

Lookup supports integer or floating-point tables and integer index vectors.
Its result has the table's C++ element type and the index vector's lane count;
each index must be in the table's range. Calls retain the shared register-table
operation until target legalization chooses a native or portable recipe.
Banked memory lookup needs a memory operation carrying pointer provenance,
effects and placement; a register lookup declaration does not provide those
contracts.

Source standard, predefines, ABI triple, integer/pointer layout, and mathematical
approximation permissions are explicit options. `--std` selects the pinned
frontend's language and version macros; it does not promise historical-standard
conformance. LP64, LLP64 and ILP32 source layouts are independent of the machine
running the importer.

The current translation surface covers scalar and explicit vector arithmetic,
conversions, typed-pointer indexing and arithmetic, aggregate record values,
record field storage, local SSA values, automatic scalar, vector, record, and
array storage, conditional regions, short-circuit `&&` and `||`, counted and
general `for` loops, `while` and `do/while` loops,
scalar/vector/fixed-array workgroup storage, direct calls, and ordinary
overloaded value operators.
Unsupported reachable types and statements produce source diagnostics. Integral
subscripts preserve their source width and signedness. Pointers carry an opaque
`buffer` origin and a signed `index` byte displacement through helper arguments,
returns, conditional regions, and loop-carried values. The origin may itself be
an interior pointer supplied by native code: `input[-1]` then uses displacement
`-sizeof(*input)`. The target selects the index carrier width. Allocation lengths,
extents, and byte counts remain nonnegative `offset` values.

Kernel pointer parameters retain their single-buffer binding ABI, and native C
calls still exchange one native pointer. The VM transports an opaque bounded
reference and its signed position; backward access must stay within that
reference's admitted bounds. A subspan cannot expose bytes preceding its start,
even when the underlying allocation contains them.

Optional pointers use ordinary C++ null spellings: `nullptr`, zero conversion,
and value initialization. Comparisons against null, `!pointer`, and implicit or
explicit Boolean conversion inspect storage identity without loading memory:

```cpp
int read_optional(const int* input, bool use) {
  const int* selected = use ? input : nullptr;
  return selected ? *selected : 0;
}
```

Null values survive helper calls, returns, branches, loops, and pointer-bearing
SSA records. Native callers can supply a null pointer directly. The VM carries
an opaque null reference, never a native address encoded as an integer. A valid
empty buffer is nonnull. The imported `buffer.null` and `buffer.compare.null`
operations fold when their nullability is known, while a mixed null/live choice
retains its runtime test. Exported C++ spells these operations
`loom::buffer::null<T>()` and `loom::buffer::compare::null(buffer)`.

Equality and inequality between live pointers preserve both byte positions:

```cpp
bool same_element(const int* left, const int* right) {
  return left + 1 == right;
}
```

The importer emits `buffer.compare.address eq` or `ne` with both buffer/index
pairs. Independently supplied buffers may alias or describe overlapping storage;
equality compares their selected positions, not their wrapper identities. When
cleanup proves a common byte origin, it reduces the operation to `index.cmp`
on the offsets. This also enables ordinary pointer-iterator termination after
inlining a helper whose `first` and `last` arguments came from one array.

Exported C++ preserves unresolved comparisons through
`loom::buffer::compare::address<loom::buffer::compare::predicate::eq>` or `ne`.
The explicit facade takes two typed buffers and independently deduces each
position as `loom::type::index` or `loom::type::offset`.
Dereferencing null remains invalid. Ordered pointer comparisons are diagnosed.

Pointer subtraction returns a signed element count when the compiler can prove
that both positions derive from the same buffer root:

```cpp
static auto distance(const int* first, const int* last) {
  return last - first;
}

auto remaining(const int* data, int position, int count) {
  return distance(data + position, data + count);
}
```

Inlining establishes the shared root here. Member arrays, nested projections,
pointer copies, and control flow can preserve that proof. The importer retains
both buffer/index pairs in `buffer.distance`, divides the signed byte distance
by the source element size, and converts to the source `ptrdiff_t` width. Once
the roots are proven equal, shared cleanup replaces `buffer.distance` with
signed integer arithmetic. Reverse distances are negative, one-past endpoints
are accepted, and subtracting two null pointers yields zero.

An unresolved pair of roots fails final lowering at the C++ subtraction with
"pointer subtraction requires both positions to derive from the same buffer
root". Supplying overlapping buffers independently does not establish that
proof. A retained helper with independent pointer parameters must likewise have
a provable common origin; ordinary inlining can expose the caller's relationship.
No native address is exposed and no runtime alias check is introduced.

Exported C++ preserves the proof obligation with
`loom::buffer::distance<Result>(left, left_offset, right, right_offset)`.
This explicit buffer operation returns bytes; ordinary `last - first` uses
source element units.

`void*`, qualified void pointers, and pointers to forward-declared objects use
the same representation. Copies, casts, helpers, branches, loops, and SSA record
fields preserve the buffer and byte origin without requiring a pointee layout.
Recovering a supported object type enables ordinary memory access:

```cpp
unsigned read_erased(const void* storage, unsigned byte_offset) {
  auto* bytes = static_cast<const unsigned char*>(storage);
  auto* element = reinterpret_cast<const unsigned*>(bytes + byte_offset);
  return *element;
}
```

Typed object projection and scaled pointer arithmetic require an admitted
storage layout. Carrying an opaque pointer does not enable loads or stores of
unsupported object formats. Builtin `&*pointer` preserves the pointer without
projecting an object, so its pointee may remain incomplete. Function pointers
have no object-pointer representation and produce a source diagnostic.

Pointer addition, subtraction by an integer, unary plus, dereference, address-of
storage elements and automatic scalar/vector/array objects, and prefix/postfix
increments are admitted.
Integer increments update automatic bindings or storage-backed elements and
return the previous or updated value. Pointer increments update automatic
bindings; `*output++ = *input++` preserves both pointer origins. Compound
assignment supports scalar and vector storage through pointers, record fields,
and array elements. The right operand executes before the destination is
resolved, and one resolved address supplies both the load and store. Arithmetic
uses the source promotions and converts back to the element type before storing
or returning:

```cpp
unsigned mark(unsigned* words, unsigned index, unsigned mask) {
  return words[index] |= mask;
}

unsigned advance(unsigned char* counts) {
  return (*counts)++;  // Promotes, increments, then converts back to a byte.
}
```

An automatic object's address identifies the same storage seen by its direct
reads, writes, and aliases. Ordinary helpers can update local state through
pointers, including across branches and loops:

```cpp
[[loom::inline]] void increment(unsigned* value) { ++*value; }

unsigned update(unsigned input, bool enabled) {
  unsigned value = input;
  if (enabled) increment(&value);
  return value;
}
```

Semantic handles can be declared before choosing their value. A branch joins
only values established on every continuing arm:

```cpp
#include <loomcxx/buffer.h>
using Buffer = loom::type::buffer<const unsigned char>;

Buffer select(Buffer first, Buffer second, bool condition) {
  Buffer result;
  if (condition) result = first;
  else result = second;
  return result;
}
```

The declaration creates neither an allocation nor a default resource. The
selection imports as an ordinary SSA region result. The same rule applies to
pointers, views, encodings, pipeline handles, and records containing them. A
view's dynamic dimensions and encoding stay with its payload at every join.

C++ export preserves that complete value through branches, loops, returns, and
staged calls. Selecting between views of different lengths or layouts copies
the selected view as a whole. Dimensions and layouts used separately in
arithmetic, predicates, or new view construction retain their own expressions.
Transporting a complete view requires no separate C++ assignments for its
otherwise unobserved metadata.
Authored IR that independently observes a dependency hidden inside a source
parameter needs a corresponding source expression. If none exists, export
identifies the dependency and its containing value instead of adding a parameter
or changing the function's contract.

Record members can be initialized independently. Reading an initialized member
does not require the other members, and a loop can carry an initialized counter
while first constructing a buffer member in its body. A `do` loop executes that
first body before producing its result; a possibly zero-trip `while` or `for`
loop cannot establish an otherwise missing value for a subsequent read.

A read before initialization produces a source diagnostic. Returning or passing
a complete semantic record, including supplying its destructor's value
receiver, requires all transported members to be initialized. Native objects
retain their ordinary addressable-storage behavior, including guarded reads,
default member initializers, and destructors that observe only initialized
fields.

Automatic storage supports the same scalar and vector types as
typed pointer storage. The importer emits `buffer.alloca<private>` at the
object's declaration, using its source size and alignment, and initializes it
with a store preserving its access qualifiers. A declaration without an
initializer leaves storage uninitialized for an output-only helper to write.
Addressed scalar parameters receive private storage initialized from their
incoming value. Internal object parameters that require identity are constructed
directly in caller-owned storage and destroyed by the callee.
Pointers retain the same buffer and byte origin
through copies and borrowed helper returns. Automatic objects retain their C++
lifetimes; returning a pointer does not extend the pointee's lifetime. Taking an
address in an unevaluated operand or a discarded `if constexpr` arm does not
create storage.

Inlining and private-storage promotion belong to the shared compiler. For the
example above they replace the allocation, accesses, and helper call with a
conditional SSA result. Volatile and atomic observations retain memory effects;
addressing an object does not promise promotion. Scalars that need no storage
continue to import directly as SSA values. An aliased loop bound or induction
object uses a general loop so indirect mutations cannot be lost by counted-loop
lowering.

Fixed one-dimensional arrays of scalars use the same private storage
contract. Braced and parenthesized element initializers execute in order, with
each element stored before evaluating the next clause. Omitted elements are
value-initialized; a declaration without an initializer emits no stores.
Array bounds can be deduced from the initializer. Decay, element addresses, and
whole-array addresses preserve the same allocation:

```cpp
unsigned guarded_update(unsigned input, bool enabled) {
  unsigned values[3] = {37, input, 41};
  if (enabled) increment(&values[1]);
  return values[0] + values[1] + values[2];
}
```

After inlining, shared promotion can carry these three scalar cells through the
branch without temporary memory. Dynamic indexing and atomic or volatile
observations retain storage where needed. Direct indexing into a declared array
publishes the C++ in-bounds precondition using its fixed extent. This is a source
precondition, not a runtime bounds check.

Conditional expressions and short-circuit operands carry binding updates only
along the executed path. Incrementing vectors or floating-point values requires
additional type projections and produces a source diagnostic. Pointer
differences, comparisons, and truth conversions also produce source diagnostics.
Distinct-root choices import as ordinary buffer values; executing them requires
the selected Loom target to support buffer transport through those control-flow
edges. Exceptions and indirect calls require additional control-flow
projections and receive source diagnostics.

Volatile scalar and vector accesses through pointers, automatic objects, and
workgroup objects become `view.load/store<volatile>` and
`vector.load/store<volatile>`. The qualifier belongs to the accessed object:
a copied pointer or a pointer member
retains its pointee's observation semantics. Discarded reads, including explicit
casts to `void`, remain observable, and repeated accesses stay distinct through
optimization. Ordinary reads retain their usual optimization.

```cpp
unsigned observe(const volatile unsigned* input, volatile unsigned* output) {
  static_cast<void>(*input);
  unsigned first = *input;
  unsigned second = *input;
  *output = first;
  *output = second;
  return first + second;
}
```

Typed views use the same contract. A
`loom::type::view<loom::type::shape<...>, volatile unsigned>` preserves its
element qualifier through copies, helpers and subviews;
`loom::view::load` returns an ordinary scalar and `loom::view::store` accepts
one. A `const volatile` element permits observations but rejects stores.

Scalar and unmasked vector accesses can also select volatility per operation,
without qualifying other accesses through the same view:

```cpp
using Access = loom::memory_access;
unsigned ordinary = loom::view::load(values, 0);
unsigned observed = loom::view::load<Access::volatile_>(values, 0);
loom::view::store<Access::volatile_ | Access::root_in_bounds>(observed, values, 1);
```

The default selector, `loom::memory_access::inferred`, derives the observation
semantics from the source object type and is normally omitted. It does not
suppress the access: loads still read, and stores still write. Ordinary typed
objects infer `type_disjoint`; `may_alias` removes that particular promise.

The selector combines with the view's element qualifier; it cannot remove
volatility. `root_in_bounds` promises the complete physical access lies within
its allocation root, while logical view bounds remain checked. C++ export uses
these per-access selectors to preserve mixed ordinary and volatile observations,
including discarded reads and repeated stores. Atomic accesses retain their
separate ordering contract and reject the ordinary volatile selector.

Volatile supplies observable accesses, without atomicity, synchronization, or a
cache-coherence guarantee. Volatile scalar, vector, and top-level-qualified
aggregate locals receive private storage even when their address is never taken.
Top-level-qualified by-value parameters initialize that storage from the incoming
value. Owned volatile members, including nested records, bases, arrays, and native
vectors, keep their access qualifiers. Internal helper results and by-value
object parameters construct directly in their final storage, so transporting an
object adds no volatile reads or writes. Actual copies and assignments retain
their source accesses. A destructor observes the same object that was constructed.

```cpp
struct Observed {
  volatile unsigned value;
  Observed(unsigned input) : value(input) {}
  ~Observed() { value = 0; }
};
static Observed make(unsigned input) { return Observed(input); }
unsigned observe(unsigned input) {
  Observed object = make(input);  // One volatile initialization store.
  return object.value;           // One volatile read; cleanup then stores zero.
}
```

Volatile pointer objects need
storage for their buffer and byte origin; namespace-scope volatile objects need
global-storage projection. Neither can fold to an ordinary SSA initializer.

`continue` skips the remaining body of the innermost `for`, `while`, or
`do/while`. Updates before the exit survive; a `for` increment and a `do/while`
condition still execute. Nested blocks and conditionals may continue from
either arm, while a shared source tail appears only once in the imported IR.
Counted loops retain `scf.for` and their explicit unroll/pipeline schedules.
This includes sparse copies, filtered pointer streams, and scalar or vector
recurrences. Each iteration uses ordinary conditional regions; there is no
extra loop-carried exit state.

Kernels and ordinary functions can return early through guard chains, nested
blocks, conditionals, switches, and `for`, `while`, or `do/while` loops. The
importer emits `func.exit` around the real callable return, so no synthetic
returned flag, inactive payload, or private result slot flows through the
lexical continuation. A callable tail that cannot execute becomes
`func.unreachable`. Returning helpers retain structured bodies and can inline
inside ordinary loops on CPU, NPU, GPU, Wasm, and SPIR-V targets.

Serial unrolling preserves an exit-bearing loop in source order. Interleaved
unrolling and pipelining reject such a loop because executing later iterations
after an earlier return would change its effects. An authored incompatible
schedule therefore receives a diagnostic instead of being silently discarded.

Logical operators preserve contextual boolean conversions and evaluate their
right operand only in the selected `scf.if` region. Exact source goldens check
guarded loads, effectful helper ordering, discarded logical expressions, and
shared continuations. Target legalization independently enforces the backend's
control-flow requirements.

## Implementation boundaries

The public importer composes native libraries with the following ownership boundaries.

| Package | Contract |
| --- | --- |
| `source/` | One configured frontend invocation, provider and diagnostic handling, immutable facade lookup, and source locations copied into the output module. |
| `value/` | Source type/layout projection, scalar/vector SSA and buffer/origin representations, arithmetic, and memory access construction from already evaluated operands. |
| `control/` | Source-owned reference origins, projected write effects, function/iteration exits, and counted-loop eligibility. The analysis consumes source facts; the separate region builder constructs conditional arms before their result signatures are known. |
| `binding/` | Admission and construction for generated operation bindings, runtime imports, named scalar configs, kernel launch contracts, and explicit loop schedules. |
| `symbol/` | Root selection, reachable function identities, deterministic linkage names, and native function declarations or definitions with explicit contracts. |
| `lifetime/` | Frontend-selected destructors and retained source origins for temporary construction and materialization. |
| `receiver/` | Lexical current-object scopes and completed source subobjects. |
| `translation/` | AST-to-IR evaluation for selected function bodies and for check cases and scenarios. |

`import.cc` validates the public API request, owns the module and source diagnostics through verification, and publishes the verified result. The translation driver evaluates expressions, maintains source-symbol-to-SSA bindings, and constructs structured regions. Ordinary bodies and check bodies share the source partition that orders and names SSA components. A check body has its own evaluator for subjects, trials, and expectations.

A staged callee retains how each parameter splits into specializations and bindings. Call translation evaluates arguments in C++ order and writes each value to those two slices. Entry translation uses the same slices to reconstruct the source value. Structured branches and loops likewise use one ordered set of live subobjects for their signature, yields, and successor bindings.

The lifetime emitter tracks each completed construction until its full expression or lexical scope ends. It resolves a named object's current value at the cleanup edge. This preserves mutations made between construction and destruction, including those carried through branches.

For example, a cast first evaluates its operand in the driver and then calls
`Scalars::convert` with the SSA value, source and destination types, and source
owner for diagnostics. Function translation consumes `Functions::define`'s
body contract and builds one `ControlFlow` analysis. Loop construction queries
its retained writes and counted-loop proof instead of traversing the body again.
Workgroup allocation similarly retains its typed array view for later accesses.

The source owns AST, symbol, token, and layout storage until translation ends.
The module owns emitted IR, interned names, and copied locations independently
of that source. The public C adapter copies diagnostic source contents before
releasing the frontend. These ownership boundaries also apply when headers come
from a caller-supplied provider.
