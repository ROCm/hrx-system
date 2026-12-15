# Loom bytecode

This package owns Loom's canonical binary format, structured malformed-input
diagnostics, retained metadata index, and full module reader and writer.
Bytecode is untrusted at the public `loom_bytecode_read_*` boundary. Successful
reads produce verified bounds and table relationships that downstream reader
stages consume directly.

## Low register types

A register type carries a descriptor-set ID, a 16-bit class ID in that set,
a unit count, and an optional value type. The class ID directly indexes the
target's register table. Each assignment is permanent. Retiring a class leaves
its slot empty, and a feature subset can leave classes unavailable.

Indexing and signature comparisons use the numeric pair without loading a
target. When materializing a module or selected symbols with a Low environment,
the reader checks that each reached class is available. An unused provider can
refer to classes the compiler does not support.

## Input diagnostics

Private readers return a Boolean indicating whether decoding can continue.
An input error increments `loom_bytecode_read_result_t::error_count` and
emits a structured `BYTECODE` diagnostic if the caller supplied a sink.
The public read returns OK and withholds the rejected output. Allocation,
diagnostic-sink, and other infrastructure failures transfer their original
status to the caller. Semantic IR verification follows materialization.
