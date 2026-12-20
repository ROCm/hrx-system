# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""STRUCTURE domain — count errors, terminators, and regions."""

from loom.errors import ErrorDef, ErrorDomain, ErrorParam, ParamKind, Severity

# ERR_STRUCTURE_001: Wrong operand count.
ERR_STRUCTURE_001 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=1,
    severity=Severity.ERROR,
    summary="Wrong operand count.",
    message="'{op_name}' has {actual_count} operands, expected {expected_count}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("actual_count", ParamKind.U32),
        ErrorParam("expected_count", ParamKind.U32),
    ),
)

# ERR_STRUCTURE_002: Wrong result count.
ERR_STRUCTURE_002 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=2,
    severity=Severity.ERROR,
    summary="Wrong result count.",
    message="'{op_name}' has {actual_count} results, expected {expected_count}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("actual_count", ParamKind.U32),
        ErrorParam("expected_count", ParamKind.U32),
    ),
)

# ERR_STRUCTURE_003: Wrong attribute count.
ERR_STRUCTURE_003 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=3,
    severity=Severity.ERROR,
    summary="Wrong attribute count.",
    message="'{op_name}' has {actual_count} attributes, expected {expected_count}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("actual_count", ParamKind.U32),
        ErrorParam("expected_count", ParamKind.U32),
    ),
)

# ERR_STRUCTURE_004: Wrong region count.
ERR_STRUCTURE_004 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=4,
    severity=Severity.ERROR,
    summary="Wrong region count.",
    message="'{op_name}' has {actual_count} regions, expected {expected_count}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("actual_count", ParamKind.U32),
        ErrorParam("expected_count", ParamKind.U32),
    ),
)

# ERR_STRUCTURE_005: Missing terminator in block.
ERR_STRUCTURE_005 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=5,
    severity=Severity.ERROR,
    summary="Missing terminator in block.",
    message="block in '{op_name}' region {region_index} is missing a terminator",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("region_index", ParamKind.U32),
    ),
)

# ERR_STRUCTURE_006: Single-block region has wrong block count.
ERR_STRUCTURE_006 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=6,
    severity=Severity.ERROR,
    summary="Single-block region has wrong block count.",
    message="'{op_name}' region {region_index} must have exactly one "
    "block, has {block_count}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("region_index", ParamKind.U32),
        ErrorParam("block_count", ParamKind.U32),
    ),
)

# ERR_STRUCTURE_007: BlockArgCount constraint violated.
ERR_STRUCTURE_007 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=7,
    severity=Severity.ERROR,
    summary="Region block argument count mismatch.",
    message="region has {actual_count} block arguments, expected {expected_count}",
    params=(
        ErrorParam("actual_count", ParamKind.U32),
        ErrorParam("expected_count", ParamKind.U32),
    ),
    fix_hint="Match the region entry argument count to its declared input tuple",
)

# ERR_STRUCTURE_008: YieldCountMatches violated.
ERR_STRUCTURE_008 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=8,
    severity=Severity.ERROR,
    summary="Yield must produce the correct number of values.",
    message="yield has {actual_count} operands, expected {expected_count}",
    params=(
        ErrorParam("actual_count", ParamKind.U32),
        ErrorParam("expected_count", ParamKind.U32),
    ),
    fix_hint="Yield exactly {expected_count} values",
)

# ERR_STRUCTURE_009: Unknown op kind.
ERR_STRUCTURE_009 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=9,
    severity=Severity.ERROR,
    summary="Unknown op kind.",
    message="unknown op kind {op_kind} in '{op_name}'",
    params=(
        ErrorParam("op_kind", ParamKind.U32),
        ErrorParam("op_name", ParamKind.STRING),
    ),
)

# ERR_STRUCTURE_010: Undeclared enum attribute value.
ERR_STRUCTURE_010 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=10,
    severity=Severity.ERROR,
    summary="Undeclared enum attribute value.",
    message="attribute '{attr_name}' has undeclared enum value {actual_value}",
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("actual_value", ParamKind.U32),
    ),
    fix_hint="'{attr_name}' must use one of its declared enum values",
)

# ERR_STRUCTURE_011: Operation not permitted at module level.
ERR_STRUCTURE_011 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=11,
    severity=Severity.ERROR,
    summary="Operation is not permitted at module level.",
    message=(
        "'{op_name}' cannot appear at module level (only symbol-defining or "
        "module-scope operations are allowed here)"
    ),
    params=(ErrorParam("op_name", ParamKind.STRING),),
    fix_hint="Move '{op_name}' inside a function body",
)

# ERR_STRUCTURE_012: Operation appears after a block terminator.
ERR_STRUCTURE_012 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=12,
    severity=Severity.ERROR,
    summary="Operation appears after a block terminator.",
    message="'{op_name}' appears after a block terminator",
    params=(ErrorParam("op_name", ParamKind.STRING),),
    fix_hint="Move '{op_name}' before the block terminator or remove the "
    "unreachable op",
)

# ERR_STRUCTURE_013: Two variadic fields disagree on element count.
ERR_STRUCTURE_013 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=13,
    severity=Severity.ERROR,
    summary="Variadic field count mismatch.",
    message="'{field_a}' has {actual_count} values but '{field_b}' has "
    "{expected_count}",
    params=(
        ErrorParam("field_a", ParamKind.STRING),
        ErrorParam("actual_count", ParamKind.U32),
        ErrorParam("field_b", ParamKind.STRING),
        ErrorParam("expected_count", ParamKind.U32),
    ),
    fix_hint="Ensure '{field_a}' and '{field_b}' have the same number of values",
)

# ERR_STRUCTURE_014: Attribute value violates a structural constraint.
ERR_STRUCTURE_014 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=14,
    severity=Severity.ERROR,
    summary="Attribute value violates a structural constraint.",
    message="attribute '{attr_name}' value {actual_value} must satisfy "
    "{expected_constraint}",
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("actual_value", ParamKind.I64),
        ErrorParam("expected_constraint", ParamKind.STRING),
    ),
    fix_hint="Choose an attribute value satisfying '{expected_constraint}'",
)

# ERR_STRUCTURE_015: Static threshold table is not ordered.
ERR_STRUCTURE_015 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=15,
    severity=Severity.ERROR,
    summary="Static threshold table is not ordered.",
    message="threshold table '{field_name}' is not ordered at entries "
    "{left_index} and {right_index}",
    params=(
        ErrorParam("field_name", ParamKind.STRING),
        ErrorParam("left_index", ParamKind.U32),
        ErrorParam("right_index", ParamKind.U32),
    ),
    fix_hint="Provide static thresholds in nondecreasing order",
)

# ERR_STRUCTURE_016: Operation traits are mutually incompatible.
ERR_STRUCTURE_016 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=16,
    severity=Severity.ERROR,
    summary="Operation traits are mutually incompatible.",
    message="'{op_name}' has incompatible traits {trait_a} and {trait_b}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("trait_a", ParamKind.STRING),
        ErrorParam("trait_b", ParamKind.STRING),
    ),
    fix_hint="Remove one of the incompatible traits from '{op_name}'",
)

# ERR_STRUCTURE_017: Callable body violates its effect contract.
ERR_STRUCTURE_017 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=17,
    severity=Severity.ERROR,
    summary="Callable body violates its effect contract.",
    message=(
        "'{op_name}' declares {contract_name} but its body has {read_count} "
        "read-like, {write_count} write-like, {convergent_count} convergent, "
        "{observable_count} independently observable, and "
        "{identity_count} fresh-resource effect(s)"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("contract_name", ParamKind.STRING),
        ErrorParam("read_count", ParamKind.U32),
        ErrorParam("write_count", ParamKind.U32),
        ErrorParam("convergent_count", ParamKind.U32),
        ErrorParam("observable_count", ParamKind.U32),
        ErrorParam("identity_count", ParamKind.U32),
    ),
    fix_hint=(
        "Remove the effect modifier or make the body satisfy its declared "
        "callable contract"
    ),
)

# ERR_STRUCTURE_018: Region terminator has the wrong op kind.
ERR_STRUCTURE_018 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=18,
    severity=Severity.ERROR,
    summary="Region terminator has the wrong op kind.",
    message=(
        "block in '{op_name}' region {region_index} must terminate with "
        "'{expected_terminator}' but found '{actual_terminator}'"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("region_index", ParamKind.U32),
        ErrorParam("expected_terminator", ParamKind.STRING),
        ErrorParam("actual_terminator", ParamKind.STRING),
    ),
    fix_hint="Use '{expected_terminator}' as the region terminator",
)

# ERR_STRUCTURE_019: Predicate list payload is missing.
ERR_STRUCTURE_019 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=19,
    severity=Severity.ERROR,
    summary="Predicate list payload is missing.",
    message=(
        "predicate list attribute '{attr_name}' has {predicate_count} "
        "entries but no payload"
    ),
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("predicate_count", ParamKind.U32),
    ),
    fix_hint="Provide a predicate payload for every list entry",
)

# ERR_STRUCTURE_020: Predicate kind is out of range.
ERR_STRUCTURE_020 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=20,
    severity=Severity.ERROR,
    summary="Predicate kind is out of range.",
    message=(
        "predicate list attribute '{attr_name}' entry {predicate_index} has "
        "kind {actual_kind}, but only {kind_count} kinds are defined"
    ),
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("predicate_index", ParamKind.U32),
        ErrorParam("actual_kind", ParamKind.U32),
        ErrorParam("kind_count", ParamKind.U32),
    ),
    fix_hint="Use a predicate kind from the predicate vocabulary",
)

# ERR_STRUCTURE_021: Predicate argument count mismatch.
ERR_STRUCTURE_021 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=21,
    severity=Severity.ERROR,
    summary="Predicate argument count mismatch.",
    message=(
        "predicate list attribute '{attr_name}' entry {predicate_index} "
        "('{predicate_name}') expects {expected_count} arguments, got "
        "{actual_count}"
    ),
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("predicate_index", ParamKind.U32),
        ErrorParam("predicate_name", ParamKind.STRING),
        ErrorParam("expected_count", ParamKind.U32),
        ErrorParam("actual_count", ParamKind.U32),
    ),
    fix_hint="Use the predicate arity defined by the predicate vocabulary",
)

# ERR_STRUCTURE_022: Predicate argument tag is out of range.
ERR_STRUCTURE_022 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=22,
    severity=Severity.ERROR,
    summary="Predicate argument tag is out of range.",
    message=(
        "predicate list attribute '{attr_name}' entry {predicate_index} "
        "argument {argument_index} has tag {actual_tag}, but only {tag_count} "
        "tags are defined"
    ),
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("predicate_index", ParamKind.U32),
        ErrorParam("argument_index", ParamKind.U32),
        ErrorParam("actual_tag", ParamKind.U32),
        ErrorParam("tag_count", ParamKind.U32),
    ),
    fix_hint="Use a predicate argument tag from the predicate vocabulary",
)

# ERR_STRUCTURE_023: Successor target is missing.
ERR_STRUCTURE_023 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=23,
    severity=Severity.ERROR,
    summary="Successor target is missing.",
    message="successor {successor_index} of '{op_name}' has no target block",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("successor_index", ParamKind.U32),
    ),
    fix_hint="Set every successor field to a block in the op's enclosing region",
)

# ERR_STRUCTURE_024: Successor target is outside the enclosing region.
ERR_STRUCTURE_024 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=24,
    severity=Severity.ERROR,
    summary="Successor target is outside the enclosing region.",
    message=(
        "successor {successor_index} of '{op_name}' targets a block outside "
        "the op's enclosing region"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("successor_index", ParamKind.U32),
    ),
    fix_hint="Branch only to blocks in the same region as the branch op",
)

# ERR_STRUCTURE_025: Successor argument count mismatch.
ERR_STRUCTURE_025 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=25,
    severity=Severity.ERROR,
    summary="Successor argument count mismatch.",
    message=(
        "successor {successor_index} of '{op_name}' passes {actual_count} "
        "arguments, expected {expected_count}"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("successor_index", ParamKind.U32),
        ErrorParam("actual_count", ParamKind.U32),
        ErrorParam("expected_count", ParamKind.U32),
    ),
    fix_hint="Pass one value per destination block argument",
)

# ERR_STRUCTURE_026: Successor argument type mismatch.
ERR_STRUCTURE_026 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=26,
    severity=Severity.ERROR,
    summary="Successor argument type mismatch.",
    message=(
        "successor {successor_index} argument {argument_index} of '{op_name}' "
        "has type {actual_type}, expected {expected_type}"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("successor_index", ParamKind.U32),
        ErrorParam("argument_index", ParamKind.U32),
        ErrorParam("actual_type", ParamKind.TYPE),
        ErrorParam("expected_type", ParamKind.TYPE),
    ),
    fix_hint="Pass a value whose type matches the destination block argument",
)

# ERR_STRUCTURE_027: String attribute value violates a structural constraint.
ERR_STRUCTURE_027 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=27,
    severity=Severity.ERROR,
    summary="String attribute value violates a structural constraint.",
    message=(
        "attribute '{attr_name}' value \"{actual_value}\" must satisfy "
        "{expected_constraint}"
    ),
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("actual_value", ParamKind.STRING),
        ErrorParam("expected_constraint", ParamKind.STRING),
    ),
    fix_hint="Choose a string value satisfying '{expected_constraint}'",
)

# ERR_STRUCTURE_029: Operation placement constraint violated.
ERR_STRUCTURE_029 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=29,
    severity=Severity.ERROR,
    summary="Operation placement constraint violated.",
    message=(
        "'{op_name}' violates {constraint_kind} ancestor placement for "
        "'{ancestor_name}' (observed ancestor: '{actual_ancestor}')"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("constraint_kind", ParamKind.STRING),
        ErrorParam("ancestor_name", ParamKind.STRING),
        ErrorParam("actual_ancestor", ParamKind.STRING),
    ),
    fix_hint="Move '{op_name}' to a region satisfying its placement contract",
)

# ERR_STRUCTURE_030: Operation order constraint violated.
ERR_STRUCTURE_030 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=30,
    severity=Severity.ERROR,
    summary="Operation order constraint violated.",
    message="'{op_name}' must appear {placement} '{reference_name}'",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("placement", ParamKind.STRING),
        ErrorParam("reference_name", ParamKind.STRING),
    ),
    fix_hint="Move '{op_name}' to the required position in its block",
)

# ERR_STRUCTURE_031: Operation block placement constraint violated.
ERR_STRUCTURE_031 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=31,
    severity=Severity.ERROR,
    summary="Operation block placement constraint violated.",
    message="'{op_name}' must appear in {expected_block}, found {actual_block}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("expected_block", ParamKind.STRING),
        ErrorParam("actual_block", ParamKind.STRING),
    ),
    fix_hint="Move '{op_name}' to the required block",
)

# ERR_STRUCTURE_032: Referenced value origin is structurally invalid.
ERR_STRUCTURE_032 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=32,
    severity=Severity.ERROR,
    summary="Referenced value origin is structurally invalid.",
    message=("'{op_name}' field '{field_name}' must reference {required_origin}"),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("field_name", ParamKind.STRING),
        ErrorParam("required_origin", ParamKind.STRING),
    ),
    fix_hint="Use a value produced by the required structural origin",
)

# ERR_STRUCTURE_033: Referenced value owner does not match.
ERR_STRUCTURE_033 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=33,
    severity=Severity.ERROR,
    summary="Referenced value owner does not match.",
    message=(
        "'{op_name}' field '{field_name}' references a value owned by a "
        "different {owner_kind}"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("field_name", ParamKind.STRING),
        ErrorParam("owner_kind", ParamKind.STRING),
    ),
    fix_hint="Use a value owned by the same enclosing operation",
)

# ERR_STRUCTURE_034: Call effect contract exceeds its callee contract.
ERR_STRUCTURE_034 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=34,
    severity=Severity.ERROR,
    summary="Call effect contract exceeds its callee contract.",
    message=(
        "'{op_name}' promises {contract_name}, but callee '@{callee_name}' "
        "does not have a compatible effect contract"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("contract_name", ParamKind.STRING),
        ErrorParam("callee_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Remove the call effect marker or give the direct callee a compatible "
        "contract after proving its body satisfies it"
    ),
)

# ERR_STRUCTURE_035: Counted loop step is not proven positive.
ERR_STRUCTURE_035 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=35,
    severity=Severity.ERROR,
    summary="Counted loop step is not proven positive.",
    message="{pass_name} requires {op_name} step to be fact-proven positive",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("pass_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Refine the loop step facts or normalize the loop before converting "
        "structured control flow to CFG"
    ),
)

# ERR_STRUCTURE_036: CFG conversion cannot preserve tied result ownership.
ERR_STRUCTURE_036 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=36,
    severity=Severity.ERROR,
    summary="CFG conversion cannot preserve tied result ownership.",
    message="{pass_name} cannot preserve tied result ownership on {op_name}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("pass_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Lower ownership transfers before CFG conversion or keep the "
        "structured op until CFG block arguments can model the transfer"
    ),
)

# ERR_STRUCTURE_038: Collective control is not uniform at its execution scope.
ERR_STRUCTURE_038 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=38,
    severity=Severity.ERROR,
    summary="Collective control is not uniform at its execution scope.",
    message=(
        "'{op_name}' requires {required_uniform_scope}-uniform "
        "{control_kind} '{control_value}' "
        "from '{control_op_name}', but its control distribution is "
        "{control_distribution}"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("required_uniform_scope", ParamKind.STRING),
        ErrorParam("control_kind", ParamKind.STRING),
        ErrorParam("control_value", ParamKind.STRING),
        ErrorParam("control_op_name", ParamKind.STRING),
        ErrorParam("control_distribution", ParamKind.STRING),
    ),
    fix_hint=(
        "Move the collective before partial exits and outside divergent branches, "
        "or ensure every invocation in its scope takes the same path"
    ),
)

# ERR_STRUCTURE_039: Low packet operation conflicts with descriptor form.
ERR_STRUCTURE_039 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=39,
    severity=Severity.ERROR,
    summary="Low packet operation conflicts with descriptor form.",
    message=(
        "low function '{function_name}' packet '{packet_key}' uses "
        "'{actual_op_name}', but its descriptor requires '{expected_op_name}'"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("packet_key", ParamKind.STRING),
        ErrorParam("actual_op_name", ParamKind.STRING),
        ErrorParam("expected_op_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Represent '{packet_key}' with '{expected_op_name}' or select a "
        "descriptor whose canonical form is '{actual_op_name}'"
    ),
)

# ERR_STRUCTURE_040: Aggregate attribute count and payload disagree.
ERR_STRUCTURE_040 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=40,
    severity=Severity.ERROR,
    summary="Aggregate attribute count and payload disagree.",
    message=(
        "attribute '{attr_name}' has {element_count} elements and payload "
        "presence {payload_present}"
    ),
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("element_count", ParamKind.U32),
        ErrorParam("payload_present", ParamKind.BOOL),
    ),
    fix_hint=(
        "Use a non-null payload for a non-empty aggregate and a null payload "
        "for an empty aggregate"
    ),
)

# ERR_STRUCTURE_041: Parameterized attribute family is not registered.
ERR_STRUCTURE_041 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=41,
    severity=Severity.ERROR,
    summary="Parameterized attribute family is not registered.",
    message=(
        "attribute '{attr_name}' references unregistered parameterized family "
        "kind {family_kind}"
    ),
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("family_kind", ParamKind.U32),
    ),
    fix_hint="Construct '{attr_name}' from a family registered in the active context",
)

# ERR_STRUCTURE_042: Parameterized attribute family mismatch.
ERR_STRUCTURE_042 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=42,
    severity=Severity.ERROR,
    summary="Parameterized attribute family mismatch.",
    message=(
        "attribute '{attr_name}' has family '{actual_family}', expected "
        "'{expected_family}'"
    ),
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("actual_family", ParamKind.STRING),
        ErrorParam("expected_family", ParamKind.STRING),
    ),
    fix_hint="Construct '{attr_name}' with the declared parameterized family",
)

# ERR_STRUCTURE_043: Parameterized attribute slot count mismatch.
ERR_STRUCTURE_043 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=43,
    severity=Severity.ERROR,
    summary="Parameterized attribute slot count mismatch.",
    message=(
        "attribute '{attr_name}' has {actual_count} parameter slots, expected "
        "{expected_count}"
    ),
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("actual_count", ParamKind.U32),
        ErrorParam("expected_count", ParamKind.U32),
    ),
    fix_hint="Construct '{attr_name}' through its generated family builder",
)

# ERR_STRUCTURE_044: Required parameterized attribute parameter is absent.
ERR_STRUCTURE_044 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=44,
    severity=Severity.ERROR,
    summary="Required parameterized attribute parameter is absent.",
    message="required parameter '{attr_name}' is absent",
    params=(ErrorParam("attr_name", ParamKind.STRING),),
    fix_hint="Provide a value for required parameter '{attr_name}'",
)

# ERR_STRUCTURE_045: Aggregate attribute nesting is too deep.
ERR_STRUCTURE_045 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=45,
    severity=Severity.ERROR,
    summary="Aggregate attribute nesting is too deep.",
    message=(
        "attribute '{attr_name}' exceeds the maximum aggregate nesting depth "
        "of {max_depth}"
    ),
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("max_depth", ParamKind.U32),
    ),
    fix_hint="Flatten nested dictionary and parameterized attribute values",
)

# ERR_STRUCTURE_046: Signed enum-set word count exceeds its stable domain.
ERR_STRUCTURE_046 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=46,
    severity=Severity.ERROR,
    summary="Signed enum-set word count exceeds its stable domain.",
    message=(
        "attribute '{attr_name}' has {word_count} words per polarity, max "
        "{max_word_count}"
    ),
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("word_count", ParamKind.U32),
        ErrorParam("max_word_count", ParamKind.U32),
    ),
    fix_hint="Remove assertions outside the stable byte enum domain",
)

# ERR_STRUCTURE_047: Signed enum-set value has contradictory assertions.
ERR_STRUCTURE_047 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=47,
    severity=Severity.ERROR,
    summary="Signed enum-set value has contradictory assertions.",
    message=(
        "attribute '{attr_name}' asserts stable enum value {enum_value} both "
        "positively and negatively"
    ),
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("enum_value", ParamKind.U32),
    ),
    fix_hint="Keep exactly one polarity for each explicitly asserted value",
)

# ERR_STRUCTURE_048: Signed enum-set payload is not canonically trimmed.
ERR_STRUCTURE_048 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=48,
    severity=Severity.ERROR,
    summary="Signed enum-set payload is not canonically trimmed.",
    message=(
        "attribute '{attr_name}' has {word_count} words per polarity but "
        "canonical form requires {canonical_word_count}"
    ),
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("word_count", ParamKind.U32),
        ErrorParam("canonical_word_count", ParamKind.U32),
    ),
    fix_hint="Remove trailing word pairs with no positive or negative assertions",
)

# ERR_STRUCTURE_049: Module-scope operation is nested.
ERR_STRUCTURE_049 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=49,
    severity=Severity.ERROR,
    summary="Module-scope operation is nested.",
    message="'{op_name}' may appear only as a direct child of the module body",
    params=(ErrorParam("op_name", ParamKind.STRING),),
    fix_hint="Move '{op_name}' to the module body",
)

# ERR_STRUCTURE_050: Symbol set is not strictly ordered.
ERR_STRUCTURE_050 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=50,
    severity=Severity.ERROR,
    summary="Symbol set is not strictly ordered.",
    message=(
        "attribute '{attr_name}' symbol set places '@{current_name}' "
        "after '@{previous_name}'"
    ),
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("current_name", ParamKind.STRING),
        ErrorParam("previous_name", ParamKind.STRING),
    ),
    fix_hint="Sort symbol names and remove duplicate entries",
)

# ERR_STRUCTURE_051: Duplicate keyed module record.
ERR_STRUCTURE_051 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=51,
    severity=Severity.ERROR,
    summary="Duplicate keyed module record.",
    message="duplicate '{op_name}' module record with key '{record_key}'",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("record_key", ParamKind.STRING),
    ),
    fix_hint="Merge the duplicate records or give each record a unique key",
)

# ERR_STRUCTURE_052: Launch configuration has observable effects.
ERR_STRUCTURE_052 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=52,
    severity=Severity.ERROR,
    summary="Launch configuration has observable effects.",
    message=(
        "'{op_name}' launch configuration has {read_count} read-like, "
        "{write_count} write-like, {convergent_count} convergent, and "
        "{observable_count} independently observable effect(s)"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("read_count", ParamKind.U32),
        ErrorParam("write_count", ParamKind.U32),
        ErrorParam("convergent_count", ParamKind.U32),
        ErrorParam("observable_count", ParamKind.U32),
    ),
    fix_hint=(
        "Express launch configuration as a pure function of workload arguments "
        "and immutable compilation inputs"
    ),
)

# ERR_STRUCTURE_053: Non-command effect in a command program.
ERR_STRUCTURE_053 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=53,
    severity=Severity.ERROR,
    summary="Non-command effect in a command program.",
    message=(
        "'{op_name}' has effects that are neither deterministic read-only "
        "preparation nor an explicit command"
    ),
    params=(ErrorParam("op_name", ParamKind.STRING),),
    fix_hint=(
        "Use an explicit command operation for writes and observable work, or "
        "declare deterministic reads with a read-only callable contract"
    ),
)

# ERR_STRUCTURE_054: Inconsistent native scheduling scope nesting.
ERR_STRUCTURE_054 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=54,
    severity=Severity.ERROR,
    summary="Inconsistent native scheduling scope nesting.",
    message="'{op_name}' has invalid scheduling scope nesting: {reason_key}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("reason_key", ParamKind.STRING),
    ),
    fix_hint=(
        "Use schedule(phased) for a function-owned scope, or pair explicit "
        "low.schedule.begin/end controls. Keep explicit nesting identical on "
        "incoming control-flow edges. low.schedule.phase requires an active "
        "scope; low.schedule.end cannot close the implicit function scope"
    ),
)

# ERR_STRUCTURE_055: Branch targets a function entry block.
ERR_STRUCTURE_055 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=55,
    severity=Severity.ERROR,
    summary="Branch targets a function entry block.",
    message=(
        "successor {successor_index} of '{op_name}' targets the function entry block"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("successor_index", ParamKind.U32),
    ),
    fix_hint=(
        "Branch to a separate loop header so function arguments retain their "
        "initial values"
    ),
)

# ERR_STRUCTURE_056: Invalid split-barrier phase lifetime.
ERR_STRUCTURE_056 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=56,
    severity=Severity.ERROR,
    summary="Invalid split-barrier phase lifetime.",
    message=("{phase_name} found invalid split-barrier state at '{op_name}': {reason}"),
    params=(
        ErrorParam("phase_name", ParamKind.STRING),
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("reason", ParamKind.STRING),
    ),
    fix_hint=(
        "Pair every kernel.barrier.arrive with its unique wait on every path, "
        "and keep other convergent operations and impure calls outside that "
        "interval"
    ),
)

# ERR_STRUCTURE_057: Variadic field has fewer values than its minimum.
ERR_STRUCTURE_057 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=57,
    severity=Severity.ERROR,
    summary="Variadic field has too few values.",
    message="'{op_name}' field '{field_name}' has {actual_count} values, "
    "expected at least {minimum_count}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("field_name", ParamKind.STRING),
        ErrorParam("actual_count", ParamKind.U32),
        ErrorParam("minimum_count", ParamKind.U32),
    ),
)

# ERR_STRUCTURE_058: Forbidden effect in launch configuration.
ERR_STRUCTURE_058 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=58,
    severity=Severity.ERROR,
    summary="Forbidden effect in launch configuration.",
    message="'{op_name}' has {effect_kind}, which launch configuration cannot execute",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("effect_kind", ParamKind.STRING),
    ),
    fix_hint=(
        "Keep launch configuration deterministic and limit memory access to "
        "loads from explicit workload buffers or views"
    ),
)

# ERR_STRUCTURE_059: Unsupported read in launch configuration.
ERR_STRUCTURE_059 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=59,
    severity=Severity.ERROR,
    summary="Unsupported read in launch configuration.",
    message=(
        "'{op_name}' reads memory without exposing a deterministic load storage operand"
    ),
    params=(ErrorParam("op_name", ParamKind.STRING),),
    fix_hint=(
        "Use a MemoryAccess load from an explicit buffer or view workload argument"
    ),
)

# ERR_STRUCTURE_060: Launch configuration reads hidden storage.
ERR_STRUCTURE_060 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=60,
    severity=Severity.ERROR,
    summary="Launch configuration reads hidden storage.",
    message=(
        "'{op_name}' reads storage that is not derived from a launch workload argument"
    ),
    params=(ErrorParam("op_name", ParamKind.STRING),),
    fix_hint="Pass the buffer or view explicitly as a kernel workload argument",
)

# ERR_STRUCTURE_061: Static launch geometry depends on workload storage.
ERR_STRUCTURE_061 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=61,
    severity=Severity.ERROR,
    summary="Static launch geometry depends on workload storage.",
    message=(
        "kernel.launch.config field '{field_name}' depends on data read from "
        "workload storage"
    ),
    params=(ErrorParam("field_name", ParamKind.STRING),),
    fix_hint=(
        "Keep workgroup and cluster sizes independent of workload storage; "
        "only workgroup counts may depend on loaded data"
    ),
)

# ERR_STRUCTURE_062: Workgroup count is not representable as u32.
ERR_STRUCTURE_062 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=62,
    severity=Severity.ERROR,
    summary="Workgroup count is not representable as u32.",
    message=(
        "kernel.launch.config field '{field_name}' depends on workload "
        "storage and has inferred range [{range_lower}, {range_upper}]"
    ),
    params=(
        ErrorParam("field_name", ParamKind.STRING),
        ErrorParam("range_lower", ParamKind.I64),
        ErrorParam("range_upper", ParamKind.I64),
    ),
    fix_hint=(
        "Use unsigned 32-bit workload data or constrain the computed count "
        "to the inclusive range [0, 4294967295]"
    ),
)

# ERR_STRUCTURE_063: Physical dispatch targets a configured kernel.
ERR_STRUCTURE_063 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=63,
    severity=Severity.ERROR,
    summary="Physical dispatch targets a configured kernel.",
    message="'kernel.dispatch' targets configured kernel '@{kernel_name}'",
    params=(ErrorParam("kernel_name", ParamKind.STRING),),
    fix_hint=(
        "Use kernel.launch with the kernel's workload operands, or dispatch a "
        "resolved kernel.entry.decl"
    ),
)

# ERR_STRUCTURE_064: Numeric attribute violates a structural constraint.
ERR_STRUCTURE_064 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=64,
    severity=Severity.ERROR,
    summary="Numeric attribute value violates a structural constraint.",
    message="attribute '{attr_name}' value {actual_value} must satisfy "
    "{expected_constraint}",
    params=(
        ErrorParam("attr_name", ParamKind.STRING),
        ErrorParam("actual_value", ParamKind.STRING),
        ErrorParam("expected_constraint", ParamKind.STRING),
    ),
    fix_hint="Choose an attribute value satisfying '{expected_constraint}'",
)

# ERR_STRUCTURE_065: Value tuple does not close over its carrier type.
ERR_STRUCTURE_065 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=65,
    severity=Severity.ERROR,
    summary="Value tuple does not match its carrier dependencies.",
    message=(
        "value tuple '{field_name}' must contain exactly the SSA dependencies "
        "referenced by its trailing {carrier_constraint} carrier"
    ),
    params=(
        ErrorParam("field_name", ParamKind.STRING),
        ErrorParam("carrier_constraint", ParamKind.STRING),
    ),
    fix_hint=(
        "Place the carrier's dynamic dimensions and encoding references before "
        "the carrier in structural order"
    ),
)

# ERR_STRUCTURE_066: CFG conversion would violate a single-block region.
ERR_STRUCTURE_066 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=66,
    severity=Severity.ERROR,
    summary="CFG conversion would violate a single-block region.",
    message=(
        "{pass_name} cannot lower '{op_name}' because its containing region "
        "must remain single-block"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("pass_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Move runtime control to a CFG-capable nested region such as "
        "pipeline.serial, or fold or fully unroll it before CFG conversion"
    ),
)

# ERR_STRUCTURE_067: Region does not identify its slot in the owner.
ERR_STRUCTURE_067 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=67,
    severity=Severity.ERROR,
    summary="Region owner or slot does not match its containing operation.",
    message="'{op_name}' region {region_index} records a different owner or slot",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("region_index", ParamKind.U32),
    ),
    fix_hint="Attach the region through its containing operation",
)

# ERR_STRUCTURE_068: Boundary flags must align with arguments and results.
ERR_STRUCTURE_068 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=68,
    severity=Severity.ERROR,
    summary="Signature flags count does not match the signature.",
    message="signature flags have {actual_count} entries, expected {expected_count}",
    params=(
        ErrorParam("actual_count", ParamKind.U32),
        ErrorParam("expected_count", ParamKind.U32),
    ),
)

# ERR_STRUCTURE_069: Shallow storage access applies only to buffer/view arguments.
ERR_STRUCTURE_069 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=69,
    severity=Severity.ERROR,
    summary="Argument access requires a buffer or view.",
    message=(
        "argument {argument_index} has type {argument_type}; "
        "access bounds require a buffer or view"
    ),
    params=(
        ErrorParam("argument_index", ParamKind.U32),
        ErrorParam("argument_type", ParamKind.TYPE),
    ),
)

# ERR_STRUCTURE_070: A body's inferred effects exceed its parameter promise.
ERR_STRUCTURE_070 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=70,
    severity=Severity.ERROR,
    summary="Function body violates an argument access bound.",
    message=(
        "argument {argument_index} declares access = {access}, "
        "but its uses permit {violation}"
    ),
    params=(
        ErrorParam("argument_index", ParamKind.U32),
        ErrorParam("access", ParamKind.STRING),
        ErrorParam("violation", ParamKind.STRING),
    ),
)

# ERR_STRUCTURE_071: Reserved bits and misplaced flag values are not admitted.
ERR_STRUCTURE_071 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=71,
    severity=Severity.ERROR,
    summary="Unsupported signature flags.",
    message="signature value {value_index} has unsupported flags {flags}",
    params=(
        ErrorParam("value_index", ParamKind.U32),
        ErrorParam("flags", ParamKind.U32),
    ),
)

ERR_STRUCTURE_072 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=72,
    severity=Severity.ERROR,
    summary="Invalid error handling scope or exit.",
    message="{op_name} {requirement}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("requirement", ParamKind.STRING),
    ),
)

ERR_STRUCTURE_073 = ErrorDef(
    domain=ErrorDomain.STRUCTURE,
    code=73,
    severity=Severity.ERROR,
    summary="An unhandled raise requires a throws declaration.",
    message="{op_name} can raise out of '@{function}' without throws",
    fix_hint=(
        "Catch the raise with scf.try or declare throws on the enclosing "
        "function or template family"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("function", ParamKind.STRING),
    ),
)

ALL_STRUCTURE_ERRORS: tuple[ErrorDef, ...] = (
    ERR_STRUCTURE_001,
    ERR_STRUCTURE_002,
    ERR_STRUCTURE_003,
    ERR_STRUCTURE_004,
    ERR_STRUCTURE_005,
    ERR_STRUCTURE_006,
    ERR_STRUCTURE_007,
    ERR_STRUCTURE_008,
    ERR_STRUCTURE_009,
    ERR_STRUCTURE_010,
    ERR_STRUCTURE_011,
    ERR_STRUCTURE_012,
    ERR_STRUCTURE_013,
    ERR_STRUCTURE_014,
    ERR_STRUCTURE_015,
    ERR_STRUCTURE_016,
    ERR_STRUCTURE_017,
    ERR_STRUCTURE_018,
    ERR_STRUCTURE_019,
    ERR_STRUCTURE_020,
    ERR_STRUCTURE_021,
    ERR_STRUCTURE_022,
    ERR_STRUCTURE_023,
    ERR_STRUCTURE_024,
    ERR_STRUCTURE_025,
    ERR_STRUCTURE_026,
    ERR_STRUCTURE_027,
    ERR_STRUCTURE_029,
    ERR_STRUCTURE_030,
    ERR_STRUCTURE_031,
    ERR_STRUCTURE_032,
    ERR_STRUCTURE_033,
    ERR_STRUCTURE_034,
    ERR_STRUCTURE_035,
    ERR_STRUCTURE_036,
    ERR_STRUCTURE_038,
    ERR_STRUCTURE_039,
    ERR_STRUCTURE_040,
    ERR_STRUCTURE_041,
    ERR_STRUCTURE_042,
    ERR_STRUCTURE_043,
    ERR_STRUCTURE_044,
    ERR_STRUCTURE_045,
    ERR_STRUCTURE_046,
    ERR_STRUCTURE_047,
    ERR_STRUCTURE_048,
    ERR_STRUCTURE_049,
    ERR_STRUCTURE_050,
    ERR_STRUCTURE_051,
    ERR_STRUCTURE_052,
    ERR_STRUCTURE_053,
    ERR_STRUCTURE_054,
    ERR_STRUCTURE_055,
    ERR_STRUCTURE_056,
    ERR_STRUCTURE_057,
    ERR_STRUCTURE_058,
    ERR_STRUCTURE_059,
    ERR_STRUCTURE_060,
    ERR_STRUCTURE_061,
    ERR_STRUCTURE_062,
    ERR_STRUCTURE_063,
    ERR_STRUCTURE_064,
    ERR_STRUCTURE_065,
    ERR_STRUCTURE_066,
    ERR_STRUCTURE_067,
    ERR_STRUCTURE_068,
    ERR_STRUCTURE_069,
    ERR_STRUCTURE_070,
    ERR_STRUCTURE_071,
    ERR_STRUCTURE_072,
    ERR_STRUCTURE_073,
)
