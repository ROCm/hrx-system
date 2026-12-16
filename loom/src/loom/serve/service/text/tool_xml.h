// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_TOOL_XML_H_
#define LOOM_SERVE_SERVICE_TEXT_TOOL_XML_H_

#include "iree/base/api.h"
#include "iree/vm/environment.h"
#include "iree/vm/module.h"

#ifdef __cplusplus
extern "C" {
#endif

// Creates tools.parse_xml(schemas: buffer, text: buffer, truncated: i64).
// Both buffers contain UTF-8. Each <tool_call> encloses one or more complete
// <function=NAME> elements. The result is a flat JSON array in source order
// with one record per function, JSON-encoded argument strings, and no IDs.
// The first literal </parameter> ends a value. Other tags in the value are
// data. Parameter type hints distinguish literal strings from JSON values.
// Unknown arguments remain literal strings, and duplicate members retain
// their original order. The harness owns schema validation, permissions, and
// execution.
// With truncated != 0, an incomplete but well-formed prefix of the final
// wrapper contributes no records. Only functions in closed wrappers count
// toward the call limit. Malformed framing fails the entire list. With
// truncated == 0, incomplete framing also fails.
// Model programs select this grammar by importing it. Native chat handling
// consumes only the returned function records. The environment must outlive
// the module and every returned buffer.
iree_status_t loom_serve_text_tool_xml_module_create(
    iree_vm_environment_t* environment, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_TOOL_XML_H_
