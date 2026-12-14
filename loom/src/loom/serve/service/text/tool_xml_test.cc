// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/tool_xml.h"

#include <algorithm>
#include <random>
#include <string>
#include <vector>

#include "iree/base/internal/json.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/buffer.h"
#include "iree/vm/sync.h"
#include "loom/runtime/program/program.h"

namespace {

class ToolXmlTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(
        iree_vm_environment_allocate(host_allocator_, &environment_));
    IREE_ASSERT_OK(iree_vm_ref_types_resolve(
        iree_vm_environment_lookup_ref_type_table(environment_, IREE_SV("vm")),
        &types_));
    IREE_ASSERT_OK(loom_serve_text_tool_xml_module_create(
        environment_, host_allocator_, &module_));
    IREE_ASSERT_OK(loom_runtime_program_link(module_, {nullptr, 0},
                                             host_allocator_, &program_));
    IREE_ASSERT_OK(iree_vm_process_lookup_function(
        loom_runtime_program_process(program_), IREE_SV("tools"),
        IREE_SV("parse_xml"), &parse_));
  }

  void TearDown() override {
    loom_runtime_program_free(program_);
    iree_vm_module_release(module_);
    iree_vm_environment_free(environment_);
  }

  iree_vm_variant_t Text(iree_string_view_t text) {
    iree_vm_buffer_t* buffer = nullptr;
    IREE_CHECK_OK(
        iree_vm_buffer_clone(IREE_VM_BUFFER_ACCESS_FLAG_READ,
                             iree_make_const_byte_span(text.data, text.size), 1,
                             host_allocator_, &buffer));
    return iree_vm_buffer_variant_from_ptr_move(&types_, &buffer);
  }

  iree_status_t Parse(iree_string_view_t text, bool truncated,
                      std::string* out_calls) {
    return Parse(text,
                 IREE_SV(
                     R"([{"type":"function","function":{"name":"search",
          "parameters":{"type":"object","properties":{
            "query":{"type":"string"},"limit":{"type":"integer"}},
            "required":["query"]}}}])"),
                 truncated, out_calls);
  }

  iree_status_t Parse(iree_string_view_t text, iree_string_view_t schemas,
                      bool truncated, std::string* out_calls) {
    out_calls->clear();
    iree_vm_variant_t arguments[] = {
        Text(schemas),
        Text(text),
        iree_vm_variant_from_i64(truncated),
    };
    iree_vm_variant_t result = iree_vm_variant_empty();
    auto status =
        iree_vm_invoke(loom_runtime_program_invocation(program_), parse_,
                       iree_vm_variant_span_from_array(arguments),
                       iree_vm_variant_span_from_ptr(&result, 1));
    if (iree_status_is_ok(status)) {
      iree_vm_buffer_t* buffer = nullptr;
      status =
          iree_vm_buffer_ptr_from_variant_borrowed(&types_, result, &buffer);
      iree_const_byte_span_t bytes = iree_const_byte_span_empty();
      if (iree_status_is_ok(status)) {
        status = iree_vm_buffer_map_read(buffer, 0,
                                         iree_vm_buffer_length(buffer), &bytes);
      }
      if (iree_status_is_ok(status)) {
        out_calls->assign(reinterpret_cast<const char*>(bytes.data),
                          bytes.data_length);
      }
    } else {
      EXPECT_TRUE(iree_vm_variant_is_empty(result));
    }
    iree_vm_variant_reset(&result);
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
    return status;
  }

  iree_status_t Parse(iree_string_view_t text, std::string* out_calls) {
    return Parse(text, /*truncated=*/false, out_calls);
  }

  iree_status_t Parse(iree_string_view_t text, iree_string_view_t schemas,
                      std::string* out_calls) {
    return Parse(text, schemas, /*truncated=*/false, out_calls);
  }

  // Allocation policy for the real native module and its invocation.
  const iree_allocator_t host_allocator_ = iree_allocator_system();
  // Type owner outliving the module, program, and result buffers.
  iree_vm_environment_t* environment_ = nullptr;
  // Canonical identities used to exchange UTF-8 buffers with the native codec.
  iree_vm_ref_types_t types_ = {};
  // Production schema-aware codec, retained by the linked program.
  iree_vm_module_t* module_ = nullptr;
  // Shared invocation reused after both successful and failed completions.
  loom_runtime_program_t* program_ = nullptr;
  // Native export resolved from the linked program.
  iree_vm_function_t parse_ = {};
};

TEST_F(ToolXmlTest, GeneratedArgumentsPreserveDeclaredTypesAndStringContent) {
  std::string calls;
  IREE_ASSERT_OK(
      Parse(IREE_SV("<tool_call><function=search>"
                    "<parameter=query>\n\"λ\"\n</parameter>"
                    "<parameter=limit>3</parameter></function></tool_call>"),
            &calls));
  EXPECT_EQ(
      calls,
      R"([{"type":"function","function":{"name":"search","arguments":"{\"query\":\"\\\"λ\\\"\",\"limit\":3}"}}])");
}

TEST_F(ToolXmlTest, InvalidLaterCallPublishesNothingAndInvocationIsReusable) {
  const std::string valid =
      "<tool_call><function=search><parameter=query>kept</parameter>"
      "</function></tool_call>";
  struct Failure {
    // Invalid second call following an otherwise valid first call.
    const char* text;
    // Diagnostic identifying the generated tool and invalid argument.
    const char* message;
  };
  const Failure failures[] = {
      {"<tool_call><function=search", "unterminated generated tool name"},
      {"<tool_call><function=search><parameter=query>cut off",
       "unterminated generated parameter"},
      {"<tool_call><function=search></function>generated-private-canary",
       "generated tool call expected '</tool_call>'"},
  };
  for (const auto& failure : failures) {
    SCOPED_TRACE(failure.text);
    const std::string text = valid + failure.text;
    std::string calls;
    auto status =
        Parse(iree_make_string_view(text.data(), text.size()), &calls);
    EXPECT_EQ(iree_status_code(status), IREE_STATUS_INVALID_ARGUMENT);
    const auto message = iree_status_message(status);
    const std::string diagnostic(message.data, message.size);
    EXPECT_NE(diagnostic.find(failure.message), std::string::npos);
    EXPECT_NE(diagnostic.find("tool call 1 at byte "), std::string::npos);
    EXPECT_EQ(diagnostic.find("generated-private-canary"), std::string::npos);
    iree_status_free(status);
    EXPECT_TRUE(calls.empty());
    IREE_ASSERT_OK(
        Parse(iree_make_string_view(valid.data(), valid.size()), &calls));
    EXPECT_EQ(
        calls,
        R"([{"type":"function","function":{"name":"search","arguments":"{\"query\":\"kept\"}"}}])");
  }
}

TEST_F(ToolXmlTest, EmptyOutputDoesNotInspectUnusedSchemas) {
  std::string calls;
  IREE_ASSERT_OK(Parse(IREE_SV("\r\n\t"), IREE_SV("unused"), &calls));
  EXPECT_EQ(calls, "[]");
}

TEST_F(ToolXmlTest, TokenLimitAtEveryBytePublishesOnlyCompleteCalls) {
  const std::string call =
      "<tool_call>\n<function=search>\n"
      "<parameter=query>\nhello\n</parameter>\n"
      "<parameter=limit>3</parameter>\n</function>\n</tool_call>";
  const std::string expected =
      R"({"type":"function","function":{"name":"search","arguments":"{\"query\":\"hello\",\"limit\":3}"}})";
  for (size_t length = 0; length <= call.size(); ++length) {
    SCOPED_TRACE(length);
    std::string calls;
    IREE_ASSERT_OK(
        Parse(iree_make_string_view(call.data(), length), true, &calls));
    EXPECT_EQ(calls, length == call.size() ? "[" + expected + "]" : "[]");
    // A complete prefix survives a later truncated call, without repairing or
    // publishing any of that last call's name or arguments.
    const std::string text = call + "\n" + call.substr(0, length);
    IREE_ASSERT_OK(
        Parse(iree_make_string_view(text.data(), text.size()), true, &calls));
    EXPECT_EQ(calls, "[" + expected +
                         (length == call.size() ? "," + expected : "") + "]");
  }
}

TEST_F(ToolXmlTest, TokenLimitDoesNotHideMalformedFraming) {
  const std::string valid =
      "<tool_call><function=search></function></tool_call>";
  for (const char* invalid :
       {"not a call", "<tool_cX", "<tool_call><funX",
        "<tool_call><function=search><paramX",
        "<tool_call><function=search></funcX",
        "<tool_call><function=search></function></tool_cX"}) {
    SCOPED_TRACE(invalid);
    for (const bool truncated : {false, true}) {
      SCOPED_TRACE(truncated);
      const std::string text = valid + invalid;
      std::string calls;
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_INVALID_ARGUMENT,
          Parse(iree_make_string_view(text.data(), text.size()), truncated,
                &calls));
      EXPECT_TRUE(calls.empty());
      IREE_ASSERT_OK(
          Parse(iree_make_cstring_view(valid.c_str()), truncated, &calls));
      EXPECT_EQ(
          calls,
          R"([{"type":"function","function":{"name":"search","arguments":"{}"}}])");
    }
  }
}

TEST_F(ToolXmlTest, NamesAreDataAndEscapesOnlyBelongToJson) {
  std::string calls;
  IREE_ASSERT_OK(
      Parse(IREE_SV("<tool_call><function=namespace/read>"
                    "<parameter=line count>3</parameter>"
                    "<parameter=λ>kept</parameter></function></tool_call>"),
            IREE_SV(R"([{"type":"function","function":{"name":"namespace\/read",
        "parameters":{"properties":{"line\u0020count":{"type":"integer"}}}}}])"),
            &calls));
  EXPECT_EQ(
      calls,
      R"([{"type":"function","function":{"name":"namespace/read","arguments":"{\"line count\":3,\"λ\":\"kept\"}"}}])");
}

TEST_F(ToolXmlTest, InvalidUtf8PublishesNoResultAndNextCallWorks) {
  std::string calls;
  const char invalid[] = {'<', '\xFF'};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse(iree_make_string_view(invalid, sizeof(invalid)), &calls));
  EXPECT_TRUE(calls.empty());
  IREE_ASSERT_OK(Parse(
      IREE_SV("<tool_call><function=search></function></tool_call>"), &calls));
  EXPECT_EQ(
      calls,
      R"([{"type":"function","function":{"name":"search","arguments":"{}"}}])");
}

TEST_F(ToolXmlTest, SemanticMistakesReachTheHarnessWithoutRepair) {
  std::string calls;
  IREE_ASSERT_OK(Parse(
      IREE_SV("<tool_call><function=search><parameter=q>where?</parameter>"
              "</function></tool_call>"
              "<tool_call><function=search><parameter=query>first</parameter>"
              "<parameter=query>second</parameter></function></tool_call>"
              "<tool_call><function=undeclared><parameter=path>123</parameter>"
              "</function></tool_call>"
              "<tool_call><function=search><parameter=limit>many</parameter>"
              "</function></tool_call>"
              "<tool_call><function=search></function></tool_call>"),
      &calls));
  EXPECT_EQ(
      calls,
      R"([{"type":"function","function":{"name":"search","arguments":"{\"q\":\"where?\"}"}},{"type":"function","function":{"name":"search","arguments":"{\"query\":\"first\",\"query\":\"second\"}"}},{"type":"function","function":{"name":"undeclared","arguments":"{\"path\":\"123\"}"}},{"type":"function","function":{"name":"search","arguments":"{\"limit\":\"many\"}"}},{"type":"function","function":{"name":"search","arguments":"{}"}}])");
}

TEST_F(ToolXmlTest, CatalogPolicyDoesNotConstrainOutputTranslation) {
  const auto schemas = IREE_SV(R"([
    {"type":"custom","custom":{"name":"client_tool"}},
    {"type":"function","function":{"name":"read","strict":true,
      "parameters":{"properties":{"path":{"type":"string"}}}}},
    {"type":"function","function":{"name":"ambiguous",
      "parameters":{"properties":{"value":{"type":"integer"}}}}},
    {"type":"function","function":{"name":"ambiguous",
      "parameters":{"properties":{"value":{"type":"string"}}}}}
  ])");
  std::string calls;
  IREE_ASSERT_OK(Parse(
      IREE_SV("<tool_call><function=read><parameter=path>123</parameter>"
              "<parameter=extra>true</parameter></function></tool_call>"
              "<tool_call><function=ambiguous><parameter=value>123</parameter>"
              "</function></tool_call>"),
      schemas, &calls));
  EXPECT_EQ(
      calls,
      R"([{"type":"function","function":{"name":"read","arguments":"{\"path\":\"123\",\"extra\":\"true\"}"}},{"type":"function","function":{"name":"ambiguous","arguments":"{\"value\":\"123\"}"}}])");
}

TEST_F(ToolXmlTest,
       CodingAndImageArgumentsUseRepresentationHintsNotConstraints) {
  const auto schemas = IREE_SV(R"([
    {"type":"function","function":{"name":"edit","parameters":{
      "type":"object","properties":{
        "path":{"type":"string"},
        "replacement":{"type":"string"},
        "offset":{"anyOf":[{"type":"integer","minimum":1},{"type":"null"}]},
        "limit":{"type":["integer","null"],"maximum":100},
        "dry_run":{"type":"boolean"},
        "edits":{"type":"array","items":{"$ref":"#/$defs/edit"}}},
      "required":["path","replacement"],"additionalProperties":false}}},
    {"type":"function","function":{"name":"generate_image","parameters":{
      "properties":{
        "prompt":{"oneOf":[{"type":"string"},{"type":"null"}]},
        "size":{"type":"string","enum":["1024x1024"]},
        "seed":{"type":"integer"},"options":{"type":"object"}}}}}
  ])");
  std::string calls;
  IREE_ASSERT_OK(Parse(
      IREE_SV("<tool_call><function=edit>"
              "<parameter=path>123</parameter>"
              "<parameter=replacement>\n  return \"λ\";\n\n</parameter>"
              "<parameter=offset>-1</parameter>"
              "<parameter=limit>null</parameter>"
              "<parameter=dry_run>FALSE</parameter>"
              "<parameter=edits>[{\"old\":\"a\",\"new\":\"b\"}]</parameter>"
              "</function></tool_call>"
              "<tool_call><function=generate_image>"
              "<parameter=prompt>null</parameter>"
              "<parameter=size>1536x1024</parameter>"
              "<parameter=seed>18446744073709551616</parameter>"
              "<parameter=options>{\"scale\":1.25e2}</parameter>"
              "</function></tool_call>"),
      schemas, &calls));
  EXPECT_EQ(
      calls,
      R"([{"type":"function","function":{"name":"edit","arguments":"{\"path\":\"123\",\"replacement\":\"  return \\\"λ\\\";\\n\",\"offset\":-1,\"limit\":null,\"dry_run\":\"FALSE\",\"edits\":[{\"old\":\"a\",\"new\":\"b\"}]}"}},{"type":"function","function":{"name":"generate_image","arguments":"{\"prompt\":null,\"size\":\"1536x1024\",\"seed\":18446744073709551616,\"options\":{\"scale\":1.25e2}}"}}])");
}

TEST_F(ToolXmlTest, StringsAreLiteralAndNonJsonValuesAreNotGuessed) {
  const auto schemas = IREE_SV(R"([{"type":"function","function":{
    "name":"values","parameters":{"properties":{
      "string":{"type":"string"},"number":{"type":"number"},
      "object":{"type":"object"},"nullable":{"type":["string","null"]}
    }}}}])");
  std::string calls;
  IREE_ASSERT_OK(Parse(IREE_SV("<tool_call><function=values>"
                               "<parameter=string>null</parameter>"
                               "<parameter=string>{\"a\":1}</parameter>"
                               "<parameter=string>&lt;tag&gt;</parameter>"
                               "<parameter=number>3 trailing</parameter>"
                               "<parameter=object>{broken</parameter>"
                               "<parameter=nullable>123</parameter>"
                               "<parameter=unknown></parameter>"
                               "</function></tool_call>"),
                       schemas, &calls));
  EXPECT_EQ(
      calls,
      R"([{"type":"function","function":{"name":"values","arguments":"{\"string\":\"null\",\"string\":\"{\\\"a\\\":1}\",\"string\":\"&lt;tag&gt;\",\"number\":\"3 trailing\",\"object\":\"{broken\",\"nullable\":\"123\",\"unknown\":\"\"}"}}])");
}

TEST_F(ToolXmlTest, OpaqueSchemaStringsAreNotReparsedAsJson) {
  const char* parameters[] = {
      R"({"properties":"{opaque"})",
      R"({"properties":{"value":{"type":"[opaque","anyOf":"{opaque"}}})",
      R"({"properties":{"value":{"type":null}}})",
  };
  for (const char* parameter_schema : parameters) {
    SCOPED_TRACE(parameter_schema);
    const std::string schemas =
        std::string(
            R"([{"type":"function","function":{"name":"read","parameters":)") +
        parameter_schema + "}}]";
    std::string calls;
    IREE_ASSERT_OK(Parse(
        IREE_SV("<tool_call><function=read><parameter=value>null</parameter>"
                "</function></tool_call>"),
        iree_make_string_view(schemas.data(), schemas.size()), &calls));
    EXPECT_EQ(
        calls,
        R"([{"type":"function","function":{"name":"read","arguments":"{\"value\":\"null\"}"}}])");
  }
}

//===----------------------------------------------------------------------===//
// Incremental XML tool-call streaming
//===----------------------------------------------------------------------===//

struct ClientCall {
  std::string id;
  std::string name;
  std::string arguments;
};

std::string Unescape(iree_string_view_t raw) {
  std::string out(raw.size, '\0');
  iree_host_size_t length = 0;
  IREE_CHECK_OK(
      iree_json_unescape_string(raw, out.size(), out.data(), &length));
  out.resize(length);
  return out;
}

struct ParsedCallReader {
  std::vector<ClientCall>* calls;
  std::string name;
  std::string arguments;
};

iree_status_t VisitParsedFunction(void* user_data, iree_string_view_t key,
                                  iree_json_value_type_t type,
                                  iree_string_view_t value) {
  auto* reader = static_cast<ParsedCallReader*>(user_data);
  if (iree_string_view_equal(key, IREE_SV("name"))) {
    reader->name = Unescape(value);
  } else if (iree_string_view_equal(key, IREE_SV("arguments"))) {
    reader->arguments = Unescape(value);
  }
  return iree_ok_status();
}

iree_status_t VisitParsedCallField(void* user_data, iree_string_view_t key,
                                   iree_json_value_type_t type,
                                   iree_string_view_t value) {
  if (iree_string_view_equal(key, IREE_SV("function"))) {
    return iree_json_enumerate_object_typed(value, VisitParsedFunction,
                                            user_data);
  }
  return iree_ok_status();
}

iree_status_t VisitParsedCall(void* user_data, iree_host_size_t index,
                              iree_json_value_type_t type,
                              iree_string_view_t value) {
  auto* calls = static_cast<std::vector<ClientCall>*>(user_data);
  ParsedCallReader reader{calls};
  IREE_RETURN_IF_ERROR(
      iree_json_enumerate_object_typed(value, VisitParsedCallField, &reader));
  calls->push_back({.name = reader.name, .arguments = reader.arguments});
  return iree_ok_status();
}

std::vector<ClientCall> DecodeParsedCalls(const std::string& json) {
  std::vector<ClientCall> calls;
  IREE_CHECK_OK(iree_json_enumerate_array_typed(
      iree_make_string_view(json.data(), json.size()), VisitParsedCall,
      &calls));
  return calls;
}

struct CollectedDeltas {
  std::vector<ClientCall> calls;
  size_t event_count = 0;
};

iree_status_t CollectDelta(void* user_data, iree_host_size_t index,
                           iree_string_view_t id, iree_string_view_t name,
                           iree_string_view_t arguments) {
  auto* collected = static_cast<CollectedDeltas*>(user_data);
  ++collected->event_count;
  if (collected->calls.size() <= index) {
    collected->calls.resize(index + 1);
  }
  ClientCall& call = collected->calls[index];
  if (id.size) {
    EXPECT_TRUE(call.id.empty());
    EXPECT_EQ(arguments.size, 0u);
    call.id.assign(id.data, id.size);
    call.name.assign(name.data, name.size);
  } else {
    EXPECT_EQ(name.size, 0u);
    EXPECT_GT(arguments.size, 0u);
    call.arguments.append(arguments.data, arguments.size);
  }
  return iree_ok_status();
}

const char kStreamSchemas[] = R"([
  {"type":"function","function":{"name":"write","parameters":{"type":"object",
    "properties":{"path":{"type":"string"},"content":{"type":"string"}}}}},
  {"type":"function","function":{"name":"edit","parameters":{"type":"object",
    "properties":{"path":{"type":"string"},"edits":{"type":"array"},
      "line":{"type":"integer"},"note":{"type":["string","null"]},
      "flag":{"type":"boolean"}}}}}])";

class ToolStreamTest : public ToolXmlTest {
 protected:
  // Streams |text| behind content already published, feeding the response in
  // |steps|, then appends any unstreamed remainder as session.c does. The
  // assembled calls must equal the authoritative parse_xml output byte for
  // byte. Returns the number of calls whose header was streamed.
  size_t ExpectStreamMatchesParse(const std::string& text,
                                  const std::vector<size_t>& steps,
                                  bool final_update) {
    const iree_string_view_t schemas = IREE_SV(kStreamSchemas);
    std::string parsed;
    IREE_CHECK_OK(Parse(iree_make_string_view(text.data(), text.size()),
                        schemas, /*truncated=*/false, &parsed));
    const std::vector<ClientCall> expected = DecodeParsedCalls(parsed);
    const std::string content = "Writing the file now.\n\n";
    loom_serve_text_tool_stream_t stream;
    loom_serve_text_tool_stream_initialize(host_allocator_, &stream);
    CollectedDeltas collected;
    size_t fed = 0;
    for (size_t i = 0; fed < text.size(); ++i) {
      fed = std::min(text.size(), fed + steps[i % steps.size()]);
      if (fed == text.size() && !final_update) {
        break;
      }
      const std::string response = content + text.substr(0, fed);
      IREE_CHECK_OK(loom_serve_text_tool_stream_update(
          &stream, schemas,
          iree_make_string_view(response.data(), response.size()),
          content.size(), /*request_id=*/7, CollectDelta, &collected));
    }
    const size_t streamed = loom_serve_text_tool_stream_count(&stream);
    EXPECT_LE(streamed, expected.size());
    EXPECT_EQ(collected.calls.size(), streamed);
    if (streamed) {
      EXPECT_EQ(loom_serve_text_tool_stream_origin(&stream), content.size());
    }
    collected.calls.resize(expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      if (i < streamed) {
        const iree_string_view_t published =
            loom_serve_text_tool_stream_arguments(&stream, i);
        const std::string prefix(published.data, published.size);
        EXPECT_EQ(collected.calls[i].arguments, prefix);
        EXPECT_EQ(expected[i].arguments.compare(0, prefix.size(), prefix), 0)
            << "call " << i << " published " << prefix;
        EXPECT_EQ(collected.calls[i].id, "call_7_" + std::to_string(i));
        collected.calls[i].arguments += expected[i].arguments.substr(
            std::min(prefix.size(), expected[i].arguments.size()));
      } else {
        collected.calls[i] = expected[i];
      }
      EXPECT_EQ(collected.calls[i].name, expected[i].name);
      EXPECT_EQ(collected.calls[i].arguments, expected[i].arguments);
    }
    loom_serve_text_tool_stream_deinitialize(&stream);
    return streamed;
  }

  void ExpectAllChunkings(const std::string& text) {
    std::vector<std::vector<size_t>> plans = {{1}, {2},  {3},  {5},
                                              {8}, {13}, {64}, {text.size()}};
    for (uint32_t seed = 1; seed <= 20; ++seed) {
      std::mt19937 random(seed);
      std::uniform_int_distribution<size_t> size(1, 40);
      std::vector<size_t> plan;
      for (int i = 0; i < 64; ++i) {
        plan.push_back(size(random));
      }
      plans.push_back(plan);
    }
    for (const auto& plan : plans) {
      for (bool final_update : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "step " << plan[0] << " final "
                                          << final_update << " text " << text);
        ExpectStreamMatchesParse(text, plan, final_update);
      }
    }
  }
};

TEST_F(ToolStreamTest, StringValuesStreamExactly) {
  ExpectAllChunkings(
      "<tool_call>\n<function=write>\n<parameter=path>\nworld/index.html\n"
      "</parameter>\n<parameter=content>\n<!DOCTYPE html>\n<p>a</p></par "
      "</parame <parameter=fake> \"quoted\" back\\slash\ttab \xC3\xA9 "
      "\xE6\xBC\xA2\xE5\xAD\x97 \xF0\x9F\x98\x80 \xE2\x80\xA8 x\r\ny\r\n\n"
      "</parameter>\n</function>\n</tool_call>");
}

TEST_F(ToolStreamTest, LeadingWhitespaceAndCarriageReturnFraming) {
  ExpectAllChunkings(
      "\n  <tool_call>\r\n<function=write>\r\n<parameter=path>\r\na.txt\r\n"
      "</parameter>\r\n<parameter=content>\r\nline1\r\nline2\r\n</parameter>"
      "\r\n</function>\r\n</tool_call>");
  ExpectAllChunkings(
      "<tool_call><function=write><parameter=path>a</parameter>"
      "<parameter=content></parameter></function></tool_call>");
  ExpectAllChunkings(
      "<tool_call><function=write><parameter=path>\n</parameter>"
      "<parameter=content>\n\n</parameter></function></tool_call>");
  ExpectAllChunkings(
      "<tool_call><function=write><parameter=path>\r</parameter>"
      "<parameter=content>\nabc\r</parameter></function></tool_call>");
}

TEST_F(ToolStreamTest, TypedAndNullableValuesWaitForTheirClosingTag) {
  ExpectAllChunkings(
      "<tool_call>\n<function=edit>\n<parameter=path>\nx.js\n</parameter>\n"
      "<parameter=line>\n42\n</parameter>\n<parameter=edits>\n"
      "[{\"old\": \"a\\n\", \"new\": \"b\"}]\n</parameter>\n"
      "<parameter=note>\nnull\n</parameter>\n<parameter=flag>\nmaybe\n"
      "</parameter>\n<parameter=extra>\nfree text\n</parameter>\n"
      "</function>\n</tool_call>");
  ExpectAllChunkings(
      "<tool_call>\n<function=edit>\n<parameter=note>\nhello\n</parameter>\n"
      "</function>\n</tool_call>");
}

TEST_F(ToolStreamTest, UnknownToolsAndSeveralCalls) {
  ExpectAllChunkings(
      "<tool_call>\n<function=mystery>\n<parameter=a>\n1\n</parameter>\n"
      "</function>\n</tool_call>");
  ExpectAllChunkings(
      "<tool_call>\n<function=write>\n<parameter=path>\na\n</parameter>\n"
      "<parameter=content>\nfirst\n</parameter>\n</function>\n</tool_call>\n"
      "<tool_call>\n<function=edit>\n<parameter=line>\n7\n</parameter>\n"
      "<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>");
}

TEST_F(ToolStreamTest, LongFileStreamsBeforeItsClosingTag) {
  std::string body;
  for (int i = 0; i < 2000; ++i) {
    body +=
        "  <div class=\"item\" data-i=\"" + std::to_string(i) + "\"></div>\n";
  }
  const std::string head =
      "<tool_call>\n<function=write>\n<parameter=path>\nindex.html\n"
      "</parameter>\n<parameter=content>\n";
  const std::string text =
      head + body + "</parameter>\n</function>\n</tool_call>";
  const iree_string_view_t schemas = IREE_SV(kStreamSchemas);
  loom_serve_text_tool_stream_t stream;
  loom_serve_text_tool_stream_initialize(host_allocator_, &stream);
  CollectedDeltas collected;
  const std::string partial = head + body;
  for (size_t fed = 1; fed <= partial.size(); fed += 17) {
    const std::string response = partial.substr(0, fed);
    IREE_ASSERT_OK(loom_serve_text_tool_stream_update(
        &stream, schemas,
        iree_make_string_view(response.data(), response.size()), 0, 1,
        CollectDelta, &collected));
  }
  ASSERT_EQ(loom_serve_text_tool_stream_count(&stream), 1u);
  EXPECT_TRUE(loom_serve_text_tool_stream_has_open_call(&stream));
  // Everything but the held-back final newline is already published.
  const iree_string_view_t published =
      loom_serve_text_tool_stream_arguments(&stream, 0);
  EXPECT_GT(published.size, body.size());
  EXPECT_GT(collected.event_count, 100u);
  loom_serve_text_tool_stream_deinitialize(&stream);
  ExpectStreamMatchesParse(text, {97}, false);
}

TEST_F(ToolStreamTest, EmptySchemasAndMalformedFramingDeclineCleanly) {
  const std::string valid_xml =
      "<tool_call><function=write><parameter=path>a</parameter></function>"
      "</tool_call>";
  {
    loom_serve_text_tool_stream_t stream;
    loom_serve_text_tool_stream_initialize(host_allocator_, &stream);
    CollectedDeltas collected;
    IREE_ASSERT_OK(loom_serve_text_tool_stream_update(
        &stream, IREE_SV("[]"),
        iree_make_string_view(valid_xml.data(), valid_xml.size()), 0, 1,
        CollectDelta, &collected));
    EXPECT_EQ(loom_serve_text_tool_stream_count(&stream), 0u);
    EXPECT_EQ(collected.event_count, 0u);
    loom_serve_text_tool_stream_deinitialize(&stream);
  }
  const iree_string_view_t schemas = IREE_SV(kStreamSchemas);
  for (const char* text :
       {"Plain answer without tools.",
        "<tool_call>\n{\"name\":\"write\",\"arguments\":{}}</tool_call>",
        "<tool_call>\n<bogus>", "<tool_call>\n<function=write>\n<oops>\n",
        "<tool_call><function=write><parameter=path>a</parameter></function>"
        "</tool_call> trailing words"}) {
    loom_serve_text_tool_stream_t stream;
    loom_serve_text_tool_stream_initialize(host_allocator_, &stream);
    CollectedDeltas collected;
    const std::string response(text);
    for (size_t fed = 0; fed <= response.size(); ++fed) {
      IREE_ASSERT_OK(loom_serve_text_tool_stream_update(
          &stream, schemas, iree_make_string_view(response.data(), fed), 0, 1,
          CollectDelta, &collected));
    }
    EXPECT_LE(collected.calls.size(), 1u) << text;
    loom_serve_text_tool_stream_deinitialize(&stream);
  }
}

TEST_F(ToolStreamTest, TruncatedSecondCallReportsOpenCallForVerification) {
  const std::string text =
      "<tool_call><function=write><parameter=path>a</parameter></function>"
      "</tool_call>"
      "<tool_call><function=write><parameter=path>b.txt</parameter>"
      "<parameter=content>partial body";
  const iree_string_view_t schemas = IREE_SV(kStreamSchemas);
  std::string parsed;
  IREE_ASSERT_OK(Parse(iree_make_string_view(text.data(), text.size()), schemas,
                       /*truncated=*/true, &parsed));
  const std::vector<ClientCall> expected = DecodeParsedCalls(parsed);
  ASSERT_EQ(expected.size(), 1u);

  loom_serve_text_tool_stream_t stream;
  loom_serve_text_tool_stream_initialize(host_allocator_, &stream);
  CollectedDeltas collected;
  for (size_t fed = 1; fed <= text.size(); fed += 5) {
    IREE_ASSERT_OK(loom_serve_text_tool_stream_update(
        &stream, schemas,
        iree_make_string_view(text.data(), std::min(fed, text.size())), 0, 7,
        CollectDelta, &collected));
  }
  EXPECT_EQ(loom_serve_text_tool_stream_count(&stream), 2u);
  EXPECT_TRUE(loom_serve_text_tool_stream_has_open_call(&stream));
  EXPECT_EQ(std::string(loom_serve_text_tool_stream_arguments(&stream, 0).data,
                        loom_serve_text_tool_stream_arguments(&stream, 0).size),
            expected[0].arguments);
  loom_serve_text_tool_stream_deinitialize(&stream);
}

}  // namespace
