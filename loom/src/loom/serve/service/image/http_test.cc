// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/image/http.h"

#include <cstring>
#include <string>
#include <vector>

#include "iree/base/internal/base64.h"
#include "iree/base/internal/json.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/media/image_codec.h"

namespace {

iree_status_t ParseImageRequest(iree_string_view_t body,
                                iree_string_view_t model, uint32_t width,
                                uint32_t height,
                                iree_allocator_t host_allocator,
                                loom_serve_image_request_t* out_request) {
  const loom_serve_image_request_options_t options = {
      .model = model,
      .width = width,
      .height = height,
      .host_allocator = host_allocator,
  };
  return loom_serve_image_http_parse(body, &options, out_request);
}

TEST(ImageHttpTest, OwnsDecodedPromptAndFullWidthSeed) {
  std::string body =
      R"({"prompt":"café \u732b\n\ud83e\udd16\u0000x","seed":"18446744073709551615","loras":[{"id":"café \u732b","scale":0.25},{"id":"other","scale":-0.5}],"model":"test-image","size":"384x256","n":1,"response_format":"b64_json"})";
  loom_serve_image_request_t request;
  IREE_ASSERT_OK(ParseImageRequest(
      iree_make_string_view(body.data(), body.size()), IREE_SV("test-image"),
      384, 256, iree_allocator_system(), &request));
  body.assign(body.size(), 'x');
  const auto prompt = iree_string_builder_view(&request.prompt);
  const char expected[] = "café 猫\n🤖\0x";
  EXPECT_EQ(std::string(prompt.data, prompt.size),
            std::string(expected, sizeof(expected) - 1));
  EXPECT_EQ(request.seed, UINT64_MAX);
  const auto selections = iree_string_builder_view(&request.loras);
  ASSERT_EQ(selections.size, 56u);
  EXPECT_EQ(iree_unaligned_load_le_u64(selections.data), 9u);
  EXPECT_EQ(iree_unaligned_load_le_f32(selections.data + 8), 0.25f);
  EXPECT_EQ(iree_unaligned_load_le_u32(selections.data + 12), 0u);
  EXPECT_EQ(std::string(selections.data + 16, 9), "café 猫");
  EXPECT_EQ(std::string(selections.data + 25, 7), std::string(7, '\0'));
  EXPECT_EQ(iree_unaligned_load_le_u64(selections.data + 32), 5u);
  EXPECT_EQ(iree_unaligned_load_le_f32(selections.data + 40), -0.5f);
  EXPECT_EQ(std::string(selections.data + 48, 5), "other");
  EXPECT_EQ(std::string(selections.data + 53, 3), std::string(3, '\0'));
  EXPECT_EQ(request.width, 384u);
  EXPECT_EQ(request.height, 256u);
  loom_serve_image_request_deinitialize(&request);
}

TEST(ImageHttpTest, EmptyPromptDefaultsAndJsonc) {
  loom_serve_image_request_t request;
  IREE_ASSERT_OK(ParseImageRequest(
      IREE_SV(" \n{/* image */\"prompt\":\"\",} // done\n"),
      IREE_SV("test-image"), 384, 256, iree_allocator_system(), &request));
  EXPECT_EQ(iree_string_builder_size(&request.prompt), 0u);
  EXPECT_EQ(request.seed, 0u);
  EXPECT_EQ(iree_string_builder_size(&request.loras), 0u);
  EXPECT_EQ(request.width, 384u);
  EXPECT_EQ(request.height, 256u);
  loom_serve_image_request_deinitialize(&request);
}

TEST(ImageHttpTest, RejectsMalformedOrUnsupportedRequests) {
  for (const char* body : {
           "{}",
           "[]",
           R"({"prompt":null})",
           R"({"prompt":12})",
           R"({"prompt":"x","prompt":"y"})",
           R"({"prompt":"x","unknown":0})",
           R"({"prompt":"x","seed":-1})",
           R"({"prompt":"x","seed":1.2})",
           R"({"prompt":"x","seed":"42junk"})",
           R"({"prompt":"x","strength":1e100})",
           R"({"prompt":"x","strength":"0"})",
           R"({"prompt":"x","loras":null})",
           R"({"prompt":"x","loras":{}})",
           R"({"prompt":"x","loras":[],"loras":[]})",
           R"({"prompt":"x","loras":["red"]})",
           R"({"prompt":"x","loras":[{}]})",
           R"({"prompt":"x","loras":[{"id":""}]})",
           R"({"prompt":"x","loras":[{"id":1}]})",
           R"({"prompt":"x","loras":[{"id":"x","id":"y"}]})",
           R"({"prompt":"x","loras":[{"id":"x","scale":1,"scale":2}]})",
           R"({"prompt":"x","loras":[{"path":"x"}]})",
           R"({"prompt":"x","loras":[{"id":"x","unknown":1}]})",
           R"({"prompt":"x","loras":[{"id":"x","scale":"1"}]})",
           R"({"prompt":"x","loras":[{"id":"x","scale":null}]})",
           R"({"prompt":"x","loras":[{"id":"x","scale":1e100}]})",
           R"({"prompt":"x","loras":[{"id":"ok"},{"id":"\ud800"}]})",
           R"({"prompt":"x","size":"auto"})",
           R"({"prompt":"x","size":"0x384"})",
           R"({"prompt":"x","size":"256x0"})",
           R"({"prompt":"x","size":"256"})",
           R"({"prompt":"x","size":"256x"})",
           R"({"prompt":"x","size":"x384"})",
           R"({"prompt":"x","size":"256X384"})",
           R"({"prompt":"x","size":"256x384x1"})",
           R"({"prompt":"x","size":"-256x384"})",
           R"({"prompt":"x","size":"256x 384"})",
           R"({"prompt":"x","size":"4294967296x384"})",
           R"({"prompt":"x","size":"4294967295x1"})",
           R"({"prompt":"x","size":"4294967295x4294967295"})",
           R"({"prompt":"x","model":"other"})",
           R"({"prompt":"x","n":2})",
           R"({"prompt":"x","response_format":"url"})",
           R"({"prompt":"x"} {})",
           R"({"prompt":"\ud800"})",
           "{\"prompt\":\"\xff\"}",
       }) {
    SCOPED_TRACE(body);
    loom_serve_image_request_t request;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        ParseImageRequest(iree_make_cstring_view(body), IREE_SV("test-image"),
                          384, 256, iree_allocator_system(), &request));
    EXPECT_EQ(request.prompt.buffer, nullptr);
    EXPECT_EQ(request.loras.buffer, nullptr);
    loom_serve_image_request_deinitialize(&request);
  }
}

TEST(ImageHttpTest, EmptyAndDefaultScaleSelections) {
  loom_serve_image_request_t request;
  IREE_ASSERT_OK(ParseImageRequest(IREE_SV(R"({"prompt":"x","loras":[]})"),
                                   IREE_SV("test-image"), 384, 256,
                                   iree_allocator_system(), &request));
  EXPECT_EQ(iree_string_builder_size(&request.loras), 0u);
  loom_serve_image_request_deinitialize(&request);

  IREE_ASSERT_OK(ParseImageRequest(
      IREE_SV(R"({"prompt":"x","loras":[{"id":"red"}]})"),
      IREE_SV("test-image"), 384, 256, iree_allocator_system(), &request));
  const auto selections = iree_string_builder_view(&request.loras);
  ASSERT_EQ(selections.size, 24u);
  EXPECT_EQ(iree_unaligned_load_le_u64(selections.data), 3u);
  EXPECT_EQ(iree_unaligned_load_le_f32(selections.data + 8), 1.0f);
  EXPECT_EQ(std::string(selections.data + 16, 3), "red");
  loom_serve_image_request_deinitialize(&request);
}

TEST(ImageHttpTest, SelectionStorageGrowsWithoutAnArbitraryCountLimit) {
  std::string body = R"({"prompt":"x","loras":[)";
  for (size_t i = 0; i < 1024; ++i) {
    if (i) {
      body += ',';
    }
    body += "{\"id\":\"" + std::to_string(i) + "\",\"scale\":0}";
  }
  body += "]}";
  loom_serve_image_request_t request;
  IREE_ASSERT_OK(ParseImageRequest(
      iree_make_string_view(body.data(), body.size()), IREE_SV("test-image"),
      384, 256, iree_allocator_system(), &request));
  const auto selections = iree_string_builder_view(&request.loras);
  EXPECT_EQ(selections.size, 1024u * 24);
  for (size_t i = 0; i < 1024; ++i) {
    const char* record = selections.data + i * 24;
    const auto length = iree_unaligned_load_le_u64(record);
    EXPECT_EQ(std::string(record + 16, length), std::to_string(i));
    EXPECT_EQ(iree_unaligned_load_le_f32(record + 8), 0.0f);
  }
  loom_serve_image_request_deinitialize(&request);
}

TEST(ImageHttpTest, ExplicitGeometryDoesNotChangeDefaults) {
  for (const char* size : {"256x384", "1536x1024", "1024x1536", "1x1"}) {
    const std::string body =
        std::string(R"({"prompt":"x","size":")") + size + "\"}";
    loom_serve_image_request_t request;
    IREE_ASSERT_OK(ParseImageRequest(
        iree_make_string_view(body.data(), body.size()), IREE_SV("test-image"),
        384, 256, iree_allocator_system(), &request));
    EXPECT_EQ(
        std::to_string(request.width) + "x" + std::to_string(request.height),
        size);
    loom_serve_image_request_deinitialize(&request);
  }
  loom_serve_image_request_t request;
  IREE_ASSERT_OK(ParseImageRequest(IREE_SV(R"({"prompt":"x"})"),
                                   IREE_SV("test-image"), 384, 256,
                                   iree_allocator_system(), &request));
  EXPECT_EQ(request.width, 384u);
  EXPECT_EQ(request.height, 256u);
  loom_serve_image_request_deinitialize(&request);
}

TEST(ImageHttpTest, AllocationFailurePublishesNoOwnership) {
  for (const char* body :
       {R"({"prompt":"x"})", R"({"prompt":"x","loras":[{"id":"red"}]})"}) {
    loom_serve_image_request_t request;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        ParseImageRequest(iree_make_cstring_view(body), IREE_SV("test-image"),
                          384, 256, iree_allocator_null(), &request));
    EXPECT_EQ(request.prompt.buffer, nullptr);
    EXPECT_EQ(request.loras.buffer, nullptr);
    loom_serve_image_request_deinitialize(&request);
  }
}

TEST(ImageHttpTest, SeedOverflowPublishesNoOwnership) {
  loom_serve_image_request_t request;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      ParseImageRequest(
          IREE_SV("{\"prompt\":\"x\",\"seed\":18446744073709551616}"),
          IREE_SV("test-image"), 384, 256, iree_allocator_system(), &request));
  EXPECT_EQ(request.prompt.buffer, nullptr);
  loom_serve_image_request_deinitialize(&request);
}

constexpr char kTestPamBase64[] =
    "UDcKV0lEVEggMgpIRUlHSFQgMgpERVBUSCA0Ck1BWFZBTCAyNTUKVFVQTFRZUEUgUkdCX0FM"
    "UEhBCkVOREhEUgoKFB4AKDI8gEZQWv9kbnjI";

constexpr char kTestPngBase64[] =
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAGklEQVR4nGPkEpFjkJOTa2Cx"
    "sbH5LycndxIAGOoD8lwtzTkAAAAASUVORK5CYII=";

std::vector<uint8_t> DecodeBase64(const char* encoded) {
  const auto sv = iree_make_cstring_view(encoded);
  std::vector<uint8_t> bytes(iree_base64_decoded_size(sv));
  size_t written = 0;
  IREE_CHECK_OK(iree_base64_decode(
      sv, iree_make_byte_span(bytes.data(), bytes.size()), &written));
  bytes.resize(written);
  return bytes;
}

loom_serve_image_request_options_t EditOptions(
    uint32_t max_images = 4,
    uint32_t flags = LOOM_SERVE_IMAGE_MEDIA_FLAG_ACCEPTS_MASK |
                     LOOM_SERVE_IMAGE_MEDIA_FLAG_SUPPORTS_AUTO_SIZE) {
  return {
      .model = IREE_SV("test-image"),
      .width = 64,
      .height = 64,
      .media =
          {
              .max_images = max_images,
              .flags = flags,
              .limits =
                  {
                      .compressed_bytes = 4096,
                      .width = 64,
                      .height = 64,
                      .pixels = 4096,
                  },
              .max_media_bytes = 65536,
          },
      .supports_v2_options = true,
      .host_allocator = iree_allocator_system(),
  };
}

class EditMultipartBuilder {
 public:
  ~EditMultipartBuilder() {
    for (auto* seq : sequences_) {
      iree_byte_sequence_release(seq);
    }
  }
  loom_serve_http_part_t Text(const char* name, iree_string_view_t value) {
    return {.name = iree_make_cstring_view(name), .contents = MakeSeq(value)};
  }
  loom_serve_http_part_t File(const char* name, const std::vector<uint8_t>& raw,
                              const char* content_type = "image/png",
                              const char* filename = "in.png") {
    return {
        .name = iree_make_cstring_view(name),
        .filename = iree_make_cstring_view(filename),
        .content_type = iree_make_cstring_view(content_type),
        .contents = MakeSeq(iree_make_const_byte_span(raw.data(), raw.size())),
    };
  }

  loom_serve_http_part_t FileSegmented(const char* name,
                                       const std::vector<uint8_t>& raw,
                                       const char* content_type = "image/png",
                                       const char* filename = "in.png") {
    const size_t split = raw.size() / 2;
    iree_byte_sequence_t* parts[2] = {
        MakeSeq(iree_make_const_byte_span(raw.data(), split)),
        MakeSeq(
            iree_make_const_byte_span(raw.data() + split, raw.size() - split)),
    };
    iree_byte_sequence_t* concat = nullptr;
    IREE_CHECK_OK(iree_byte_sequence_create_concat(
        IREE_ARRAYSIZE(parts), parts, iree_allocator_system(), &concat));
    sequences_.push_back(concat);
    return {
        .name = iree_make_cstring_view(name),
        .filename = iree_make_cstring_view(filename),
        .content_type = iree_make_cstring_view(content_type),
        .contents = concat,
    };
  }

 private:
  iree_byte_sequence_t* MakeSeq(iree_string_view_t sv) {
    return MakeSeq(iree_make_const_byte_span(sv.data, sv.size));
  }
  iree_byte_sequence_t* MakeSeq(iree_const_byte_span_t span) {
    iree_byte_span_t dst = iree_byte_span_empty();
    if (span.data_length) {
      IREE_CHECK_OK(iree_allocator_malloc(iree_allocator_system(),
                                          span.data_length,
                                          reinterpret_cast<void**>(&dst.data)));
      dst.data_length = span.data_length;
      memcpy(dst.data, span.data, span.data_length);
    }
    iree_byte_sequence_t* seq = nullptr;
    IREE_CHECK_OK(iree_byte_sequence_create_from_span_move(
        &dst, iree_allocator_system(), &seq));
    sequences_.push_back(seq);
    return seq;
  }
  std::vector<iree_byte_sequence_t*> sequences_;
};

TEST(ImageHttpTest, GenerationV2OptionsNormalizeAndV1RejectsThem) {
  auto v1_options = EditOptions(/*max_images=*/0, 0);
  v1_options.supports_v2_options = false;
  loom_serve_image_request_t req = {};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_image_http_parse(IREE_SV(R"({"prompt":"x","steps":4})"),
                                  &v1_options, &req));
  loom_serve_image_request_deinitialize(&req);

  auto v2_options = EditOptions(/*max_images=*/0, 0);
  IREE_ASSERT_OK(loom_serve_image_http_parse(
      IREE_SV(
          R"({"prompt":"x","num_inference_steps":8,"guidance_scale":1.5,"negative_prompt":"blur \"test\""})"),
      &v2_options, &req));
  EXPECT_EQ(req.endpoint, LOOM_SERVE_IMAGE_ENDPOINT_GENERATIONS);
  const auto opts = iree_string_builder_view(&req.options_json);
  EXPECT_EQ(
      std::string(opts.data, opts.size),
      R"({"endpoint":"generations","steps":8,"guidance_scale":1.5,"negative_prompt":"blur \"test\""})");
  loom_serve_image_request_deinitialize(&req);
}

TEST(ImageHttpTest, ParsesEditMultipartWithMultipleImagesMaskLorasAndAutoSize) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM)) {
    GTEST_SKIP() << "PAM codec disabled";
  }
  const auto pam = DecodeBase64(kTestPamBase64);
  EditMultipartBuilder builder;
  const std::vector<loom_serve_http_part_t> parts = {
      builder.Text("model", IREE_SV("test-image")),
      builder.Text("prompt", IREE_SV("make it blue")),
      builder.File("image[]", pam, "application/octet-stream", "a.pam"),
      builder.File("image[]", pam, "image/x-portable-arbitrarymap", "b.pam"),
      builder.File("mask", pam, "image/x-portable-arbitrarymap", "m.pam"),
      builder.Text("size", IREE_SV("auto")),
      builder.Text("seed", IREE_SV("42")),
      builder.Text("strength", IREE_SV("0.75")),
      builder.Text("num_inference_steps", IREE_SV("6")),
      builder.Text("guidance_scale", IREE_SV("2.5")),
      builder.Text("negative_prompt", IREE_SV("noise")),
      builder.Text("edit_mode", IREE_SV("reference")),
      builder.Text("loras", IREE_SV(R"([{"id":"edit","scale":0.8}])")),
  };
  const auto options = EditOptions();
  loom_serve_image_request_t req = {};
  IREE_ASSERT_OK(loom_serve_image_http_parse_edit_multipart(
      {parts.size(), parts.data()}, &options, &req));
  EXPECT_EQ(req.endpoint, LOOM_SERVE_IMAGE_ENDPOINT_EDITS);
  EXPECT_EQ(req.width, 0u);
  EXPECT_EQ(req.height, 0u);
  EXPECT_EQ(req.seed, 42u);
  EXPECT_EQ(req.image_count, 2u);
  EXPECT_TRUE(req.has_mask);
  ASSERT_NE(req.media_inputs, nullptr);
  EXPECT_EQ(req.media_inputs[0].info.width, 2u);
  EXPECT_EQ(req.media_inputs[1].info.width, 2u);
  EXPECT_EQ(req.media_inputs[2].info.pixel_length, 16u);
  EXPECT_EQ(iree_string_builder_size(&req.loras), 24u);
  const auto opts = iree_string_builder_view(&req.options_json);
  EXPECT_EQ(
      std::string(opts.data, opts.size),
      R"({"endpoint":"edits","strength":0.75,"steps":6,"guidance_scale":2.5,"negative_prompt":"noise","edit_mode":"reference"})");
  loom_serve_image_request_release_media(&req);
  EXPECT_EQ(req.media_inputs, nullptr);
  EXPECT_EQ(req.image_count, 2u);
  loom_serve_image_request_deinitialize(&req);
}

TEST(ImageHttpTest, ParsesEditJsonAndRejectsUnsupportedCapabilities) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM)) {
    GTEST_SKIP() << "PAM codec disabled";
  }
  const std::string data_url =
      std::string("data:image/x-portable-arbitrarymap;base64,") +
      kTestPamBase64;
  const std::string body =
      R"({"model":"test-image","prompt":"restyle","images":[")" + data_url +
      R"("],"mask":")" + data_url +
      R"(","size":"128x64","strength":0.5,"steps":4,"loras":[{"id":"style","scale":0.5}]})";
  const auto options = EditOptions();
  loom_serve_image_request_t req = {};
  IREE_ASSERT_OK(loom_serve_image_http_parse_edit_json(
      iree_make_string_view(body.data(), body.size()), &options, &req));
  EXPECT_EQ(req.endpoint, LOOM_SERVE_IMAGE_ENDPOINT_EDITS);
  EXPECT_EQ(req.width, 128u);
  EXPECT_EQ(req.height, 64u);
  EXPECT_EQ(req.image_count, 1u);
  EXPECT_TRUE(req.has_mask);
  ASSERT_NE(req.media_inputs, nullptr);
  EXPECT_EQ(req.media_inputs[0].info.width, 2u);
  EXPECT_EQ(req.media_inputs[1].info.width, 2u);
  loom_serve_image_request_deinitialize(&req);

  // Disabled image inputs reject /v1/images/edits cleanly.
  const auto t2i_only = EditOptions(/*max_images=*/0, 0);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_image_http_parse_edit_json(
          iree_make_string_view(body.data(), body.size()), &t2i_only, &req));

  // Model without ACCEPTS_MASK rejects mask inputs.
  const auto no_mask =
      EditOptions(/*max_images=*/2, LOOM_SERVE_IMAGE_MEDIA_FLAG_NONE);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_image_http_parse_edit_json(
          iree_make_string_view(body.data(), body.size()), &no_mask, &req));

  // Invalid strength, steps+num_inference_steps conflict, and unsupported PNG
  // signature/MIME mismatch leave no leaked allocations.
  for (const std::string& bad : {
           std::string(R"({"prompt":"x","images":[]})"),
           std::string(R"({"prompt":"x","images":[123]})"),
           std::string(
               R"({"prompt":"x","images":["not-a-data-url"],"strength":0})"),
           R"({"prompt":"x","images":[")" + data_url + R"("],"strength":0})",
           R"({"prompt":"x","images":[")" + data_url + R"("],"strength":1.5})",
           R"({"prompt":"x","images":[")" + data_url + R"("],"steps":0})",
           R"({"prompt":"x","images":[")" + data_url +
               R"("],"steps":1,"num_inference_steps":2})",
           R"({"prompt":"x","images":[")" + data_url +
               R"("],"guidance_scale":-0.1})",
           R"({"prompt":"x","images":[")" + data_url +
               R"("],"edit_mode":"bogus"})",
           R"({"prompt":"x","images":[")" + data_url + R"("],"size":"auto"})",
       }) {
    // Skip no-auto check for default options; use no_mask which disables auto.
    const auto& use_opts =
        bad.find("auto") != std::string::npos ? no_mask : options;
    loom_serve_image_request_t bad_req = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_image_http_parse_edit_json(
            iree_make_string_view(bad.data(), bad.size()), &use_opts, &bad_req))
        << bad;
    EXPECT_EQ(bad_req.media_inputs, nullptr);
    EXPECT_EQ(bad_req.prompt.buffer, nullptr);
    loom_serve_image_request_deinitialize(&bad_req);
  }
}

TEST(ImageHttpTest, RejectsInvalidMultipartEditFields) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM)) {
    GTEST_SKIP() << "PAM codec disabled";
  }
  const auto pam = DecodeBase64(kTestPamBase64);
  const auto options = EditOptions(/*max_images=*/1);
  EditMultipartBuilder builder;
  {
    const std::vector<loom_serve_http_part_t> too_many = {
        builder.Text("prompt", IREE_SV("x")),
        builder.File("image", pam, "image/x-portable-arbitrarymap"),
        builder.File("image", pam, "image/x-portable-arbitrarymap"),
    };
    loom_serve_image_request_t req = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_image_http_parse_edit_multipart(
            {too_many.size(), too_many.data()}, &options, &req));
    EXPECT_EQ(req.media_inputs, nullptr);
  }
  {
    const std::vector<loom_serve_http_part_t> bad_magic = {
        builder.Text("prompt", IREE_SV("x")),
        builder.File("image", {'b', 'a', 'd'}, "image/x-portable-arbitrarymap"),
    };
    loom_serve_image_request_t req = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_image_http_parse_edit_multipart(
            {bad_magic.size(), bad_magic.data()}, &options, &req));
    EXPECT_EQ(req.media_inputs, nullptr);
  }
  {
    auto file_prompt = builder.Text("prompt", IREE_SV("x"));
    file_prompt.filename = IREE_SV("prompt.txt");
    const std::vector<loom_serve_http_part_t> bad_prompt = {
        file_prompt,
        builder.File("image", pam, "image/x-portable-arbitrarymap"),
    };
    loom_serve_image_request_t req = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_image_http_parse_edit_multipart(
            {bad_prompt.size(), bad_prompt.data()}, &options, &req));
    EXPECT_EQ(req.media_inputs, nullptr);
  }
}

TEST(ImageHttpTest, JsonUnescapesKeysAndScalarStrings) {
  auto gen_options = EditOptions(/*max_images=*/0, 0);
  gen_options.model = IREE_SV("test/image");
  loom_serve_image_request_t gen_req = {};
  IREE_ASSERT_OK(loom_serve_image_http_parse(
      IREE_SV(
          R"({"\u006dodel":"test\/image","prompt":"ok","seed":"4\u0032","size":"16\u007816","response_format":"b64_\u006ason","steps":2})"),
      &gen_options, &gen_req));
  EXPECT_EQ(gen_req.width, 16u);
  EXPECT_EQ(gen_req.height, 16u);
  EXPECT_EQ(gen_req.seed, 42u);
  loom_serve_image_request_deinitialize(&gen_req);

  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM)) {
    GTEST_SKIP() << "PAM codec disabled";
  }
  const std::string data_url =
      std::string("data:image/x-portable-arbitrarymap;base64,") +
      kTestPamBase64;
  auto edit_options = EditOptions();
  edit_options.model = IREE_SV("test/image");
  const std::string body =
      R"({"\u006dodel":"test\/image","prompt":"ok","images":[")" + data_url +
      R"("],"size":"au\u0074o","response_format":"b64_\u006ason","edit_mode":"sde\u0064it","seed":"4\u0032"})";
  loom_serve_image_request_t edit_req = {};
  IREE_ASSERT_OK(loom_serve_image_http_parse_edit_json(
      iree_make_string_view(body.data(), body.size()), &edit_options,
      &edit_req));
  EXPECT_EQ(edit_req.width, 0u);
  EXPECT_EQ(edit_req.height, 0u);
  EXPECT_EQ(edit_req.seed, 42u);
  const auto opts = iree_string_builder_view(&edit_req.options_json);
  EXPECT_EQ(std::string(opts.data, opts.size),
            R"({"endpoint":"edits","edit_mode":"sdedit"})");
  loom_serve_image_request_deinitialize(&edit_req);
}

TEST(ImageHttpTest, OmittedEditSizeAndMultipartEdgeRejections) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM)) {
    GTEST_SKIP() << "PAM codec disabled";
  }
  const auto pam = DecodeBase64(kTestPamBase64);
  const std::string data_url =
      std::string("data:image/x-portable-arbitrarymap;base64,") +
      kTestPamBase64;

  // Omitted size resolves to auto (0x0) only when SUPPORTS_AUTO_SIZE is set.
  const std::string omitted_body =
      R"({"prompt":"ok","images":[")" + data_url + R"("]})";
  const auto auto_options = EditOptions();
  loom_serve_image_request_t auto_req = {};
  IREE_ASSERT_OK(loom_serve_image_http_parse_edit_json(
      iree_make_string_view(omitted_body.data(), omitted_body.size()),
      &auto_options, &auto_req));
  EXPECT_EQ(auto_req.width, 0u);
  EXPECT_EQ(auto_req.height, 0u);
  loom_serve_image_request_deinitialize(&auto_req);

  const auto fixed_options =
      EditOptions(/*max_images=*/2, LOOM_SERVE_IMAGE_MEDIA_FLAG_NONE);
  loom_serve_image_request_t fixed_req = {};
  IREE_ASSERT_OK(loom_serve_image_http_parse_edit_json(
      iree_make_string_view(omitted_body.data(), omitted_body.size()),
      &fixed_options, &fixed_req));
  EXPECT_EQ(fixed_req.width, fixed_options.width);
  EXPECT_EQ(fixed_req.height, fixed_options.height);
  loom_serve_image_request_deinitialize(&fixed_req);

  // Multipart rejections: duplicate mask, mask without image, wrong model,
  // and Content-Type/magic mismatch.
  EditMultipartBuilder builder;
  const std::vector<std::vector<loom_serve_http_part_t>> bad_cases = {
      {
          builder.Text("prompt", IREE_SV("x")),
          builder.File("image", pam, "image/x-portable-arbitrarymap"),
          builder.File("mask", pam, "image/x-portable-arbitrarymap"),
          builder.File("mask", pam, "image/x-portable-arbitrarymap"),
      },
      {
          builder.Text("prompt", IREE_SV("x")),
          builder.File("mask", pam, "image/x-portable-arbitrarymap"),
      },
      {
          builder.Text("model", IREE_SV("other-model")),
          builder.Text("prompt", IREE_SV("x")),
          builder.File("image", pam, "image/x-portable-arbitrarymap"),
      },
      {
          builder.Text("prompt", IREE_SV("x")),
          builder.File("image", pam, "image/jpeg", "mismatch.jpg"),
      },
  };
  for (const auto& parts : bad_cases) {
    loom_serve_image_request_t req = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_image_http_parse_edit_multipart({parts.size(), parts.data()},
                                                   &auto_options, &req));
    EXPECT_EQ(req.media_inputs, nullptr);
  }
}

TEST(ImageHttpTest, ParsesOpenAiEditJsonAndRejectsInvalidImageObjects) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM)) {
    GTEST_SKIP() << "PAM codec disabled";
  }
  const std::string data_url =
      std::string("data:image/x-portable-arbitrarymap;base64,") +
      kTestPamBase64;
  const auto options = EditOptions();

  // OpenAI images[] object wrapper and mask object wrapper.
  {
    const std::string body =
        R"({"model":"test-image","prompt":"ok","size":"4x4","images":[{"image\u005furl":")" +
        data_url + R"("}],"mask":{"image_url":")" + data_url + R"("}})";
    loom_serve_image_request_t req = {};
    IREE_ASSERT_OK(loom_serve_image_http_parse_edit_json(
        iree_make_string_view(body.data(), body.size()), &options, &req));
    EXPECT_EQ(req.image_count, 1u);
    EXPECT_TRUE(req.has_mask);
    EXPECT_EQ(req.media_inputs[0].info.width, 2u);
    EXPECT_EQ(req.media_inputs[1].info.width, 2u);
    loom_serve_image_request_deinitialize(&req);
  }

  // Singular image alias (both object and string forms).
  for (const std::string& image_field :
       {R"({"image_url":")" + data_url + R"("})", R"(")" + data_url + R"(")"}) {
    const std::string body =
        R"({"prompt":"ok","image":)" + image_field + R"(})";
    loom_serve_image_request_t req = {};
    IREE_ASSERT_OK(loom_serve_image_http_parse_edit_json(
        iree_make_string_view(body.data(), body.size()), &options, &req));
    EXPECT_EQ(req.image_count, 1u);
    EXPECT_FALSE(req.has_mask);
    loom_serve_image_request_deinitialize(&req);
  }

  // Reject conflicting image+images, file_id, https:// URL, non-string, empty,
  // and extra object fields.
  const std::vector<std::string> bad_bodies = {
      R"({"prompt":"ok","image":")" + data_url + R"(","images":[")" + data_url +
          R"("]})",
      R"({"prompt":"ok","images":[{"file_id":"file-123"}]})",
      R"({"prompt":"ok","image":{"file_id":"file-123"}})",
      R"({"prompt":"ok","mask":{"file_id":"file-123"},"images":[")" + data_url +
          R"("]})",
      R"({"prompt":"ok","images":[{"image_url":"https://example.com/a.png"}]})",
      R"({"prompt":"ok","images":[{"image_url":42}]})",
      R"({"prompt":"ok","images":[{}]})",
      R"({"prompt":"ok","images":[{"image_url":")" + data_url +
          R"(","extra":true}]})",
  };
  for (const auto& bad : bad_bodies) {
    loom_serve_image_request_t req = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_image_http_parse_edit_json(
            iree_make_string_view(bad.data(), bad.size()), &options, &req));
    EXPECT_EQ(req.media_inputs, nullptr);
  }
}

TEST(ImageHttpTest, ParsesNonContiguousMultipartEditAndChecksMediaBudget) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM)) {
    GTEST_SKIP() << "PAM codec disabled";
  }
  const auto pam = DecodeBase64(kTestPamBase64);
  const auto options = EditOptions();
  EditMultipartBuilder builder;
  const auto segmented_part = builder.FileSegmented(
      "image", pam, "image/x-portable-arbitrarymap", "seg.pam");
  iree_const_byte_span_t contiguous = iree_const_byte_span_empty();
  EXPECT_FALSE(iree_byte_sequence_try_get_contiguous_span(
      segmented_part.contents, &contiguous));
  const std::vector<loom_serve_http_part_t> parts = {
      builder.Text("prompt", IREE_SV("segmented")),
      segmented_part,
  };
  loom_serve_image_request_t req = {};
  IREE_ASSERT_OK(loom_serve_image_http_parse_edit_multipart(
      {parts.size(), parts.data()}, &options, &req));
  EXPECT_EQ(req.image_count, 1u);
  EXPECT_EQ(req.media_inputs[0].info.width, 2u);
  EXPECT_EQ(req.media_inputs[0].info.height, 2u);
  EXPECT_EQ(req.media_inputs[0].info.pixel_length, 16u);
  loom_serve_image_request_deinitialize(&req);

  // Single-request max_media_bytes overflow is rejected during parse.
  auto tight = EditOptions();
  tight.media.max_media_bytes = 64;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_image_http_parse_edit_multipart(
                            {parts.size(), parts.data()}, &tight, &req));
  EXPECT_EQ(req.media_inputs, nullptr);

  const std::string data_url =
      std::string("data:image/x-portable-arbitrarymap;base64,") +
      kTestPamBase64;
  const std::string json_body =
      R"({"prompt":"ok","image":")" + data_url + R"("})";
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_image_http_parse_edit_json(
          iree_make_string_view(json_body.data(), json_body.size()), &tight,
          &req));
  EXPECT_EQ(req.media_inputs, nullptr);
}

}  // namespace
