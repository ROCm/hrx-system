// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/util/digest.h"

#include <string.h>

// The Arm transform byte-swaps each input word for little-endian lanes.
#if defined(IREE_ARCH_ARM_64_SHA2) && defined(IREE_ENDIANNESS_LITTLE)
#include <arm_neon.h>
#define LOOM_SHA256_ARM_SHA2 1
#endif  // IREE_ARCH_ARM_64_SHA2 && IREE_ENDIANNESS_LITTLE

#if defined(IREE_ARCH_X86_64)
#include <immintrin.h>

#include "iree/base/internal/atomics.h"
#include "iree/base/internal/cpu_x86_64_cpuid.h"
#endif  // IREE_ARCH_X86_64

// SHA-256 round constants K[0..63] from FIPS 180-4, section 4.2.2.
static const uint32_t loom_sha256_round_constants[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

//===----------------------------------------------------------------------===//
// Portable SHA-256 compression
//===----------------------------------------------------------------------===//

#if !defined(LOOM_SHA256_ARM_SHA2)

static inline uint32_t loom_sha256_rotate_right(uint32_t value,
                                                uint32_t count) {
  return (value >> count) | (value << (32u - count));
}

static inline uint32_t loom_sha256_load_be_u32(const uint8_t* data) {
  return ((uint32_t)data[0] << 24) | ((uint32_t)data[1] << 16) |
         ((uint32_t)data[2] << 8) | (uint32_t)data[3];
}

static void loom_sha256_transform_scalar(uint32_t state[8],
                                         const uint8_t block[64]) {
  uint32_t schedule[64];
  for (uint32_t i = 0; i < 16; ++i) {
    schedule[i] = loom_sha256_load_be_u32(block + i * 4);
  }
  for (uint32_t i = 16; i < 64; ++i) {
    const uint32_t x = schedule[i - 15];
    const uint32_t y = schedule[i - 2];
    const uint32_t sigma0 = loom_sha256_rotate_right(x, 7) ^
                            loom_sha256_rotate_right(x, 18) ^ (x >> 3);
    const uint32_t sigma1 = loom_sha256_rotate_right(y, 17) ^
                            loom_sha256_rotate_right(y, 19) ^ (y >> 10);
    schedule[i] = schedule[i - 16] + sigma0 + schedule[i - 7] + sigma1;
  }

  uint32_t a = state[0];
  uint32_t b = state[1];
  uint32_t c = state[2];
  uint32_t d = state[3];
  uint32_t e = state[4];
  uint32_t f = state[5];
  uint32_t g = state[6];
  uint32_t h = state[7];
  for (uint32_t i = 0; i < 64; ++i) {
    const uint32_t sum1 = loom_sha256_rotate_right(e, 6) ^
                          loom_sha256_rotate_right(e, 11) ^
                          loom_sha256_rotate_right(e, 25);
    const uint32_t choice = (e & f) ^ (~e & g);
    const uint32_t temporary1 =
        h + sum1 + choice + loom_sha256_round_constants[i] + schedule[i];
    const uint32_t sum0 = loom_sha256_rotate_right(a, 2) ^
                          loom_sha256_rotate_right(a, 13) ^
                          loom_sha256_rotate_right(a, 22);
    const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t temporary2 = sum0 + majority;
    h = g;
    g = f;
    f = e;
    e = d + temporary1;
    d = c;
    c = b;
    b = a;
    a = temporary1 + temporary2;
  }
  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
  state[5] += f;
  state[6] += g;
  state[7] += h;
}

#endif  // !LOOM_SHA256_ARM_SHA2

//===----------------------------------------------------------------------===//
// x86-64 SHA extensions
//===----------------------------------------------------------------------===//

#if defined(IREE_ARCH_X86_64)

// Only the host CPU matters here. The transform uses ordinary XMM state
// with SSSE3 byte shuffles and the SHA extensions. Concurrent first callers
// can repeat the probe because the atomic publishes only the decision.
static bool loom_sha256_has_x86_sha(void) {
  static iree_atomic_int32_t cached = IREE_ATOMIC_VAR_INIT(0);
  int32_t support = iree_atomic_load(&cached, iree_memory_order_relaxed);
  if (IREE_UNLIKELY(!support)) {
    const bool available =
        iree_cpu_x86_64_cpuid(0, 0).eax >= 7 &&
        (iree_cpu_x86_64_cpuid(1, 0).ecx & (1u << 9)) &&  // SSSE3
        (iree_cpu_x86_64_cpuid(7, 0).ebx & (1u << 29));   // SHA
    support = available ? 1 : -1;
    iree_atomic_store(&cached, support, iree_memory_order_relaxed);
  }
  return support > 0;
}

// Keep optional instructions inside the guarded function, including under LTO.
#if IREE_HAVE_ATTRIBUTE(target)
__attribute__((target("ssse3,sha")))
#endif  // IREE_HAVE_ATTRIBUTE(target)
static IREE_ATTRIBUTE_NOINLINE void loom_sha256_transform_x86(
    uint32_t state[8], const uint8_t* data, iree_host_size_t block_count) {
  // SHA256RNDS2 takes ABEF and CDGH in high-to-low lane order. Interleave
  // 64-bit pairs and reverse the two words within each pair once per run.
  __m128i abcd, efgh;
  memcpy(&abcd, state, sizeof(abcd));
  memcpy(&efgh, state + 4, sizeof(efgh));
  __m128i abef = _mm_shuffle_epi32(_mm_unpacklo_epi64(efgh, abcd), 0xB1);
  __m128i cdgh = _mm_shuffle_epi32(_mm_unpackhi_epi64(efgh, abcd), 0xB1);
  const __m128i byte_swap =
      _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
  for (iree_host_size_t block = 0; block < block_count; ++block) {
    const __m128i initial_abef = abef;
    const __m128i initial_cdgh = cdgh;
    __m128i schedule[4];
    for (uint32_t i = 0; i < 4; ++i) {
      __m128i input;
      memcpy(&input, data + block * 64 + i * 16, sizeof(input));
      schedule[i] = _mm_shuffle_epi8(input, byte_swap);
    }
    // As each group of four words is consumed, replace it with the words
    // needed 16 rounds later. PALIGNR supplies the W[t-7] terms.
    for (uint32_t round = 0; round < 64; round += 16) {
      for (uint32_t i = 0; i < 4; ++i) {
        __m128i constants;
        memcpy(&constants, loom_sha256_round_constants + round + i * 4,
               sizeof(constants));
        const __m128i message = _mm_add_epi32(schedule[i], constants);
        // After two rounds the old ABEF becomes CDGH. The next two
        // consume the upper message words and restore the register roles.
        cdgh = _mm_sha256rnds2_epu32(cdgh, abef, message);
        abef =
            _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(message, 0x0E));
        if (round < 48) {
          __m128i next =
              _mm_sha256msg1_epu32(schedule[i], schedule[(i + 1) % 4]);
          const __m128i last = schedule[(i + 3) % 4];
          next = _mm_add_epi32(next,
                               _mm_alignr_epi8(last, schedule[(i + 2) % 4], 4));
          schedule[i] = _mm_sha256msg2_epu32(next, last);
        }
      }
    }
    abef = _mm_add_epi32(abef, initial_abef);
    cdgh = _mm_add_epi32(cdgh, initial_cdgh);
  }
  abef = _mm_shuffle_epi32(abef, 0xB1);
  cdgh = _mm_shuffle_epi32(cdgh, 0xB1);
  abcd = _mm_unpackhi_epi64(abef, cdgh);
  efgh = _mm_unpacklo_epi64(abef, cdgh);
  memcpy(state, &abcd, sizeof(abcd));
  memcpy(state + 4, &efgh, sizeof(efgh));
}

#endif  // IREE_ARCH_X86_64

//===----------------------------------------------------------------------===//
// Arm64 SHA2
//===----------------------------------------------------------------------===//

#if defined(LOOM_SHA256_ARM_SHA2)

// The Arm64 build target guarantees SHA2. The chaining words already have
// the lane order required by SHA256H and SHA256H2. Share one unrolled round
// sequence across the block runs in update and finalize.
static IREE_ATTRIBUTE_NOINLINE void loom_sha256_transform_arm64(
    uint32_t state[8], const uint8_t* data, iree_host_size_t block_count) {
  uint32x4_t abcd = vld1q_u32(state);
  uint32x4_t efgh = vld1q_u32(state + 4);
  for (iree_host_size_t block = 0; block < block_count; ++block) {
    const uint32x4_t initial_abcd = abcd;
    const uint32x4_t initial_efgh = efgh;
    uint32x4_t schedule[4];
    for (uint32_t i = 0; i < 4; ++i) {
      const uint8x16_t input = vld1q_u8(data + block * 64 + i * 16);
      schedule[i] = vreinterpretq_u32_u8(vrev32q_u8(input));
    }
    for (uint32_t round = 0; round < 64; round += 16) {
      for (uint32_t i = 0; i < 4; ++i) {
        const uint32x4_t constants =
            vld1q_u32(loom_sha256_round_constants + round + i * 4);
        const uint32x4_t message = vaddq_u32(schedule[i], constants);
        // Both halves use the state from before this group of four rounds.
        const uint32x4_t previous_abcd = abcd;
        abcd = vsha256hq_u32(abcd, efgh, message);
        efgh = vsha256h2q_u32(efgh, previous_abcd, message);
        if (round < 48) {
          // Advance the consumed words by one 16-word schedule window.
          const uint32x4_t next =
              vsha256su0q_u32(schedule[i], schedule[(i + 1) % 4]);
          schedule[i] = vsha256su1q_u32(next, schedule[(i + 2) % 4],
                                        schedule[(i + 3) % 4]);
        }
      }
    }
    abcd = vaddq_u32(abcd, initial_abcd);
    efgh = vaddq_u32(efgh, initial_efgh);
  }
  vst1q_u32(state, abcd);
  vst1q_u32(state + 4, efgh);
}

#endif  // LOOM_SHA256_ARM_SHA2

//===----------------------------------------------------------------------===//
// Incremental SHA-256
//===----------------------------------------------------------------------===//

// Chooses a transform once per run of complete 64-byte blocks.
static inline void loom_sha256_transform_blocks(uint32_t state[8],
                                                const uint8_t* data,
                                                iree_host_size_t block_count) {
#if defined(IREE_ARCH_X86_64)
  if (loom_sha256_has_x86_sha()) {
    loom_sha256_transform_x86(state, data, block_count);
    return;
  }
#endif  // IREE_ARCH_X86_64
#if defined(LOOM_SHA256_ARM_SHA2)
  loom_sha256_transform_arm64(state, data, block_count);
#else
  for (iree_host_size_t i = 0; i < block_count; ++i) {
    loom_sha256_transform_scalar(state, data + i * 64);
  }
#endif  // LOOM_SHA256_ARM_SHA2
}

static inline void loom_sha256_store_be_u32(uint32_t value, uint8_t* data) {
  data[0] = (uint8_t)(value >> 24);
  data[1] = (uint8_t)(value >> 16);
  data[2] = (uint8_t)(value >> 8);
  data[3] = (uint8_t)value;
}

void loom_sha256_initialize(loom_sha256_state_t* out_state) {
  *out_state = (loom_sha256_state_t){
      .state = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu,
                0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u},
  };
}

void loom_sha256_update(loom_sha256_state_t* context,
                        iree_const_byte_span_t data) {
  context->data_length += data.data_length;
  iree_host_size_t pending = context->block_length;
  const iree_host_size_t available = sizeof(context->block) - pending;
  if (data.data_length >= available) {
    // Complete the pending block before consuming whole blocks in place.
    if (pending) {
      memcpy(context->block + pending, data.data, available);
      loom_sha256_transform_blocks(context->state, context->block, 1);
      pending = 0;
      data.data += available;
      data.data_length -= available;
    }
    const iree_host_size_t block_count =
        data.data_length / sizeof(context->block);
    if (block_count) {
      loom_sha256_transform_blocks(context->state, data.data, block_count);
      const iree_host_size_t consumed = block_count * sizeof(context->block);
      data.data += consumed;
      data.data_length -= consumed;
    }
  }
  context->block_length = (uint8_t)(pending + data.data_length);
  if (data.data_length) {
    memcpy(context->block + pending, data.data, data.data_length);
  }
}

void loom_sha256_finalize(loom_sha256_state_t* context,
                          loom_sha256_t* out_digest) {
  const uint64_t bit_length = context->data_length * 8u;
  context->block[context->block_length++] = 0x80;
  if (context->block_length > 56) {
    memset(context->block + context->block_length, 0,
           sizeof(context->block) - context->block_length);
    loom_sha256_transform_blocks(context->state, context->block, 1);
    context->block_length = 0;
  }
  memset(context->block + context->block_length, 0, 56 - context->block_length);
  for (uint32_t i = 0; i < 8; ++i) {
    context->block[63 - i] = (uint8_t)(bit_length >> (i * 8));
  }
  loom_sha256_transform_blocks(context->state, context->block, 1);
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(context->state); ++i) {
    loom_sha256_store_be_u32(context->state[i], out_digest->bytes + i * 4);
  }
}

void loom_sha256_compute(iree_const_byte_span_t data,
                         loom_sha256_t* out_digest) {
  loom_sha256_state_t context;
  loom_sha256_initialize(&context);
  loom_sha256_update(&context, data);
  loom_sha256_finalize(&context, out_digest);
}

bool loom_sha256_equal(const loom_sha256_t* lhs, const loom_sha256_t* rhs) {
  uint8_t difference = 0;
  for (iree_host_size_t i = 0; i < sizeof(lhs->bytes); ++i) {
    difference |= lhs->bytes[i] ^ rhs->bytes[i];
  }
  return difference == 0;
}
