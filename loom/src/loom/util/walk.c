// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/util/walk.h"

#include "loom/ops/op_defs.h"

//===----------------------------------------------------------------------===//
// DFS stack
//===----------------------------------------------------------------------===//

typedef struct loom_walk_frame_t {
  // Block whose operations this frame visits.
  loom_block_t* block;
  // Operation owning the region containing |block|, or NULL at the root.
  loom_op_t* parent_op;
  // Next operation in |block| to visit.
  loom_op_t* next_op;
  // For post-order: the op whose children have just been visited.
  // When non-NULL, the callback fires for this op before advancing
  // to the next op in the block.
  loom_op_t* deferred_post_op;
  // Region nesting depth of operations in |block|.
  uint16_t depth;
} loom_walk_frame_t;

static_assert(sizeof(loom_walk_frame_t) == (IREE_PTR_SIZE == 8 ? 40 : 20),
              "walk frames must retain their pointer-width layout");

#define LOOM_WALK_INLINE_STACK_CAPACITY 8

typedef struct loom_walk_stack_t {
  // Active frame storage, initially |inline_frames| and then spill storage.
  loom_walk_frame_t* frames;
  // Number of active frames.
  iree_host_size_t count;
  // Number of frames available in |frames|.
  iree_host_size_t capacity;
  // Allocator owning spill storage for this invocation.
  iree_allocator_t allocator;
  // Frame storage covering common shallow region trees without allocation.
  loom_walk_frame_t inline_frames[LOOM_WALK_INLINE_STACK_CAPACITY];
} loom_walk_stack_t;

static void loom_walk_stack_initialize(loom_walk_stack_t* stack,
                                       iree_allocator_t allocator) {
  stack->frames = stack->inline_frames;
  stack->count = 0;
  stack->capacity = IREE_ARRAYSIZE(stack->inline_frames);
  stack->allocator = allocator;
}

static void loom_walk_stack_deinitialize(loom_walk_stack_t* stack) {
  if (stack->frames != stack->inline_frames) {
    iree_allocator_free(stack->allocator, stack->frames);
  }
}

static iree_status_t loom_walk_stack_reserve(loom_walk_stack_t* stack,
                                             iree_host_size_t additional) {
  iree_host_size_t required = stack->count + additional;
  if (required <= stack->capacity) {
    return iree_ok_status();
  }
  loom_walk_frame_t* frames =
      stack->frames == stack->inline_frames ? NULL : stack->frames;
  IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
      stack->allocator, required, sizeof(loom_walk_frame_t), &stack->capacity,
      (void**)&frames));
  if (stack->frames == stack->inline_frames) {
    memcpy(frames, stack->inline_frames, stack->count * sizeof(*frames));
  }
  stack->frames = frames;
  return iree_ok_status();
}

static void loom_walk_stack_push(loom_walk_stack_t* stack, loom_block_t* block,
                                 loom_op_t* parent_op, uint16_t depth) {
  IREE_ASSERT(stack->count < stack->capacity);
  stack->frames[stack->count++] = (loom_walk_frame_t){
      .block = block,
      .parent_op = parent_op,
      .next_op = block->first_op,
      .deferred_post_op = NULL,
      .depth = depth,
  };
}

//===----------------------------------------------------------------------===//
// Region child frame pushing
//===----------------------------------------------------------------------===//

// Counts the block frames needed for the visited regions.
static iree_host_size_t loom_walk_total_block_count(
    loom_region_slice_t children) {
  iree_host_size_t total = 0;
  loom_region_t** regions = children.regions;
  for (uint8_t r = 0; r < children.count; ++r) {
    if (regions[r]) {
      total += regions[r]->block_count;
    }
  }
  return total;
}

// Push in reverse physical order so the first visited region's entry block
// is at the top of the stack.
static void loom_walk_push_region_frames(loom_walk_stack_t* stack,
                                         loom_op_t* op,
                                         loom_region_slice_t children,
                                         uint16_t child_depth) {
  for (uint8_t r = children.count; r > 0; --r) {
    loom_region_t* region = children.regions[r - 1];
    if (!region) {
      continue;
    }
    for (uint16_t b = region->block_count; b > 0; --b) {
      loom_walk_stack_push(stack, loom_region_block(region, b - 1), op,
                           child_depth);
    }
  }
}

//===----------------------------------------------------------------------===//
// Walk implementation
//===----------------------------------------------------------------------===//

iree_status_t loom_walk_region(const loom_module_t* module,
                               loom_region_t* region, loom_walk_order_t order,
                               loom_walk_callback_t callback,
                               loom_walk_result_t* out_result) {
  *out_result = LOOM_WALK_CONTINUE;
  if (!region || region->block_count == 0) {
    return iree_ok_status();
  }

  loom_walk_stack_t stack;
  loom_walk_stack_initialize(&stack, module->arena.block_pool->block_allocator);

  // Push the region's blocks onto the stack. For multi-block regions,
  // entry block goes on top (processed first).
  iree_status_t status = loom_walk_stack_reserve(&stack, region->block_count);
  if (iree_status_is_ok(status) && region->block_count == 1) {
    loom_walk_stack_push(&stack, loom_region_entry_block(region), NULL, 0);
  } else if (iree_status_is_ok(status)) {
    for (int32_t b = (int32_t)region->block_count - 1; b >= 1; --b) {
      loom_walk_stack_push(&stack, loom_region_block(region, (uint16_t)b), NULL,
                           0);
    }
    loom_walk_stack_push(&stack, loom_region_entry_block(region), NULL, 0);
  }

  while (iree_status_is_ok(status) && stack.count > 0) {
    loom_walk_frame_t* frame = &stack.frames[stack.count - 1];

    // Handle deferred post-order callback: the op's children have
    // been fully visited, now fire the callback for the op itself.
    if (frame->deferred_post_op) {
      loom_walk_context_t context = {
          .block = frame->block,
          .region = frame->block->parent_region,
          .parent_op = frame->parent_op,
          .depth = frame->depth,
      };
      loom_walk_result_t result = LOOM_WALK_CONTINUE;
      status = callback.fn(callback.user_data, frame->deferred_post_op,
                           &context, &result);
      if (!iree_status_is_ok(status)) {
        break;
      }
      frame->deferred_post_op = NULL;
      if (result == LOOM_WALK_ABORT) {
        *out_result = LOOM_WALK_ABORT;
        break;
      }
      // SKIP in post-order is a no-op (children already visited).
      continue;
    }

    // Block done — pop frame.
    if (!frame->next_op) {
      --stack.count;
      continue;
    }

    loom_op_t* op = frame->next_op;
    frame->next_op = op->next_op;
    if (op->flags & LOOM_OP_FLAG_DEAD) {
      continue;
    }

    loom_walk_context_t context = {
        .block = frame->block,
        .region = frame->block->parent_region,
        .parent_op = frame->parent_op,
        .depth = frame->depth,
    };

    loom_walk_result_t result = LOOM_WALK_CONTINUE;
    if (order == LOOM_WALK_PRE_ORDER) {
      status = callback.fn(callback.user_data, op, &context, &result);
      if (!iree_status_is_ok(status)) {
        break;
      }
      if (result == LOOM_WALK_ABORT) {
        *out_result = LOOM_WALK_ABORT;
        break;
      }
    }

    // Push child frames for nested regions.
    if (op->region_count > 0 && result != LOOM_WALK_SKIP) {
      loom_region_slice_t children = {.regions = loom_op_regions(op),
                                      .count = op->region_count};
      if (result >= LOOM_WALK_REGION_BASE) {
        children.regions += result - LOOM_WALK_REGION_BASE;
        children.count = 1;
      }
      iree_host_size_t child_block_count =
          loom_walk_total_block_count(children);
      if (child_block_count > 0) {
        status = loom_walk_stack_reserve(&stack, child_block_count);
        if (!iree_status_is_ok(status)) {
          break;
        }
        // Re-fetch frame pointer — reserve may have reallocated.
        frame = &stack.frames[stack.count - 1];

        if (order == LOOM_WALK_POST_ORDER) {
          // Defer the callback until after children are processed.
          frame->deferred_post_op = op;
        }

        uint16_t child_depth = (uint16_t)(frame->depth + 1);
        loom_walk_push_region_frames(&stack, op, children, child_depth);
        continue;
      }
    }
    if (order == LOOM_WALK_POST_ORDER) {
      // An owner with no child blocks is also a leaf.
      status = callback.fn(callback.user_data, op, &context, &result);
      if (!iree_status_is_ok(status)) {
        break;
      }
      if (result == LOOM_WALK_ABORT) {
        *out_result = LOOM_WALK_ABORT;
        break;
      }
    }
  }

  loom_walk_stack_deinitialize(&stack);
  return status;
}

iree_status_t loom_walk_function(const loom_module_t* module,
                                 loom_func_like_t function,
                                 loom_walk_order_t order,
                                 loom_walk_callback_t callback,
                                 loom_walk_result_t* out_result) {
  *out_result = LOOM_WALK_CONTINUE;
  for (uint8_t i = 0; i < loom_func_like_region_count(function); ++i) {
    loom_region_t* region = loom_func_like_region(function, i);
    if (!region) {
      continue;
    }
    IREE_RETURN_IF_ERROR(
        loom_walk_region(module, region, order, callback, out_result));
    if (*out_result == LOOM_WALK_ABORT) {
      break;
    }
  }
  return iree_ok_status();
}
