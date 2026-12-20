# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Source closure for the incremental waveform serving fixture."""

SOURCE_FILES = [
    "context_card.json",
    "context_generate.loom",
    "context_service.loom",
    "control.loom",
    "generate.loom",
    "model.json",
    "negative.data",
    "positive.data",
    "prepare.loom",
    "stock_voice_card.json",
    "take_card.json",
    "recording.loom",
    "take_service.loom",
    "voice_card.json",
    "voice_generate.loom",
    "voice_service.loom",
]
VARIANT_FILES = ["identity.loom", "policy.loom", "prepare.loom", "tokenizer.json", "weights.loom"]
SOURCES = ["//loom/src/loom/serve/fixture/speech:" + path for path in SOURCE_FILES]
VARIANT_SOURCES = ["//loom/src/loom/serve/fixture/speech/variants:" + path for path in VARIANT_FILES]
