# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""All validated XDNA deployment profiles in stable table order."""

from __future__ import annotations

from loom.target.arch.amd.xdna.device.model import validate_device_profile
from loom.target.arch.amd.xdna.device.phoenix import PHOENIX_PROFILE
from loom.target.arch.amd.xdna.device.strix import DEVICE_PROFILES as STRIX_PROFILES

# Preserve the existing Strix/Krackan row order; Phoenix is appended so
# existing generated profile indices remain stable.
DEVICE_PROFILES = (*STRIX_PROFILES, PHOENIX_PROFILE)

for _profile in DEVICE_PROFILES:
    validate_device_profile(_profile)
