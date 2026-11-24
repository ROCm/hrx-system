// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { openConversation } from "./chat.js";
import { openTelemetry } from "./telemetry.js";

if (document.documentElement.classList.contains("chat")) openConversation();
else openTelemetry();
