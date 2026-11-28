// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { page, showPages } from "./topbar.js";
import { openConversation } from "./chat.js";
import { openManagement } from "./management.js";
import { openTelemetry } from "./telemetry.js";

try {
  if (!await showPages()) throw Error("This page is disabled on the API listener.");
  ({ conversation: openConversation, management: openManagement, telemetry: openTelemetry })[page]();
} catch (error) {
  document.querySelector("main").replaceChildren(error.message);
  document.querySelector("main").inert = false;
}
