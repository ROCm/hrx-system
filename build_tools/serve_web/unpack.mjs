// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { unpack } from "./codec.mjs";

// The shell and its policy name the same release as this module. A server
// replacement between their two GETs restarts navigation before mounting it.
export default function mount(revision, payload, scriptLength, styleLength, length) {
  if (new URL(document.querySelector("script[src]").src).search !== "?" + revision) {
    location.reload();
    return;
  }
  const packed = Uint8Array.from(atob(payload), (byte) => byte.charCodeAt(0));
  const bytes = unpack(packed, length);
  const text = new TextDecoder("utf-8", { fatal: true });
  const templateStart = scriptLength + styleLength;
  const style = document.createElement("style");
  style.textContent = text.decode(bytes.subarray(scriptLength, templateStart));
  document.head.prepend(style);
  // Only the native build's two page templates enter the shared document.
  document.body.insertAdjacentHTML("beforeend", text.decode(bytes.subarray(templateStart)));
  const module = document.createElement("script");
  module.type = "module";
  module.textContent = text.decode(bytes.subarray(0, scriptLength));
  document.head.append(module);
}
