// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// TextDecoderStream retains split UTF-8. SSE fields can span any HTTP read.
export async function* events(body) {
  const reader = body.pipeThrough(new TextDecoderStream("utf-8", { fatal: true })).getReader();
  let pending = "",
    afterCR = false,
    fields = [];
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      const chunk = afterCR && value.startsWith("\n") ? value.slice(1) : value;
      afterCR = value.endsWith("\r");
      const lines = chunk.split(/\r\n?|\n/);
      lines[0] = pending + lines[0];
      pending = lines.pop();
      for (const line of lines) {
        if (line === "" && fields.length) {
          const data = fields.join("\n");
          fields = [];
          yield data;
        } else if (line === "data" || line.startsWith("data:")) {
          fields.push(line.slice(line[5] === " " ? 6 : 5));
        }
      }
    }
  } finally {
    try {
      await reader.cancel();
    } finally {
      reader.releaseLock();
    }
  }
}
