// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { readFile } from "node:fs/promises";
import { parseArgs } from "node:util";
import { messages } from "./wire.js";

const usage = "node replay.mjs CHAT.json [--turn N] [--workload] [--options OPTIONS.json]";

async function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      turn: { type: "string" },
      workload: { type: "boolean" },
      options: { type: "string" },
      help: { type: "boolean" },
    },
  });
  if (values.help) {
    console.log(usage + "\nPrint one native chat request or a JSONL record for the workload runner.\n" +
      "Turns count assistant messages from 1 and default to the last. Older exports need recovered request options.");
    return;
  }
  if (positionals.length !== 1) throw Error(usage);
  const { format, entries } = JSON.parse(await readFile(positionals[0], "utf8"));
  if (format !== "loom.conversation.v1" || !Array.isArray(entries)) throw Error("Expected a Conversation export");
  const replies = entries.flatMap((entry, index) => entry.message?.role === "assistant" ? [index] : []);
  const turn = values.turn === undefined ? replies.length : Number(values.turn);
  if (!Number.isSafeInteger(turn) || turn < 1 || turn > replies.length)
    throw Error("Choose an assistant turn from 1 to " + replies.length);
  const index = replies[turn - 1], entry = entries[index];
  let options = entry.request;
  if (Number.isSafeInteger(options) && options >= 0 && options < index) options = entries[options].request;
  if (values.options !== undefined) {
    if (entry.request !== undefined) throw Error("This turn already has captured request options");
    options = await readFile(values.options, "utf8");
  }
  if (typeof options !== "string")
    throw Error("No captured request for turn " + turn + ". Supply its recovered wire options with --options.");
  const fields = JSON.parse(options);
  if (fields?.model !== entry.model || typeof fields?.model !== "string" || Object.hasOwn(fields, "messages"))
    throw Error("Expected the selected model's request options without messages");
  const history = await messages(entries.slice(0, index), undefined, (file) => {
    if (typeof file?.data !== "string" || !file.data.startsWith("data:" + file.type + ";base64,"))
      throw Error("Missing embedded image");
    return file.data;
  });
  if (entry.settings?.system) history.unshift({ role: "system", content: entry.settings.system });
  // Splice the captured object after the history so uint64 seeds survive
  // even on Node versions whose JSON parser only exposes binary64 numbers.
  // In validated JSON, literal line breaks are always outside string values.
  const body = '{"messages":' + JSON.stringify(history) + "," + options.trim().slice(1).replace(/[\r\n]/g, "");
  if (values.workload && !(fields.stream && fields.stream_options?.include_usage))
    throw Error("The workload runner needs streamed chat with usage. Omit --workload for the native request.");
  const record = values.workload
    ? '{"id":"turn-' + turn + '","at_ms":0,"path":"/v1/chat/completions","body":' + body + "}"
    : body;
  process.stdout.write(record + "\n");
}

main().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
