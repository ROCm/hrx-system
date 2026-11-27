// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { mcpSettings, restoreMcp } from "./mcp.js";

// Native control names are the persisted keys for projects, presets and exports.
const fields = document.querySelectorAll("aside [name]");
const numbers = Array.from(
  document.querySelectorAll("#limit, #sampling input[type=number]"),
  (field) => field.name,
);
export const samplingKeys = [...numbers, "seed", "stop", "reasoning_effort"];
export function importSettings(input = {}) {
  if (!input || typeof input !== "object" || Array.isArray(input))
    throw new Error("Invalid conversation settings");
  const values = {};
  for (const { name: key, type, defaultChecked } of fields) {
    const checkbox = type === "checkbox";
    if (Object.hasOwn(input, key)) {
      if (typeof input[key] !== (checkbox ? "boolean" : "string"))
        throw new Error("Invalid conversation setting · " + key);
      values[key] = input[key];
    } else if (checkbox) values[key] = defaultChecked;
  }
  return values;
}
export function settings() {
  const values = mcpSettings();
  for (const field of fields) {
    if (!field.checkValidity()) {
      const { rangeOverflow, rangeUnderflow } = field.validity;
      const reason = rangeOverflow ? "Maximum " + field.max
        : rangeUnderflow ? "Minimum " + field.min : field.validationMessage;
      throw new Error(field.labels[0].textContent.trim() + " · " + reason);
    }
    if (field.type === "checkbox") values[field.name] = field.checked;
    else if (field.value !== "") values[field.name] = field.value;
  }
  if (values.template && values.template.split("{{input}}").length !== 2) {
    throw new Error("Template needs one {{input}}");
  }
  if (values.seed && !/^(0|[1-9]\d*)$/.test(values.seed))
    throw new Error("Seed must be unsigned decimal");
  if (values.seed && BigInt(values.seed) > 18446744073709551615n)
    throw new Error("Seed exceeds uint64");
  return values;
}
export function restoreSettings(values) {
  restoreMcp(values);
  for (const field of fields) {
    if (field.type === "checkbox") field.checked = values[field.name] ?? field.defaultChecked;
    else field.value = values[field.name] ?? "";
    if (["reader", "recognizer", "imageModel"].includes(field.name) && field.selectedIndex < 0)
      field.selectedIndex = 0;
  }
}
export function chatSettings(values) {
  const options = {};
  for (const key of numbers) {
    if (values[key] !== undefined) options[key] = Number(values[key]);
  }
  if (values.seed !== undefined) {
    const seed = Number(values.seed);
    if (!Number.isSafeInteger(seed) && !JSON.rawJSON)
      throw new Error("Browser lacks exact 64-bit seeds");
    options.seed = Number.isSafeInteger(seed) ? seed : JSON.rawJSON(values.seed);
  }
  if (values.reasoning_effort) options.reasoning_effort = values.reasoning_effort;
  if (values.stop) options.stop = values.stop.split(/\r?\n/).filter(Boolean);
  return options;
}
export function userText(input, values) {
  return values.template ? values.template.replace("{{input}}", () => input) : input;
}
