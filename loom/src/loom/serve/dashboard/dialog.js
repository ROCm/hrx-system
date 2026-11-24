// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { byId, debounce, element } from "./view.js";

const dialog = byId("action-dialog");
const fields = byId("action-fields");
const apply = byId("apply"),
  dismiss = byId("dismiss");

export function field(label, control) {
  const node = element("label", label);
  node.append(control);
  return node;
}
export function ask(title, inputs, verb, accept, destructive = false) {
  byId("action-title").textContent = title;
  dismiss.textContent = verb ? "Cancel" : "Close";
  fields.replaceChildren(...inputs);
  apply.textContent = verb || "";
  apply.hidden = !verb;
  apply.classList.toggle("failed", destructive);
  if (destructive) dialog.setAttribute("aria-describedby", fields.id);
  else dialog.removeAttribute("aria-describedby");
  dismiss.onclick = () => dialog.close();
  dialog.querySelector("form").onsubmit = (event) => {
    event.preventDefault();
    const choice = event.submitter?.value;
    if (!verb && !choice) return;
    dialog.close();
    accept(choice);
  };
  dialog.showModal();
  (fields.querySelector("input,select") || dismiss).focus();
}
export function askName(title, value, verb, accept, maxLength = 100) {
  const name = element("input");
  name.value = value;
  name.required = true;
  name.maxLength = maxLength;
  name.pattern = ".*\\S.*";
  ask(title, [field("Name", name)], verb, () => accept(name.value.trim()));
  name.select();
}
export function selectChoices(choices, select = element("select"), selected) {
  select.replaceChildren(...choices.map(([label, value = label]) => new Option(label, value)));
  if (selected !== undefined) select.value = selected;
  return select;
}
export function findChats(heading, label, search, select, title) {
  const input = element("input"),
    list = element("div", undefined, "search-results");
  input.type = "search";
  list.ariaLive = "polite";
  const refresh = debounce(async (signal) => {
    try {
      const rows = await search(input.value.trim().toLowerCase(), signal);
      if (!dialog.open || signal.aborted) return;
      list.replaceChildren(...rows.map((row) => {
        const choice = element("button", title(row));
        choice.value = row.id;
        return choice;
      }));
      if (!rows.length) list.textContent = "No matches";
    } catch (error) {
      if (!signal.aborted) list.textContent = error.message;
    }
  });
  input.oninput = () => {
    list.textContent = "Searching…";
    refresh(160);
  };
  ask(heading, [field(label, input), list], "", select);
  dialog.addEventListener("close", () => refresh(), { once: true });
  refresh(0);
}
