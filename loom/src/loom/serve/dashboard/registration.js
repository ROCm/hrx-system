// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { byId, button, element } from "./view.js";
import { checked, deploymentBody, endpoint } from "./wire.js";

export function bindRegistration(register, editor, mutate) {
  const { deployment, documentFile, sourceFiles, requestPath, members, save, cancel } = editor.elements;
  const paths = byId("source-paths"), filename = byId("document-name"), feedback = editor.querySelector("output");
  const sources = new Map();
  let reading;
  function show(open) {
    editor.hidden = !open;
    register.ariaExpanded = String(open);
    (open ? deployment : register).focus();
  }
  register.onclick = () => {
    if (editor.inert) return;
    if (!deployment.value) deployment.value = JSON.stringify({
      name: "", admission: "drained", model: { path: "/srv/models/model.json" }, definition: { kind: "text" },
    }, null, 2);
    show(editor.hidden);
  };
  cancel.onclick = () => show(false);
  documentFile.onchange = async () => {
    const file = documentFile.files[0];
    if (!file) return;
    reading = file;
    deployment.readOnly = save.disabled = true;
    feedback.value = "Opening…";
    try {
      const text = await file.text();
      if (reading !== file) return;
      deployment.value = text;
      filename.textContent = requestPath.value = file.name;
      feedback.value = "";
    } catch (error) {
      if (reading === file) feedback.value = error.message;
    } finally {
      if (reading === file) {
        reading = null;
        documentFile.value = "";
        deployment.readOnly = save.disabled = false;
      }
    }
  };
  sourceFiles.onchange = () => {
    for (const file of sourceFiles.files) {
      const row = element("div"), path = element("input");
      path.value = file.name;
      path.required = true;
      path.ariaLabel = "Package path for " + file.name;
      sources.set(path, file);
      const remove = button("Remove", () => {
        sources.delete(path);
        row.remove();
        members.hidden = members.disabled = !sources.size;
        sourceFiles.focus();
      });
      remove.ariaLabel = "Remove " + file.name;
      row.append(element("span", file.name), path, remove);
      paths.append(row);
    }
    sourceFiles.value = "";
    members.hidden = members.disabled = !sources.size;
  };
  editor.onsubmit = (event) => {
    event.preventDefault();
    if (reading) return;
    mutate(async () => {
      save.disabled = true;
      feedback.value = "Registering…";
      try {
        const files = Array.from(sources, ([path, file]) => [path.value, file]);
        await checked(await fetch(endpoint("/v1/models/register"), {
          method: "POST", body: deploymentBody(deployment.value, requestPath.value, files),
        }));
        editor.reset();
        sources.clear();
        paths.replaceChildren();
        members.hidden = members.disabled = true;
        filename.textContent = feedback.value = "";
        show(false);
      } catch (error) {
        feedback.value = error.message;
      } finally {
        save.disabled = false;
      }
    });
  };
}
