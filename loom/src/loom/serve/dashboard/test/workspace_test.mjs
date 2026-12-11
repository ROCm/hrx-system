// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";
import { gunzipSync } from "node:zlib";

const file = (name) => readFileSync(new URL("../" + name, import.meta.url));
const gzipText = (name) => gunzipSync(file("gzip/" + name)).toString("utf8");
const shell = gzipText("index.html");
const loader = gzipText("app.js");
const moduleURL = shell.match(/src=["']?(app\.js\?[\w-]+)/)[1];
const digest = (bytes) => createHash("sha256").update(bytes).digest();

function load(src) {
  const changes = [];
  const document = {
    querySelector: () => ({ src: new URL(src, "http://localhost/dashboard/").href }),
    createElement: (tag) => ({ tag }),
    head: { prepend: (node) => changes.push(node), append: (node) => changes.push(node) },
    body: { insertAdjacentHTML: (position, text) => changes.push({ position, text }) },
  };
  const location = { reload: () => changes.push("reload") };
  runInNewContext(loader, { document, location, URL, TextDecoder, atob });
  return changes;
}

test("the built loader reconstructs the native policy's exact script and styles", () => {
  const [style, templates, script] = load(moduleURL);
  assert.equal(style.tag, "style");
  assert.equal(script.tag, "script");
  assert.equal(script.type, "module");
  assert.equal(templates.position, "beforeend");
  for (const page of ["conversation", "management", "telemetry"]) {
    assert.match(shell, new RegExp(`<a href=["']?${page}["' ]`));
    assert.ok(templates.text.includes(`<template id=${page}>`));
    assert.ok(style.textContent.includes(`:where(.${page})`));
  }
  const metadata = file("etags.h").toString("utf8");
  for (const [name, content] of [["SCRIPT", script.textContent], ["PAGE_STYLE", style.textContent]]) {
    const source = "'sha256-" + digest(content).toString("base64") + "'";
    assert.ok(metadata.includes(`#define LOOM_SERVE_DASHBOARD_${name}_SOURCE "${source}"`));
  }
  const sections = [script.textContent, style.textContent, templates.text].map(digest);
  const revision = digest(Buffer.concat(sections)).subarray(0, 16).toString("base64url");
  assert.equal(moduleURL, "app.js?" + revision);
});

test("a deployment between the document and module GETs reloads before mounting", () => {
  assert.deepEqual(load("app.js?previous-release"), ["reload"]);
});
