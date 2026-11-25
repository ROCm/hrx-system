// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { createHash } from "node:crypto";
import { readFile, mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { parseArgs } from "node:util";
import { rollup } from "@rollup/wasm-node";
import { minifySync } from "@swc/wasm";
import zopfli from "@gfx/zopfli";
import CleanCSS from "clean-css";
import { minify as minifyHTML } from "html-minifier-terser";

const list = { type: "string", multiple: true, default: [] };
const { values } = parseArgs({
  options: {
    entry: list,
    page: list,
    style: list,
    scoped: list,
    output: list,
    etags: { type: "string" },
  },
});
const assets = new Map();
const bundle = await rollup({
  input: values.entry.map((file) => path.resolve(file)),
  preserveEntrySignatures: "allow-extension",
});
try {
  const { output } = await bundle.generate({
    format: "es",
    entryFileNames: "[name].js",
    chunkFileNames: "[name].js",
    minifyInternalExports: true,
    hoistTransitiveImports: false,
  });
  for (const { fileName, code } of output) {
    const result = minifySync(code, {
      ecma: 2022,
      module: true,
      compress: { passes: 3 },
      mangle: true,
      format: { comments: "some" },
    });
    assets.set(fileName, result.code);
  }
} finally {
  await bundle.close();
}

for (const file of values.page) {
  const html = await minifyHTML(await readFile(file, "utf8"), {
    collapseWhitespace: true,
    collapseBooleanAttributes: true,
    sortAttributes: true,
    minifyJS: path.basename(file) === "code.html",
    removeAttributeQuotes: true,
    removeOptionalTags: true,
    removeComments: true,
    ignoreCustomComments: [/^!/],
  });
  assets.set(path.basename(file), html);
}
// Nest each minified page sheet under its zero-specificity document selector.
// Root rules use & to select the document itself.
const sheets = [];
for (const file of [...values.scoped, ...values.style]) {
  const css = new CleanCSS({ level: 2, rebase: false }).minify(await readFile(file, "utf8"));
  if (css.errors.length || css.warnings.length)
    throw new Error([...css.errors, ...css.warnings].join("\n"));
  const page = path.basename(file, ".css");
  sheets.push(values.scoped.includes(file) ? `:where(.${page}){${css.styles}}` : css.styles);
}
// The two routes share one document. Its policy admits exactly this sheet.
const style = sheets.join("\n");
const workspace = assets.get("index.html");
if (!workspace.includes("<style></style>")) throw new Error("Missing dashboard stylesheet slot");
assets.set("index.html", workspace.replace("<style></style>", () => "<style>" + style + "</style>"));
const styleHash = createHash("sha256").update(style).digest("base64");

// The output list is also the native server's resource table. A new or
// missing module must change the declared inputs to the embed action.
const etags = [];
let total = 0;
for (const file of values.output) {
  const name = path.basename(file);
  if (!assets.has(name)) throw new Error("Missing dashboard resource: " + name);
  const encoded = await zopfli.gzipAsync(Buffer.from(assets.get(name)), { numiterations: 15 });
  encoded[9] = 255; // OS-independent gzip header.
  total += encoded.length;
  const digest = createHash("sha256").update(encoded).digest().subarray(0, 16);
  etags.push(`  "${digest.toString("base64url")}",`);
  await mkdir(path.dirname(file), { recursive: true });
  await writeFile(file, encoded);
  assets.delete(name);
}
if (assets.size)
  throw new Error("Undeclared dashboard resources: " + [...assets.keys()].join(", "));
if (total >= 50000)
  throw new Error(`Dashboard is ${total} gzip bytes. The budget is below 50,000.`);
// The embed-data generator consumes the same ordered list of files.
await writeFile(
  values.etags,
  [
    `#define LOOM_SERVE_DASHBOARD_STYLE_SOURCE "'sha256-${styleHash}'"`,
    "static const char loom_serve_dashboard_etags[][23] = {", ...etags, "};", "",
  ].join("\n"),
);
