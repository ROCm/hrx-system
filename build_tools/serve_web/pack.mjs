// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { createHash } from "node:crypto";
import { readFile, mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { rollup } from "@rollup/wasm-node";
import { minifySync } from "@swc/wasm";
import zopfli from "@gfx/zopfli";
import CleanCSS from "clean-css";
import { minify as minifyHTML } from "html-minifier-terser";
import { pack } from "./codec.mjs";

const list = { type: "string", multiple: true, default: [] };
const { values } = parseArgs({
  options: {
    entry: list,
    page: list,
    style: list,
    scoped: list,
    templates: { type: "string" },
    output: list,
    etags: { type: "string" },
  },
});
const assets = new Map();
function minifyScript(code) {
  return minifySync(code, {
    ecma: 2022,
    module: true,
    compress: { passes: 3 },
    mangle: true,
    format: { comments: "some" },
  }).code;
}

async function bundleScripts(input, options) {
  const bundle = await rollup({ input, preserveEntrySignatures: "allow-extension" });
  try {
    return (await bundle.generate(options)).output;
  } finally {
    await bundle.close();
  }
}
for (const { fileName, code } of await bundleScripts(values.entry.map((file) => path.resolve(file)), {
  format: "es",
  entryFileNames: "[name].js",
  chunkFileNames: "[name].js",
  minifyInternalExports: true,
  hoistTransitiveImports: false,
})) assets.set(fileName, minifyScript(code));

function markup(source, file) {
  return minifyHTML(source, {
    collapseWhitespace: true,
    collapseBooleanAttributes: true,
    sortAttributes: true,
    minifyJS: path.basename(file) === "code.html",
    removeAttributeQuotes: true,
    removeOptionalTags: true,
    removeComments: true,
    ignoreCustomComments: [/^!/],
  });
}
async function stylesheet(files, scoped) {
  const sheets = [];
  for (const file of files) {
    const css = new CleanCSS({ level: 2, rebase: false }).minify(await readFile(file, "utf8"));
    if (css.errors.length || css.warnings.length)
      throw new Error([...css.errors, ...css.warnings].join("\n"));
    sheets.push(scoped ? `:where(.${path.basename(file, ".css")}){${css.styles}}` : css.styles);
  }
  return sheets.join("\n");
}
const shellStyle = await stylesheet(values.style, false);
const pageStyle = await stylesheet(values.scoped, true);
const moduleBytes = Buffer.from(assets.get("app.js"));
const styleBytes = Buffer.from(pageStyle);
const templateBytes = Buffer.from(await markup(await readFile(values.templates, "utf8"), values.templates));
const digest = (bytes) => createHash("sha256").update(bytes).digest();
const scriptHash = digest(moduleBytes);
const pageStyleHash = digest(styleBytes);
const revision = digest(Buffer.concat([scriptHash, pageStyleHash, digest(templateBytes)]))
  .subarray(0, 16).toString("base64url");
const workspace = Buffer.concat([moduleBytes, styleBytes, templateBytes]);
const [loader] = await bundleScripts(fileURLToPath(new URL("./unpack.mjs", import.meta.url)), {
  format: "iife", name: "mount", exports: "default",
});
const packed = Buffer.from(pack(workspace)).toString("base64");
const args = [revision, packed, moduleBytes.length, styleBytes.length, workspace.length];
assets.set("app.js", minifyScript(`${loader.code}\nmount(...${JSON.stringify(args)});`));
for (const file of values.page) {
  const name = path.basename(file);
  let source = await readFile(file, "utf8");
  if (name === "index.html") {
    if (!source.includes("<style></style>") || !source.includes('src="app.js"'))
      throw new Error("Missing dashboard stylesheet or module slot");
    source = source.replace("<style></style>", () => "<style>" + shellStyle + "</style>")
      .replace('src="app.js"', () => `src="app.js?${revision}"`);
  }
  assets.set(name, await markup(source, file));
}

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
  etags.push(`  "${digest(encoded).subarray(0, 16).toString("base64url")}",`);
  await mkdir(path.dirname(file), { recursive: true });
  await writeFile(file, encoded);
  assets.delete(name);
}
if (assets.size)
  throw new Error("Undeclared dashboard resources: " + [...assets.keys()].join(", "));
if (total > 50000)
  throw new Error(`Dashboard is ${total} gzip bytes. The budget is 50,000 bytes.`);
// The embed-data generator consumes the same ordered list of files.
await writeFile(
  values.etags,
  [
    `#define LOOM_SERVE_DASHBOARD_STYLE_SOURCE "'sha256-${digest(shellStyle).toString("base64")}'"`,
    `#define LOOM_SERVE_DASHBOARD_PAGE_STYLE_SOURCE "'sha256-${pageStyleHash.toString("base64")}'"`,
    `#define LOOM_SERVE_DASHBOARD_SCRIPT_SOURCE "'sha256-${scriptHash.toString("base64")}'"`,
    "static const char loom_serve_dashboard_etags[][23] = {", ...etags, "};", "",
  ].join("\n"),
);
