// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { gzipSync } from "node:zlib";
import { pack } from "./codec.mjs";

// The locked tool set is installed beside this script and resolves through
// ordinary ES module imports. Package dependency mode provides equivalent
// distribution modules through Node's global CommonJS resolution paths, which
// ES module resolution does not consult, so those names load with require().
const require = createRequire(import.meta.url);
async function load(...names) {
  const errors = [];
  for (const name of names) {
    try {
      return await import(name);
    } catch (error) {
      if (error.code !== "ERR_MODULE_NOT_FOUND") throw error;
      errors.push(error.message.split("\n")[0]);
    }
    try {
      return require(name);
    } catch (error) {
      if (error.code !== "MODULE_NOT_FOUND") throw error;
      errors.push(error.message.split("\n")[0]);
    }
  }
  throw new Error(`None of ${names.join(", ")} is available:\n${errors.join("\n")}`);
}
async function tryLoad(...names) {
  try {
    return await load(...names);
  } catch {
    return null;
  }
}
// A CommonJS module loaded through import() places module.exports on
// `default`; the same module loaded through require() is module.exports.
function unwrap(module) {
  return module && module.default !== undefined ? module.default : module;
}

const { rollup } = await load("@rollup/wasm-node", "rollup");
const swc = unwrap(await tryLoad("@swc/wasm"));
const terser = swc ? null : await load("terser");
const zopfliModule = unwrap(await tryLoad("@gfx/zopfli"));
const CleanCSS = unwrap(await load("clean-css"));
const { minify: minifyHTML } = await load("html-minifier-terser");

async function minifyJS(code) {
  if (swc) {
    return swc.minifySync(code, {
      ecma: 2022,
      module: true,
      compress: { passes: 3 },
      mangle: true,
      format: { comments: "some" },
    }).code;
  }
  const result = await terser.minify(code, {
    ecma: 2022,
    module: true,
    compress: { passes: 3 },
    mangle: true,
    format: { comments: "some" },
  });
  return result.code;
}

function hasZopfliExecutable() {
  try {
    execFileSync("zopfli", ["--help"], { stdio: "ignore" });
    return true;
  } catch {
    return false;
  }
}
const zopfliExecutable = zopfliModule ? false : hasZopfliExecutable();
// The size budget below guards the locked tool set's output. Substitute
// minifiers and encoders produce slightly different sizes, so distribution
// builds are not held to it.
const budgeted = Boolean(swc) && Boolean(zopfliModule);

async function gzip(buffer, file) {
  if (zopfliModule) {
    return zopfliModule.gzipAsync(buffer, { numiterations: 15 });
  }
  if (zopfliExecutable) {
    const source = file + ".raw";
    await writeFile(source, buffer);
    try {
      return execFileSync("zopfli", ["--i15", "-c", source], {
        maxBuffer: 64 * 1024 * 1024,
      });
    } finally {
      await rm(source, { force: true });
    }
  }
  return gzipSync(buffer, { level: 9 });
}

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
})) assets.set(fileName, await minifyJS(code));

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
assets.set("app.js", await minifyJS(`${loader.code}\nmount(...${JSON.stringify(args)});`));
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
  await mkdir(path.dirname(file), { recursive: true });
  const encoded = await gzip(Buffer.from(assets.get(name)), file);
  encoded[9] = 255; // OS-independent gzip header.
  total += encoded.length;
  etags.push(`  "${digest(encoded).subarray(0, 16).toString("base64url")}",`);
  await writeFile(file, encoded);
  assets.delete(name);
}
if (assets.size)
  throw new Error("Undeclared dashboard resources: " + [...assets.keys()].join(", "));
if (budgeted && total > 50000)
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
