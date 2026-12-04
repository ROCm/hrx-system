// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import path from "node:path";
import { parseArgs } from "node:util";
import { gzipSync } from "node:zlib";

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
    assets.set(fileName, await minifyJS(code));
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
// Each page owns its ordinary element selectors. :where() adds the document
// scope without changing their specificity relative to shared controls.
function scopeRules(scope) {
  return {
    level2: {
      block(tokens) {
        for (const [kind, selectors] of tokens) {
          if (kind !== "rule") continue;
          for (const selector of selectors) {
            const text = selector[1];
            if (text.includes(scope)) continue; // Nested block already processed.
            selector[1] = /^(html|:root)\b/.test(text)
              ? text.replace(/^(html|:root)/, "$1" + scope)
              : scope + " " + text;
          }
        }
      },
    },
  };
}

const sheets = [];
for (const file of [...values.scoped, ...values.style]) {
  const page = path.basename(file, ".css");
  const plugins = values.scoped.includes(file) ? [scopeRules(`:where(.${page})`)] : [];
  const css = new CleanCSS({ level: 2, rebase: false, plugins }).minify(
    await readFile(file, "utf8"),
  );
  if (css.errors.length || css.warnings.length)
    throw new Error([...css.errors, ...css.warnings].join("\n"));
  sheets.push(css.styles);
}
assets.set("style.css", sheets.join("\n"));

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
  const digest = createHash("sha256").update(encoded).digest().subarray(0, 16);
  etags.push(`  "${digest.toString("base64url")}",`);
  await writeFile(file, encoded);
  assets.delete(name);
}
if (assets.size)
  throw new Error("Undeclared dashboard resources: " + [...assets.keys()].join(", "));
if (budgeted && total >= 50000)
  throw new Error(`Dashboard is ${total} gzip bytes. The budget is below 50,000.`);
// The embed-data generator consumes the same ordered list of files.
await writeFile(
  values.etags,
  ["static const char loom_serve_dashboard_etags[][23] = {", ...etags, "};", ""].join("\n"),
);
