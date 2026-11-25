// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

export const imageTypes = ["image/png", "image/jpeg", "image/webp", "image/gif"];

// A bare ordinal addresses a generated image. A slot addresses an image
// received with that entry from another conversation.
export const imageReference = (position) => "loom:image/" + position;
export const imagePattern = /\bloom:image\/[1-9]\d*(?:\.[1-9]\d*)?\b/g;
export function referencedImage(entries, uri) {
  const [position, slot] = uri.slice(imageReference("").length).split(".");
  const entry = entries[position - 1];
  return slot ? entry?.images?.[slot - 1] : entry?.image;
}

export function imageBytes(encoded) {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(encoded);
  return Uint8Array.from(atob(encoded), (byte) => byte.charCodeAt(0));
}

export async function attachment(file, images) {
  if (imageTypes.includes(file.type)) {
    if (!images) throw new Error(file.name + " needs image input");
    return { type: "image", file };
  }
  if (/^(image|audio|video)\//.test(file.type) || file.type === "application/pdf")
    throw new Error(file.name + " · expected UTF-8 text or image");
  try {
    const text = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
    if (/[\x00-\x08\x0e-\x1f]/.test(text)) throw new Error("Binary file");
    return { type: "document", name: file.name, text };
  } catch (error) {
    throw new Error(file.name + " · invalid UTF-8 (" + error.message + ")");
  }
}
export const partName = (part) => part.name ?? part.file?.name ?? "Image";
export function namePastedImages(parts, attachments) {
  const used = new Set(attachments.map(partName));
  let index = 0;
  return parts
    .map((part) => {
      do {
        part.name = "[Image " + ++index + "]";
      } while (used.has(part.name));
      return part.name;
    })
    .join(" ");
}
export const documentText = (part) => "[File: " + part.name + "]\n" + part.text;
// An addressed assignment can end its header with a delivery note and a blank line.
export const mailEnvelope = /^(?:From|Assigned by) loom:chat\/([\w.-]+)(?: to loom:chat\/[\w.-]+(?:\. [^\n]+\n)?)?\n(.*)/s;
export const mailPart = (text) => ({ type: "text", text, mail: true });

// Older receipts joined a batch into one string. Recover only unambiguous
// boundaries; a quoted envelope inside the body is ordinary authored text.
export function restoreMail(entry) {
  const content = entry.message?.content;
  if (entry.mail && typeof content === "string") {
    const parts = entry.mail.length === 1 ? [content] : content.split(/\n\n(?=From loom:chat\/)/);
    if (parts.length === entry.mail.length) entry.message.content = parts.map(mailPart);
  }
  return entry;
}

export const entryContent = (entry) => entry.message?.content ?? entry.text;
export function entryText(entry, includeImages = true) {
  const content = entryContent(entry);
  if (Array.isArray(content))
    return content
      .filter((part) => includeImages || part.type !== "image")
      .map((part) =>
        part.type === "document" ? documentText(part) : (part.text ?? partName(part)),
      )
      .join("\n\n");
  return content || entry.imagePrompt || "";
}

// Compaction keeps its own prompt immediately before the summary. A tool
// availability notice can also occupy a user message with no actual input.
export function isUserTurn(entry, index, entries) {
  return (
    (entry.message?.role ?? entry.role) === "user" &&
    !entry.automatic &&
    !entries[index + 1]?.compaction &&
    entryContent(entry)?.length > 0
  );
}

// Older exports stored only the expanded user text. Remove the exact template
// framing once when reopening one of those turns in the composer.
export function editable(entry, values) {
  const content = entryContent(entry);
  const files = [];
  let text = content;
  if (Array.isArray(content)) {
    const lines = [];
    for (const part of content) {
      if (part.type === "text") lines.push(part.text);
      else files.push(part);
    }
    text = lines.join("\n\n");
  }
  if (entry.draft !== undefined) text = entry.draft;
  else if (entry.message && values.template) {
    const [head, tail] = values.template.split("{{input}}");
    if (
      tail !== undefined &&
      text.startsWith(head) &&
      text.endsWith(tail) &&
      text.length >= head.length + tail.length
    )
      text = text.slice(head.length, text.length - tail.length);
  }
  return { text, files };
}
