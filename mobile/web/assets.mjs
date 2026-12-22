#!/usr/bin/env node
// Run explicitly from the consuming app. No install hooks or network access.
import {constants} from "node:fs";
import {copyFile, mkdir, readFile} from "node:fs/promises";
import {resolve, dirname} from "node:path";
import {fileURLToPath} from "node:url";

const args = process.argv.slice(2);
const runtimeOnly = args.includes("--runtime-only");
const [dir] = args.filter(arg => arg !== "--runtime-only");
if (!dir || dir.startsWith("-") || args.length !== (runtimeOnly ? 2 : 1)) {
  console.error("Usage: sparrow-assets public/sparrow [--runtime-only]");
  process.exit(1);
}
const manifest = JSON.parse(await readFile(new URL("package.json", import.meta.url), "utf8"));
const files = ["worker.js", "decoder.js", ...manifest.files.filter(f => f.startsWith("ort/"))];
if (!runtimeOnly) files.push("sparrow_web.onnx");
const pending = [];
for (const name of files) {
  const from = fileURLToPath(new URL(name, import.meta.url));
  const to = resolve(dir, name);
  try {
    const current = await readFile(to);
    if (!current.equals(await readFile(from))) {
      console.error("Different file already exists at " + to + ". Choose an empty directory.");
      process.exit(1);
    }
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
    pending.push({from, to});
  }
}
for (const {from, to} of pending) {
  await mkdir(dirname(to), {recursive: true});
  await copyFile(from, to, constants.COPYFILE_EXCL);
}
console.log("Sparrow " + (runtimeOnly ? "runtime" : "worker and model") + " ready in " + dir);
