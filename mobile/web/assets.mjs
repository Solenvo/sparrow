#!/usr/bin/env node
// Run explicitly from the consuming app. No install hooks or network access.
import {constants} from "node:fs";
import {copyFile, mkdir, readFile} from "node:fs/promises";
import {resolve, dirname} from "node:path";
import {fileURLToPath} from "node:url";

const dir = process.argv[2];
if (!dir || process.argv.length !== 3) {
  console.error("Usage: sparrow-assets public/sparrow");
  process.exit(1);
}
const manifest = JSON.parse(await readFile(new URL("package.json", import.meta.url), "utf8"));
const files = ["worker.js", "decoder.js", "sparrow_web.onnx", ...manifest.files.filter(f => f.startsWith("ort/"))];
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
console.log("Sparrow worker and model ready in " + dir);
