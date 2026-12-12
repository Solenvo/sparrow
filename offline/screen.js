"use strict";
const $ = (id) => document.getElementById(id);
const bytes = (id) => decode64($(id).textContent.trim());
function decode64(s) {
  if (typeof Uint8Array.fromBase64 === "function") return Uint8Array.fromBase64(s);
  const a = atob(s),
    b = new Uint8Array(a.length);
  for (let i = 0; i < a.length; i++) b[i] = a.charCodeAt(i);
  return b;
}
let backend = "wasm",
  workerUrl = null;
function shutdown() {
  clearTimeout(loadTimer);
  if (run) {
    run.terminate();
    run = null;
  }
  if (workerUrl) {
    URL.revokeObjectURL(workerUrl);
    workerUrl = null;
  }
}
function bootModel() {
  const blob = new Blob([$("inference").textContent], { type: "text/javascript" });
  workerUrl = URL.createObjectURL(blob);
  const worker = (run = new Worker(workerUrl));
  worker.onmessage = (ev) => {
    if (worker === run) receive(ev.data);
  };
  worker.onerror = (ev) => {
    if (worker === run) recover(ev.message || "Unable to start the local worker.");
  };
  const graph = bytes("graph"),
    wasm = bytes("wasm");
  const config = { kind: "load", backend, graph, wasm, module: $("ort-loader").textContent };
  const transfers = [graph.buffer, wasm.buffer];
  if (backend === "webgpu") {
    config.overlay = bytes("gpuMeta");
    config.layout = JSON.parse($("gpuMeta").dataset.layout);
    config.digest = $("gpuDigest").textContent;
    transfers.push(config.overlay.buffer);
  }
  worker.postMessage(config, transfers);
}
const sample = (id) => new File([bytes(id === "film" ? "bird" : id)], id + ".jpg", { type: "image/jpeg" });
let run = null,
  current = null,
  seq = 0,
  busy = true,
  selected = 0,
  pointing = -1;
let posterMode = false,
  ink = 0,
  customTitle = false;
const photo = $("photo"),
  out = $("cutout"),
  poster = $("poster"),
  ctx = photo.getContext("2d");
const palettes = [
  ["Cobalt", "#0c267b", "#2458dc", "#ffeba3", "#fb8435", "#fffdf7"],
  ["Forest", "#073329", "#146551", "#fbe7b4", "#e78b65", "#fffbe9"],
  ["Vermilion", "#951b20", "#de4633", "#fde8a0", "#ffc565", "#fffae8"],
  ["Ink", "#111821", "#334459", "#e7ecfa", "#8ba0cb", "#fffdf8"],
];
const label = (w) => w.charAt(0).toUpperCase() + w.slice(1);
const conf = (o) => Math.round(o.score * 100) + "%";
const show = (msg) => {
  $("note").textContent = msg;
};
const canvas = (w, h) => Object.assign(document.createElement("canvas"), { width: w, height: h });
const png = (c) =>
  new Promise((resolve, reject) =>
    c.toBlob((blob) => (blob ? resolve(blob) : reject(Error("PNG export failed."))), "image/png"),
  );
function download(blob, name) {
  const u = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.download = name;
  a.href = u;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(u), 30000);
}
function lock(state) {
  busy = state;
  $("cpu").disabled = state && !(backend === "webgpu" && pending);
  $("gpu").disabled = state;
  $("cpu").setAttribute("aria-pressed", backend === "wasm");
  $("gpu").setAttribute("aria-pressed", backend === "webgpu");
  const off = state || !current?.objects.length;
  for (const id of ["open", "upload"]) $(id).disabled = state;
  document.querySelectorAll("[data-source]").forEach((b) => (b.disabled = state));
  for (const id of ["previous", "next"]) $(id).disabled = off || current.objects.length === 1;
  for (const id of ["objects", "clean", "art", "save", "bundle", "downloadZip", "downloadAll"])
    $(id).disabled = off;
}
function alertStage(msg) {
  $("progress").hidden = !msg;
  $("progress").firstElementChild.textContent = msg;
}
let loadTimer, pending;
function recover(msg) {
  shutdown();
  if (backend === "webgpu") {
    console.warn("WebGPU fallback", msg);
    backend = "wasm";
    show("WebGPU could not finish this photo. Using CPU instead.");
    if (pending) {
      dispatch();
      return;
    }
    if (busy) return; // A new photo is still decoding and will use CPU.
    if (current) {
      rerun();
      return;
    }
  }
  pending = null;
  lock(false);
  alertStage(current ? "" : "Open in a recent desktop browser with WebAssembly support.");
  show("Could not run Sparrow. " + msg);
}
function dispatch() {
  lock(true);
  try {
    alertStage(
      backend === "webgpu" && !run ? "Starting WebGPU…" : run ? "Finding objects…" : "Starting CPU…",
    );
    const input = prepare(pending.src);
    loadTimer = setTimeout(
      () => recover("The model took too long to respond."),
      backend === "webgpu" ? 45000 : 60000,
    );
    if (!run) bootModel();
    run.postMessage({ ...input, seq }, [input.inputArr.buffer]);
  } catch (e) {
    recover(String(e.message || e));
  }
}
function rerun() {
  if (!pending) {
    if (!current) return;
    const { src, stem, example, objects } = current;
    pending = { src, stem, example, previous: objects[selected] || null, replay: true };
  }
  seq++;
  pointing = -1;
  $("tip").hidden = true;
  dispatch();
}
function useDevice(target) {
  if (backend === target || (!current && !pending)) return;
  shutdown();
  backend = target;
  show("");
  rerun();
}
$("cpu").onclick = () => useDevice("wasm");
$("gpu").onclick = () => useDevice("webgpu");
async function processFile(file, example) {
  if (!file || (busy && seq > 0)) return;
  if (!/^image\/(jpg|jpeg|png|webp|avif|bmp)$/i.test(file.type)) {
    show("Choose a JPEG, PNG or WebP photo.");
    return;
  }
  lock(true);
  show("");
  pointing = -1;
  $("tip").hidden = true;
  const ticket = ++seq;
  alertStage(run ? "Finding objects…" : "Opening the local model…");
  try {
    let src = await loadImageCanvasFromFile(file, 1280);
    if (example === "film") {
      // Same source rectangle as the cutout shot in the film. No stored prediction.
      const crop = canvas(736, 567);
      crop.getContext("2d").drawImage(src, -256, -140);
      src = crop;
    }
    if (ticket !== seq) return;
    const stem =
      file.name
        .replace(/\.[^.]+$/, "")
        .replace(/[^a-zA-Z0-9_-]+/g, "_")
        .slice(0, 40) || "photo";
    pending = { src, stem, example };
    if (!current) {
      photo.width = src.width;
      photo.height = src.height;
      ctx.drawImage(src, 0, 0);
    }
    dispatch();
  } catch (e) {
    alertStage("");
    lock(false);
    show("Could not read that file. Try a different photo.");
  }
}
function receive(msg) {
  if (msg.kind === "error") {
    recover(msg.message);
    return;
  }
  if (msg.kind === "loaded") {
    if (workerUrl) {
      URL.revokeObjectURL(workerUrl);
      workerUrl = null;
    }
    alertStage(backend === "webgpu" ? "Running on WebGPU…" : "Finding objects…");
    return;
  }
  if (msg.seq !== seq) return;
  clearTimeout(loadTimer);
  const valid = msg.objects.filter((o) => o.roiProb.some((p) => p > 0.47));
  const { previous, replay, ...source } = pending;
  current = {
    ...source,
    objects: valid,
    ms: msg.ms,
    threshold: msg.threshold,
    backend: msg.backend,
    software: msg.software,
  };
  pending = null;
  const { src, objects, ms, example } = current;
  photo.width = src.width;
  photo.height = src.height;
  document
    .querySelectorAll("[data-source]")
    .forEach((b) => b.setAttribute("aria-pressed", b.dataset.source === example));
  const occurrences = new Map();
  $("objects").replaceChildren(
    ...objects.map((o, i) => {
      const nth = (occurrences.get(o.name) || 0) + 1;
      occurrences.set(o.name, nth);
      o.title = label(o.name) + (objects.filter((v) => v.name === o.name).length > 1 ? " " + nth : "");
      return new Option(o.title + " · " + conf(o), i);
    }),
  );
  const mode = msg.backend === "wasm" ? "2.72M" : msg.software ? "WebGPU (software)" : "WebGPU";
  $("metrics").textContent = mode + " · " + Math.round(ms) + " ms model time";
  $("hint").textContent = "640 × 640 · Photos stay on this device.";
  if (example === "bird")
    $("subtitle").textContent = "Try the bird, cup or plant. You can also drop in your own photo.";
  else if (example === "film") {
    $("subtitle").textContent = "The bird from the launch film, cut out here on your device.";
    if (!replay) {
      posterMode = true;
      ink = 0;
    }
    Array.from($("palette").children).forEach((el, i) => el.setAttribute("aria-pressed", i === ink));
  } else if (example === "skate")
    $("subtitle").textContent = "Select the skater and the skateboard separately.";
  else $("subtitle").textContent = "Select a mask to save a cutout or make a poster.";
  if (!replay) customTitle = false;
  alertStage("");
  lock(false);
  if (!objects.length) {
    $("objects").add(new Option("No objects found", ""));
    $("position").textContent = "";
    $("size").textContent = "";
    $("subtitle").textContent =
      "No matching object found. Try a closer photo of a person, animal or vehicle.";
    out.hidden = poster.hidden = $("custom").hidden = true;
    out.width = out.height = 1;
    $("empty").hidden = false;
    $("empty").textContent = "No cutout available.";
    ctx.drawImage(src, 0, 0);
    return;
  }
  $("empty").hidden = true;
  // Preserve the selected instance on a device change even if score order changes.
  let index = 0,
    best = Infinity;
  if (previous)
    objects.forEach((obj, i) => {
      if (obj.cls !== previous.cls) return;
      const delta =
        Math.abs(obj.x1 - previous.x1) +
        Math.abs(obj.y1 - previous.y1) +
        Math.abs(obj.x2 - previous.x2) +
        Math.abs(obj.y2 - previous.y2);
      if (delta < best) {
        best = delta;
        index = i;
      }
    });
  choose(index);
}
function makeLayer(o, src = current.src) {
  const layer = canvas(o.roiW, o.roiH),
    c = layer.getContext("2d");
  c.drawImage(src, -o.ix1, -o.iy1);
  const img = c.getImageData(0, 0, layer.width, layer.height);
  for (let i = 0; i < o.roiProb.length; i++) {
    const a = Math.round(255 * Math.min(1, Math.max(0, (o.roiProb[i] - 0.33) / 0.28)));
    if (a === 0) img.data.fill(0, i * 4, i * 4 + 4);
    else img.data[i * 4 + 3] = Math.round((a * img.data[i * 4 + 3]) / 255);
  }
  c.putImageData(img, 0, 0);
  return layer;
}
function focusObject(index) {
  if (!current || busy || !current.objects.length) return;
  const { src, objects } = current;
  const o = objects[index];
  const layer = index === selected ? out : makeLayer(o);
  ctx.clearRect(0, 0, photo.width, photo.height);
  ctx.drawImage(src, 0, 0);
  ctx.fillStyle = "rgba(2,12,30,.30)";
  ctx.fillRect(0, 0, photo.width, photo.height);
  const sc = Math.max(photo.width, photo.height) / 740;
  const contour = canvas(layer.width, layer.height),
    m = contour.getContext("2d");
  m.drawImage(layer, 0, 0);
  m.globalCompositeOperation = "source-in";
  m.fillStyle = "#fff";
  m.fillRect(0, 0, layer.width, layer.height);
  const w = Math.min(3 * sc, Math.max(1.1, Math.min(layer.width, layer.height) / 48));
  ctx.globalAlpha = 0.76;
  for (let j = 0; j < 12; j++) {
    const a = (j * Math.PI) / 6;
    ctx.drawImage(contour, o.ix1 + Math.cos(a) * w, o.iy1 + Math.sin(a) * w);
  }
  ctx.globalAlpha = 1;
  ctx.drawImage(layer, o.ix1, o.iy1);
  const d = 6 * sc;
  const l = Math.min(18 * sc, Math.max(layer.width, layer.height) / 5 + 3);
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 1.6 * sc;
  ctx.beginPath();
  for (const xSign of [1, -1])
    for (const ySign of [1, -1]) {
      const x = (xSign === 1 ? o.ix1 : o.ix2) - xSign * d,
        y = (ySign === 1 ? o.iy1 : o.iy2) - ySign * d;
      ctx.moveTo(x + xSign * l, y);
      ctx.lineTo(x, y);
      ctx.lineTo(x, y + ySign * l);
    }
  ctx.stroke();
}
function choose(n) {
  if (busy || !current?.objects.length) return;
  const items = current.objects;
  selected = (n + items.length) % items.length;
  const o = items[selected];
  $("objects").value = selected;
  $("position").textContent = selected + 1 + " of " + items.length;
  out.width = o.roiW;
  out.height = o.roiH;
  out.getContext("2d").drawImage(makeLayer(o), 0, 0);
  if (!customTitle)
    $("caption").value =
      o.cls === 14 && (current.example === "bird" || current.example === "film")
        ? "Sparrow"
        : current.example === "skate" && o.name === "person"
          ? "Airtime"
          : label(o.name);
  focusObject(selected);
  updateMode(posterMode);
}
function hits(e) {
  const rect = photo.getBoundingClientRect();
  const x = Math.floor(((e.clientX - rect.x) * photo.width) / rect.width);
  const y = Math.floor(((e.clientY - rect.y) * photo.height) / rect.height);
  const picks = [],
    boxes = [];
  current.objects.forEach((o, i) => {
    if (x >= o.ix1 && x < o.ix2 && y >= o.iy1 && y < o.iy2) {
      const prob = o.roiProb[(y - o.iy1) * o.roiW + x - o.ix1];
      if (prob > 0.47) picks.push(i);
      boxes.push(i);
    }
  });
  const area = (i) => current.objects[i].roiW * current.objects[i].roiH;
  return (picks.length ? picks : boxes).sort((a, b) => area(a) - area(b));
}
function restorePhoto() {
  $("tip").hidden = true;
  if (pointing >= 0) {
    pointing = -1;
    focusObject(selected);
  }
}
photo.addEventListener("pointerleave", restorePhoto);
photo.addEventListener("pointermove", (e) => {
  if (busy || e.pointerType !== "mouse" || !current?.objects.length) return;
  const i = hits(e)[0];
  if (i === undefined) {
    restorePhoto();
    photo.style.cursor = "default";
    return;
  }
  photo.style.cursor = "pointer";
  if (pointing !== i) {
    pointing = i;
    focusObject(i);
  }
  const tip = $("tip"),
    box = $("viewport").getBoundingClientRect();
  const o = current.objects[i];
  tip.textContent = o.title + " · " + conf(o);
  tip.hidden = false;
  tip.style.left = Math.max(2, Math.min(e.clientX - box.x + 12, box.width - tip.offsetWidth - 5)) + "px";
  tip.style.top = Math.max(2, Math.min(e.clientY - box.y + 10, box.height - tip.offsetHeight - 5)) + "px";
});
photo.onclick = (e) => {
  if (!current?.objects.length || busy) return;
  const found = hits(e);
  if (found.length) {
    const k = found.indexOf(selected);
    restorePhoto();
    choose(found[(k + 1) % found.length]);
  }
};
$("objects").onchange = (e) => choose(+e.target.value);
$("previous").onclick = () => choose(selected - 1);
$("next").onclick = () => choose(selected + 1);
function updateMode(art) {
  posterMode = art;
  $("clean").setAttribute("aria-pressed", !art);
  $("art").setAttribute("aria-pressed", art);
  $("preview").classList.toggle("art", art);
  $("custom").hidden = !art;
  out.hidden = art;
  poster.hidden = !art;
  if (art) printPoster();
  const c = art ? poster : out;
  $("save").querySelector("span").textContent = art ? "Save poster" : "Save PNG";
  $("size").textContent = c.width + " × " + c.height + " px";
}
$("clean").onclick = () => updateMode(false);
$("art").onclick = () => updateMode(true);
function printPoster() {
  const c = poster.getContext("2d");
  const [name, deep, light, hi, lo, paper] = palettes[ink];
  const gradient = c.createLinearGradient(0, 0, 850, 1320);
  gradient.addColorStop(0, deep);
  gradient.addColorStop(1, light);
  c.fillStyle = gradient;
  c.fillRect(0, 0, 1080, 1350);
  const head = $("caption").value.trim();
  const cy = head ? 765 : 675;
  const sun = c.createLinearGradient(0, cy - 363, 0, cy + 363);
  sun.addColorStop(0, hi);
  sun.addColorStop(1, lo);
  c.beginPath();
  c.arc(540, cy, 363, 0, Math.PI * 2);
  c.fillStyle = sun;
  c.fill();
  c.strokeStyle = paper;
  c.lineWidth = 1.25;
  for (let i = 0; i < 13; i++) {
    c.beginPath();
    c.globalAlpha = 0.66 - i * 0.026;
    c.arc(540, cy, 385 + 12.6 * i, -1.47 + 0.097 * i, 2.52 + 0.049 * i);
    c.stroke();
  }
  c.globalAlpha = 1;
  if (head) {
    c.fillStyle = paper;
    c.textAlign = "center";
    c.font = "italic 230px Georgia, 'Times New Roman', serif";
    const scale = Math.min(1, 914 / Math.max(1, c.measureText(head).width));
    c.font = "italic " + 230 * scale + "px Georgia, 'Times New Roman', serif";
    c.fillText(head, 526, 206 + 81 * scale, 940);
  }
  const scale = Math.min(936 / out.width, (head ? 812 : 1062) / out.height);
  const w = out.width * scale,
    h = out.height * scale;
  c.save();
  c.shadowBlur = 22;
  c.shadowOffsetX = 4;
  c.shadowOffsetY = 16;
  c.shadowColor = "rgba(13,20,36,.19)";
  c.imageSmoothingQuality = "high";
  c.drawImage(out, 540 - w * 0.5, cy - h * 0.5, w, h);
  c.restore();
}
$("caption").oninput = () => {
  customTitle = true;
  printPoster();
};
palettes.forEach(([n, color, light], i) => {
  const b = document.createElement("button");
  b.type = "button";
  b.title = n;
  b.setAttribute("aria-label", n);
  b.setAttribute("aria-pressed", i === 0);
  b.style.setProperty("--swatch", light);
  b.onclick = () => {
    ink = i;
    for (const old of $("palette").children) old.setAttribute("aria-pressed", old === b);
    printPoster();
  };
  $("palette").append(b);
});
$("save").onclick = async () => {
  const name =
    current.stem +
    "-" +
    current.objects[selected].name.replaceAll(" ", "-") +
    "-" +
    (selected + 1) +
    (posterMode ? "-poster.png" : "-cutout.png");
  try {
    download(await png(posterMode ? poster : out), name);
  } catch (e) {
    show("Unable to save the PNG in this browser.");
  }
};

// COCO RLE alternates background and foreground in column-major order.
// Keep zero runs at the origin and full precision for the box coordinates.
function annotation(o, i, width, height) {
  const counts = [];
  let span = 0,
    last = 0,
    area = 0;
  function put(v, n) {
    if (n === 0) return;
    if (v !== last) {
      counts.push(span);
      last = v;
      span = 0;
    }
    span += n;
  }
  put(0, o.ix1 * height);
  for (let x = 0; x < o.roiW; x++) {
    put(0, o.iy1);
    for (let y = 0; y < o.roiH; y++) {
      const v = o.roiProb[y * o.roiW + x] > 0.47 ? 1 : 0;
      put(v, 1);
      area += v;
    }
    put(0, height - o.iy2);
  }
  put(0, (width - o.ix2) * height);
  counts.push(span);
  return {
    id: i + 1,
    image_id: 1,
    category_id: categoryIds[o.cls],
    bbox: [o.x1, o.y1, o.x2 - o.x1, o.y2 - o.y1],
    iscrowd: 0,
    area,
    score: o.score,
    segmentation: { size: [height, width], counts },
  };
}
const enc = new TextEncoder();
const crcLut = Uint32Array.from({ length: 256 }, (_, i) => {
  let v = i;
  for (let k = 0; k < 8; k++) v = v & 1 ? (v >>> 1) ^ 0xedb88320 : v >>> 1;
  return v;
});
function storeZip(files) {
  const streams = [],
    index = [];
  let offset = 0,
    ilen = 0;
  function record(size, fields) {
    const a = new Uint8Array(size);
    const d = new DataView(a.buffer);
    for (const [at, n, sz = 2] of fields) sz === 4 ? d.setUint32(at, n, true) : d.setUint16(at, n, true);
    return a;
  }
  for (const [path, data] of files) {
    const name = enc.encode(path),
      n = data.length;
    let crc = 0xffffffff;
    for (const v of data) crc = (crc >>> 8) ^ crcLut[(crc ^ v) & 255];
    crc = (crc ^ 0xffffffff) >>> 0;
    const h = record(30, [
      [0, 0x04034b50, 4],
      [4, 20],
      [12, 33],
      [14, crc, 4],
      [18, n, 4],
      [22, n, 4],
      [26, name.length],
    ]);
    const ref = record(46, [
      [0, 0x02014b50, 4],
      [4, 20],
      [42, offset, 4],
    ]);
    ref.set(h.subarray(4), 6);
    streams.push(h, name, data);
    index.push(ref, name);
    offset += 30 + name.length + n;
    ilen += 46 + name.length;
  }
  const end = record(22, [
    [0, 0x06054b50, 4],
    [8, files.length],
    [10, files.length],
    [12, ilen, 4],
    [16, offset, 4],
  ]);
  return new Blob([...streams, ...index, end], { type: "application/zip" });
}
$("bundle").onclick = () => {
  const { objects } = current;
  $("countMsg").textContent =
    "Save " +
    objects.length +
    (objects.length === 1 ? " object" : " objects") +
    " from this photo as separate transparent PNGs in one ZIP.";
  $("advanced").open = false;
  $("exportDialog").showModal();
};
async function cutouts(snapshot) {
  const files = [];
  let lastYield = performance.now();
  for (const [i, o] of snapshot.objects.entries()) {
    if (!$("exportDialog").open || current !== snapshot) throw Error("Export cancelled.");
    const layer = makeLayer(o, snapshot.src);
    // Encode one bounded crop at a time. Waiting for an idle callback on every
    // toBlob() can add a second per tiny mask in a throttled browser tab.
    const data = decode64(layer.toDataURL("image/png").split(",")[1]);
    layer.width = layer.height = 1;
    const name = String(i + 1).padStart(2, "0") + "-" + o.name.replaceAll(" ", "-") + ".png";
    files.push([name, data]);
    if (performance.now() - lastYield > 16) {
      $("downloadAll").textContent = "Saving " + (i + 1) + " of " + snapshot.objects.length + "…";
      await new Promise((resolve) => setTimeout(resolve, 0));
      lastYield = performance.now();
    }
  }
  return storeZip(files);
}
async function dataset(snapshot) {
  const { src, objects, threshold } = snapshot;
  const { width, height } = src;
  const doc = {
    info: {
      description: "Sparrow Offline model predictions for manual review",
      source: "sparrow_web.onnx",
      score_threshold: threshold,
      mask_threshold: 0.47,
    },
    licenses: [],
    images: [{ id: 1, file_name: "photo.png", width, height }],
    categories: COCO_NAMES.map((name, i) => ({ name, id: categoryIds[i] })),
    annotations: objects.map((o, i) => annotation(o, i, width, height)),
  };
  const rgba = await png(src);
  return storeZip([
    ["images/photo.png", new Uint8Array(await rgba.arrayBuffer())],
    ["annotations/instances.json", enc.encode(JSON.stringify(doc))],
    [
      "dataset.yaml",
      enc.encode(
        "# Model predictions. Review before training.\npath: .\ntrain:\n  images: images\n  annotations: annotations/instances.json\n",
      ),
    ],
  ]);
}
async function saveBundle(writer, suffix) {
  const snap = current,
    dialog = $("exportDialog");
  $("downloadAll").disabled = $("downloadZip").disabled = true;
  try {
    const blob = await writer(snap);
    if (dialog.open && snap === current) {
      download(blob, snap.stem + suffix);
      dialog.close();
    }
  } catch (e) {
    if (dialog.open) {
      dialog.close();
      show("Could not create the ZIP in this browser.");
    }
  } finally {
    $("downloadAll").textContent = "Save all cutouts";
    $("downloadAll").disabled = $("downloadZip").disabled = busy || !current?.objects.length;
  }
}
$("downloadAll").onclick = () => saveBundle(cutouts, "-cutouts.zip");
$("downloadZip").onclick = () => saveBundle(dataset, "-coco.zip");
$("info").onclick = () => $("about").showModal();
$("open").onclick = () => $("upload").click();
$("upload").onchange = (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (f) processFile(f, null);
};
document
  .querySelectorAll("[data-source]")
  .forEach((b) => (b.onclick = () => processFile(sample(b.dataset.source), b.dataset.source)));
document.addEventListener("paste", (e) => {
  if (e.target.matches("input") || document.querySelector("dialog[open]")) return;
  const f = Array.from(e.clipboardData?.files || []).find((f) => f.type.startsWith("image/"));
  if (f) {
    e.preventDefault();
    processFile(f, null);
  }
});
let leaveDelay;
window.addEventListener("dragover", (e) => {
  e.preventDefault();
  if (
    !busy &&
    !document.querySelector("dialog[open]") &&
    Array.from(e.dataTransfer.types).includes("Files")
  ) {
    clearTimeout(leaveDelay);
    $("drop").hidden = false;
    leaveDelay = setTimeout(() => ($("drop").hidden = true), 290);
  }
});
window.addEventListener("drop", (e) => {
  e.preventDefault();
  $("drop").hidden = true;
  if (!document.querySelector("dialog[open]")) processFile(e.dataTransfer.files[0], null);
});
$("logo").src = document.querySelector("link[rel=icon]").href;
processFile(sample("bird"), "bird");
