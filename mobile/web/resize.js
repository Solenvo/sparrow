// Match the Python SDK's antialiased bilinear filter. Browser downsampling
// varies across engines and can change which small objects clear the threshold.
function resizeAxis(pixels, width, height, size, horizontal) {
  const src = horizontal ? width : height;
  if (src === size) return pixels;
  const scale = src / size;
  const radius = Math.max(1, scale);
  const weights = new Float64Array(Math.ceil(2 * radius) + 1);
  const stride = horizontal ? 4 : width * 4;
  const lines = horizontal ? height : width;
  const out = new Uint8Array(size * lines * 4);
  for (let i = 0; i < size; i++) {
    const center = (i + 0.5) * scale - 0.5;
    const start = Math.max(0, Math.ceil(center - radius));
    const count = Math.min(src, Math.floor(center + radius) + 1) - start;
    let sum = 0;
    for (let k = 0; k < count; k++) {
      weights[k] = Math.max(0, 1 - Math.abs(start + k - center) / radius);
      sum += weights[k];
    }
    // Pillow quantizes each tap to 22 bits and rounds between the two passes.
    for (let k = 0; k < count; k++) weights[k] = Math.round(weights[k] / sum * (1 << 22));
    for (let line = 0; line < lines; line++) {
      let at = start * stride + (horizontal ? line * width * 4 : line * 4);
      const dst = i * stride + (horizontal ? line * size * 4 : line * 4);
      let r = 1 << 21, g = r, b = r;
      for (let k = 0; k < count; k++, at += stride) {
        r += pixels[at] * weights[k];
        g += pixels[at + 1] * weights[k];
        b += pixels[at + 2] * weights[k];
      }
      out[dst] = r >> 22;
      out[dst + 1] = g >> 22;
      out[dst + 2] = b >> 22;
    }
  }
  return out;
}

function prepareCustom({rgba, workW, workH, snapshotW = workW, snapshotH = workH}, inputW, inputH) {
  const scale = Math.min(inputW / workW, inputH / workH);
  // Python rounds exact halves to the nearest even integer.
  const rounded = value => Math.max(1, value % 2 === 0.5 ? Math.floor(value) : Math.round(value));
  const nw = rounded(workW * scale);
  const nh = rounded(workH * scale);
  const left = Math.floor((inputW - nw) / 2);
  const top = Math.floor((inputH - nh) / 2);
  const rows = resizeAxis(rgba, workW, workH, nw, true);
  const rgb = resizeAxis(rows, nw, workH, nh, false);
  const plane = inputW * inputH;
  const inputArr = new Float32Array(3 * plane).fill(114 / 255);
  for (let y = 0; y < nh; y++) {
    let dst = (y + top) * inputW + left;
    for (let x = 0; x < nw; x++, dst++) {
      const i = 4 * (y * nw + x);
      inputArr[dst] = rgb[i] / 255;
      inputArr[dst + plane] = rgb[i + 1] / 255;
      inputArr[dst + 2 * plane] = rgb[i + 2] / 255;
    }
  }
  // Decode boxes and mask crops in the coordinates of the returned snapshot.
  return {inputArr, geom: {workW: snapshotW, workH: snapshotH, nw, nh, left, top, inputW, inputH}};
}
