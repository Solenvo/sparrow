/* Recorded Sparrow scores. The motion test uses one prediction per pan position. */
(() => {
  'use strict';
  const root = document.querySelector('#precision .wing');
  const data = window.sparrowWing;
  if (!root || !data || !window.Path2D) return;
  const get = selector => root.querySelector(selector);
  const image = get('img'), canvas = get('canvas'), ctx = canvas.getContext('2d');
  if (!ctx) return;
  const play = get('.wing-play'), range = get('input'), test = get('.wing-shift');
  const speed = get('.wing-speed'), panBar = get('.wing-pan-bar'), offset = get('.wing-offset span');
  const views = Array.from(root.querySelectorAll('[data-view]'));
  const stops = Array.from(root.querySelectorAll('[data-at]'));
  const frames = Array.from(root.querySelectorAll('[data-frame]'));
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const ink = '#11161f', blue = '#a9ceff', white = '#f7f8fb', change = '#e85e80';
  root.style.setProperty('--change', change);
  const font = getComputedStyle(root).fontFamily;
  const tau = 2 * Math.PI;
  const outline = new Path2D(data.outline);
  let w, h, mobile, density;
  const mix = (a, b, t) => a + (b - a) * t;
  const ease = (a, b, t) => {
    const f = Math.max(0, Math.min(1, (t - a) / (b - a)));
    return f * f * (3 - 2 * f);
  };

  // Pixel centers start at (0.5, 0.5). Interpolate logits before the sigmoid.
  const level = Math.log(0.47 / 0.53), row = 248.5;
  function logit(x, y) {
    const u = (x - data.origin[0]) / data.stride, v = (y - data.origin[1]) / data.stride;
    const i = Math.floor(u), j = Math.floor(v), z = data.field;
    return mix(mix(z[j][i], z[j][i + 1], u - i),
      mix(z[j + 1][i], z[j + 1][i + 1], u - i), v - j);
  }
  const score = z => 1 / (1 + Math.exp(-z));
  function crossing(y) {
    let a = 820;
    let za = logit(a, y);
    for (let b = a + 8; b <= 900; b += 8) {
      const zb = logit(b, y);
      if (za <= level && zb > level) return a + 8 * (level - za) / (zb - za);
      a = b;
      za = zb;
    }
  }
  const x0 = crossing(row);
  const steps = data.pan.cells.length - 1;
  // The seven rows in the pan stay inside a single 8 × 8 logit cell.
  function panX(k, y) {
    const [a, b, c, d] = data.pan.cells[k];
    const t = (y - data.pan.origin[1]) / data.stride;
    const left = mix(a, c, t), right = mix(b, d, t);
    return data.pan.origin[0] + data.stride * (level - left) / (right - left);
  }
  const positions = data.pan.cells.map((_, i) => panX(i, row));
  const paths = [positions.map(Math.round), positions];
  const jump = paths[0].findIndex(x => x !== paths[0][0]);
  const halfTravel = (positions[steps / 2] - positions[0]).toFixed(3);
  const adjacent = [856.5, 857.5].map(x => Math.round(100 * score(logit(x, row))) + '%');
  const captions = [
    get('.wing-narration p').textContent,
    'A pixel can contain both wing and sky. The binary mask keeps or drops the whole pixel.',
    'Height shows Sparrow’s mask score. The higher the score, the more likely this point belongs to the wing.',
    'The blue line traces the <strong>47%</strong> cutoff where the mask changes from sky to wing.',
    'The mask keeps the ' + adjacent[1] + ' pixel and drops the ' + adjacent[0] + ' pixel. The <strong>47%</strong> edge runs through the dropped pixel.',
    'The binary edge follows the pixel grid. The trace follows the 47% contour, even inside a pixel.'
  ];
  const plotCaptions = [
    'The ring moves with the photo. The dot marks the edge. The gap between them shows motion error.',
    'At the 0.5 px mark, the trace had moved <strong>' + halfTravel + ' px</strong>. The binary edge was still at its starting point.',
    'The binary edge has jumped a full pixel. The trace follows the photo in smaller steps.',
    'Whole-pixel jumps can make a cutout jitter in video. The traced edge followed this pan more smoothly.'
  ];
  const stillCaptions = [
    'We’ve canceled the camera motion. Pink shows where the edge moved against the photo.',
    'Halfway through the pan, the binary edge slipped half a pixel. The trace barely moved.',
    'The binary mask switches pixels in a single jump. The trace stays closer to its starting point.',
    'After one pixel the binary mask lines up again. The jumps in between cause the flicker.'
  ];

  function line(x, y, u, v, color, width = 1) {
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(u, v);
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  function dot(x, y, r, color, fill = true, width = 1) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, tau);
    if (fill) {
      ctx.fillStyle = color;
      ctx.fill();
    } else {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    }
  }
  function text(str, x, y, color = white, align = 'left', size = 12) {
    ctx.save();
    ctx.textAlign = align;
    ctx.textBaseline = 'middle';
    ctx.font = '500 ' + size + 'px ' + font;
    ctx.shadowColor = '#10172299';
    ctx.shadowBlur = 3;
    ctx.fillStyle = color;
    ctx.fillText(str, x, y);
    ctx.restore();
  }
  function trace(path, width) {
    ctx.lineWidth = width * 2.4;
    ctx.strokeStyle = '#0a1e3e99';
    ctx.stroke(path);
    ctx.lineWidth = width;
    ctx.strokeStyle = blue;
    ctx.stroke(path);
  }
  function beacon(x, y, r) {
    dot(x, y, r + 2, '#0f274c');
    dot(x, y, r, white);
    dot(x, y, r * .65, '#5189d3');
  }

  // Orient a 24 x 24 source-pixel patch in 3D. A score of 47% has
  // elevation zero, keeping the probe fixed as the camera tilts and orbits.
  const side = 49;
  const mesh = Array.from({length: side * side}, (_, i) => {
    const x = (i % side) / 2 - 12, y = Math.floor(i / side) / 2 - 12;
    return {x, y, p: score(logit(x0 + x, row + y)), u: 0, v: 0};
  });
  const colors = ['#456184','#5e7b9f','#7191b4','#83a1c4','#9ab6d3','#aac2df',
    '#bdd1ea','#cddcec','#dde6f1','#e6eaf0','#f4f1ed'];
  function relief(cx, cy, yaw, lift) {
    const a = Math.cos(yaw), b = Math.sin(yaw);
    const scale = mix(gridScale(), Math.min(w / 36, h / 19.4), lift);
    const pitch = mix(1, mobile ? .43 : .25, lift);
    const amplitude = h * .36 * lift;
    const project = (x, y, p, dst = {}) => {
      const depth = x * b + y * a;
      const k = 1 / (1 - depth * lift / 74);
      dst.u = cx + (x * a - y * b) * scale * k;
      dst.v = cy + (depth * scale * pitch - (p - .47) * amplitude) * k;
      return dst;
    };
    const back = ctx.createRadialGradient(cx, cy, 1, cx, cy, w * .62);
    back.addColorStop(0, '#2b394b');
    back.addColorStop(1, '#0e121a');
    ctx.fillStyle = back;
    ctx.fillRect(0, 0, w, h);
    ctx.save();
    const segment = (p, q, color, weight) => line(p.u, p.v, q.u, q.v, color, weight);
    if (lift) {
      // Ground projection, with one grid line per source pixel.
      ctx.globalAlpha = lift;
      for (let i = -12; i <= 12; i++) {
        const color = i % 4 ? '#99b1d124' : '#a9c2e142';
        segment(project(i, -12, 0), project(i, 12, 0), color);
        segment(project(-12, i, 0), project(12, i, 0), color);
      }
      for (let i = -12; i <= 12; i += 24) {
        for (let j = -12; j <= 12; j += 24) {
          segment(project(i,j,0), project(i,j,1), '#bcd2ef38');
        }
      }
      ctx.globalAlpha = 1;
    }
    const bands = colors.map(() => new Path2D());
    for (const pt of mesh) project(pt.x, pt.y, pt.p, pt);
    // Join adjacent segments in the same color band into one continuous stroke.
    for (const step of [1, side]) {
      for (let n = 0; n < side; n++) {
        let last, next = mesh[n * (step === 1 ? side : 1)];
        for (let i = 1; i < side; i++) {
          const pt = next;
          next = mesh[n * (step === 1 ? side : 1) + i * step];
          const stripe = bands[Math.round((pt.p + next.p) * 5)];
          if (stripe !== last) stripe.moveTo(pt.u, pt.v);
          stripe.lineTo(next.u, next.v);
          last = stripe;
        }
      }
    }
    if (lift) {
      // Drop selected score samples onto the base of the volume.
      for (const v of mesh) {
        if (v.x % 2 || v.y % 2 || v.p < .12) continue;
        const foot = project(v.x, v.y, 0);
        const outer = Math.abs(v.x) === 12 || Math.abs(v.y) === 12;
        segment(v, foot, outer ? '#e5e9f33b' : '#c3d6f01d', .9);
        dot(foot.u, foot.v, 1, '#aac6eb65');
      }
    }
    bands.forEach((path, i) => {
      ctx.strokeStyle = colors[i];
      ctx.globalAlpha = .72;
      ctx.lineWidth = mobile ? .68 : .9;
      ctx.stroke(path);
    });
    ctx.globalAlpha = 1;
    for (const v of mesh) {
      if (v.x % 1 || v.y % 1) continue;
      dot(v.u, v.v, mobile ? .8 : 1.25, v.p > .47 ? '#ffffffd0' : '#adcbebca');
    }
    const edge = new Path2D(), shadow = new Path2D();
    for (let j = -96; j <= 96; j++) {
      const y = j / 8, x = crossing(row + y) - x0;
      const top = project(x, y, .47), base = project(x, y, 0);
      edge.lineTo(top.u, top.v);
      shadow.lineTo(base.u, base.v);
      if (j % 4 === 0) segment(top, base, '#8ebcf074', .9);
    }
    ctx.restore();
    ctx.strokeStyle = '#96bef299';
    ctx.lineWidth = 1.2;
    ctx.stroke(shadow);
    trace(edge, 2.4);
    beacon(cx, cy, 5);
  }


  // Both renderings sample the same field. Coordinates stay in the source
  // image so the loupe, grid, cutouts and motion test all agree at the probe.
  const gridScale = () => Math.min(w / 27, h / 16);
  function boundary(pixelated, frameIndex, shift = 0) {
    const path = new Path2D();
    const moving = frameIndex !== undefined;
    const edgeX = moving ? y => panX(frameIndex, y) : crossing;
    for (let y = moving ? 245 : 200; y < (moving ? 252 : 292); y++) {
      if (pixelated) {
        // Undo camera motion after the mask has been sampled on its pixel grid.
        const x = Math.round(edgeX(y + .5)) - shift;
        path.lineTo(x, y);
        path.lineTo(x, y + 1);
      } else {
        for (let j = 0; j < 8; j++) {
          const v = y + j / 8;
          path.lineTo(edgeX(v) - shift, v);
        }
      }
    }
    if (moving && !pixelated) path.lineTo(edgeX(252) - shift, 252);
    return path;
  }
  const pixels = boundary(true), curve = boundary(false);
  function silhouette(edge, top = 200, bottom = 292) {
    const path = new Path2D(edge);
    path.lineTo(950, bottom);
    path.lineTo(950, top);
    path.closePath();
    return path;
  }
  const cuts = [silhouette(pixels), silhouette(curve)];
  function focus(cx, cy, scale, x = x0) {
    ctx.translate(cx, cy);
    ctx.scale(scale, scale);
    ctx.translate(-x, -row);
  }

  function probe(x, y, scale) {
    const r = mobile ? Math.min(w * .184, h * .19) : Math.min(w * .148, h * .29);
    const cx = mobile ? w * .23 : w * .211;
    const cy = mobile ? h * .269 : h * .423;
    const endX = cx + r * .79, endY = cy - r * .61;
    ctx.save();
    ctx.strokeStyle = '#e3eaf3b5';
    ctx.beginPath();
    ctx.moveTo(endX, endY);
    ctx.lineTo(endX + (x - endX) * .19, y);
    ctx.lineTo(x - 13, y);
    ctx.stroke();
    dot(x, y, 13, white, false, 1.15);
    beacon(x, y, 3);

    // Enlarge the photo and its outline together, keeping the wing in the same orientation.
    const magnification = scale * 2;
    dot(cx, cy, r + 4, '#09132259');
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, tau);
    ctx.clip();
    ctx.save();
    focus(cx, cy, magnification);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(image, 0, 0);
    trace(outline, (mobile ? 1.7 : 2.2) / magnification);
    ctx.restore();
    const rim = ctx.createRadialGradient(cx, cy, r * .7, cx, cy, r);
    rim.addColorStop(0, '#11161f00');
    rim.addColorStop(1, '#09132255');
    dot(cx, cy, r, rim);
    beacon(cx, cy, mobile ? 3 : 4);
    ctx.restore();
    dot(cx, cy, r, '#eef4ffdf', false, 1.35);
    text('2×', cx, cy + r + (mobile ? 15 : 22), white, 'center', mobile ? 12 : 14);
    ctx.restore();
  }

  // The ruler stays fixed on screen. Ticks move with the image and hand
  // off to finer subdivisions without resizing the bar or jumping the label.
  const divisions = [1, 2, 5, 10, 20, 50, 100, 200, 500];
  function ruler(s) {
    const span = mobile ? 112 : 154;
    const gap = (mobile ? 36 : 45) / s;
    let lo = 0;
    while (lo < divisions.length - 2 && divisions[lo + 1] < gap) lo++;
    const a = divisions[lo], b = divisions[lo + 1];
    const blend = ease(.28, .72, Math.log(gap / a) / Math.log(b / a));
    ctx.save();
    ctx.translate(w * .04, mobile ? 29 : 38);
    const alpha = ctx.globalAlpha;
    const fade = ctx.createLinearGradient(0, 0, span, 0);
    fade.addColorStop(0, '#f2f5fcec');
    fade.addColorStop(.78, '#f2f5fccc');
    fade.addColorStop(1, '#f2f5fc00');
    ctx.shadowColor = '#071121a0';
    ctx.shadowBlur = 2;
    line(0, 0, span, 0, fade);
    text('px', 0, -14, white, 'left', 11);
    for (let i = 0; i * s < span; i++) {
      const x = i * s;
      const weight = i % a === 0 ? 1 - blend : 0;
      const major = weight + (i % b === 0 ? blend : 0);
      const minor = (i % Math.max(1, a / 5) === 0 ? 1 - blend : 0)
        + (i % Math.max(1, b / 5) === 0 ? blend : 0);
      if (major + minor === 0) continue;
      const opacity = alpha * (1 - ease(.77, 1, x / span));
      ctx.globalAlpha = opacity * (.58 * minor + .42 * major);
      line(x, 0, x, -3 - 4 * major, white);
      if (i && major > .02) {
        ctx.globalAlpha = opacity * major;
        text(String(i), x, -14, white, 'center', 11);
      }
    }
    ctx.restore();
  }

  function grid(cx, cy, s, showEstimate) {
    ctx.save();
    focus(cx, cy, s);
    const lines = new Path2D();
    const top = Math.floor(row - cy / s), bottom = Math.ceil(row + (h - cy) / s);
    const left = Math.floor(x0 - cx / s), right = Math.ceil(x0 + (w - cx) / s);
    for (let x = left; x <= right; x++) {
      lines.moveTo(x, top);
      lines.lineTo(x, bottom);
    }
    for (let y = top; y <= bottom; y++) {
      lines.moveTo(left, y);
      lines.lineTo(right, y);
    }
    ctx.lineWidth = 1 / s;
    ctx.strokeStyle = '#dae5f432';
    ctx.stroke(lines);
    ctx.lineWidth = 1.8 / s;
    ctx.strokeStyle = '#f9fafbec';
    ctx.setLineDash([5 / s, 4 / s]);
    ctx.stroke(pixels);
    ctx.setLineDash([]);
    if (showEstimate) {
      ctx.globalAlpha *= showEstimate;
      trace(curve, 2.3 / s);
    }
    ctx.restore();
  }

  // Show the two samples that bracket the cutoff before revealing the cutouts.
  function samples(cx, cy, s) {
    const a = cx + (856.5 - x0) * s;
    for (const [i, value] of adjacent.entries()) {
      const x = a + s * i;
      ctx.fillStyle = i ? '#b5d3ff40' : '#f7f8fb26';
      ctx.fillRect(x - s / 2, cy - s / 2, s, s);
      ctx.strokeStyle = '#e5eefcc4';
      ctx.lineWidth = 1;
      ctx.strokeRect(x - s / 2, cy - s / 2, s, s);
      dot(x, cy, 5, ink);
      dot(x, cy, 3.5, white);
      const end = x + (i ? 1 : -1) * (s / 2 + 13);
      line(x, cy, end, cy, white);
      text(value, end + (i ? 8 : -8), cy, white, i ? 'left' : 'right', mobile ? 15 : 18);
    }
    line(a, cy, a + s, cy, '#dbe6f5aa');
    line(cx, cy, cx, cy - s / 2 - 18, blue);
    tag('47%', cx, cy - s / 2 - 24, blue, mobile ? 14 : 16);
    beacon(cx, cy, 5);
  }

  function tag(label, x, y, color, size) {
    const width = label.length * size * .63 + 16;
    ctx.fillStyle = '#101722ed';
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x - width / 2, y - size * .9, width, size * 1.8, 5);
    else ctx.rect(x - width / 2, y - size * .9, width, size * 1.8);
    ctx.fill();
    text(label, x, y, color, 'center', size);
  }

  const closeScale = t => mix(gridScale(), Math.min(w / 4.65, h * .18), ease(.682, .738, t));
  function scene(t) {
    const zoom = ease(.04, .31, t);
    const s0 = mobile ? Math.min(w / 679, h / 692) : Math.min(w / 990, h / 565);
    const s = s0 * Math.pow(closeScale(t) / s0, zoom);
    const startX = w * (mobile ? .522 : .65) + s0 * (x0 - 665);
    const startY = h * (mobile ? .513 : .453) + s0 * (row - 420);
    const cx = mix(startX, w / 2, zoom), cy = mix(startY, h * .441, zoom);
    const detail = ease(.24, .285, t), appear = 1 - ease(.04, .105, t);
    ctx.save();
    ctx.fillStyle = ink;
    ctx.fillRect(0, 0, w, h);
    ctx.save();
    focus(cx, cy, s);
    ctx.imageSmoothingEnabled = s < 6;
    ctx.drawImage(image, 0, 0);
    ctx.restore();
    if (appear) {
      const shade = ctx.createLinearGradient(0, 0, w * .46, 0);
      shade.addColorStop(0, ink);
      shade.addColorStop(.24, '#11161fc2');
      shade.addColorStop(1, '#11161f00');
      ctx.fillStyle = shade;
      ctx.fillRect(0, 0, w, h);
    }
    const v = ctx.createRadialGradient(w / 2, cy, .12 * h, w / 2, cy, Math.max(w * .64, h * .8));
    v.addColorStop(0, 'rgba(10,18,30,' + detail * .28 + ')');
    v.addColorStop(1, 'rgba(10,16,26,' + (.28 + detail * .38) + ')');
    ctx.fillStyle = v;
    ctx.fillRect(0, 0, w, h);
    if (detail < 1) {
      ctx.save();
      focus(cx, cy, s);
      ctx.globalAlpha *= 1 - detail;
      trace(outline, 1.45 / s);
      ctx.restore();
    }
    if (detail) {
      ctx.save();
      ctx.globalAlpha *= detail;
      grid(cx, cy, s, t > .5 ? 1 : ease(.338, .38, t));
      ctx.restore();
    }
    if (appear) {
      ctx.save();
      ctx.globalAlpha *= appear;
      probe(cx, cy, s);
      ctx.restore();
    } else {
      beacon(cx, cy, 4);
    }
    if (t > .69) {
      ctx.globalAlpha *= ease(.69, .734, t) * (1 - ease(.802, .842, t));
      samples(cx, cy, s);
    } else if (t < .35) {
      ctx.globalAlpha *= (mobile ? ease(.08, .11, t) : 1) * (1 - ease(.302, .347, t));
      ruler(s);
    }
    ctx.restore();
  }

  // The picture and magnification are identical on both sides. Only the
  // clipping path differs: thresholded pixels vs. the interpolated contour.
  function compare(t) {
    const reveal = ease(.811, .942, t);
    const s = mix(closeScale(t), Math.max(h / 65, w / 123), reveal);
    const y = h * .441;
    for (let i = 0; i < 2; i++) {
      const left = w * i / 2;
      ctx.save();
      ctx.beginPath();
      ctx.rect(left, 0, w / 2, h);
      ctx.clip();
      ctx.fillStyle = '#e9edf3';
      ctx.fillRect(left, 0, w / 2, h);
      const cx = mix(w / 2, left + w * .25, reveal);
      ctx.save();
      focus(cx, y, s);
      ctx.clip(cuts[i]);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(image, 0, 0);
      ctx.restore();
      ctx.globalAlpha *= ease(.898, .942, t);
      ctx.fillStyle = ink;
      ctx.textBaseline = 'middle';
      ctx.font = '500 ' + (mobile ? 12 : 16) + 'px ' + font;
      ctx.fillText(i ? 'Sub-pixel trace' : 'Binary mask', left + (mobile ? 12 : 27), mobile ? 24 : 36);
      ctx.restore();
    }
    line(w / 2, 0, w / 2, h, '#828c9d80', 1);
  }

  // Compare each rendering with its own first frame, in the photo's reference
  // frame. The even-odd fill covers only the area gained or lost by the cutout.
  const initialCuts = [true, false].map(binary => silhouette(boundary(binary, 0), 245, 252));
  function stabilized(k, t) {
    const panel = w / 2;
    const picH = h - (mobile ? 116 : 126);
    const zoom = panIntro && !k ? ease(.015, .147, t) : 1;
    const start = Math.max(h / 65, w / 123);
    const s = start * Math.pow((picH / 6.9) / start, zoom);
    ctx.fillStyle = ink;
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 2; i++) {
      const cx = panel * (i + .5);
      ctx.save();
      ctx.beginPath();
      ctx.rect(i * panel, 0, panel, picH);
      ctx.clip();
      ctx.fillStyle = '#e9edf3';
      ctx.fillRect(i * panel, 0, panel, picH);
      focus(cx, picH / 2, s);
      const current = k ? silhouette(boundary(i === 0, k, k / steps), 245, 252) : cuts[i];
      ctx.save();
      ctx.clip(current);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(image, 0, 0);
      ctx.restore();
      if (k) {
        const changed = new Path2D(initialCuts[i]);
        changed.addPath(current);
        ctx.fillStyle = change;
        ctx.fill(changed, 'evenodd');
      }
      ctx.restore();
      text(i ? 'Sub-pixel trace' : 'Binary mask', cx, picH + 21, white, 'center', mobile ? 13 : 16);
    }
    line(panel, 0, panel, picH + 36, '#6571838c');
  }

  // Use the same line styles and markers in the key and both plots.
  function panKey() {
    const compact = w < 400;
    const size = compact ? 12 : mobile ? 13 : 15;
    const y = mobile ? 22 : 34;
    const pad = compact ? 10 : 16, arm = compact ? 14 : 21;
    const left = 'Photo';
    const right = compact ? 'Edge' : 'Cutout edge';
    ctx.save();
    ctx.font = '500 ' + size + 'px ' + font;
    const leftWidth = ctx.measureText(left).width, rightWidth = ctx.measureText(right).width;
    const width = leftWidth + rightWidth + 4 * (pad + arm) + 16;
    const x = (w - width) / 2;
    ctx.fillStyle = '#101722f5';
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x, y - size * 1.15, width, size * 2.3, 6);
    else ctx.rect(x, y - size * 1.15, width, size * 2.3);
    ctx.fill();
    const divider = x + 2 * (pad + arm) + 8 + leftWidth;
    line(divider, y - size * .6, divider, y + size * .6, '#75829793');
    for (const [i, label] of [left, right].entries()) {
      const start = (i ? divider : x) + pad;
      const color = i ? blue : white;
      ctx.setLineDash(i ? [] : [4, 3]);
      line(start, y, start + 2 * arm, y, color, i ? 2 : 1.5);
      ctx.setLineDash([]);
      dot(start + arm, y, size * .36, i ? color : ink);
      if (!i) dot(start + arm, y, size * .36, white, false, 1.5);
      text(label, start + 2 * arm + 8, y, color, 'left', size);
    }
    ctx.restore();
  }

  // The target travels with the known shift. Each dot starts at its own
  // edge, so the ring tests motion without assuming a true feather boundary.
  function marker(x, y, target) {
    const radius = mobile ? 9 : 13;
    line(target, y, x, y, '#23344ccc', 1.4);
    dot(x, y, radius * .57, white);
    dot(x, y, radius * .44, '#165cbc');
    dot(target, y, radius, '#0f1d34aa', false, 4);
    dot(target, y, radius, white, false, 1.8);
  }

  // Draw measured movement up to the selected frame. Keep the vertical
  // riser of each whole-pixel step rather than drawing a diagonal ramp.
  function history(k, path, l, top, width, height) {
    const gutter = mobile ? 25 : 36;
    text('1 px', l, top, '#bcc6d4', 'left', mobile ? 10 : 12);
    text('0', l, top + height, '#bcc6d4', 'left', mobile ? 10 : 12);
    l += gutter;
    width -= gutter;
    const start = path[0], dx = width / steps;
    const plotY = v => top + height * (1 - v);
    const x = l + k * dx, y = plotY(path[k] - start);
    ctx.save();
    for (const t of [0, .5, 1]) {
      line(l, plotY(t), l + width, plotY(t), '#354050');
    }
    ctx.setLineDash([4, 4]);
    line(l, plotY(0), l + width, plotY(1), '#edf1f7bb', 1.35);
    ctx.setLineDash([]);
    ctx.strokeStyle = blue;
    ctx.lineWidth = mobile ? 1.8 : 2.3;
    ctx.beginPath();
    ctx.moveTo(l, plotY(0));
    for (let i = 1; i <= k; i++) {
      if (path === paths[0]) ctx.lineTo(l + i * dx, plotY(path[i - 1] - start));
      ctx.lineTo(l + i * dx, plotY(path[i] - start));
    }
    ctx.stroke();
    dot(x, plotY(k / steps), 5.5, ink);
    dot(x, plotY(k / steps), 5.5, white, false, 1.3);
    dot(x, y, 3.3, blue);
    ctx.restore();
  }

  function experiment(k, t) {
    const shift = k / steps;
    const panel = w / 2, chartBottom = Math.min(h * .8, h - (mobile ? 86 : 72));
    const picH = chartBottom * .67;
    const zoom = panIntro && k === 0 ? ease(.015, .147, t) : 1;
    const start = Math.max(h / 65, w / 123);
    const end = Math.max(picH / 6.9, Math.min(panel / 3.75, picH / 4));
    const s = start * Math.pow(end / start, zoom);
    const cy = picH / 2, inset = mobile ? 10 : 28;
    ctx.fillStyle = ink;
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 2; i++) {
      const l = panel * i, cx = l + panel / 2;
      const path = paths[i];
      const center = mix(x0, 857.45, zoom);
      const edge = k ? boundary(i === 0, k) : (i ? curve : pixels);
      ctx.save();
      ctx.beginPath();
      ctx.rect(l, 0, panel, picH);
      ctx.clip();
      ctx.fillStyle = '#e9edf3';
      ctx.fillRect(l, 0, panel, picH);
      ctx.save();
      focus(cx, cy, s, center);
      ctx.save();
      ctx.clip(k ? silhouette(edge, 245, 252) : cuts[i]);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(image, shift, 0);
      ctx.restore();
      ctx.strokeStyle = i ? '#2b64aa' : '#283446';
      ctx.lineWidth = 2 / s;
      ctx.stroke(edge);
      ctx.restore();
      ctx.globalAlpha = zoom;
      for (let n = -3; n < 4; n++) {
        const d = (n + .5) * s;
        line(l, cy + d, l + panel, cy + d, '#596c8426');
        const gx = cx + (857 + n - center) * s;
        line(gx, 0, gx, picH, '#596c8426');
      }
      ctx.globalAlpha = 1;
      const a = cx + (path[0] - center) * s;
      const x = cx + (path[k] - center) * s;
      line(l, cy, l + panel, cy, '#55698368');
      marker(x, cy, a + s * shift);
      ctx.restore();
      const titleY = chartBottom * .746;
      const name = i ? (w < 320 ? 'Sub-pixel' : 'Sub-pixel trace') : 'Binary mask';
      text(name, l + inset, titleY, white, 'left', mobile ? 12 : 16);
      const distance = path[k] - path[0];
      text((Number.isInteger(distance) ? distance : distance.toFixed(3)) + ' px',
        l + panel - inset, titleY, blue, 'right', mobile ? 12 : 16);
      history(k, path, l + inset, chartBottom * .83, panel - 2 * inset, chartBottom * .17);
    }
    line(panel, 0, panel, picH, '#6571838c');
    line(panel, picH, panel, chartBottom + 8, '#374250');
    panKey();
  }

  // Pause for a reading at half a pixel before the binary mask snaps.
  function panFrame(t) {
    const portion = t < .17 ? 0 : t < .43 ? (t - .17) / .52
      : t < .65 ? .5 : t < .94 ? .5 + (t - .65) / .58 : 1;
    return Math.round(steps * portion);
  }
  function panTime(f) {
    if (f === 0 || f === 1) return f * 1000;
    return f <= .5 ? 170 + f * 520 : 650 + (f - .5) * 580;
  }

  function zoomFrame(t) {
    const lift = ease(.36, .494, t) * (1 - ease(.578, .67, t));
    const surface = ease(.335, .382, t) * (1 - ease(.647, .685, t));
    if (surface) {
      // Keep the contour sloping toward the same feather tip as the photo.
      const yaw = -lift * mix(.015, .35, ease(.425, .638, t));
      relief(w / 2, h * .441, yaw, lift);
      text('Background', w * .043, h * .081, blue, 'left', mobile ? 12 : 15);
      text('Wing', w * .957, h * .081, white, 'right', mobile ? 12 : 15);
      if (t >= .50) tag('47%', w / 2, h * .441 - 29, blue, 15);
    }
    const split = ease(.81, .858, t);
    if (surface < 1 && split < 1) {
      ctx.globalAlpha = 1 - surface;
      scene(t);
      ctx.globalAlpha = 1;
    }
    if (split) {
      ctx.save();
      ctx.globalAlpha = split;
      compare(t);
      ctx.restore();
    }
  }


  let progress = 0, frame = 0, previous = -1, lastChapter = -1;
  let testing = false, savedZoom = 0, panIntro = false, fixed = true;
  function paint() {
    const t = progress / 1000;
    const k = testing ? panFrame(t) : 0;
    ctx.setTransform(density, 0, 0, density, 0, 0);
    ctx.lineJoin = 'round';
    if (testing) {
      if (fixed) stabilized(k, t);
      else experiment(k, t);
      const value = (k / steps).toFixed(2) + ' px';
      if (offset.textContent !== value) offset.textContent = value;
    } else zoomFrame(t);
    const chapter = testing ? (k < steps / 2 ? 0 : k < jump ? 1 : k < steps ? 2 : 3) :
      t < .228 ? 0 : t < .37 ? 1 : t < .51 ? 2 : t < .68 ? 3 : t < .847 ? 4 : 5;
    if (chapter !== lastChapter) {
      lastChapter = chapter;
      const script = testing ? (fixed ? stillCaptions : plotCaptions) : captions;
      get('.wing-narration p').innerHTML = script[chapter];
      if (!testing) {
        const current = [0, 1, 2, 2, 3, 4][chapter];
        stops.forEach((b, i) => {
          if (i === current) b.setAttribute('aria-current', 'step');
          else b.removeAttribute('aria-current');
        });
      }
    }
    if (testing) {
      frames.forEach(b => b.setAttribute('aria-pressed', String(k === steps * Number(b.dataset.frame))));
      range.value = k;
      range.style.setProperty('--progress', k * 100 / steps + '%');
      range.setAttribute('aria-valuetext', 'Photo moved ' + (k / steps).toFixed(3) +
        ' px, left binary mask moved ' + (paths[0][k] - paths[0][0]) + ' px, right sub-pixel trace moved ' +
        (positions[k] - positions[0]).toFixed(3) + ' px');
    } else {
      range.value = Math.round(progress);
      range.style.setProperty('--progress', progress / 10 + '%');
      const names = ['Wing', 'Pixel grid', 'Mask scores', 'Cutoff', 'Pixel scores', 'Cutouts'];
      range.setAttribute('aria-valuetext', names[chapter] + ', ' + Math.round(progress / 10) + '%');
    }
  }

  function size() {
    const bounds = canvas.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    w = bounds.width;
    h = bounds.height;
    mobile = w <= 630;
    density = Math.min(2, window.devicePixelRatio || 1, 1320 / w, 860 / h);
    canvas.width = Math.round(w * density);
    canvas.height = Math.round(h * density);
    paint();
  }

  function setPlay() {
    const label = frame ? 'Pause' : progress >= 1000 ? 'Replay' : speed.value === '0' ? 'Next view' :
      progress === 0 ? (testing ? 'Play pan' : 'Play zoom') : 'Resume';
    play.querySelector('span').textContent = label;
    play.querySelector('path').setAttribute('d', frame ?
      'M11 10h3.5v12H11zM17.5 10H21v12h-3.5z' : 'M12 9.5 23 16 12 22.5Z');
  }
  function stop() {
    cancelAnimationFrame(frame);
    frame = 0;
    previous = -1;
    setPlay();
  }
  function seek(value) {
    progress = value;
    panIntro = false;
    stop();
    paint();
  }
  function advance(time) {
    const dt = previous < 0 ? 0 : time - previous;
    if (previous < 0 || dt >= 31) {
      previous = time;
      const duration = (testing ? 8.2 : 16.5) * Number(speed.value);
      progress = Math.min(1000, progress + Math.min(90, dt) / duration);
      paint();
    }
    if (progress === 1000 || document.hidden) stop();
    else frame = requestAnimationFrame(advance);
  }
  function toggle() {
    if (frame) return stop();
    if (speed.value === '0') {
      const stopsAt = testing ? [panTime(.5), panTime(jump / steps), 1000] : [300, 450, 550, 770, 1000];
      return seek(stopsAt.find(v => v > progress) || 0);
    }
    if (progress === 1000) progress = 0;
    if (testing && !progress) panIntro = true;
    frame = requestAnimationFrame(advance);
    setPlay();
  }
  function changeView() {
    stop();
    if (!testing) savedZoom = progress;
    testing = !testing;
    lastChapter = -1;
    panBar.hidden = !testing;
    root.classList.toggle('is-panning', testing);
    get('.wing-stops').hidden = testing;
    get('.wing-frames').hidden = !testing;
    range.max = testing ? steps : 1000;
    range.setAttribute('aria-label', testing ? 'Photo movement' : 'Zoom sequence');
    test.setAttribute('aria-pressed', String(testing));
    test.firstChild.nodeValue = testing ? 'Back to zoom ' : 'Slow pan ';
    test.querySelector('span').textContent = testing ? '←' : '→';
    progress = testing ? (speed.value === '0' ? panTime(.5) : 0) : savedZoom;
    panIntro = testing && !progress;
    size();
    if (panIntro) toggle();
    else setPlay();
  }
  function useMotionPreference() {
    speed.value = motion.matches ? '0' : '1';
    stop();
  }
  function init() {
    if (!image.naturalWidth) return;
    size();
    get('.wing-controls').hidden = false;
    useMotionPreference();
    canvas.addEventListener('click', toggle);
    play.addEventListener('click', toggle);
    range.addEventListener('input', () => seek(testing ? panTime(range.valueAsNumber / steps) : range.valueAsNumber));
    stops.forEach(button => button.addEventListener('click', () => seek(Number(button.dataset.at))));
    frames.forEach(button => button.addEventListener('click', () => seek(panTime(Number(button.dataset.frame)))));
    test.addEventListener('click', changeView);
    speed.addEventListener('change', () => {
      if (speed.value === '0') stop();
      else setPlay();
    });
    views.forEach(button => button.addEventListener('click', () => {
      fixed = button.dataset.view === 'still';
      get('.wing-change-key').hidden = !fixed;
      views.forEach(b => b.setAttribute('aria-pressed', String(b === button)));
      lastChapter = -1;
      paint();
    }));
    if ('ResizeObserver' in window) new ResizeObserver(size).observe(canvas);
    else window.addEventListener('resize', size);
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(([entry]) => { if (!entry.isIntersecting) stop(); }).observe(canvas);
    }
    window.addEventListener('pagehide', stop);
    document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
    motion.addEventListener('change', useMotionPreference);
  }
  if (image.complete) init();
  else image.addEventListener('load', init, { once: true });
})();
