// COCO model results and per-category comparisons.
(() => {
  'use strict';
  const $ = (id) => document.getElementById('coco-' + id);
  const overview = $('overview');
  if (overview) {
    const table = $('results');
    const body = table.tBodies[0];
    const rows = [...body.rows];
    const toggle = $('expand');
    const headers = [...table.querySelectorAll('th[data-sort]')];
    const mask = table.tHead.querySelector('.ap');
    let active = table.querySelector('[aria-sort]');
    let direction = active.dataset.sort;

    const numericValue = cell => parseFloat(cell.textContent.replace('~', ''));
    // One square per million. Only the last square can be fractional.
    for (const cell of body.querySelectorAll('td.params')) {
      const millions = numericValue(cell);
      cell.style.setProperty('--millions', millions);
      cell.style.setProperty('--gaps', Math.ceil(millions) - 1);
    }
    $('param-unit').hidden = false;

    // Both views read the same scores. Compact bars use the printed axis endpoints.
    for (const axis of table.tFoot.querySelectorAll('div')) {
      const lo = Number(axis.firstElementChild.textContent);
      const hi = Number(axis.lastElementChild.textContent);
      for (const row of rows) {
        if (row.classList.contains('extended')) continue;
        const cell = row.cells[axis.parentElement.cellIndex];
        cell.style.setProperty('--position', (Number(cell.textContent) - lo) / (hi - lo));
      }
    }

    function sortRows() {
      // The short list always ranks masks. Remember the reader's sort in the full table.
      const compact = overview.classList.contains('compact');
      const column = compact ? mask : active;
      const order = compact ? 'descending' : direction;
      const score = row => numericValue(row.cells[column.cellIndex]);
      const sorted = rows.slice().sort((a, b) => {
        const x = score(a), y = score(b);
        // Box-only models always follow the models with mask scores.
        if (Number.isNaN(x) || Number.isNaN(y)) return Number(Number.isNaN(x)) - Number(Number.isNaN(y));
        return order === 'ascending' ? x - y : y - x;
      });
      body.append(...sorted);
      for (const header of headers) header.removeAttribute('aria-sort');
      column.setAttribute('aria-sort', order);
      const label = order === 'ascending' ? 'low → high' : 'high → low';
      $('order').textContent = 'Ordered by ' + column.textContent + ' (' + label + ')';
    }

    for (const header of headers) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = header.textContent;
      button.setAttribute('aria-label', header.textContent);
      button.addEventListener('click', () => {
        direction = active === header
          ? (direction === 'ascending' ? 'descending' : 'ascending')
          : header.dataset.sort;
        active = header;
        sortRows();
      });
      header.replaceChildren(button);
    }

    function showResults(full) {
      overview.classList.toggle('compact', !full);
      toggle.setAttribute('aria-expanded', String(full));
      for (const header of headers) header.firstChild.disabled = !full;
      sortRows();
    }
    toggle.hidden = false;
    toggle.addEventListener('click', () => {
      const full = overview.classList.contains('compact');
      showResults(full);
      history.replaceState(history.state, '', full ? '#coco-models' : '#coco-overview');
    });

    // Keep links to both table views and the category chart usable across benchmark tabs.
    function followAnchor() {
      const hash = location.hash;
      if (!['#coco-models', '#coco-overview', '#categories'].includes(hash)) return;
      const tab = document.querySelector('[aria-controls="bench-coco"]');
      if (tab && tab.getAttribute('aria-pressed') === 'false') tab.click();
      if (hash !== '#categories') showResults(hash === '#coco-models');
      document.querySelector(hash).scrollIntoView({block: 'start'});
    }
    showResults(location.hash === '#coco-models');
    window.addEventListener('hashchange', followAnchor);
  }
  const cats = window.sparrowCoco;
  if (!$('explorer') || !cats || cats.length !== 80) return;
  const indices = cats.map((_, i) => i);
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const plus = '#2553cf',
    minus = '#c85a33',
    grey = '#657083',
    dark = '#122036';
  let pinned = false;
  function hint() {
    $('hint').textContent = gallery
      ? 'Choose a silhouette.'
      : $('graph').clientWidth < 540
        ? 'Tap a bar.'
        : pinned
          ? 'Click the selected bar to release.'
          : 'Hover to explore. Click to hold.';
  }
  const fmt = (v) => Math.abs(v).toFixed(2),
    signed = (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + fmt(v),
    mean = (a) => a.reduce((s, n) => s + n, 0) / a.length;
  const title = (name) => name[0].toUpperCase() + name.slice(1);
  const catname = (i) => ({ tv: 'TV', 'hair drier': 'Hair dryer' })[cats[i].name] || title(cats[i].name);
  const col = (n) => (n > 0 ? plus : n < 0 ? minus : grey);
  const coords = (a, b) => a.toFixed(2) + ',' + b.toFixed(2);
  const sigil = (i, color = 'currentColor') =>
    `<svg aria-hidden="true" viewBox="0 0 200 200"><path fill-rule="evenodd" fill="${color}" d="${cats[i].d}"/></svg>`;
  let task = 'segm',
    head = 1,
    active = cats.findIndex((c) => c.name === 'bird'),
    gallery = false,
    dif = [],
    order = [],
    geometry,
    hoverThreshold = -1;
  const score = (i, source = 0, t = 0) => cats[i][task][source][t];
  const label = (x, y, text, cls = 'axis', anchor = 'middle', attrs = '') =>
    `<text x="${x}" y="${y}" class="${cls}" text-anchor="${anchor}" ${attrs}>${text}</text>`;
  const ln = (x, y, x2, y2, c, w = 1, a = '') =>
    `<line x1="${x}" x2="${x2}" y1="${y}" y2="${y2}" stroke="${c}" stroke-width="${w}" ${a}/>`;
  const countName = (n) => n.toLocaleString('en-US');
  const barLabel = (i) =>
    `${catname(i)}, Sparrow ${fmt(score(i))}, YOLO26n-seg ${fmt(score(i, head))}, difference ${signed(dif[i])} AP`;
  function refresh(animate = false) {
    $('tip').hidden = true;
    head = +$('head').value;
    const P = mean(indices.map((i) => score(i))),
      Y = mean(indices.map((i) => score(i, head)));
    dif = indices.map((i) => score(i) - score(i, head));
    order = indices.slice().sort((i, j) => dif[i] - dif[j]);
    const wins = dif.filter((v) => v > 0).length;
    $('lead').innerHTML =
      `Sparrow scores higher in <b>${wins} of ${cats.length}</b> categories for ${task === 'segm' ? 'instance masks' : 'bounding boxes'}.`;
    $('scoreP').textContent = fmt(P);
    $('scoreY').textContent = fmt(Y);
    $('scoreGap').textContent = signed(P - Y);
    $('scoreGap').style.color = col(P - Y);
    for (const key of ['segm', 'bbox']) $(key).setAttribute('aria-pressed', task === key);
    $('chart').setAttribute(
      'aria-label',
      `${task === 'segm' ? 'Mask' : 'Box'} AP difference by category, ordered from largest YOLO lead to largest Sparrow lead. Use arrow keys to explore.`,
    );
    $('desc').innerHTML = gallery
      ? 'One predicted mask per category, sorted by AP difference.'
      : `${$('graph').clientWidth < 540 ? '' : 'AP difference by category. '}<strong>Above zero favors Sparrow.</strong>`;
    hint();
    $('chart').style.display = gallery ? 'none' : 'block';
    $('grid').hidden = !gallery;
    $('toggle').textContent = gallery ? 'Ranked bars' : 'All silhouettes';
    $('browse').setAttribute('aria-pressed', gallery);
    if (gallery) {
      $('grid').innerHTML = order
        .map(
          (i) =>
            `<button type="button" data-idx="${i}" aria-label="${barLabel(i)}">${sigil(i, col(dif[i]))}${catname(i)}<b style="color:${col(dif[i])}">${signed(dif[i])}</b></button>`,
        )
        .join('');
    } else {
      paint(animate);
    }
    detail();
  }
  function paint(animate = false) {
    const chart = $('chart'),
      w = Math.floor($('graph').clientWidth),
      tiny = w < 540,
      narrow = w < 800;
    const h = tiny ? 275 : narrow ? 310 : 352;
    const lo = Math.floor(dif[order[0]] / 2) * 2,
      hi = Math.ceil(dif[order.at(-1)] / 2) * 2;
    const right = w - 5,
      pad = tiny ? 27 : 39,
      step = (right - pad) / cats.length,
      bw = step * (tiny ? 0.78 : 0.8);
    const y = (v) => Math.round(((hi - v) / (hi - lo)) * (h - 36)) + 20,
      zero = y(0);
    const x = (k) => pad + (k + 0.5) * step;
    const prior = geometry;
    geometry = { pad, step, x, y, zero, h, w, order, dif, scale: (h - 36) / (hi - lo) };
    chart.setAttribute('viewBox', '0 0 ' + w + ' ' + h);
    chart.setAttribute('height', h);
    let out = '';
    for (let n = lo; n <= hi; n += 2) {
      out += label(pad - 9, y(n) + 4, n > 0 ? '+' + n : n < 0 ? '−' + -n : '0', 'axis', 'end');
      out += ln(
        pad,
        y(n),
        right,
        y(n),
        n === 0 ? '#687181' : '#d7e0eb',
        n === 0 ? 1.2 : 0.9,
        n === 0 ? '' : 'stroke-dasharray="2 4"',
      );
    }
    out += '<g id="coco-focusbar" pointer-events="none"></g>';
    const bars = [];
    for (const [k, i] of order.entries()) {
      const origin = x(k),
        height = hi - lo === 0 ? 0 : (dif[i] * (h - 36)) / (hi - lo);
      const q = Math.min(1, Math.abs(dif[i]) / 5),
        colr = dif[i] > 0 ? '#2354db' : '#cc542e';
      bars.push(
        `<rect class="c" id="coco-r${i}" x="${origin - bw / 2}" y="${Math.min(zero, zero - height)}" width="${bw}" height="${Math.max(0.7, Math.abs(height))}" rx="${Math.min(1.3, step * 0.14)}" fill="${colr}" opacity="${0.6 + 0.4 * Math.sqrt(q)}"/>`,
      );
    }
    out += bars.join('');
    // Place leaders in open space below or above the bar run. Positions stay tied to category values.
    const markers = markersFor(w);
    for (const [i, anchor, L, above] of markers) {
      const value = dif[i],
        color = col(value);
      const ix = x(order.indexOf(i)),
        tx = anchor * (right - pad) + pad;
      const top = above ? zero - Math.max(0, zero - y(value)) : zero + Math.max(0, y(value) - zero);
      const d = tiny ? 31 : narrow ? 42 : 54,
        cy = L * h;
      const bottom = cy + (above ? d * 0.5 + (tiny ? 30 : 36) : -d * 0.5 - 6);
      const bend = above ? bottom + (top - bottom) * 0.45 : bottom + (top - bottom) * 0.36;
      const conn = `M${coords(tx, bottom)} L${coords(tx, bend)} L${coords(ix, bend)} L${coords(ix, top + (above ? -3 : 3))}`;
      out += `<g class="callout" data-idx="${i}"><path stroke="${color}" stroke-opacity=".62" stroke-width="1" d="${conn}" fill="none"/>`;
      out += `<circle cx="${ix}" cy="${top + (above ? -3 : 3)}" r="2.4" fill="${color}"/>`;
      out += `<path d="${cats[i].d}" fill-rule="evenodd" fill="${color}" transform="translate(${coords(tx - d / 2, cy - d / 2)}) scale(${d / 200})"/>`;
      out += label(tx, cy + d / 2 + (tiny ? 11 : 14), catname(i), 'tag', 'middle', 'fill="' + dark + '"');
      out += `${label(tx, cy + d / 2 + (tiny ? 25 : 30), signed(value), 'amt', 'middle', 'fill="' + color + '"')}</g>`;
    }
    chart.innerHTML = out;
    if (animate && prior && prior.w === w && !reduce.matches && Element.prototype.animate) {
      for (const [k, i] of order.entries()) {
        const delta = prior.x(prior.order.indexOf(i)) - x(k),
          el = $('r' + i);
        el.style.transformOrigin = x(k) + 'px ' + zero + 'px';
        const prevHeight = prior.dif[i] * prior.scale,
          nextHeight = dif[i] * geometry.scale;
        const scale = (prevHeight / Math.max(0.7, Math.abs(nextHeight))) * Math.sign(nextHeight);
        el.animate(
          [
            {
              transform: `translate(${delta}px,${prior.zero - zero}px) scaleY(${scale})`,
              fill: col(prior.dif[i]),
            },
            { transform: 'translate(0,0) scaleY(1)', fill: el.getAttribute('fill') },
          ],
          { duration: 460, easing: 'cubic-bezier(.24,.76,.35,1)' },
        );
      }
    }
  }
  // Callouts use [class index, horizontal fraction, vertical fraction, above baseline].
  // Only label placement is fixed. Each pointer follows its category's actual rank and AP.
  function markersFor(w) {
    const short = w < 540,
      middle = w >= 540 && w < 800;
    if (task === 'segm') {
      if (short)
        return [
          [15, 0.13, 0.24, true],
          [17, 0.43, 0.22, true],
          [14, 0.73, 0.11, true],
        ];
      if (middle)
        return [
          [15, 0.1, 0.245, true],
          [17, 0.4, 0.23, true],
          [14, 0.735, 0.105, true],
          [4, 0.67, 0.773, false],
        ];
      return [
        [15, 0.104, 0.21, true],
        [16, 0.223, 0.318, true],
        [20, 0.365, 0.168, true],
        [17, 0.492, 0.265, true],
        [14, 0.799, 0.122, true],
        [4, 0.694, 0.776, false],
        [19, 0.914, 0.776, false],
      ];
    }
    if (short)
      return [
        [16, 0.13, 0.16, true],
        [15, 0.389, 0.136, true],
        [14, 0.845, head === 2 ? 0.78 : 0.703, false],
      ];
    if (middle)
      return [
        [16, 0.104, 0.188, true],
        [15, 0.29, 0.135, true],
        [17, 0.616, 0.12, true],
        [14, 0.872, head === 2 ? 0.77 : 0.7, false],
      ];
    return [
      [16, 0.105, 0.156, true],
      [15, 0.252, 0.183, true],
      [20, 0.451, 0.114, true],
      [17, 0.613, 0.107, true],
      [0, 0.699, head === 2 ? 0.755 : 0.66, false],
      [14, 0.921, head === 2 ? 0.816 : 0.736, false],
    ];
  }
  function detail() {
    const c = cats[active],
      v = dif[active],
      a = score(active),
      b = score(active, head);
    if (!gallery) {
      const { x, step, h } = geometry,
        k = order.indexOf(active);
      $('focusbar').innerHTML =
        `<rect width="${step + 3}" height="${h}" x="${x(k) - step / 2 - 1.5}" fill="${col(v)}" opacity=".072"/>`;
      $('chart').querySelector('.selected')?.classList.remove('selected');
      $('r' + active).classList.add('selected');
      $('chart').setAttribute('aria-valuenow', k + 1);
      $('chart').setAttribute('aria-valuetext', barLabel(active));
    } else {
      for (const el of $('grid').children) el.classList.toggle('on', +el.dataset.idx === active);
    }
    $('glyph').innerHTML = sigil(active);
    $('selectCat').value = active;
    $('count').textContent =
      countName(c.n) + (c.n === 1 ? ' object' : ' objects') + ' in ' + countName(c.im) + ' images';
    $('example').textContent = 'Mask from image ' + c.src;
    $('detailP').textContent = fmt(a);
    $('detailY').textContent = fmt(b);
    $('barP').style.width = a + '%';
    $('barY').style.width = b + '%';
    $('verdict').textContent = (v > 0 ? 'Sparrow +' : v < 0 ? 'YOLO26n-seg +' : 'Tie ') + fmt(v) + ' AP';
    $('verdict').style.color = col(v);
    profile();
  }
  function profile() {
    const ra = cats[active][task][0].slice(1),
      rb = cats[active][task][head].slice(1);

    const s = $('detailPlot'),
      w = 300,
      h = 91,
      r = 11,
      l = 27,
      k = (w - r - l) / 9,
      top = 10,
      bot = 68;
    const yy = (v) => bot - ((bot - top) * v) / 100;
    let svg = '';
    for (let i = 0; i <= 100; i += 50) {
      svg +=
        ln(l, yy(i), w - r, yy(i), '#d7e0eb') +
        label(l - 6, yy(i) + 4, i, '', 'end', 'font-size="11.5" fill="#5b6678"');
    }
    for (const i of [0, 2, 4, 6, 9])
      svg += label(l + i * k, h - 6, ((i + 10) * 0.05).toFixed(2), '', 'middle', 'font-size="12" fill="#5b6678"');
    const draw = (a, c, dashed) =>
      '<polyline stroke="' +
      c +
      '" stroke-width="1.9" ' +
      (dashed ? 'stroke-dasharray="4 2"' : '') +
      ' fill="none" points="' +
      a.map((v, i) => coords(l + k * i, yy(v))).join(' ') +
      '"/>' +
      a
        .map((v, i) =>
          dashed
            ? `<circle cx="${l + i * k}" cy="${yy(v)}" r="2.8" fill="#fff" stroke="${c}" stroke-width="1.6"/>`
            : `<rect x="${l + i * k - 2.2}" y="${yy(v) - 2.2}" width="4.4" height="4.4" fill="${c}"/>`,
        )
        .join('');
    svg += draw(rb, minus, true) + draw(ra, plus, false);
    if (hoverThreshold >= 0) {
      const n = hoverThreshold;
      svg += ln(l + n * k, 0, l + n * k, bot, dark, 1);
      $('quality').innerHTML =
        `IoU ${((10 + n) * 0.05).toFixed(2)} &nbsp; <b class="p">${fmt(ra[n])}</b> vs <b class="y">${fmt(rb[n])}</b> AP`;
    } else $('quality').textContent = 'AP by required overlap (IoU)';
    s.setAttribute('viewBox', '0 0 ' + w + ' ' + h);
    s.innerHTML = svg;
    s.setAttribute(
      'aria-label',
      `Average precision by overlap. ${ra.map((a, i) => 'IoU ' + (50 + i * 5) + '%, Sparrow ' + fmt(a) + ' vs YOLO ' + fmt(rb[i])).join('. ')}`,
    );
  }
  function choose(i) {
    if (active === i || i == null) return;
    active = i;
    detail();
  }
  // Make the whole column a target, including the space above very small differences.
  function pick(event) {
    const marker = event.target.closest('[data-idx]');
    const rect = $('chart').getBoundingClientRect();
    const k = Math.floor((event.clientX - rect.left - geometry.pad) / geometry.step);
    const i = marker ? +marker.dataset.idx : order[k];
    const tip = $('tip');
    if (i == null) {
      tip.hidden = true;
      return;
    }
    if (event.type === 'click') {
      pinned = event.pointerType !== 'touch' && !(pinned && i === active);
      hint();
    }
    choose(i);
    if (marker) {
      tip.hidden = true;
      return;
    }
    if (tip.hidden || tip.dataset.idx !== String(i)) {
      tip.innerHTML = `${sigil(i, col(dif[i]))}<div>${catname(i)}<b style="color:${col(dif[i])}">${signed(dif[i])} AP</b></div>`;
      tip.dataset.idx = String(i);
      tip.hidden = false;
      const left = geometry.x(k) - tip.offsetWidth / 2;
      tip.style.left = `${Math.max(2, Math.min(geometry.w - tip.offsetWidth - 2, left))}px`;
    }
    tip.style.top = `${event.clientY - rect.top < geometry.h * 0.51 ? geometry.h - tip.offsetHeight - 9 : 8}px`;
  }
  for (const key of ['segm', 'bbox'])
    $(key).onclick = () => {
      if (task !== key) {
        task = key;
        refresh(true);
      }
    };
  $('head').onchange = () => refresh(true);
  $('browse').onclick = () => {
    gallery = !gallery;
    pinned = false;
    refresh();
  };
  $('chart').addEventListener('pointermove', (ev) => {
    if (!pinned) pick(ev);
  });
  $('chart').addEventListener('click', pick);
  for (const event of ['pointerleave', 'pointercancel', 'blur']) {
    $('chart').addEventListener(event, () => {
      $('tip').hidden = true;
    });
  }
  document.addEventListener('pointerdown', (event) => {
    if (!$('tip').hidden && !$('chart').contains(event.target)) $('tip').hidden = true;
  });
  $('grid').addEventListener('click', (ev) => {
    const button = ev.target.closest('button');
    if (!button) return;
    active = Number(button.dataset.idx);
    gallery = false;
    pinned = false;
    refresh();
    $('chart').focus({ preventScroll: true });
    const rect = $('detail').getBoundingClientRect();
    if (rect.bottom > innerHeight || rect.top < 60)
      $('detail').scrollIntoView({ block: 'end', behavior: reduce.matches ? 'instant' : 'auto' });
  });
  $('chart').addEventListener('keydown', (e) => {
    $('tip').hidden = true;
    let next = order.indexOf(active);
    if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = order.length - 1;
    else if (['ArrowRight', 'ArrowUp'].includes(e.key)) next++;
    else if (['ArrowLeft', 'ArrowDown'].includes(e.key)) next--;
    else if (e.key !== 'Escape') return;
    e.preventDefault();
    pinned = false;
    hint();
    choose(order[next]);
  });
  function showIoU(e) {
    const rect = $('detailPlot').getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * 300;
    const next = Math.min(9, Math.max(0, Math.round(((x - 27) / 262) * 9)));
    if (next !== hoverThreshold) {
      hoverThreshold = next;
      profile();
    }
  }
  $('detailPlot').addEventListener('pointermove', showIoU);
  $('detailPlot').addEventListener('click', showIoU);
  $('detailPlot').addEventListener('pointerleave', () => {
    hoverThreshold = -1;
    profile();
  });
  $('selectCat').innerHTML = indices
    .slice()
    .sort((i, j) => catname(i).localeCompare(catname(j)))
    .map((i) => `<option value="${i}">${catname(i)}</option>`)
    .join('');
  $('selectCat').onchange = (e) => {
    pinned = false;
    hint();
    choose(+e.target.value);
  };
  $('save').onclick = () => {
    document.body.classList.add('print-categories');
    window.addEventListener('afterprint', () => document.body.classList.remove('print-categories'), { once: true });
    window.print();
  };
  $('csv').onclick = () => {
    const rows = [
      'coco_id,category,objects_non_crowd,images_with_objects,task,model,AP,AP50,AP55,AP60,AP65,AP70,AP75,AP80,AP85,AP90,AP95',
    ];
    for (const c of cats)
      for (const m of ['segm', 'bbox'])
        for (const [j, key] of ['sparrow', 'nms_enabled', 'nms_free'].entries())
          rows.push([c.id, c.name, c.n, c.im, m, key, ...c[m][j]].join(','));
    const href = URL.createObjectURL(new Blob([rows.join('\r\n') + '\r\n'], { type: 'text/csv;charset=utf-8' }));
    const a = document.createElement('a');
    a.download = 'sparrow-coco-categories.csv';
    a.href = href;
    a.click();
    setTimeout(() => URL.revokeObjectURL(href), 3000);
  };

  $('explorer').hidden = false;
  refresh();
  if (overview) overview.querySelector('a').hidden = false;
  let lastWidth = $('graph').clientWidth;
  function resize() {
    const width = $('graph').clientWidth;
    if (width && width !== lastWidth) {
      lastWidth = width;
      refresh();
    }
  }
  if (window.ResizeObserver) new ResizeObserver(resize).observe($('graph'));
  window.addEventListener('resize', resize);
})();
