/**
 * 模块 1：Self-Attention 自注意力实时透视
 *  - 发光贝塞尔弧线（粗细 / 透明度 / 发光 ∝ 注意力权重）
 *  - 多头切换、例句对照切换：权重矩阵整体补间过渡
 *  - N×N 热力图联动 + 「数学原理一步步看」面板（真实的 Q·K/√d → Softmax）
 */
import { SENTENCES, HEADS, D_K, byId, buildScores, isPunct } from '../data/attention-data.js';
import { rowSoftmax, buildQK, dot, argmax, clamp, hashString } from '../lib/math.js';
import { tween, easeInOutCubic } from '../lib/anim.js';

const NS = 'http://www.w3.org/2000/svg';
const svgEl = (tag, attrs = {}) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  return e;
};
const pct = (w, d = 1) => `${(w * 100).toFixed(d)}%`;
const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);

/* 热力图色带：深空蓝 → 电光紫 → 发光青 → 暖金 */
const STOPS = [
  [0, [14, 21, 38]],
  [0.3, [76, 60, 160]],
  [0.62, [56, 189, 248]],
  [1, [251, 191, 36]],
];
export function heatColor(w) {
  const v = Math.pow(clamp(w, 0, 1), 0.72);
  for (let s = 1; s < STOPS.length; s++) {
    const [p1, c1] = STOPS[s];
    const [p0, c0] = STOPS[s - 1];
    if (v <= p1) {
      const t = (v - p0) / (p1 - p0);
      const c = c0.map((x, i) => Math.round(x + (c1[i] - x) * t));
      return `rgb(${c[0]},${c[1]},${c[2]})`;
    }
  }
  return 'rgb(251,191,36)';
}

export function createAttentionModule(root) {
  const $ = (s) => root.querySelector(s);
  const els = {
    sentences: $('#attn-sentences'),
    swap: $('#attn-swap'),
    heads: $('#attn-heads'),
    headDesc: $('#attn-head-desc'),
    stage: $('#attn-stage'),
    svg: $('#attn-svg'),
    tokens: $('#attn-tokens'),
    caption: $('#attn-caption'),
    note: $('#attn-note'),
    heat: $('#attn-heatmap'),
    heatHead: $('#heat-head'),
    math: $('#attn-math'),
  };

  /* ---------- 模型缓存：scores / weights / Q / K ---------- */
  const models = new Map();
  function getModel(sid, h) {
    const key = `${sid}:${h}`;
    if (!models.has(key)) {
      const s = byId(sid);
      const scores = buildScores(s, h);
      const weights = rowSoftmax(scores);
      const { Q, K } = buildQK(scores, D_K, hashString(`${s.group}#${h}`));
      models.set(key, { scores, weights, Q, K });
    }
    return models.get(key);
  }

  const state = {
    sid: null,
    head: 0,
    locked: 0,
    hover: null,
    hoverKey: null,
    mathKey: null,
    display: [],
    n: 0,
    tokenEls: [],
    cells: [],
    rowHeads: [],
    colHeads: [],
    arcs: [],
    arcFocus: -1,
    centers: [],
    baseY: 0,
    stopTween: null,
  };
  const sentence = () => byId(state.sid);
  const focus = () => (state.hover ?? state.locked);

  /* ---------- SVG 骨架 ---------- */
  const defs = svgEl('defs');
  defs.innerHTML = `
    <linearGradient id="arcGradR" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#38BDF8"/><stop offset="0.55" stop-color="#A78BFA"/><stop offset="1" stop-color="#FBBF24"/>
    </linearGradient>
    <linearGradient id="arcGradL" x1="1" y1="0" x2="0" y2="0">
      <stop offset="0" stop-color="#38BDF8"/><stop offset="0.55" stop-color="#A78BFA"/><stop offset="1" stop-color="#FBBF24"/>
    </linearGradient>
    <radialGradient id="dotGrad">
      <stop offset="0" stop-color="#fff"/><stop offset="0.35" stop-color="#FDE68A"/><stop offset="1" stop-color="#FBBF24" stop-opacity="0"/>
    </radialGradient>`;
  const arcLayer = svgEl('g', { class: 'arc-layer' });
  const labelLayer = svgEl('g', { class: 'label-layer' }); // 百分比标签永远在最上层，不被粗弧线遮挡
  els.svg.append(defs, arcLayer, labelLayer);

  /* ---------- 控件 ---------- */
  els.sentences.innerHTML = SENTENCES.map(
    (s) => `<button class="seg-btn" data-sid="${s.id}"><b>${s.tag}</b><span>${esc(s.label)}</span></button>`,
  ).join('');
  els.sentences.addEventListener('click', (e) => {
    const b = e.target.closest('[data-sid]');
    if (b) setSentence(b.dataset.sid);
  });

  els.heads.innerHTML = HEADS.map(
    (h, i) => `<button class="head-btn" data-h="${i}" style="--hc:${h.color}"><i></i>${esc(h.name)}</button>`,
  ).join('');
  els.heads.addEventListener('click', (e) => {
    const b = e.target.closest('[data-h]');
    if (b) setHead(Number(b.dataset.h));
  });

  els.swap.addEventListener('click', () => setSentence(state.sid === 'A' ? 'B' : 'A'));

  function updateControls() {
    els.sentences.querySelectorAll('[data-sid]').forEach((b) => b.classList.toggle('active', b.dataset.sid === state.sid));
    els.heads.querySelectorAll('[data-h]').forEach((b) => b.classList.toggle('active', Number(b.dataset.h) === state.head));
    const s = sentence();
    els.swap.classList.toggle('is-hidden', s.group !== 'animal');
    els.swap.dataset.side = state.sid;
    els.headDesc.textContent = HEADS[state.head].desc;
    els.heatHead.textContent = HEADS[state.head].name;
    els.heatHead.style.setProperty('--hc', HEADS[state.head].color);
  }

  /* ---------- Token 行 ---------- */
  function buildTokens() {
    const s = sentence();
    els.tokens.innerHTML = s.tokens
      .map(
        (t, i) =>
          `<button class="tok${isPunct(t) ? ' punct' : ''}" data-i="${i}" aria-label="Token ${esc(t)}"><span class="t">${esc(t)}</span><span class="tbar"><i></i></span></button>`,
      )
      .join('');
    state.tokenEls = [...els.tokens.querySelectorAll('.tok')];
    state.tokenEls.forEach((el, i) => {
      el.addEventListener('mouseenter', () => setHover(i));
      el.addEventListener('focus', () => setHover(i));
      el.addEventListener('mouseleave', () => setHover(null));
      el.addEventListener('blur', () => setHover(null));
      el.addEventListener('click', () => lock(i));
    });
  }

  function swapTokenTexts(prev, next) {
    next.tokens.forEach((t, i) => {
      if (prev.tokens[i] === t) return;
      const el = state.tokenEls[i];
      el.querySelector('.t').textContent = t;
      el.classList.remove('flip');
      void el.offsetWidth; // 重新触发动画
      el.classList.add('flip');
    });
  }

  /* ---------- 热力图 ---------- */
  function buildHeatmap() {
    const s = sentence();
    const n = s.tokens.length;
    els.heat.style.setProperty('--n', n);
    let html = '<div class="hm-corner">Q＼K</div>';
    html += s.tokens.map((t, j) => `<div class="hm-col" data-j="${j}">${esc(t)}</div>`).join('');
    for (let i = 0; i < n; i++) {
      html += `<div class="hm-row" data-i="${i}">${esc(s.tokens[i])}</div>`;
      for (let j = 0; j < n; j++) html += `<div class="hm-cell" data-i="${i}" data-j="${j}"></div>`;
    }
    els.heat.innerHTML = html;
    state.cells = [];
    els.heat.querySelectorAll('.hm-cell').forEach((c) => {
      const i = Number(c.dataset.i);
      (state.cells[i] ||= [])[Number(c.dataset.j)] = c;
    });
    state.rowHeads = [...els.heat.querySelectorAll('.hm-row')];
    state.colHeads = [...els.heat.querySelectorAll('.hm-col')];
  }

  els.heat.addEventListener('mouseover', (e) => {
    const c = e.target.closest('.hm-cell');
    if (!c) return;
    const i = Number(c.dataset.i);
    const j = Number(c.dataset.j);
    if (state.hover === i && state.hoverKey === j) return;
    state.hover = i;
    state.hoverKey = j;
    state.mathKey = j;
    paint();
    renderMath();
  });
  els.heat.addEventListener('mouseleave', () => {
    state.hover = null;
    state.hoverKey = null;
    state.mathKey = null;
    paint();
    renderMath();
  });
  els.heat.addEventListener('click', (e) => {
    const c = e.target.closest('.hm-cell, .hm-row');
    if (c) lock(Number(c.dataset.i));
  });

  /* ---------- 几何 & 弧线 ---------- */
  function measure() {
    const sr = els.stage.getBoundingClientRect();
    if (sr.width === 0) return false;
    els.svg.setAttribute('viewBox', `0 0 ${sr.width} ${sr.height}`);
    els.svg.setAttribute('width', sr.width);
    els.svg.setAttribute('height', sr.height);
    state.centers = state.tokenEls.map((el) => {
      const r = el.getBoundingClientRect();
      return { x: r.left + r.width / 2 - sr.left, y: r.top - sr.top };
    });
    state.baseY = Math.min(...state.centers.map((c) => c.y)) - 6;
    return true;
  }

  function arcGeom(i, j) {
    const a = state.centers[i];
    const b = state.centers[j];
    const y = state.baseY;
    if (i === j) {
      const x = a.x;
      return { d: `M ${x - 10} ${y} C ${x - 34} ${y - 66}, ${x + 34} ${y - 66}, ${x + 10} ${y}`, lx: x, ly: y - 56, dir: 'R' };
    }
    const dx = b.x - a.x;
    const maxH = Math.max(60, (y - 34) / 0.75);
    const h = Math.min(maxH, 46 + Math.abs(dx) * 0.48);
    return {
      d: `M ${a.x} ${y} C ${a.x} ${y - h}, ${b.x} ${y - h}, ${b.x} ${y}`,
      lx: (a.x + b.x) / 2,
      ly: y - 0.75 * h - 8,
      dir: dx >= 0 ? 'R' : 'L',
    };
  }

  function rebuildArcs(animate = true) {
    arcLayer.replaceChildren();
    labelLayer.replaceChildren();
    state.arcs = [];
    state.arcOrder = '';
    const f = focus();
    state.arcFocus = f;
    if (!state.centers.length) return;
    arcLayer.classList.toggle('draw', animate);
    // 先画远的再画近的，权重大的弧线叠在上面由 paint 时的 opacity 决定
    for (let j = 0; j < state.n; j++) {
      const g = arcGeom(f, j);
      const grp = svgEl('g', { class: 'arc' });
      // 性能：不使用 feGaussianBlur（每帧重算模糊非常昂贵），改用两层半透明宽描边模拟光晕
      const halo = svgEl('path', { d: g.d, class: 'arc-glow', stroke: `url(#arcGrad${g.dir})`, pathLength: 1 });
      const glow = svgEl('path', { d: g.d, class: 'arc-glow', stroke: `url(#arcGrad${g.dir})`, pathLength: 1 });
      const core = svgEl('path', { d: g.d, class: 'arc-core', stroke: `url(#arcGrad${g.dir})`, pathLength: 1 });
      const dotEl = svgEl('circle', { r: 7, class: 'arc-dot', fill: 'url(#dotGrad)' });
      const motion = svgEl('animateMotion', { dur: `${1.5 + (j % 3) * 0.2}s`, repeatCount: 'indefinite', path: g.d });
      dotEl.append(motion);
      const label = svgEl('text', { x: g.lx, y: g.ly, class: 'arc-label', 'text-anchor': 'middle' });
      grp.append(halo, glow, core, dotEl);
      arcLayer.append(grp);
      labelLayer.append(label);
      state.arcs.push({ grp, halo, glow, core, dot: dotEl, label });
    }
  }

  /* ---------- 每帧绘制 ---------- */
  function paint() {
    const n = state.n;
    if (!n || !state.display.length) return;
    const f = focus();
    if (f !== state.arcFocus) rebuildArcs(true);
    const row = state.display[f];
    const hk = state.hoverKey;

    // 弧线：按权重升序排列 DOM，保证强连线在最上层
    const sorted = row.map((w, j) => [w, j]).sort((a, b) => a[0] - b[0]);
    const orderKey = sorted.map((x) => x[1]).join(',');
    const reorder = orderKey !== state.arcOrder;
    state.arcOrder = orderKey;
    sorted.forEach(([w, j]) => {
      const a = state.arcs[j];
      if (!a) return;
      const dim = hk != null && hk !== j;
      const hi = hk === j;
      a.core.style.strokeWidth = (0.8 + w * 11).toFixed(2);
      a.core.style.opacity = dim ? 0.07 : (0.1 + 0.9 * Math.pow(w, 0.6)).toFixed(3);
      a.halo.style.strokeWidth = (8 + w * 38).toFixed(2);
      a.halo.style.opacity = dim ? 0.01 : Math.min(0.3, w * 0.22 + (hi ? 0.08 : 0)).toFixed(3);
      a.glow.style.strokeWidth = (3 + w * 20).toFixed(2);
      a.glow.style.opacity = dim ? 0.02 : Math.min(0.5, w * 0.4 + (hi ? 0.15 : 0)).toFixed(3);
      a.dot.style.opacity = !dim && w >= 0.12 ? Math.min(1, w * 2).toFixed(2) : 0;
      const show = (w >= 0.04 && !dim) || hi;
      a.label.textContent = show ? pct(w) : '';
      a.label.style.fontSize = `${(11 + Math.min(w, 0.9) * 9).toFixed(1)}px`;
      a.label.style.opacity = show ? Math.min(1, 0.55 + w * 1.5).toFixed(2) : 0;
      if (reorder) arcLayer.append(a.grp);
    });

    // Token 光晕 & 迷你权重条
    state.tokenEls.forEach((el, j) => {
      const w = row[j];
      el.style.setProperty('--w', j === f ? 0 : w.toFixed(3));
      el.classList.toggle('focus', j === f);
      el.classList.toggle('locked', j === state.locked);
      el.classList.toggle('key', j === hk);
      el.querySelector('.tbar i').style.width = pct(w, 2);
    });

    // 热力图
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const w = state.display[i][j];
        const c = state.cells[i][j];
        c.style.background = heatColor(w);
        c.style.color = w > 0.42 ? '#0A1020' : 'rgba(226,232,240,.78)';
        c.textContent = w >= 0.095 ? Math.round(w * 100) : '';
        c.classList.toggle('row-on', i === f);
        c.classList.toggle('hit', i === f && j === hk);
      }
    }
    state.rowHeads.forEach((el, i) => el.classList.toggle('on', i === f));
    state.colHeads.forEach((el, j) => el.classList.toggle('on', j === hk));

    // 标题字幕
    const s = sentence();
    let top = -1;
    row.forEach((w, j) => {
      if (j !== f && (top < 0 || w > row[top])) top = j;
    });
    const capHtml =
      `<span class="cap-q">「${esc(s.tokens[f])}」</span> 在 <span class="cap-h" style="--hc:${HEADS[state.head].color}">${esc(HEADS[state.head].name)}</span> 里最关注 ` +
      `<span class="cap-k">「${esc(s.tokens[top])}」</span><span class="cap-p">${pct(row[top])}</span>` +
      `<span class="cap-self">自注意 ${pct(row[f])}</span>`;
    if (capHtml !== state.capHtml) els.caption.innerHTML = state.capHtml = capHtml;
    const note = f === s.focus && state.head === 0 ? `📌 ${s.note}` : `🔎 ${HEADS[state.head].short}：${HEADS[state.head].desc}`;
    if (note !== els.note.textContent) els.note.textContent = note;
  }

  /* ---------- 数学原理面板 ---------- */
  function strip(vec, cls = '') {
    const m = Math.max(...vec.map(Math.abs)) || 1;
    return `<div class="strip ${cls}">${vec
      .map((v) => {
        const a = Math.min(1, Math.abs(v) / m);
        const col = v >= 0 ? `rgba(56,189,248,${(0.12 + a * 0.88).toFixed(2)})` : `rgba(167,139,250,${(0.12 + a * 0.88).toFixed(2)})`;
        return `<i style="background:${col}" title="${v.toFixed(3)}"></i>`;
      })
      .join('')}</div>`;
  }

  function renderMath() {
    if (!state.n) return;
    const s = sentence();
    const m = getModel(state.sid, state.head);
    const f = focus();
    const w = m.weights[f];
    const key = state.mathKey ?? state.hoverKey ?? argmax(w.map((v, j) => (j === f ? -1 : v)));
    const q = m.Q[f];
    const k = m.K[key];
    const prod = q.map((v, d) => v * k[d]);
    const sq = Math.sqrt(D_K);
    const dots = m.K.map((kj) => dot(q, kj));
    const scaled = dots.map((d) => d / sq);
    const sMin = Math.min(...scaled);
    const sMax = Math.max(...scaled);
    const exps = scaled.map((v) => Math.exp(v - sMax));
    const total = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / total);
    const pSum = probs.reduce((a, b) => a + b, 0);

    const rows = s.tokens
      .map((t, j) => {
        const sw = sMax > sMin ? (scaled[j] - sMin) / (sMax - sMin) : 1;
        return `<div class="m-row${j === key ? ' on' : ''}" data-j="${j}">
          <span class="m-tok">${esc(t)}</span>
          <span class="m-num">${dots[j].toFixed(2)}</span>
          <span class="m-bar"><i class="sb" style="width:${(6 + sw * 94).toFixed(1)}%"></i><em>${scaled[j].toFixed(2)}</em></span>
          <span class="m-bar"><i class="pb" style="width:${(probs[j] * 100).toFixed(2)}%"></i><em>${pct(probs[j])}</em></span>
        </div>`;
      })
      .join('');

    els.math.innerHTML = `
      <div class="m-formula">α<sub>${esc(s.tokens[f])},j</sub> = softmax<sub>j</sub>( q · k<sub>j</sub> / √d<sub>k</sub> )，d<sub>k</sub> = ${D_K}，√d<sub>k</sub> = ${sq}</div>
      <div class="m-vecs">
        <div class="m-vec"><span class="lbl">q<sub>${esc(s.tokens[f])}</sub></span>${strip(q)}</div>
        <div class="m-vec"><span class="lbl">k<sub>${esc(s.tokens[key])}</sub></span>${strip(k)}</div>
        <div class="m-vec"><span class="lbl">q⊙k</span>${strip(prod, 'prod')}<span class="m-sum">Σ = ${dots[key].toFixed(2)}</span></div>
      </div>
      <div class="m-table">
        <div class="m-row m-head"><span>Key</span><span>① q·k</span><span>② ÷√${D_K}</span><span>③ Softmax</span></div>
        ${rows}
        <div class="m-total">exp 归一化后 Σ = <b>${pct(pSum, 2)}</b> · 悬停行可查看该 Key 的逐维乘积</div>
      </div>`;
  }

  els.math.addEventListener('mouseover', (e) => {
    const r = e.target.closest('.m-row[data-j]');
    if (!r) return;
    const j = Number(r.dataset.j);
    if (state.mathKey === j) return;
    state.mathKey = j;
    state.hoverKey = j;
    paint();
    renderMath();
  });
  els.math.addEventListener('mouseleave', () => {
    if (state.mathKey == null) return;
    state.mathKey = null;
    state.hoverKey = null;
    paint();
    renderMath();
  });

  /* ---------- 交互状态 ---------- */
  function setHover(i) {
    if (state.hover === i && state.hoverKey == null) return;
    state.hover = i;
    state.hoverKey = null;
    state.mathKey = null;
    paint();
    renderMath();
  }

  function lock(i) {
    state.locked = i;
    paint();
    renderMath();
  }

  function retarget() {
    const target = getModel(state.sid, state.head).weights;
    const from = state.display.map((r) => r.slice());
    state.stopTween && state.stopTween();
    state.stopTween = tween(
      720,
      easeInOutCubic,
      (t) => {
        state.display = from.map((r, i) => r.map((v, j) => v + (target[i][j] - v) * t));
        paint();
      },
      () => {
        state.stopTween = null;
      },
    );
    renderMath();
  }

  function setSentence(id) {
    if (id === state.sid) return;
    const prev = state.sid ? sentence() : null;
    const next = byId(id);
    const samePair = prev && prev.group === next.group && prev.tokens.length === next.tokens.length;
    state.sid = id;
    if (samePair) {
      swapTokenTexts(prev, next);
    } else {
      state.n = next.tokens.length;
      state.locked = next.focus;
      state.hover = null;
      state.hoverKey = null;
      state.mathKey = null;
      buildTokens();
      buildHeatmap();
      state.display = Array.from({ length: state.n }, () => new Array(state.n).fill(1 / state.n));
      measure();
      rebuildArcs(true);
    }
    updateControls();
    retarget();
  }

  function setHead(h) {
    if (h === state.head) return;
    state.head = h;
    updateControls();
    retarget();
  }

  function refresh() {
    if (!state.n) return;
    if (measure()) {
      rebuildArcs(false);
      paint();
    }
  }

  new ResizeObserver(() => refresh()).observe(els.stage);
  setSentence('A');

  return { refresh, setSentence, setHead };
}
