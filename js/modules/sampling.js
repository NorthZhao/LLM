/**
 * 模块 2：Next-Token 采样实验室
 *  scaled = logits / T → Softmax → Top-K → Top-P → 重新归一化 → 轮盘采样
 */
import { SCENES, PRESETS, KIND_META, TOTAL_STEPS, kindOf, candidatesFor, wordsFor } from '../data/sampling-data.js';
import { computeDistribution, sampleIndex, entropyBits } from '../lib/math.js';
import { tweenPromise, easeOutQuart, sleep, prefersReducedMotion } from '../lib/anim.js';

const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
const SEG_COLORS = ['#38BDF8', '#A78BFA', '#FBBF24', '#2DD4BF', '#F472B6', '#818CF8', '#FB923C', '#4ADE80', '#E879F9', '#60A5FA', '#FACC15', '#94A3B8'];

/** 概率格式化：保证小概率也能看见，不出现 NaN */
export function fmtP(p) {
  if (!(p > 0)) return '0%';
  const v = p * 100;
  if (v >= 10) return `${v.toFixed(1)}%`;
  if (v >= 0.1) return `${v.toFixed(2)}%`;
  if (v >= 0.001) return `${v.toFixed(3)}%`;
  return '<0.001%';
}

export function createSamplingModule(root, { toast } = {}) {
  const $ = (s) => root.querySelector(s);
  const els = {
    scenes: $('#samp-scenes'),
    context: $('#samp-context'),
    step: $('#samp-step'),
    btnSample: $('#btn-sample'),
    btnBatch: $('#btn-batch'),
    btnAuto: $('#btn-auto'),
    btnReset: $('#btn-reset'),
    presets: $('#samp-presets'),
    temp: $('#sl-temp'),
    topp: $('#sl-topp'),
    topk: $('#sl-topk'),
    tempOut: $('#out-temp'),
    toppOut: $('#out-topp'),
    topkOut: $('#out-topk'),
    formula: $('#samp-formula'),
    pipeline: $('#samp-pipeline'),
    bars: $('#samp-bars'),
    roulette: $('#samp-roulette'),
    segs: $('#samp-roulette .segs'),
    pointer: $('#samp-roulette .pointer'),
    hist: $('#samp-hist'),
    sumBadge: $('#samp-sum'),
  };

  const state = { scene: 0, path: [], T: 0.8, P: 0.95, K: 12, busy: false, auto: false, rows: [], segRanges: [], batch: null };
  const scene = () => SCENES[state.scene];
  const cands = () => candidatesFor(scene(), state.path);
  const done = () => state.path.length >= TOTAL_STEPS;
  const dist = () => {
    const c = cands();
    return c ? computeDistribution(c.map((x) => x.z), { temperature: state.T, topK: state.K, topP: state.P }) : null;
  };

  /* ---------- 场景 / 预设 ---------- */
  els.scenes.innerHTML = SCENES.map(
    (s, i) => `<button class="seg-btn" data-scene="${i}"><b>${s.emoji} 场景 ${i + 1}</b><span>${esc(s.title)}</span></button>`,
  ).join('');
  els.scenes.addEventListener('click', (e) => {
    const b = e.target.closest('[data-scene]');
    if (!b || state.busy) return;
    state.scene = Number(b.dataset.scene);
    reset();
  });

  els.presets.innerHTML = PRESETS.map(
    (p) => `<button class="preset" data-preset="${p.id}"><span>${p.label}</span><small>${p.sub}</small></button>`,
  ).join('');
  els.presets.addEventListener('click', (e) => {
    const b = e.target.closest('[data-preset]');
    if (!b || state.busy) return;
    const p = PRESETS.find((x) => x.id === b.dataset.preset);
    Object.assign(state, { T: p.T, P: p.P, K: p.K });
    syncSliders();
    updateDistribution();
  });

  /* ---------- 滑块 ---------- */
  function setFill(input) {
    const min = Number(input.min);
    const max = Number(input.max);
    input.style.setProperty('--fill', `${(((Number(input.value) - min) / (max - min)) * 100).toFixed(2)}%`);
  }
  function syncSliders() {
    els.temp.value = state.T;
    els.topp.value = state.P;
    els.topk.value = state.K;
    [els.temp, els.topp, els.topk].forEach(setFill);
  }
  els.temp.addEventListener('input', () => {
    state.T = Number(els.temp.value);
    setFill(els.temp);
    updateDistribution();
  });
  els.topp.addEventListener('input', () => {
    state.P = Number(els.topp.value);
    setFill(els.topp);
    updateDistribution();
  });
  els.topk.addEventListener('input', () => {
    state.K = Number(els.topk.value);
    setFill(els.topk);
    updateDistribution();
  });

  /* ---------- 上文 ---------- */
  function renderContext(highlightLast = false) {
    const words = wordsFor(scene(), state.path);
    els.context.innerHTML =
      `<span class="prompt">${esc(scene().prompt)}</span>` +
      words
        .map(
          (c, i) =>
            `<span class="gen${highlightLast && i === words.length - 1 ? ' landed' : ''}" style="--kc:${KIND_META[kindOf(c)].color}">${esc(c.w)}</span>`,
        )
        .join('') +
      (done() ? '<span class="end-mark">✓</span>' : '<span class="caret"></span>');
    const n = cands()?.length ?? 0;
    els.step.textContent = done() ? `✅ 续写完成 · 共 ${TOTAL_STEPS} 步` : `第 ${state.path.length + 1} / ${TOTAL_STEPS} 步 · ${n} 个候选`;
  }

  /* ---------- 柱状图 ---------- */
  function buildBars() {
    const c = cands();
    if (!c) {
      const words = wordsFor(scene(), state.path).map((x) => x.w).join('');
      els.bars.innerHTML = `<div class="bars-done"><div class="big">✅ 续写完成</div><p>${esc(scene().prompt)}<b>${esc(words)}</b></p><p class="explain">调一调温度，点「↺ 重置」再来一次，看看会不会写出完全不同的故事。</p></div>`;
      state.rows = [];
      return;
    }
    const order = c.map((_, i) => i).sort((a, b) => c[b].z - c[a].z || a - b);
    els.bars.innerHTML = order
      .map((idx, r) => {
        const cand = c[idx];
        const kind = kindOf(cand);
        return `<div class="bar-row" data-idx="${idx}" style="--kc:${KIND_META[kind].color}">
          <span class="rank">${r + 1}</span>
          <span class="word" title="${esc(cand.w)}">${esc(cand.w)}</span>
          <span class="logit" title="原始 logit">${cand.z.toFixed(1)}</span>
          <span class="track"><i class="ghost"></i><i class="fill"></i></span>
          <span class="pct">–</span>
          <span class="tag"></span>
        </div>`;
      })
      .join('');
    state.rows = [...els.bars.querySelectorAll('.bar-row')].map((el) => ({
      el,
      idx: Number(el.dataset.idx),
      ghost: el.querySelector('.ghost'),
      fill: el.querySelector('.fill'),
      pct: el.querySelector('.pct'),
      tag: el.querySelector('.tag'),
    }));
  }

  function updateBars(d) {
    state.rows.forEach((r) => {
      const st = d.status[r.idx];
      r.el.classList.toggle('cut', st !== 'kept');
      r.ghost.style.width = `${(d.probs[r.idx] * 100).toFixed(3)}%`;
      r.fill.style.width = `${(d.final[r.idx] * 100).toFixed(3)}%`;
      r.pct.textContent = st === 'kept' ? fmtP(d.final[r.idx]) : '0%';
      r.tag.textContent = st === 'topk' ? 'Top-K ✂' : st === 'topp' ? 'Top-P ✂' : '';
      r.tag.dataset.t = st;
    });
  }

  function updateRoulette(d) {
    let start = 0;
    state.segRanges = [];
    const html = [];
    d.order.forEach((idx, r) => {
      const p = d.final[idx];
      if (p <= 0) return;
      const w = cands()[idx].w.replace(/^，/, '');
      state.segRanges.push({ idx, start, end: start + p });
      html.push(
        `<div class="seg" data-idx="${idx}" style="width:${(p * 100).toFixed(4)}%;--sc:${SEG_COLORS[r % SEG_COLORS.length]}">${p > 0.085 ? `<span>${esc(w.length > 6 ? w.slice(0, 6) + '…' : w)}</span>` : ''}</div>`,
      );
      start += p;
    });
    els.segs.innerHTML = html.join('');
  }

  function updateFormula(d) {
    const n = d.final.length;
    const T = state.T.toFixed(2);
    const H = entropyBits(d.final);
    const total = d.final.reduce((a, b) => a + b, 0);
    els.formula.innerHTML = `
      <div class="f-line"><span class="f-step">① 温度缩放</span><code>z'ᵢ = zᵢ / <b class="c">${T}</b></code></div>
      <div class="f-line"><span class="f-step">② Softmax</span><code>pᵢ = exp(z'ᵢ) / Σⱼ exp(z'ⱼ)</code></div>
      <div class="f-line"><span class="f-step">③ Top-K</span><span>只留概率最高的 <b class="v">${d.k}</b> 个（共 ${n} 个）</span></div>
      <div class="f-line"><span class="f-step">④ Top-P</span><span>从高到低累加，凑够 <b class="v">${Math.round(state.P * 100)}%</b> 即截断 → 剩 <b class="g">${d.keptCount}</b> 个</span></div>
      <div class="f-line"><span class="f-step">⑤ 重归一化</span><span>保留词概率 ÷ ${d.keptSum.toFixed(4)} → Σ = <b class="g">${(total * 100).toFixed(2)}%</b> · 熵 ${H.toFixed(2)} bit</span></div>`;
    els.pipeline.textContent = `${n} 候选 → Top-K ${d.k} → Top-P ${d.keptCount}`;
    els.sumBadge.textContent = `Σ = ${(total * 100).toFixed(2)}%`;
  }

  function updatePresetActive() {
    els.presets.querySelectorAll('[data-preset]').forEach((b) => {
      const p = PRESETS.find((x) => x.id === b.dataset.preset);
      b.classList.toggle('active', Math.abs(p.T - state.T) < 1e-9 && Math.abs(p.P - state.P) < 1e-9 && p.K === state.K);
    });
  }

  function updateDistribution() {
    els.tempOut.textContent = state.T.toFixed(2);
    els.toppOut.textContent = state.P.toFixed(2);
    const n = cands()?.length ?? 12;
    els.topkOut.textContent = state.K > n ? `${state.K}（本步仅 ${n} 个）` : `${state.K}`;
    updatePresetActive();
    const d = dist();
    root.classList.toggle('is-done', !d);
    if (!d) {
      els.segs.innerHTML = '';
      els.pipeline.textContent = '续写完成';
      els.sumBadge.textContent = '';
      els.formula.innerHTML = '<div class="f-line"><span class="f-step">✅ 完成</span><span>本轮 3 步续写已结束，点「↺ 重置」或切换场景重新开始。</span></div>';
      return;
    }
    updateBars(d);
    updateRoulette(d);
    updateFormula(d);
    if (state.batch) els.hist.classList.add('stale');
  }

  function setBusy(b) {
    state.busy = b;
    root.classList.toggle('is-busy', b);
    const fin = done();
    els.btnSample.disabled = b || fin;
    els.btnBatch.disabled = b || fin;
    els.btnAuto.disabled = b || fin;
    els.btnReset.disabled = b && !state.auto;
    els.btnReset.textContent = state.auto ? '⏹ 停止' : '↺ 重置';
    [els.temp, els.topp, els.topk].forEach((el) => (el.disabled = b));
  }

  /* ---------- 轮盘扫光 ---------- */
  async function spin(u) {
    const turns = 2;
    let lastIdx = -1;
    const segEls = [...els.segs.querySelectorAll('.seg')];
    const rowOf = (idx) => state.rows.find((r) => r.idx === idx);
    els.roulette.classList.add('spinning');
    await tweenPromise(prefersReducedMotion() ? 1 : 850, easeOutQuart, (t) => {
      const pos = t >= 1 ? u : ((turns + u) * t) % 1;
      els.pointer.style.left = `${(pos * 100).toFixed(3)}%`;
      const seg = state.segRanges.find((s) => pos < s.end) || state.segRanges[state.segRanges.length - 1];
      if (seg && seg.idx !== lastIdx) {
        if (lastIdx >= 0) rowOf(lastIdx)?.el.classList.remove('scan');
        segEls.forEach((s) => s.classList.toggle('scan', Number(s.dataset.idx) === seg.idx));
        rowOf(seg.idx)?.el.classList.add('scan');
        lastIdx = seg.idx;
      }
    });
    els.roulette.classList.remove('spinning');
    return lastIdx;
  }

  async function flyToContext(idx) {
    const row = state.rows.find((r) => r.idx === idx);
    const word = cands()[idx].w;
    const caret = els.context.querySelector('.caret');
    const ph = document.createElement('span');
    ph.className = 'gen pending';
    ph.style.setProperty('--kc', KIND_META[kindOf(cands()[idx])].color);
    ph.textContent = word;
    els.context.insertBefore(ph, caret);
    if (!row || prefersReducedMotion()) return;
    const from = row.el.querySelector('.word').getBoundingClientRect();
    const to = ph.getClientRects()[0] || ph.getBoundingClientRect();
    const fly = document.createElement('span');
    fly.className = 'flyer';
    fly.textContent = word;
    fly.style.left = `${from.left}px`;
    fly.style.top = `${from.top - 6}px`;
    document.body.append(fly);
    const dx = to.left - from.left;
    const dy = to.top - from.top;
    await fly.animate(
      [
        { transform: 'translate(0,0) scale(.75)', opacity: 0.4 },
        { transform: `translate(${dx * 0.5}px, ${dy * 0.5 - 70}px) scale(1.15)`, opacity: 1, offset: 0.5 },
        { transform: `translate(${dx}px, ${dy}px) scale(1)`, opacity: 1 },
      ],
      { duration: 620, easing: 'cubic-bezier(.55,0,.25,1)' },
    ).finished;
    fly.remove();
  }

  async function sampleOnce() {
    if (state.busy && !state.auto) return;
    if (done()) return;
    setBusy(true);
    const d = dist();
    const u = Math.random();
    const idx = sampleIndex(d.final, u, d.order);
    await spin(u);
    const row = state.rows.find((r) => r.idx === idx);
    row?.el.classList.add('chosen');
    await sleep(160);
    await flyToContext(idx);
    state.path.push(idx);
    renderStep(true);
    if (!state.auto) setBusy(false);
    if (done() && !state.auto) toast?.('✅ 续写完成！试试换个温度再来一次');
  }

  async function autoRun() {
    if (state.busy || done()) return;
    state.auto = true;
    setBusy(true);
    while (!done() && state.auto) {
      await sampleOnce();
      await sleep(380);
    }
    state.auto = false;
    setBusy(false);
  }

  /* ---------- 连抽 10 次 ---------- */
  async function batch10() {
    if (state.busy || done()) return;
    setBusy(true);
    const d = dist();
    const c = cands();
    const counts = new Array(c.length).fill(0);
    const seq = [];
    const params = `T=${state.T.toFixed(2)} · Top-P=${state.P.toFixed(2)} · Top-K=${d.k}`;
    const kept = d.order.filter((i) => d.final[i] > 0);
    els.hist.classList.remove('stale', 'empty');
    els.hist.innerHTML = `
      <div class="hist-head"><b>🔁 连抽 10 次</b><span class="hist-params">${params}</span></div>
      <div class="hist-seq"></div>
      <div class="hist-rows">${kept
        .map(
          (i) => `<div class="h-row" data-idx="${i}" style="--kc:${KIND_META[kindOf(c[i])].color}">
            <span class="h-word" title="${esc(c[i].w)}">${esc(c[i].w)}</span>
            <span class="h-track"><i class="h-fill"></i><i class="h-exp" style="left:${(d.final[i] * 100).toFixed(2)}%" title="理论概率 ${fmtP(d.final[i])}"></i></span>
            <span class="h-count">0</span></div>`,
        )
        .join('')}</div>
      <div class="hist-summary"></div>`;
    const seqEl = els.hist.querySelector('.hist-seq');
    const sumEl = els.hist.querySelector('.hist-summary');
    for (let t = 0; t < 10; t++) {
      const idx = sampleIndex(d.final, Math.random(), d.order);
      counts[idx]++;
      seq.push(idx);
      const chip = document.createElement('span');
      chip.className = 'chip';
      chip.style.setProperty('--kc', KIND_META[kindOf(c[idx])].color);
      chip.textContent = c[idx].w.replace(/^，/, '');
      seqEl.append(chip);
      const hr = els.hist.querySelector(`.h-row[data-idx="${idx}"]`);
      hr.classList.add('show');
      hr.querySelector('.h-fill').style.width = `${counts[idx] * 10}%`;
      hr.querySelector('.h-count').textContent = `×${counts[idx]}`;
      hr.classList.remove('bump');
      void hr.offsetWidth;
      hr.classList.add('bump');
      await sleep(prefersReducedMotion() ? 0 : 110);
    }
    const uniq = counts.filter((x) => x > 0).length;
    const best = counts.indexOf(Math.max(...counts));
    sumEl.innerHTML = `10 次中出现 <b>${uniq}</b> 种不同的词 · 最高频「${esc(c[best].w.replace(/^，/, ''))}」×${counts[best]} · ${
      uniq <= 2 ? '🧊 低温：几乎在复读' : uniq >= 6 ? '🔥 高温：千奇百怪' : '⚖️ 有主有次'
    }<span class="explain"> ｜ 竖线 = 理论概率</span>`;
    state.batch = { counts, seq };
    setBusy(false);
  }

  function emptyHist() {
    state.batch = null;
    els.hist.className = 'hist empty';
    els.hist.innerHTML = `<div class="hist-empty">点击「🔁 连抽 10 次看分布」：低温时几乎次次相同，高温时千奇百怪。</div>`;
  }

  /* ---------- 渲染一步 ---------- */
  function renderStep(highlight = false) {
    renderContext(highlight);
    buildBars();
    els.pointer.style.left = '0%';
    updateDistribution();
    emptyHist();
  }

  function reset() {
    state.auto = false;
    state.path = [];
    els.scenes.querySelectorAll('[data-scene]').forEach((b) => b.classList.toggle('active', Number(b.dataset.scene) === state.scene));
    renderStep();
    setBusy(false);
  }

  els.btnSample.addEventListener('click', () => sampleOnce());
  els.btnBatch.addEventListener('click', () => batch10());
  els.btnAuto.addEventListener('click', () => autoRun());
  els.btnReset.addEventListener('click', () => {
    if (state.busy && !state.auto) return;
    if (state.auto) {
      state.auto = false;
      return;
    }
    reset();
  });

  syncSliders();
  reset();

  return { sampleOnce, reset, get state() { return state; } };
}
