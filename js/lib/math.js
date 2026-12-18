/**
 * 数学核心：所有概率计算均为严格实现（无近似、无伪造）。
 *  - softmax：数值稳定版（先减去最大值再取指数）
 *  - computeDistribution：logits / T → Softmax → Top-K → Top-P → 重新归一化
 *  - buildQK：构造真实的 Q / K 向量，使 q·k/√d 精确等于给定的注意力打分
 */

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const sum = (arr) => arr.reduce((a, b) => a + b, 0);
export const dot = (a, b) => a.reduce((acc, v, i) => acc + v * b[i], 0);
export const argmax = (arr) => arr.reduce((best, v, i) => (v > arr[best] ? i : best), 0);

/** 数值稳定的 Softmax（支持温度）。任意有限输入都不会产生 NaN。 */
export function softmax(logits, temperature = 1) {
  if (!logits.length) return [];
  const T = Math.max(Number(temperature) || 1, 1e-6);
  const scaled = logits.map((z) => z / T);
  const m = Math.max(...scaled);
  const exps = scaled.map((s) => Math.exp(s - m)); // 最大项恒为 e^0 = 1，分母 ≥ 1
  const total = sum(exps);
  return exps.map((e) => e / total);
}

/** 对矩阵逐行做 Softmax（注意力矩阵每行和为 1）。 */
export const rowSoftmax = (M) => M.map((row) => softmax(row, 1));

/**
 * 完整的采样分布流水线（与 HuggingFace transformers 的 warper 顺序一致：先 Top-K，再 Top-P）。
 * @returns {{
 *   scaled:number[], probs:number[], final:number[], status:('kept'|'topk'|'topp')[],
 *   order:number[], k:number, keptCount:number, keptSum:number
 * }}
 */
export function computeDistribution(logits, { temperature = 1, topK = Infinity, topP = 1 } = {}) {
  const n = logits.length;
  const T = clamp(Number(temperature) || 1, 0.01, 100);
  const scaled = logits.map((z) => z / T);
  const probs = softmax(logits, T);

  // 按概率从高到低排序（概率下溢为 0 时按 logit 打破平局，保证顺序稳定）
  const order = probs
    .map((_, i) => i)
    .sort((a, b) => probs[b] - probs[a] || logits[b] - logits[a] || a - b);

  const k = clamp(Math.round(Number(topK) || n), 1, n);
  const p = clamp(Number(topP), 0, 1);
  const status = new Array(n).fill('kept');

  // ① Top-K：只保留前 k 名
  order.forEach((idx, r) => {
    if (r >= k) status[idx] = 'topk';
  });

  // ② Top-P（核采样）：在 Top-K 幸存者重新归一化后的分布上，从高到低累加；
  //    一旦"之前的累计概率"已达到 p，后面的词全部淘汰。第 1 名永远保留。
  if (p < 1) {
    let kSum = 0;
    for (let r = 0; r < k; r++) kSum += probs[order[r]];
    let cum = 0;
    for (let r = 0; r < k; r++) {
      const idx = order[r];
      if (r > 0 && cum >= p - 1e-9) status[idx] = 'topp'; // 1e-9 容差：避免 0.5+0.3=0.7999… 的浮点误差
      cum += probs[idx] / kSum;
    }
  }

  // ③ 重新归一化：保留词的概率除以保留词概率之和（第 1 名恒保留，分母 > 0）
  let keptSum = 0;
  let keptCount = 0;
  for (let i = 0; i < n; i++) {
    if (status[i] === 'kept') {
      keptSum += probs[i];
      keptCount++;
    }
  }
  const final = probs.map((pr, i) => (status[i] === 'kept' ? pr / keptSum : 0));

  return { scaled, probs, final, status, order, k, keptCount, keptSum };
}

/**
 * 轮盘采样：给定 u ∈ [0,1)，沿 order 顺序累加概率，落在哪一段就抽中哪个词。
 * 这与轮盘动画中指针最终停留的位置一一对应。
 */
export function sampleIndex(final, u, order = final.map((_, i) => i)) {
  let cum = 0;
  let last = -1;
  for (const idx of order) {
    if (final[idx] <= 0) continue;
    cum += final[idx];
    last = idx;
    if (u < cum) return idx;
  }
  return last; // 浮点误差兜底：u 落在 [cum, 1) 的极小缝隙时返回最后一个保留词
}

/** 香农熵（bit）：衡量分布有多"随机" */
export const entropyBits = (p) => -p.reduce((acc, v) => (v > 0 ? acc + v * Math.log2(v) : acc), 0);

/* ---------------- 线性代数：构造真实的 Q / K ---------------- */

/** 可复现的伪随机数（mulberry32） */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function hashString(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

/** 高斯消元（部分主元）求解 A x = b */
export function solveLinear(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    const d = M[c][c] || 1e-12;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / d;
      if (f === 0) continue;
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((row, i) => row[n] / (row[i] || 1e-12));
}

/**
 * 给定注意力打分矩阵 S（n×n），构造 d 维的 K（随机）与 Q（最小范数解），
 * 使得 qᵢ · kⱼ / √d === S[i][j] 精确成立。这样"数学原理"面板里展示的点积全部是真算出来的。
 */
export function buildQK(S, d, seed) {
  const n = S.length;
  const rand = mulberry32(seed);
  const gauss = () => {
    const u = Math.max(rand(), 1e-12);
    const v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * 0.7;
  };
  const K = Array.from({ length: n }, () => Array.from({ length: d }, gauss));
  const G = K.map((ki) => K.map((kj) => dot(ki, kj))); // K Kᵀ
  const sq = Math.sqrt(d);
  const Q = S.map((row) => {
    const y = solveLinear(G, row.map((s) => s * sq));
    return Array.from({ length: d }, (_, c) => y.reduce((acc, yj, j) => acc + yj * K[j][c], 0));
  });
  return { Q, K };
}
