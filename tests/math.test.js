// 运行：npm test  （Node ≥ 18，零依赖）
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { softmax, computeDistribution, sampleIndex, buildQK, dot, rowSoftmax } from '../js/lib/math.js';
import { SCENES, candidatesFor } from '../js/data/sampling-data.js';
import { SENTENCES, buildScores, D_K } from '../js/data/attention-data.js';

const EPS = 1e-9;
const sum = (a) => a.reduce((x, y) => x + y, 0);
const finite = (a) => a.every((v) => Number.isFinite(v));

// 收集所有步骤的所有候选集合
const allCandidateSets = [];
for (const s of SCENES) {
  allCandidateSets.push(s.step0);
  for (const b of Object.values(s.branches)) allCandidateSets.push(b);
  allCandidateSets.push(s.closers);
}

test('数据完整性：每个场景第 1 步恰好 12 个候选，所有分支都存在', () => {
  for (const s of SCENES) {
    assert.equal(s.step0.length, 12);
    for (const c of s.step0) assert.ok(s.branches[c.f], `${s.id}: 缺少分支 ${c.f}`);
    for (let i = 0; i < 12; i++) assert.ok(candidatesFor(s, [i]).length > 0);
    assert.ok(candidatesFor(s, [0, 0]).length > 0);
    assert.equal(candidatesFor(s, [0, 0, 0]), null);
  }
});

test('Softmax 和为 1，极端温度不产生 NaN', () => {
  for (const set of allCandidateSets) {
    const z = set.map((c) => c.z);
    for (const T of [0.1, 0.2, 0.8, 1, 1.8, 2]) {
      const p = softmax(z, T);
      assert.ok(finite(p));
      assert.ok(Math.abs(sum(p) - 1) < EPS);
    }
  }
  assert.ok(finite(softmax([1000, -1000, 0], 0.1)));
});

test('全参数网格：最终概率恒为 100%、无 NaN、至少保留 1 个词', () => {
  let combos = 0;
  for (const set of allCandidateSets) {
    const z = set.map((c) => c.z);
    for (let T = 0.1; T <= 2.0001; T += 0.05) {
      for (let P = 0.1; P <= 1.0001; P += 0.01) {
        for (let K = 1; K <= 12; K++) {
          const d = computeDistribution(z, { temperature: T, topK: K, topP: Math.min(P, 1) });
          assert.ok(finite(d.final) && finite(d.probs), `NaN @T=${T} P=${P} K=${K}`);
          assert.ok(Math.abs(sum(d.final) - 1) < EPS, `Σ≠1 @T=${T} P=${P} K=${K}`);
          assert.ok(d.keptCount >= 1);
          assert.ok(d.keptCount <= Math.min(K, z.length));
          combos++;
        }
      }
    }
  }
  console.log(`  已验证 ${combos} 组参数组合`);
});

test('边界值：T=0.1 / Top-K=1 / Top-P=0.1', () => {
  const z = SCENES[0].step0.map((c) => c.z);
  const d1 = computeDistribution(z, { temperature: 0.1, topK: 12, topP: 1 });
  assert.ok(d1.final[0] > 0.99 && finite(d1.final));
  const d2 = computeDistribution(z, { temperature: 1.8, topK: 1, topP: 1 });
  assert.equal(d2.keptCount, 1);
  assert.equal(d2.final[0], 1);
  const d3 = computeDistribution(z, { temperature: 2, topK: 12, topP: 0.1 });
  assert.equal(d3.keptCount, 1); // 第 1 名概率 > 10%，只保留它
  assert.equal(d3.final[0], 1);
});

test('Top-P 语义：保留"最小的、累计概率 ≥ P"的集合', () => {
  const z = [Math.log(0.5), Math.log(0.3), Math.log(0.15), Math.log(0.05)];
  const keep = (P) => computeDistribution(z, { temperature: 1, topP: P }).keptCount;
  assert.equal(keep(0.5), 1);
  assert.equal(keep(0.51), 2);
  assert.equal(keep(0.8), 2);
  assert.equal(keep(0.81), 3);
  assert.equal(keep(1), 4);
  const d = computeDistribution(z, { temperature: 1, topP: 0.8 });
  assert.ok(Math.abs(d.final[0] - 0.625) < 1e-9 && Math.abs(d.final[1] - 0.375) < 1e-9);
});

test('轮盘采样：u 的落点与概率区间一致，经验频率逼近理论概率', () => {
  const z = SCENES[1].step0.map((c) => c.z);
  const d = computeDistribution(z, { temperature: 1, topK: 6, topP: 0.9 });
  const N = 200000;
  const cnt = new Array(z.length).fill(0);
  for (let i = 0; i < N; i++) cnt[sampleIndex(d.final, i / N, d.order)]++;
  cnt.forEach((c, i) => assert.ok(Math.abs(c / N - d.final[i]) < 1e-4));
  assert.ok(d.final[sampleIndex(d.final, 0.999999999, d.order)] > 0);
});

test('注意力：每行和为 1；Q·K/√d 精确复现打分矩阵', () => {
  for (const s of SENTENCES) {
    for (let h = 0; h < 3; h++) {
      const S = buildScores(s, h);
      const W = rowSoftmax(S);
      W.forEach((row) => assert.ok(Math.abs(sum(row) - 1) < EPS && finite(row)));
      const { Q, K } = buildQK(S, D_K, 12345 + h);
      for (let i = 0; i < S.length; i++)
        for (let j = 0; j < S.length; j++) assert.ok(Math.abs(dot(Q[i], K[j]) / Math.sqrt(D_K) - S[i][j]) < 1e-6);
    }
  }
});

test('教学叙事：句 A「它」→「动物」，句 B「它」→「马路」，C/D「苹果」被正确吸引', () => {
  const top = (sid, i, h = 0) => {
    const s = SENTENCES.find((x) => x.id === sid);
    const row = rowSoftmax(buildScores(s, h))[i];
    return { tok: s.tokens[row.indexOf(Math.max(...row.filter((_, j) => j !== i)))], w: row };
  };
  assert.equal(top('A', 6).tok, '动物');
  assert.equal(top('B', 6).tok, '马路');
  assert.ok(['发布', '手机'].includes(top('C', 0).tok));
  assert.ok(['咬', '脆', '甜'].includes(top('D', 9).tok));
});
