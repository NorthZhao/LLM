/**
 * 入口：Tab 切换、录屏演示模式、全屏与快捷键
 */
import { createAttentionModule } from './modules/attention.js';
import { createSamplingModule } from './modules/sampling.js';

const toastEl = document.getElementById('toast');
let toastTimer = 0;
function toast(msg, ms = 2200) {
  toastEl.textContent = msg;
  toastEl.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.remove('show'), ms);
}

const attention = createAttentionModule(document.getElementById('panel-attention'));
const sampling = createSamplingModule(document.getElementById('panel-sampling'), { toast });

/* ---------- Tabs ---------- */
const tabs = [...document.querySelectorAll('.tab')];
const indicator = document.querySelector('.tab-indicator');
let current = 'attention';

function moveIndicator() {
  const active = tabs.find((t) => t.dataset.tab === current);
  if (!active) return;
  indicator.style.width = `${active.offsetWidth}px`;
  indicator.style.transform = `translateX(${active.offsetLeft}px)`;
}

function switchTab(name, { silent = false } = {}) {
  if (!document.getElementById(`panel-${name}`)) return;
  current = name;
  tabs.forEach((t) => {
    const on = t.dataset.tab === name;
    t.classList.toggle('active', on);
    t.setAttribute('aria-selected', String(on));
  });
  document.querySelectorAll('.panel').forEach((p) => p.classList.toggle('active', p.id === `panel-${name}`));
  moveIndicator();
  if (name === 'attention') requestAnimationFrame(() => attention.refresh());
  if (!silent) history.replaceState(null, '', `#${name}`);
}

tabs.forEach((t) => t.addEventListener('click', () => switchTab(t.dataset.tab)));
switchTab(location.hash === '#sampling' ? 'sampling' : 'attention', { silent: true });
window.addEventListener('resize', moveIndicator);
document.fonts?.ready.then(moveIndicator);

/* ---------- 录屏演示模式 ---------- */
const btnRec = document.getElementById('btn-rec');
function setRec(on) {
  document.body.classList.toggle('rec', on);
  btnRec.textContent = on ? '✕ 退出录屏模式' : '🎬 录屏演示模式';
  btnRec.classList.toggle('on', on);
  requestAnimationFrame(() => {
    moveIndicator();
    attention.refresh();
  });
  if (on) toast('🎬 录屏模式已开启：按 F 全屏，再按一次退出');
}
btnRec.addEventListener('click', () => setRec(!document.body.classList.contains('rec')));

/* ---------- 全屏 ---------- */
function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen?.().catch(() => {});
  else document.documentElement.requestFullscreen?.().catch(() => toast('当前浏览器不允许全屏'));
}
document.getElementById('btn-fs').addEventListener('click', toggleFullscreen);
document.addEventListener('fullscreenchange', () => {
  document.body.classList.toggle('is-fs', !!document.fullscreenElement);
  requestAnimationFrame(() => {
    moveIndicator();
    attention.refresh();
  });
});

/* ---------- 快捷键 ---------- */
document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const tag = e.target.tagName;
  const typing = tag === 'TEXTAREA' || (tag === 'INPUT' && e.target.type !== 'range');
  if (typing) return;
  const k = e.key.toLowerCase();
  if (k === 'f') {
    e.preventDefault();
    toggleFullscreen();
  } else if (k === '1') switchTab('attention');
  else if (k === '2') switchTab('sampling');
  else if (e.key === ' ' && current === 'sampling' && tag !== 'BUTTON' && tag !== 'SUMMARY') {
    e.preventDefault();
    sampling.sampleOnce();
  }
});
