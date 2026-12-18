/** 轻量动画工具（requestAnimationFrame 驱动，保证 60fps） */

export const easeInOutCubic = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
export const easeOutCubic = (t) => 1 - Math.pow(1 - t, 3);
export const easeOutQuart = (t) => 1 - Math.pow(1 - t, 4);

export const prefersReducedMotion = () =>
  window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/**
 * 补间动画。返回取消函数。
 * @param {number} duration 毫秒
 * @param {(t:number)=>number} ease
 * @param {(v:number)=>void} onUpdate
 * @param {()=>void} [onDone]
 */
export function tween(duration, ease, onUpdate, onDone) {
  let raf = 0;
  let start = null;
  let cancelled = false;
  const dur = prefersReducedMotion() ? 1 : duration;
  const step = (ts) => {
    if (cancelled) return;
    if (start === null) start = ts;
    const t = Math.min(1, (ts - start) / dur);
    onUpdate(ease(t));
    if (t < 1) raf = requestAnimationFrame(step);
    else onDone && onDone();
  };
  raf = requestAnimationFrame(step);
  return () => {
    cancelled = true;
    cancelAnimationFrame(raf);
  };
}

export const tweenPromise = (duration, ease, onUpdate) =>
  new Promise((resolve) => tween(duration, ease, onUpdate, resolve));

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
