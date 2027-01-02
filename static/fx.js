/**
 * MetaForgeFX — HiDPI Chart Canvas Helper
 */
window.MetaForgeFX = (() => {
  function sizeHiDPI(canvas, minH = 240) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width || canvas.clientWidth || 600));
    const h = Math.max(minH, Math.floor(rect.height || canvas.clientHeight || minH));
    const tw = Math.floor(w * dpr);
    const th = Math.floor(h * dpr);
    if (canvas.width !== tw || canvas.height !== th) {
      canvas.width = tw;
      canvas.height = th;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  return { sizeHiDPI };
})();
