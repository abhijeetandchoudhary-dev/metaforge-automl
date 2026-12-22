/**
 * MetaForgeFX — Spotlight Tracking, Laser Scan-Line Pulse & Diagonal Polygon Theme Wipe
 * (Distinct from water ripples and reticle brackets used in sibling projects)
 */
window.MetaForgeFX = (() => {
  let enabled = true;
  const pulses = [];
  let animActive = false;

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

  function spawnScanWave(x, y) {
    if (!enabled) return;
    pulses.push({ x, y, start: performance.now(), duration: 420 });
    if (!animActive) {
      animActive = true;
      requestAnimationFrame(drawWaves);
    }
  }

  function drawWaves(now) {
    const c = document.getElementById("scanline-fx-canvas");
    if (!c) { animActive = false; return; }
    const { ctx, w, h } = sizeHiDPI(c, window.innerHeight);
    ctx.clearRect(0, 0, w, h);

    const isDark = document.documentElement.getAttribute("data-theme") !== "light";
    const lime = isDark ? "163, 230, 53" : "77, 124, 15";
    const cyan = isDark ? "34, 211, 238" : "14, 116, 144";

    for (let i = pulses.length - 1; i >= 0; i--) {
      const p = pulses[i];
      const t = (now - p.start) / p.duration;
      if (t >= 1) { pulses.splice(i, 1); continue; }
      const ease = 1 - Math.pow(1 - t, 3);
      const span = 24 + ease * 110;
      const alpha = (1 - t) * 0.72;

      // Crisp horizontal & vertical laser sweep lines (no circles/ripples)
      const grad = ctx.createLinearGradient(p.x - span, p.y, p.x + span, p.y);
      grad.addColorStop(0, `rgba(${lime}, 0)`);
      grad.addColorStop(0.5, `rgba(${lime}, ${alpha.toFixed(3)})`);
      grad.addColorStop(1, `rgba(${cyan}, 0)`);

      ctx.strokeStyle = grad;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(p.x - span, p.y);
      ctx.lineTo(p.x + span, p.y);
      ctx.stroke();

      ctx.fillStyle = `rgba(${cyan}, ${(alpha * 0.9).toFixed(3)})`;
      ctx.fillRect(p.x - 3, p.y - 3, 6, 6);
    }

    if (pulses.length > 0) requestAnimationFrame(drawWaves);
    else { ctx.clearRect(0, 0, w, h); animActive = false; }
  }

  function init() {
    document.addEventListener("pointermove", (e) => {
      if (!enabled) return;
      const card = e.target.closest(".spotlight-card");
      if (!card) return;
      const r = card.getBoundingClientRect();
      card.style.setProperty("--mx", `${e.clientX - r.left}px`);
      card.style.setProperty("--my", `${e.clientY - r.top}px`);
    });

    document.addEventListener("pointerdown", (e) => {
      spawnScanWave(e.clientX, e.clientY);
    });
  }

  /* Diagonal Blade Theme Wipe */
  function triggerDiagonalReveal(onToggle) {
    if (!enabled) { onToggle(); return; }
    if (typeof document.startViewTransition === "function") {
      const vt = document.startViewTransition(onToggle);
      vt.ready.then(() => {
        document.documentElement.animate(
          {
            clipPath: [
              "polygon(0 0, 0 0, -25% 100%, 0 100%)",
              "polygon(0 0, 125% 0, 100% 100%, 0 100%)",
            ],
          },
          { duration: 480, easing: "cubic-bezier(0.2, 0.9, 0.3, 1)", pseudoElement: "::view-transition-new(root)" }
        );
      }).catch(() => {});
      return;
    }
    onToggle();
  }

  return {
    init,
    sizeHiDPI,
    setEnabled: (v) => { enabled = Boolean(v); },
    isEnabled: () => enabled,
    triggerDiagonalReveal,
  };
})();
