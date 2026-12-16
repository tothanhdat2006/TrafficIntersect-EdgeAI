/* Short observed trajectories; never join tracks across a seek, source or tracker reset. */
(() => {
  'use strict';
  const finitePoint = point => Array.isArray(point) && point.length === 2 && point.every(Number.isFinite);
  class TrailHistory {
    constructor() { this.reset(); }
    reset() { this.tracks = new Map(); this.current = []; this.last = null; }
    update(frame, source = '') {
      const recorded = frame.action === 'replay_frame';
      const key = `${frame.recording || source}:${frame.track_epoch ?? 0}`;
      const sequence = Number(recorded ? frame.record_index : frame.frame_id);
      const time = Number(frame.timestamp_ms ?? frame.frame_id * 100);
      const previous = this.last;
      const discontinuity = !previous || previous.key !== key || sequence < previous.sequence ||
        (recorded && sequence > previous.sequence + 1) || time - previous.time > 1500;
      const fresh = discontinuity || sequence !== previous.sequence;
      if (discontinuity) this.tracks.clear();
      const ground = new Map((frame.map_tracks || []).map(track => [String(track.id), track]));
      const image = new Map((frame.image_tracks || []).map(track => [String(track.id), track]));
      const ids = new Set([...ground.keys(), ...image.keys()]);
      this.current = [];
      for (const id of ids) {
        const g = ground.get(id), i = image.get(id);
        const cls = i?.class || g?.class;
        let track = this.tracks.get(id);
        if (!track || track.class !== cls || time - track.time > 500) track = { id, class: cls, ground: [], image: [] };
        for (const [name, position, jump] of [['ground', g?.pos, 12], ['image', i?.pos, .12]]) {
          if (!finitePoint(position)) continue;
          const path = track[name], last = path[path.length - 1];
          if (last && Math.hypot(position[0] - last.pos[0], position[1] - last.pos[1]) > jump) path.length = 0;
          if (!last || last.time !== time) path.push({ pos: position.slice(), time });
          track[name] = path.filter(point => time - point.time <= 2500).slice(-30);
        }
        track.time = time; track.conflict = !!(g?.conflict || i?.conflict);
        this.tracks.set(id, track); this.current.push(track);
      }
      for (const [id, track] of this.tracks) if (time - track.time > 500) this.tracks.delete(id);
      this.last = { key, sequence, time };
      return { fresh, discontinuity };
    }
  }

  if (typeof module !== 'undefined' && module.exports) { module.exports = { TrailHistory }; return; }

  const history = new TrailHistory();
  const canvas = document.getElementById('trackingCanvas');
  const stage = document.getElementById('videoStage');
  const image = document.getElementById('frameImg');
  let enabled = true;

  function strokeTrail(ctx, points, conflict, scale = 1) {
    if (points.length < 2) return;
    const first = points[0], last = points[points.length - 1];
    if (Math.hypot(last[0] - first[0], last[1] - first[1]) < 2 * scale) return;
    const color = conflict ? '241,129,129' : '100,220,210';
    const gradient = ctx.createLinearGradient(first[0], first[1], last[0], last[1]);
    gradient.addColorStop(0, `rgba(${color},.05)`); gradient.addColorStop(1, `rgba(${color},.95)`);
    ctx.save(); ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.strokeStyle = gradient;
    ctx.lineWidth = (conflict ? 3 : 2) * scale;
    ctx.shadowBlur = 5 * scale; ctx.shadowColor = `rgba(${color},.35)`;
    ctx.beginPath(); ctx.moveTo(...first); points.slice(1).forEach(point => ctx.lineTo(...point)); ctx.stroke();
    // A small arrow shows observed travel direction without projecting future motion.
    const before = points[Math.max(0, points.length - 4)];
    const angle = Math.atan2(last[1] - before[1], last[0] - before[0]);
    if (Math.hypot(last[0] - before[0], last[1] - before[1]) > 2 * scale) {
      ctx.strokeStyle = `rgba(${color},.95)`; ctx.lineWidth = 1.5 * scale;
      ctx.beginPath(); ctx.moveTo(last[0] - 6 * scale * Math.cos(angle - .5), last[1] - 6 * scale * Math.sin(angle - .5));
      ctx.lineTo(...last); ctx.lineTo(last[0] - 6 * scale * Math.cos(angle + .5), last[1] - 6 * scale * Math.sin(angle + .5)); ctx.stroke();
    }
    ctx.restore();
  }
  function drawVideo() {
    const w = stage.clientWidth, h = stage.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio);
    const ctx = canvas.getContext('2d'); ctx.scale(ratio, ratio);
    if (!enabled || image.style.display === 'none' || !image.naturalWidth) return;
    const bounds = image.getBoundingClientRect(), stageBounds = stage.getBoundingClientRect();
    const fit = Math.min(bounds.width / image.naturalWidth, bounds.height / image.naturalHeight);
    const iw = image.naturalWidth * fit, ih = image.naturalHeight * fit;
    const x = bounds.left - stageBounds.left + (bounds.width - iw) / 2;
    const y = bounds.top - stageBounds.top + (bounds.height - ih) / 2;
    ctx.save(); ctx.beginPath(); ctx.rect(x, y, iw, ih); ctx.clip();
    for (const track of history.current) strokeTrail(ctx, track.image.map(point => [x + point.pos[0] * iw, y + point.pos[1] * ih]), track.conflict);
    ctx.restore();
  }
  function drawMap(ctx, project) {
    if (!enabled) return;
    const scale = Math.max(1, ctx.canvas.width / 850);
    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, ctx.canvas.width, ctx.canvas.height); ctx.clip();
    for (const track of history.current) strokeTrail(ctx, track.ground.map(point => project(point.pos)), track.conflict, scale);
    ctx.restore();
  }
  function reset() { history.reset(); drawVideo(); }
  const button = document.getElementById('trailBtn');
  button.onclick = () => {
    enabled = !enabled; button.textContent = `Tracking line: ${enabled ? 'ON' : 'OFF'}`; button.setAttribute('aria-pressed', String(enabled));
    drawVideo(); window.dispatchEvent(new Event('traffic:trails'));
  };
  new ResizeObserver(drawVideo).observe(stage);
  window.trafficVisuals = { update: (frame, source) => history.update(frame, source), reset, drawVideo, drawMap };
})();
