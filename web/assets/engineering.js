/* Traffic Engineering & Surrogate Safety workbench (PCU, HCM LOS, O-D, SSM, Cordon & Heatmap). */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const esc = text => String(text ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');

  const state = {
    params: null,
    data: null,
    requestSeq: 0,
    heatmapMode: 'model',
    cordonLines: [],
    cordonResults: [],
    customLinesUsed: false,
    drawingMode: false,
    pendingPoint: null,
    eventTab: 'fluid',
  };

  function fmtTime(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = (seconds % 60).toFixed(1).padStart(4, '0');
    return `${String(mins).padStart(2, '0')}:${secs}`;
  }

  function currentVideoPath() {
    return $('videoSelect')?.value || '';
  }

  function renderEmptyEngineering(msg) {
    const strip = $('engKpiStrip');
    if (strip) strip.innerHTML = `<div class="eng-kpi"><span class="label">KỸ THUẬT GIAO THÔNG</span><strong>—</strong><small>${esc(msg)}</small></div>`;
    for (const id of ['odMatrixContainer', 'ssmPyramidContainer', 'losApproachContainer', 'modelVsGtContainer']) {
      const el = $(id);
      if (el) el.innerHTML = `<p class="muted">${esc(msg)}</p>`;
    }
    const tbody = $('modelEventRows');
    if (tbody) tbody.innerHTML = `<tr><td colspan="7">${esc(msg)}</td></tr>`;
    const cbody = $('cordonTableBody');
    if (cbody) cbody.innerHTML = `<tr><td colspan="9">${esc(msg)}</td></tr>`;
  }

  function renderKpis(data) {
    const ref = data.reference;
    const mod = data.model;
    const flow = ref.flow;
    const los = ref.delay_los;
    const ssm = ref.ssm;
    const losGrade = los.los_grade || '—';
    const losBadge = los.los_grade ? `<span class="los-badge los-${esc(los.los_grade)}">LOS ${esc(los.los_grade)}</span>` : '<strong>—</strong>';

    $('engKpiStrip').innerHTML = `
      <div class="eng-kpi">
        <span class="label">Lưu lượng quy đổi (FLUID)</span>
        <strong>${flow.pcu_per_hour.toLocaleString('vi-VN')} <small>PCU/h</small></strong>
        <small>${flow.veh_per_hour.toLocaleString('vi-VN')} veh/h · VRU: ${flow.vru_count}</small>
      </div>
      <div class="eng-kpi">
        <span class="label">Mức phục vụ ước tính (HCM)</span>
        <div style="margin:6px 0 3px">${losBadge}</div>
        <small>Trễ TB: ${los.mean_delay_s != null ? los.mean_delay_s.toFixed(1) + ' s' : '—'} · P95: ${los.p95_travel_s != null ? los.p95_travel_s.toFixed(1) + ' s' : '—'}</small>
      </div>
      <div class="eng-kpi">
        <span class="label">${esc(flow.phf_label)}</span>
        <strong>${flow.phf_value != null ? flow.phf_value.toFixed(2) : '—'}</strong>
        <small>${flow.total_movements} lượt route · ${(ref.window_hours * 60).toFixed(1)} phút</small>
      </div>
      <div class="eng-kpi">
        <span class="label">Xung đột nghiêm trọng (≤1,5s)</span>
        <strong style="color:${ssm.severity_tiers.critical > 0 ? 'var(--danger)' : 'var(--text)'}">${ssm.severity_tiers.critical}</strong>
        <small>Tổng SSM: ${ssm.total_conflicts} (${ssm.conflicts_per_hour}/h)</small>
      </div>
      <div class="eng-kpi">
        <span class="label">Đối chiếu Model vs FLUID</span>
        <strong>${mod.available ? `${mod.episodes_per_hour}/h` : '—'}</strong>
        <small>${mod.available ? `${mod.episode_count} đợt ConflictNet · FLUID ${ssm.conflicts_per_hour}/h` : 'Chưa có JSONL đã lưu'}</small>
      </div>
    `;
  }

  function renderOdMatrix(ref) {
    const od = ref.od_matrix;
    const dirs = od.approaches || [];
    if (!dirs.length) {
      $('odMatrixContainer').innerHTML = '<p class="muted">Không có dữ liệu O-D.</p>';
      return;
    }
    const maxCell = Math.max(1, ...dirs.flatMap(e => dirs.map(x => od.cells[e]?.[x] || 0)));
    const grandTotal = Math.max(1, dirs.reduce((acc, e) => acc + (od.row_totals[e] || 0), 0));

    let head = '<tr><th>Vào \\ Ra</th>' + dirs.map(d => `<th>${esc(d)}</th>`).join('') + '<th>Tổng vào</th></tr>';
    let rows = '';
    for (const ent of dirs) {
      rows += `<tr><td>${esc(ent)}</td>`;
      for (const ext of dirs) {
        const val = od.cells[ent]?.[ext] || 0;
        const pct = ((val / grandTotal) * 100).toFixed(1);
        const alpha = val > 0 ? (0.12 + 0.55 * (val / maxCell)).toFixed(2) : '0.02';
        const bg = val > 0 ? `rgba(117,182,223,${alpha})` : 'transparent';
        rows += `<td class="od-cell" style="background:${bg}" title="${ent} → ${ext}: ${val} lượt (${pct}%)">${val}<br><small class="muted">${pct}%</small></td>`;
      }
      rows += `<td><strong>${od.row_totals[ent] || 0}</strong></td></tr>`;
    }
    rows += `<tr><td>Tổng ra</td>` + dirs.map(d => `<td><strong>${od.col_totals[d] || 0}</strong></td>`).join('') + `<td><strong>${grandTotal}</strong></td></tr>`;

    const turnNames = { s: 'Đi thẳng', l: 'Rẽ trái', r: 'Rẽ phải', t: 'Quay đầu' };
    const turnChips = Object.entries(od.turn_shares || {})
      .filter(([k]) => turnNames[k])
      .map(([k, v]) => `<span>${turnNames[k]}: <strong>${v.pct}%</strong> (${v.count})</span>`)
      .join('');

    $('odMatrixContainer').innerHTML = `
      <div class="table-scroll"><table class="od-table"><thead>${head}</thead><tbody>${rows}</tbody></table></div>
      <div class="eng-stat-row">${turnChips}</div>
    `;
  }

  function renderSsmPyramid(ref) {
    const ssm = ref.ssm;
    const tiers = ssm.severity_tiers;
    const total = Math.max(1, ssm.total_conflicts);
    const ttc = ssm.ttc_percentiles;
    const pet = ssm.pet_percentiles;
    const typeLabels = { 'rear end': 'Đâm sau', angle: 'Cắt góc', sideswipe: 'Va quệt bên', 'head on': 'Đối đầu' };

    const typeRows = Object.entries(ssm.by_type_severity || {})
      .sort((a, b) => b[1].total - a[1].total)
      .map(([k, v]) => `<tr><td>${esc(typeLabels[k] || k)}</td><td>${v.critical}</td><td>${v.moderate}</td><td>${v.interaction}</td><td><strong>${v.total}</strong></td></tr>`)
      .join('') || '<tr><td colspan="5">Không có xung đột trong khoảng chọn.</td></tr>';

    $('ssmPyramidContainer').innerHTML = `
      <div class="ssm-tier-list">
        <div class="ssm-tier"><span>Nghiêm trọng (≤1,5s)</span><div class="ssm-bar crit"><i style="width:${(tiers.critical / total * 100).toFixed(1)}%"></i></div><strong class="mono">${tiers.critical} (${(tiers.critical / total * 100).toFixed(0)}%)</strong></div>
        <div class="ssm-tier"><span>Trung bình (1,5–3,0s)</span><div class="ssm-bar mod"><i style="width:${(tiers.moderate / total * 100).toFixed(1)}%"></i></div><strong class="mono">${tiers.moderate} (${(tiers.moderate / total * 100).toFixed(0)}%)</strong></div>
        <div class="ssm-tier"><span>Tương tác (>3,0s)</span><div class="ssm-bar inter"><i style="width:${(tiers.interaction / total * 100).toFixed(1)}%"></i></div><strong class="mono">${tiers.interaction} (${(tiers.interaction / total * 100).toFixed(0)}%)</strong></div>
      </div>
      <div class="eng-stat-row">
        <span>TTC (P15 / P50 / P85): <strong>${ttc.p15 ?? '—'} / ${ttc.p50 ?? '—'} / ${ttc.p85 ?? '—'} s</strong></span>
        <span>PET (P15 / P50 / P85): <strong>${pet.p15 ?? '—'} / ${pet.p50 ?? '—'} / ${pet.p85 ?? '—'} s</strong></span>
      </div>
      <div class="table-scroll" style="margin-top:10px">
        <table><thead><tr><th>Hình thái</th><th>≤1,5s</th><th>1,5–3s</th><th>>3s</th><th>Tổng</th></tr></thead><tbody>${typeRows}</tbody></table>
      </div>
    `;
  }

  function renderLosApproach(ref) {
    const rows = (ref.delay_los.by_approach || []).map(a => `
      <tr>
        <td><strong>${esc(a.approach)}</strong></td>
        <td>${a.sample}</td>
        <td>${a.median_travel_s.toFixed(1)} s</td>
        <td>${a.p95_travel_s.toFixed(1)} s</td>
        <td>${a.mean_delay_s.toFixed(1)} s</td>
        <td><span class="los-badge los-${esc(a.los_grade)}">${esc(a.los_grade)}</span></td>
      </tr>
    `).join('') || '<tr><td colspan="6">Chưa đủ mẫu hành trình.</td></tr>';

    const sigSplits = (ref.signals.splits || []).slice(0, 6).map(s => `
      <div style="margin-top:8px">
        <div style="display:flex;justify-content:space-between;font-size:10px;color:var(--muted)">
          <span>Hướng ${esc(s.direction)}</span>
          <span class="mono">G ${s.green_pct}% · Y ${s.yellow_pct}% · R ${s.red_pct}%</span>
        </div>
        <div class="signal-bar">
          <div class="signal-g" style="width:${s.green_pct}%"></div>
          <div class="signal-y" style="width:${s.yellow_pct}%"></div>
          <div class="signal-r" style="width:${s.red_pct}%"></div>
        </div>
      </div>
    `).join('');

    $('losApproachContainer').innerHTML = `
      <p class="muted small">Dòng tự do tham chiếu (P15): <strong>${ref.delay_los.free_flow_p15_s != null ? ref.delay_los.free_flow_p15_s + ' s' : '—'}</strong> · Tổng mẫu: ${ref.delay_los.sample_size} xe</p>
      <div class="table-scroll" style="margin-top:8px">
        <table><thead><tr><th>Nhánh</th><th>Mẫu</th><th>Trung vị</th><th>P95</th><th>Trễ TB</th><th>LOS</th></tr></thead><tbody>${rows}</tbody></table>
      </div>
      ${sigSplits}
    `;
  }

  function renderModelComparison(data) {
    const mod = data.model;
    const ref = data.reference;
    const badge = $('engModelBadge');
    if (!mod.available) {
      if (badge) badge.textContent = 'CHƯA CÓ JSONL';
      $('modelVsGtContainer').innerHTML = '<p class="muted">Video này chưa có bản ghi JSONL để đối chiếu với nhãn FLUID.</p>';
      return;
    }
    if (badge) badge.textContent = mod.backend;

    const CLASS_HEX = {
      car: '#38bdf8',
      moped: '#facc15',
      tricycle: '#fb923c',
      van: '#34d399',
      truck: '#a78bfa',
      bus: '#ec4899',
      trailer: '#c084fc',
      pedestrian: '#22c55e',
    };

    const clsAll = new Set([
      ...Object.keys(mod.class_counts || {}),
      ...(ref.flow.modal_split || []).map(x => x.class),
    ]);
    const refMap = Object.fromEntries((ref.flow.modal_split || []).map(x => [x.class, x.count]));
    const spdByCls = mod.speed?.by_class || {};
    const modalRows = [...clsAll].sort().map(cls => {
      const mCnt = mod.class_counts[cls] || 0;
      const rCnt = refMap[cls] || 0;
      const dot = `<span style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${CLASS_HEX[cls] || '#94a3b8'};margin-right:6px"></span>`;
      const sp = spdByCls[cls];
      const spTxt = sp ? `${sp.median_kmh} / ${sp.mean_kmh} km/h` : '—';
      return `<tr><td>${dot}${esc(cls)}</td><td>${mCnt}</td><td>${rCnt}</td><td>${spTxt}</td></tr>`;
    }).join('');

    const spd = mod.speed || {};
    const hist = spd.histogram || {};
    const histMax = Math.max(1, ...Object.values(hist));
    const histBars = Object.entries(hist).map(([label, cnt]) => {
      const pct = Math.round((cnt / histMax) * 100);
      return `<div style="flex:1;min-width:48px"><div style="height:36px;display:flex;align-items:flex-end;background:rgba(148,163,184,0.12);border-radius:4px;overflow:hidden"><div style="width:100%;height:${pct}%;background:#38bdf8"></div></div><div class="muted" style="font-size:10px;text-align:center;margin-top:3px">${esc(label)}<br><strong>${cnt}</strong></div></div>`;
    }).join('');
    const speedBlock = spd.sample_tracks > 0 ? `
      <h3 style="margin:12px 0 6px">Tốc độ phương tiện (${spd.sample_tracks} tracks đã hiệu chỉnh)</h3>
      <div class="eng-stat-row" style="margin-top:0;padding-top:0;border-top:0">
        <span>V15: <strong>${spd.v15_kmh} km/h</strong></span>
        <span>V50 (Trung vị): <strong>${spd.v50_kmh} km/h</strong></span>
        <span>V85: <strong>${spd.v85_kmh} km/h</strong></span>
        <span>TB / Max: <strong>${spd.mean_kmh} / ${spd.max_kmh} km/h</strong></span>
      </div>
      <div style="display:flex;gap:8px;margin-top:8px">${histBars}</div>
    ` : '<p class="muted small" style="margin-top:8px">Chưa đủ mẫu quỹ đạo đã hiệu chỉnh để tính tốc độ.</p>';

    const benchRows = (data.benchmark_comparison || []).map(b => {
      const l = b.latency_ms || {};
      return `
        <tr>
          <td>${esc(b.backend)}<br><small class="muted">${esc(b.recording)}</small></td>
          <td>${l.detect?.mean ?? '—'} ms</td>
          <td>${l.decode_nms?.mean ?? '—'} ms</td>
          <td>${l.conflict?.mean ?? '—'} ms</td>
          <td><strong>${l.pipeline_total?.mean ?? '—'} ms</strong> (P95: ${l.pipeline_total?.p95 ?? '—'})</td>
        </tr>
      `;
    }).join('');

    $('modelVsGtContainer').innerHTML = `
      <div class="eng-stat-row" style="margin-top:0;padding-top:0;border-top:0">
        <span>Tracks lọc (≥5f): <strong>${mod.unique_tracks_filtered}</strong></span>
        <span>PCU model ước tính: <strong>${mod.pcu_per_hour_estimated.toLocaleString('vi-VN')}/h</strong></span>
        <span>PCU FLUID: <strong>${ref.flow.pcu_per_hour.toLocaleString('vi-VN')}/h</strong></span>
      </div>
      <div class="table-scroll" style="margin-top:8px">
        <table><thead><tr><th>Loại phương tiện</th><th>Model tracks</th><th>FLUID route labels</th><th>Tốc độ (V50 / TB)</th></tr></thead><tbody>${modalRows}</tbody></table>
      </div>
      ${speedBlock}
      <h3 style="margin:12px 0 6px">So sánh độ trễ theo Backend (Mean / P95)</h3>
      <div class="table-scroll">
        <table><thead><tr><th>Backend</th><th>Detect</th><th>NMS</th><th>Conflict</th><th>Pipeline Total</th></tr></thead><tbody>${benchRows}</tbody></table>
      </div>
    `;
  }

  function renderModelEvents(data) {
    const mod = data.model;
    const tbody = $('modelEventRows');
    const csvBtn = $('modelEventsCsv');
    const status = $('modelEventsStatus');
    if (!tbody) return;
    tbody.replaceChildren();
    if (!mod.available) {
      if (status) status.textContent = 'Video này chưa có bản ghi JSONL của model.';
      if (csvBtn) csvBtn.disabled = true;
      tbody.innerHTML = '<tr><td colspan="7">Chưa có bản ghi JSONL.</td></tr>';
      return;
    }
    const episodes = mod.conflict_episodes || [];
    if (status) status.textContent = `${episodes.length} đợt cảnh báo (${mod.backend} · ${mod.recording}). Nhấn Xem Replay để mở tại -2 giây trước đợt cảnh báo.`;
    if (csvBtn) csvBtn.disabled = !episodes.length;

    const vPath = currentVideoPath();
    for (const ep of episodes) {
      const tr = document.createElement('tr');
      const score = ep.max_prob != null ? `score=${ep.max_prob.toFixed(3)}` : (ep.min_ttc_s != null ? `TTC=${ep.min_ttc_s}s` : '—');
      const pos = Array.isArray(ep.point_m) ? `[${ep.point_m[0].toFixed(1)}, ${ep.point_m[1].toFixed(1)}]` : '—';
      const cells = [
        fmtTime(ep.time_s),
        `#${ep.first_frame}–${ep.last_frame}`,
        `#${ep.id_a} ↔ #${ep.id_b}`,
        `${(ep.duration_frames / 10).toFixed(1)} s (${ep.duration_frames} f)`,
        score,
        pos,
      ];
      for (const val of cells) {
        const td = document.createElement('td');
        td.textContent = val;
        tr.append(td);
      }
      const tdAct = document.createElement('td');
      const btn = document.createElement('button');
      btn.textContent = 'Xem Replay';
      btn.onclick = () => window.trafficUI?.seekRecordedEvent?.(vPath, ep.seek_frame, mod.recording);
      tdAct.append(btn);
      tr.append(tdAct);
      tbody.append(tr);
    }
    if (!episodes.length) {
      tbody.innerHTML = '<tr><td colspan="7">Không có đợt cảnh báo model trong khoảng thời gian đã chọn.</td></tr>';
    }
  }

  function renderCordonTable(linesResult, backendLabel = '') {
    const tbody = $('cordonTableBody');
    const badge = $('cordonSourceBadge');
    if (badge) badge.textContent = backendLabel || 'MODEL TRACKS';
    if (!tbody) return;
    if (!linesResult || !linesResult.length) {
      tbody.innerHTML = '<tr><td colspan="9">Chưa có vạch đếm nào. Chọn “4 vạch chuẩn” hoặc kẻ vạch trên bản đồ.</td></tr>';
      return;
    }
    tbody.innerHTML = linesResult.map(line => `
      <tr>
        <td><strong>${esc(line.name)}</strong></td>
        <td class="mono">${line.total}</td>
        <td class="mono">${line.forward} / ${line.reverse}</td>
        <td class="mono">${line.by_group.motor_4w}</td>
        <td class="mono">${line.by_group.two_wheeler}</td>
        <td class="mono">${line.by_group.heavy}</td>
        <td class="mono">${line.by_group.pedestrian}</td>
        <td class="mono"><strong>${line.pcu_per_hour.toLocaleString('vi-VN')}</strong></td>
        <td class="mono">${line.veh_per_hour.toLocaleString('vi-VN')}</td>
      </tr>
    `).join('');
  }

  function drawHeatmap(ctx, point, points) {
    if (!points || !points.length) return;
    const scale = Math.max(1, ctx.canvas.width / 900);
    const radius = 26 * scale;
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    for (const [xm, ym, weight] of points) {
      const [px, py] = point([xm, ym]);
      if (px < -radius || py < -radius || px > ctx.canvas.width + radius || py > ctx.canvas.height + radius) continue;
      const alpha = Math.min(0.45, Math.max(0.08, (weight || 0.5) * 0.22));
      const grad = ctx.createRadialGradient(px, py, 0, px, py, radius);
      grad.addColorStop(0, `rgba(241, 129, 129, ${alpha})`);
      grad.addColorStop(0.55, `rgba(227, 189, 120, ${alpha * 0.45})`);
      grad.addColorStop(1, 'rgba(241, 129, 129, 0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(px, py, radius, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  function drawCountingLines(ctx, point) {
    const scale = Math.max(1, ctx.canvas.width / 900);
    const resultMap = new Map(state.cordonResults.map(r => [r.id, r]));
    ctx.save();
    for (const line of state.cordonLines) {
      const [x1, y1] = point(line.p1);
      const [x2, y2] = point(line.p2);
      ctx.strokeStyle = '#e3bd78';
      ctx.lineWidth = 2.5 * scale;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      // Normal vector arrow indicating "Vào / Forward" direction (cross(P2-P1, v) > 0)
      const dx = x2 - x1, dy = y2 - y1;
      const len = Math.hypot(dx, dy);
      if (len > 4) {
        const mx = (x1 + x2) * 0.5, my = (y1 + y2) * 0.5;
        // Screen Y points down while ground Y points up, so screen inward normal follows (p1->p2) rotated in ground coords
        const [mxG, myG] = [(line.p1[0] + line.p2[0]) * 0.5, (line.p1[1] + line.p2[1]) * 0.5];
        const ldx = line.p2[0] - line.p1[0], ldy = line.p2[1] - line.p1[1];
        const llen = Math.max(1e-6, Math.hypot(ldx, ldy));
        // v = (-ldy, ldx) gives ldx*v_y - ldy*v_x = ldx^2 + ldy^2 > 0 (forward!)
        const [ax, ay] = point([mxG + (-ldy / llen) * 4.0, myG + (ldx / llen) * 4.0]);
        ctx.strokeStyle = '#75b6df';
        ctx.lineWidth = 2 * scale;
        ctx.beginPath();
        ctx.moveTo(mx, my);
        ctx.lineTo(ax, ay);
        ctx.stroke();

        const res = resultMap.get(line.id);
        const tag = res ? `${line.name} · ${res.pcu_per_hour} PCU/h` : line.name;
        ctx.font = `600 ${Math.round(12 * scale)}px sans-serif`;
        const tw = ctx.measureText(tag).width;
        ctx.fillStyle = 'rgba(11, 15, 21, 0.85)';
        ctx.fillRect(mx - tw * 0.5 - 5 * scale, my - 19 * scale, tw + 10 * scale, 17 * scale);
        ctx.fillStyle = '#e3bd78';
        ctx.fillText(tag, mx - tw * 0.5, my - 6 * scale);
      }
    }
    if (state.pendingPoint) {
      const [px, py] = point(state.pendingPoint);
      ctx.fillStyle = '#e3bd78';
      ctx.beginPath();
      ctx.arc(px, py, 5 * scale, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  function updateHeatmapStats() {
    const el = $('heatmapStats');
    if (!el) return;
    if (state.heatmapMode === 'off') {
      el.textContent = 'Lớp nhiệt đang tắt.';
      return;
    }
    if (state.heatmapMode === 'model') {
      const pts = state.data?.model?.heatmap_points_m || [];
      el.textContent = state.data?.model?.available
        ? `Đang vẽ ${pts.length.toLocaleString('vi-VN')} điểm xung đột từ ${state.data.model.recording}.`
        : 'Chưa có bản ghi model JSONL cho video này.';
      return;
    }
    const pts = state.data?.reference?.ssm?.heatmap_points_m || [];
    el.textContent = `Đang vẽ ${pts.length.toLocaleString('vi-VN')} điểm xung đột tham chiếu FLUID.`;
  }

  async function evaluateCustomCordon() {
    if (!state.params?.site || !state.params?.video || !state.cordonLines.length) {
      renderCordonTable([], '');
      window.trafficMap?.redraw?.();
      return;
    }
    try {
      const response = await fetch('/api/engineering/cordon', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          site: state.params.site,
          video: state.params.video,
          recording: state.params.recording || null,
          start: Number(state.params.start || 0),
          end: state.params.end !== '' && state.params.end != null ? Number(state.params.end) : null,
          lines: state.cordonLines,
        }),
      });
      if (!response.ok) throw new Error('Không đếm được lưu lượng qua vạch.');
      const res = await response.json();
      state.cordonResults = res.lines || [];
      renderCordonTable(state.cordonResults, res.backend);
      window.trafficMap?.redraw?.();
    } catch (error) {
      if ($('cordonStatus')) $('cordonStatus').textContent = error.message;
    }
  }

  async function refresh(params) {
    state.params = params;
    if (!params || !params.site || !params.video) {
      state.data = null;
      state.cordonResults = [];
      renderEmptyEngineering('Chọn video FLUID để xem phân tích kỹ thuật giao thông.');
      updateHeatmapStats();
      window.trafficMap?.redraw?.();
      return;
    }
    const seq = ++state.requestSeq;
    const query = new URLSearchParams({
      site: params.site,
      video: params.video,
      start: params.start || '0',
    });
    if (params.recording) query.set('recording', params.recording);
    if (params.end !== '' && params.end != null) query.set('end', params.end);

    try {
      const response = await fetch('/api/engineering?' + query);
      if (!response.ok) throw new Error('Không tải được dữ liệu kỹ thuật giao thông.');
      const data = await response.json();
      if (seq !== state.requestSeq) return;
      state.data = data;

      renderKpis(data);
      renderOdMatrix(data.reference);
      renderSsmPyramid(data.reference);
      renderLosApproach(data.reference);
      renderModelComparison(data);
      renderModelEvents(data);
      updateHeatmapStats();

      if (data.model?.available) {
        if (!state.customLinesUsed) {
          state.cordonResults = data.model.default_lines || [];
          state.cordonLines = state.cordonResults.map(l => ({ id: l.id, name: l.name, p1: l.p1, p2: l.p2 }));
          renderCordonTable(state.cordonResults, data.model.backend);
        } else {
          await evaluateCustomCordon();
        }
      } else {
        state.cordonResults = [];
        renderCordonTable([], 'CHƯA CÓ JSONL');
      }
      window.trafficMap?.redraw?.();
    } catch (error) {
      if (seq === state.requestSeq) renderEmptyEngineering(error.message);
    }
  }

  function drawMapOverlays(ctx, point, mapMeta) {
    if (!mapMeta) return;
    if (state.heatmapMode === 'model' && state.data?.model?.heatmap_points_m) {
      drawHeatmap(ctx, point, state.data.model.heatmap_points_m);
    } else if (state.heatmapMode === 'gt' && state.data?.reference?.ssm?.heatmap_points_m) {
      drawHeatmap(ctx, point, state.data.reference.ssm.heatmap_points_m);
    }
    if (state.cordonLines.length || state.pendingPoint) {
      drawCountingLines(ctx, point);
    }
  }

  // Event source tabs in 03 Events & conflicts
  document.querySelectorAll('[data-event-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.eventTab = btn.dataset.eventTab;
      document.querySelectorAll('[data-event-tab]').forEach(b => b.classList.toggle('active', b === btn));
      $('fluidEventsPane').hidden = state.eventTab !== 'fluid';
      $('modelEventsPane').hidden = state.eventTab !== 'model';
      $('modelEventsCsv').hidden = state.eventTab !== 'model';
    });
  });

  $('modelEventsCsv')?.addEventListener('click', () => {
    const mod = state.data?.model;
    if (!mod?.available || !mod.conflict_episodes?.length) return;
    const rows = [
      ['recording', 'backend', 'time_s', 'end_time_s', 'first_frame', 'last_frame', 'id_a', 'id_b', 'duration_frames', 'max_prob', 'min_ttc_s', 'x_m', 'y_m'],
      ...mod.conflict_episodes.map(ep => [
        mod.recording, mod.backend, ep.time_s, ep.end_time_s, ep.first_frame, ep.last_frame,
        ep.id_a, ep.id_b, ep.duration_frames, ep.max_prob, ep.min_ttc_s,
        ep.point_m?.[0] ?? '', ep.point_m?.[1] ?? '',
      ]),
    ];
    const csv = rows.map(r => r.map(v => '"' + String(v ?? '').replaceAll('"', '""') + '"').join(',')).join('\r\n');
    const url = URL.createObjectURL(new Blob(['\ufeff' + csv], { type: 'text/csv;charset=utf-8' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = `${mod.recording.replace(/\.jsonl$/, '')}_model_conflicts.csv`;
    a.click();
    URL.revokeObjectURL(url);
  });

  $('heatmapSource')?.addEventListener('change', e => {
    state.heatmapMode = e.target.value;
    updateHeatmapStats();
    window.trafficMap?.redraw?.();
  });

  $('cordonPresetBtn')?.addEventListener('click', async () => {
    state.customLinesUsed = false;
    state.drawingMode = false;
    state.pendingPoint = null;
    $('cordonDrawBtn')?.classList.remove('active-draw');
    $('mapCanvas')?.classList.remove('drawing-cordon');
    if (state.data?.model?.default_lines) {
      state.cordonResults = state.data.model.default_lines;
      state.cordonLines = state.cordonResults.map(l => ({ id: l.id, name: l.name, p1: l.p1, p2: l.p2 }));
      renderCordonTable(state.cordonResults, state.data.model.backend);
      window.trafficMap?.redraw?.();
    } else {
      await refresh(state.params);
    }
    if ($('cordonStatus')) $('cordonStatus').textContent = 'Đang dùng 4 vạch nhánh chuẩn (N/E/S/W).';
  });

  $('cordonClearBtn')?.addEventListener('click', () => {
    state.customLinesUsed = true;
    state.drawingMode = false;
    state.pendingPoint = null;
    state.cordonLines = [];
    state.cordonResults = [];
    $('cordonDrawBtn')?.classList.remove('active-draw');
    $('mapCanvas')?.classList.remove('drawing-cordon');
    renderCordonTable([], state.data?.model?.backend || '');
    window.trafficMap?.redraw?.();
    if ($('cordonStatus')) $('cordonStatus').textContent = 'Đã xóa vạch đếm.';
  });

  $('cordonDrawBtn')?.addEventListener('click', () => {
    state.drawingMode = !state.drawingMode;
    state.pendingPoint = null;
    $('cordonDrawBtn').classList.toggle('active-draw', state.drawingMode);
    $('mapCanvas')?.classList.toggle('drawing-cordon', state.drawingMode);
    if ($('cordonStatus')) {
      $('cordonStatus').textContent = state.drawingMode
        ? 'Nhấn 2 điểm trên bản đồ (P1 → P2) để tạo một vạch đếm mới.'
        : 'Đã thoát chế độ kẻ vạch.';
    }
    window.trafficMap?.redraw?.();
  });

  $('mapCanvas')?.addEventListener('click', async event => {
    if (!state.drawingMode) return;
    const canvas = $('mapCanvas');
    const meta = window.trafficMap?.getMeta?.();
    if (!canvas || !meta?.image_to_ground) return;
    const rect = canvas.getBoundingClientRect();
    const imgX = ((event.clientX - rect.left) / rect.width) * meta.width;
    const imgY = ((event.clientY - rect.top) / rect.height) * meta.height;
    const [a, b, x0, c, d, y0] = meta.image_to_ground;
    const gx = a * imgX + b * imgY + x0;
    const gy = c * imgX + d * imgY + y0;

    if (!state.pendingPoint) {
      state.pendingPoint = [Number(gx.toFixed(2)), Number(gy.toFixed(2))];
      if ($('cordonStatus')) $('cordonStatus').textContent = `Đã chọn P1 (${state.pendingPoint[0]}m, ${state.pendingPoint[1]}m). Nhấn điểm P2…`;
      window.trafficMap?.redraw?.();
      return;
    }

    const p2 = [Number(gx.toFixed(2)), Number(gy.toFixed(2))];
    const idx = state.cordonLines.length + 1;
    state.customLinesUsed = true;
    state.cordonLines.push({ id: `custom_${Date.now()}_${idx}`, name: `Vạch #${idx}`, p1: state.pendingPoint, p2 });
    state.pendingPoint = null;
    state.drawingMode = false;
    $('cordonDrawBtn')?.classList.remove('active-draw');
    canvas.classList.remove('drawing-cordon');
    if ($('cordonStatus')) $('cordonStatus').textContent = `Đã thêm Vạch #${idx} và đếm lại lưu lượng trên quỹ đạo model.`;
    await evaluateCustomCordon();
  });

  window.trafficEngineering = { refresh, drawMapOverlays };
})();
