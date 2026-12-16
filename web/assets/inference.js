const wsProto = location.protocol === "https:" ? "wss" : "ws";
const ws = new WebSocket(`${wsProto}://${location.host}/ws/stream`);
let replayMode=false, replaySocket=null, replayPlaying=false, replayCatalog=[], renderVersion=0, replayOnly=false, replayConflictFrames=0, recordingRequest=0, replayMeta=null, scrubberDragging=false;
const latencyHistory = [];
function sendLive(message){if(ws.readyState===WebSocket.OPEN)ws.send(JSON.stringify(message));}
function drawConflictTicks(meta) {
  const canvas = document.getElementById('conflictTickCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!meta || !meta.available_frames || !Array.isArray(meta.conflict_indices)) return;
  const total = Math.max(1, meta.available_frames - 1);
  ctx.fillStyle = 'rgba(241, 129, 129, 0.85)';
  for (const idx of meta.conflict_indices) {
    const x = Math.round((idx / total) * (w - 4)) + 2;
    ctx.fillRect(x, 1, 2, h - 2);
  }
}
function stopReplay(){
  const wasReplay=replayMode;
  replayMode=false;replayPlaying=false;replayMeta=null;scrubberDragging=false;renderVersion++;
  if(replaySocket){replaySocket.close();replaySocket=null;}
  document.getElementById('replayPanel').classList.remove('open');
  const bar = document.getElementById('replayTimelineBar');
  if (bar) bar.hidden = true;
  drawConflictTicks(null);
  if(wasReplay){
    document.getElementById('frameImg').style.display='none';
    document.getElementById('stagePlaceholder').style.display='block';
  }
  updateReplayControls();
}
function updateReplayControls(){
  for(const id of ['modeSelect','confSlider','fpsSlider'])document.getElementById(id).disabled=replayMode||replayOnly;
  document.getElementById('zoneBtn').disabled=replayOnly&&!replayMode;
  document.getElementById('pauseBtn').disabled=replayOnly&&!replayMode;
  const connected = replayMode && replaySocket?.readyState === WebSocket.OPEN;
  for (const id of ['replayPause', 'replayStep', 'stepBackBtn', 'stepFwdBtn', 'replayScrubber']) {
    const el = document.getElementById(id);
    if (el) el.disabled = !connected;
  }
  document.getElementById('replayNext').disabled = !connected || !replayConflictFrames;
  document.getElementById('stopLiveBtn').disabled = replayOnly;
  updateNextConflictVisibility();
}
let camTimer = null, cameraFrameInFlight = false, liveSource = null;
let mapSite = null, mapMeta = null, mapImage = null, mapRequest = null, latestMapTracks = [];
const mapCanvas = document.getElementById("mapCanvas");
function drawLatencySpark() {
  const canvas = document.getElementById('latencySpark'), ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height; ctx.clearRect(0, 0, w, h);
  if (!latencyHistory.length) return;
  const max = Math.max(100, ...latencyHistory), min = Math.min(0, ...latencyHistory), range = Math.max(1, max - min);
  ctx.strokeStyle = 'rgba(117,182,223,.16)'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, h - 1); ctx.lineTo(w, h - 1); ctx.stroke();
  ctx.beginPath();
  latencyHistory.forEach((value, index) => {
    const x = index / Math.max(1, latencyHistory.length - 1) * (w - 4) + 2;
    const y = h - 4 - ((value - min) / range) * (h - 10);
    if (!index) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = '#75b6df'; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.stroke();
}
function updateLatency(latency, recorded) {
  const total = Number(latency?.total);
  if (!Number.isFinite(total)) return;
  latencyHistory.push(total); if (latencyHistory.length > 60) latencyHistory.shift();
  document.getElementById('monitorLatency').textContent = total.toFixed(1);
  document.getElementById('monitorLatency').title = `${total} ms`;
  document.getElementById('monitorLatencyContext').textContent = recorded ? 'Latency gốc đã ghi trên thiết bị' : 'Latency của frame hiện tại';
  drawLatencySpark();
}
async function drawMap(site, tracks) {
  latestMapTracks = tracks || [];
  if (!site) {
    mapSite = null; mapMeta = null; mapImage = null; mapRequest = null;
    mapCanvas.style.display = "none";
    document.getElementById("mapPlaceholder").textContent = "Chưa có bản đồ cho nguồn này.";
    document.getElementById("mapPlaceholder").style.display = "block";
    return;
  }
  document.getElementById("mapSiteLabel").textContent = site;
  if (site !== mapSite) {
    mapCanvas.style.display = "none";
    document.getElementById("mapPlaceholder").style.display = "block";
    document.getElementById("mapPlaceholder").textContent = "Đang tải bản đồ nút giao…";
    mapSite = site; mapMeta = null; mapImage = null;
    mapRequest = site;
    try {
      const response = await fetch(`/api/maps/${site}`);
      if (!response.ok) throw new Error("map unavailable");
      const meta = await response.json();
      const image = new Image();
      image.src = meta.image_url;
      await image.decode();
      if (mapRequest !== site) return;
      mapMeta = meta; mapImage = image;
      mapCanvas.width = image.naturalWidth; mapCanvas.height = image.naturalHeight;
      mapCanvas.style.display = "block";
      document.getElementById("mapPlaceholder").style.display = "none";
    } catch (_) {
      if (mapRequest === site) document.getElementById("mapPlaceholder").textContent = "Chưa có bản đồ FLUID cho nút giao này.";
      return;
    }
  }
  if (!mapMeta || !mapImage || site !== mapSite) return;
  const ctx = mapCanvas.getContext("2d");
  ctx.drawImage(mapImage, 0, 0);
  const [a,b,x0,c,d,y0] = mapMeta.image_to_ground, det = a*d-b*c;
  if (Math.abs(det) < 1e-12) return;
  const point = pos => {
    const x = pos[0]-x0, y = pos[1]-y0;
    return [(d*x-b*y)/det/mapMeta.width*mapCanvas.width, (-c*x+a*y)/det/mapMeta.height*mapCanvas.height];
  };
  window.trafficEngineering?.drawMapOverlays(ctx, point, mapMeta);
  window.trafficVisuals?.drawMap(ctx, point);
  for (const track of latestMapTracks) {
    if (!Array.isArray(track.pos)) continue;
    const [px, py] = point(track.pos);
    if (px < 0 || py < 0 || px > mapCanvas.width || py > mapCanvas.height) continue;
    ctx.beginPath(); ctx.arc(px, py, track.conflict ? 6 : 3.5, 0, 2*Math.PI);
    ctx.fillStyle = track.conflict ? "#ef4444" : "#38bdf8"; ctx.shadowColor = ctx.fillStyle; ctx.shadowBlur = track.conflict ? 10 : 5; ctx.fill(); ctx.shadowBlur = 0;
  }
}
window.trafficMap = {
  getMeta: () => mapMeta,
  getSite: () => mapSite,
  getCanvas: () => mapCanvas,
  redraw: () => { if (mapSite) return drawMap(mapSite, latestMapTracks); },
};
window.addEventListener('traffic:trails', () => { if (mapSite) drawMap(mapSite, latestMapTracks); });

function updateNextConflictVisibility() {
  const opt = document.getElementById("videoSelect").selectedOptions[0];
  const cnt = replayMode ? replayConflictFrames : replayOnly ? 0 : opt ? +(opt.dataset.conflicts || 0) : 0;
  nextConflictBtn.style.display = cnt > 0 ? "inline-block" : "none";
  const calib = document.getElementById("calibrationInfo");
  calib.textContent = opt && opt.dataset.calibrated === "true"
    ? "Có hiệu chỉnh theo dữ liệu FLUID cho video này."
    : "Chưa có hiệu chỉnh cho video này; khoảng cách và cảnh báo chỉ mang tính minh họa.";
}

async function refreshVideos() {
  const response = await fetch("/api/videos");
  if (!response.ok) throw new Error("Không tải được catalog video.");
  const res = await response.json();
  const sel = document.getElementById("videoSelect");
  const current = sel.value;
  sel.replaceChildren();
  for (const v of res.videos) {
    const opt = document.createElement("option");
    opt.value = v.path;
    opt.dataset.conflicts = v.gt_conflicts || 0;
    opt.dataset.site = v.site || "";
    opt.dataset.video = v.path.split('/').pop().replace(/\.[^.]+$/, '');
    opt.dataset.calibrated = String(v.calibrated);
    opt.textContent = v.name;
    sel.appendChild(opt);
  }
  if ([...sel.options].some(opt => opt.value === current)) sel.value = current;
  document.getElementById("videoInfo").textContent = `${res.videos.length} video có sẵn · ${res.runtime}`;
  window.trafficUI?.onCatalog(res);
  replayOnly=res.runtime==='Replay only';
  if(!replayMode)document.getElementById('runtimeBadge').textContent=res.runtime;
  for(const id of ['startBtn','camBtn','rtspBtn'])document.getElementById(id).disabled=res.runtime==='Replay only';
  if(replayOnly)document.getElementById('stagePlaceholder').textContent='Chọn video rồi nhấn Replay infer thật để xem kết quả đã ghi.';
  await refreshReplayRecordings();
  updateReplayControls();
  if (!mapSite) drawMap(sel.selectedOptions[0]?.dataset.site, []);
}
async function changeVideo() {
  sendLive({action:'stop'}); stopCam(); stopReplay(); liveSource = null;
  window.trafficVisuals?.reset(); latencyHistory.length = 0; drawLatencySpark();
  window.trafficUI?.sourceChanged();
  recentAlerts.clear(); document.getElementById('alertList').replaceChildren();
  window.trafficUI?.notice('');
  document.getElementById('runtimeBadge').textContent = window.trafficUI?.state.runtime || '—';
  document.getElementById('analysisStart').value = '0';
  document.getElementById('analysisEnd').value = '';
  drawMap(document.getElementById('videoSelect').selectedOptions[0]?.dataset.site, []);
  updateNextConflictVisibility();
  await Promise.all([refreshReplayRecordings(), loadAnalysis()]);
}
document.getElementById('videoSelect').onchange = () => changeVideo().catch(error => window.trafficUI?.notice(error.message));
refreshVideos().then(loadAnalysis).catch(error => window.trafficUI?.catalogError(error.message));
setInterval(() => refreshVideos().catch(error => window.trafficUI?.catalogError(error.message)), 30000);

const uploadInput = document.getElementById("uploadInput");
document.getElementById("uploadBtn").onclick = () => uploadInput.click();
uploadInput.onchange = async () => {
  const f = uploadInput.files[0];
  if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  try {
    const response = await fetch('/api/upload', { method: 'POST', body: fd });
    if (!response.ok) throw new Error('Không upload được video.');
    const res = await response.json();
    await refreshVideos();
    document.getElementById('videoSelect').value = res.path;
    await changeVideo();
  } catch (error) { window.trafficUI?.notice(error.message); }
  uploadInput.value = '';
};

document.getElementById("confSlider").oninput = e => {
  document.getElementById("confVal").textContent = e.target.value;
  sendLive({ action: "config", conf: +e.target.value, fps: +fpsSlider.value, conflict_mode: modeSelect.value });
};
document.getElementById("fpsSlider").oninput = e => {
  document.getElementById("fpsVal").textContent = e.target.value;
  sendLive({ action: "config", conf: +confSlider.value, fps: +e.target.value, conflict_mode: modeSelect.value });
};
document.getElementById("modeSelect").onchange = () => {
  sendLive({ action: "config", conf: +confSlider.value, fps: +fpsSlider.value, conflict_mode: modeSelect.value });
};

document.getElementById("startBtn").onclick = () => {
  if (ws.readyState !== WebSocket.OPEN) { window.trafficUI?.notice('Chưa kết nối máy xử lý. Hãy tải lại trang.'); return; }
  stopReplay();
  stopCam();
  window.trafficUI?.setSourceMode('video');
  liveSource = null;
  liveStatus.textContent = "Đang phân tích video đã chọn.";
  setPaused(false);
  recentAlerts.clear();
  document.getElementById("alertList").innerHTML = '<div id="emptyAlerts" style="color:var(--muted); font-size:14px;">Chưa ghi nhận xung đột nào.</div>';
  ws.send(JSON.stringify({
    action: "start_video",
    video: document.getElementById("videoSelect").value,
    conflict_mode: document.getElementById("modeSelect").value,
    conf: +document.getElementById("confSlider").value,
    fps: +document.getElementById("fpsSlider").value
  }));
};

let paused = false;
let showGt = false;
let showZone = true;
const recentAlerts = new Map();
const gtBtn = document.getElementById("gtBtn");
const zoneBtn = document.getElementById("zoneBtn");
const nextConflictBtn = document.getElementById("nextConflictBtn");
const gtStatsBar = document.getElementById("gtStatsBar");

let analysisData = null, analysisRequest = 0;
const analysisRows = document.getElementById("analysisRows");
const analysisStatus = document.getElementById("analysisStatus");
const kindLabels = {"rear end":"Đâm từ phía sau", "angle":"Cắt góc", "sideswipe":"Va quệt bên", "head on":"Đối đầu"};
function clockTime(seconds) {
  const mins = Math.floor(seconds / 60), secs = (seconds % 60).toFixed(1).padStart(4, "0");
  return `${String(mins).padStart(2, "0")}:${secs}`;
}
function makeSummary(label, value) {
  const box = document.createElement("div"), title = document.createElement("span"), number = document.createElement("strong");
  title.textContent = label; number.textContent = value; box.append(title, number); return box;
}
async function loadAnalysis() {
  const selected = videoSelect.selectedOptions[0];
  const requestId = ++analysisRequest;
  analysisData = null; window.trafficUI?.onAnalysis(null); analysisRows.replaceChildren(); analysisSummary.replaceChildren();
  analysisBars.replaceChildren(); analysisDirections.textContent = ""; analysisClasses.textContent = ""; analysisSignals.textContent = ""; analysisCsv.disabled = true;
  if (!selected || !selected.dataset.site) {
    analysisStatus.textContent = "Video này chưa có dữ liệu FLUID để phân tích.";
    window.trafficEngineering?.refresh({ site: null });
    return;
  }
  const hasReplay = replayCatalog.some(r => r.source === selected.value && r.video_url);
  window.trafficEngineering?.refresh({
    site: selected.dataset.site,
    video: selected.dataset.video,
    recording: document.getElementById('replayRecording').value,
    start: analysisStart.value || "0",
    end: analysisEnd.value || "",
  });
  const query = new URLSearchParams({site:selected.dataset.site, video:selected.dataset.video, start:analysisStart.value || "0", kind:analysisKind.value});
  if (analysisEnd.value !== "") query.set("end", analysisEnd.value);
  if (analysisTtc.value !== "") query.set("max_ttc", analysisTtc.value);
  analysisStatus.textContent = "Đang tải dữ liệu phân tích…";
  try {
    const response = await fetch('/api/analysis?' + query);
    const data = await response.json();
    if (requestId !== analysisRequest) return;
    if (!response.ok) throw new Error(data.error || "Không thể tải dữ liệu.");
    analysisData = data; analysisCsv.disabled = false;
    analysisStatus.textContent = `${data.site} / ${data.video} · ${clockTime(data.start_s)}–${clockTime(data.end_s)} / ${clockTime(data.duration_s)} · Nhãn FLUID, không phải dự đoán của model`;
    const summary = data.summary;
    analysisSummary.append(makeSummary("Xung đột phù hợp bộ lọc", summary.filtered_conflicts),
      makeSummary("Xung đột / phút quan sát", summary.conflicts_per_minute.toFixed(2)),
      makeSummary("Lượt xe vào nút theo route", summary.movement_count),
      makeSummary("Lưu lượng quy đổi · lượt/giờ", summary.movement_rate_per_hour.toFixed(0)),
      makeSummary(`Thời gian qua nút trung vị · ${summary.travel_time_sample} xe`, summary.median_travel_time_s == null ? "—" : `${summary.median_travel_time_s.toFixed(1)} s`));
    window.trafficUI?.onAnalysis(data);
    analysisClasses.textContent = "Loại xe: " + (Object.entries(summary.vehicle_classes).sort((a,b)=>b[1]-a[1]).map(([k,v])=>`${k}: ${v}`).join(' · ') || '—');
    const states = summary.entry_signal_states;
    analysisSignals.textContent = `Trạng thái đèn khi vào nút theo route — xanh: ${states.G || 0} · đỏ: ${states.r || 0} · vàng: ${states.y || 0} · chưa rõ: ${states['Không rõ'] || 0}. Đây không tự động là vi phạm.`;
    const byMinute = new Map(data.histogram.map(x=>[x.minute,x.count]));
    const first = Math.floor(data.start_s / 60), last = Math.ceil(data.end_s / 60), max = Math.max(1, ...byMinute.values());
    for (let minute=first; minute<last; minute++) {
      const bar=document.createElement('div'), value=byMinute.get(minute)||0;
      bar.dataset.empty = String(!value); bar.style.height = `${Math.max(2, value/max*100)}%`; bar.title=`Phút ${minute}: ${value} sự kiện`; analysisBars.append(bar);
    }
    for (const event of data.events) {
      const row=document.createElement('tr');
      for (const value of [clockTime(event.time_s), event.frame, kindLabels[event.type] || event.type, `#${event.id_a} ↔ #${event.id_b}`, event.ttc_s == null ? '—' : event.ttc_s.toFixed(2)]) {
        const cell=document.createElement('td'); cell.textContent=value; row.append(cell);
      }
      const cell=document.createElement('td'), btn=document.createElement('button');
      const canReplay = hasReplay || replayCatalog.some(r => r.source === selected.value && r.video_url);
      btn.textContent = (replayOnly && canReplay) ? 'Xem Replay' : 'Xem';
      btn.disabled = replayOnly && !canReplay;
      if (replayOnly && !canReplay) btn.title = 'Cần bản ghi JSONL hoặc server nạp model để xem sự kiện.';
      btn.onclick=()=>{
        if (replayOnly) {
          if (canReplay) {
            window.trafficUI.seekRecordedEvent(selected.value, event.seek_frame);
          } else {
            window.trafficUI?.notice('Chưa có bản ghi JSONL cho video này.');
          }
          return;
        }
        stopReplay(); stopCam(); liveSource=null; liveStatus.textContent="Đang phân tích video đã chọn."; setPaused(false); recentAlerts.clear();
        window.trafficUI?.setView('operations'); window.trafficUI?.setSourceMode('video');
        document.getElementById('alertList').innerHTML='<div id="emptyAlerts" style="color:var(--muted);font-size:14px;">Chưa ghi nhận xung đột nào.</div>';
        ws.send(JSON.stringify({action:'seek_event',video:selected.value,frame:event.seek_frame,conflict_mode:modeSelect.value}));
        document.getElementById('frameImg').scrollIntoView({behavior:'smooth',block:'center'});
      }; cell.append(btn);row.append(cell);analysisRows.append(row);
    }
    if (!data.events.length) { const row=document.createElement('tr'), cell=document.createElement('td');cell.colSpan=6;cell.textContent='Không có sự kiện phù hợp.';row.append(cell);analysisRows.append(row); }
  } catch (error) { if (requestId === analysisRequest) analysisStatus.textContent=error.message; }
}
analysisApply.onclick = loadAnalysis;
analysisCsv.onclick = () => {
  if (!analysisData) return;
  const lines=[['site','video','time_s','fluid_frame','type','id_a','id_b','ttc_s','mttc_s','dgt_pet_s'],...analysisData.events.map(e=>[analysisData.site,analysisData.video,e.time_s.toFixed(2),e.frame,e.type,e.id_a,e.id_b,e.ttc_s,e.mttc_s,e.dgt_pet_s])];
  const csv=lines.map(row=>row.map(v=>'"'+String(v ?? '').replaceAll('"','""')+'"').join(',')).join('\r\n');
  const url=URL.createObjectURL(new Blob(['\ufeff'+csv],{type:'text/csv;charset=utf-8'})), a=document.createElement('a');
  a.href=url;a.download=`${analysisData.site}_${analysisData.video}_conflicts.csv`;a.click();URL.revokeObjectURL(url);
};

zoneBtn.onclick = () => {
  showZone = !showZone;
  zoneBtn.textContent = showZone ? "Zone: ON" : "Zone: OFF";
  zoneBtn.setAttribute("aria-pressed", String(showZone));
  if (replayMode) {
    replayConfig();
  } else {
    ws.send(JSON.stringify({ action: "toggle_conflict_zone", show_conflict_zone: showZone }));
  }
};

nextConflictBtn.onclick = () => {
  if(replayMode){sendReplay({action:'next_conflict'});return;}
  stopCam();
  liveSource = null;
  liveStatus.textContent = "Đang phân tích video đã chọn.";
  setPaused(false);
  ws.send(JSON.stringify({
    action: "next_conflict",
    video: document.getElementById("videoSelect").value,
    conflict_mode: document.getElementById("modeSelect").value
  }));
};

function setPaused(val) {
  paused = val;
  window.trafficUI?.setSourceMode(paused ? 'paused' : liveSource || 'video');
  if (!paused) { showGt = false; gtBtn.textContent = "Hiện GT"; gtStatsBar.style.display = "none"; }
  gtBtn.style.display = paused ? "inline-block" : "none";
  document.getElementById("pauseBtn").textContent = paused ? "Tiếp tục" : "Tạm dừng";
}

document.getElementById("pauseBtn").onclick = () => {
  if(replayMode){toggleReplayPause();return;}
  setPaused(!paused);
  ws.send(JSON.stringify({ action: paused ? "pause" : "resume" }));
};

gtBtn.onclick = () => {
  showGt = !showGt;
  gtBtn.textContent = showGt ? "Ẩn GT" : "Hiện GT";
  ws.send(JSON.stringify({ action: "toggle_gt", show_gt: showGt }));
};

function stopCam() {
  if (camTimer) { clearInterval(camTimer); camTimer = null; }
  cameraFrameInFlight = false;
  const v = document.getElementById("localCam");
  if (v.srcObject) { v.srcObject.getTracks().forEach(t => t.stop()); v.srcObject = null; }
}

function calibrationValue() {
  const value = document.getElementById("liveCalibration").value.trim();
  if (!value) return null;
  const data = JSON.parse(value), flat = data.flat(Infinity);
  if (!Array.isArray(data) || flat.length !== 9 || flat.some(x => typeof x !== "number" || !Number.isFinite(x))) throw new Error("Ma trận cần 9 số hữu hạn.");
  return flat;
}

document.getElementById("camBtn").onclick = async () => {
  try {
    stopReplay();
    const calibration = calibrationValue();
    if (ws.readyState !== WebSocket.OPEN) throw new Error("Mất kết nối với máy xử lý. Hãy tải lại trang.");
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("Camera cần localhost hoặc kết nối HTTPS.");
    stopCam();
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    document.getElementById("localCam").srcObject = stream;
    liveSource = "camera"; setPaused(false); recentAlerts.clear();
    ws.send(JSON.stringify({action:"start_live",source_type:"camera",calibration,conflict_mode:modeSelect.value,conf:+confSlider.value,fps:+fpsSlider.value}));
    liveStatus.textContent = "Đang kết nối camera…";
  } catch (error) { liveStatus.textContent = `Không mở được camera: ${error.message}`; }
};

document.getElementById("rtspBtn").onclick = () => {
  try {
    stopReplay();
    const calibration = calibrationValue(), url = document.getElementById("rtspUrl").value.trim();
    if (!/^rtsps?:\/\//i.test(url)) throw new Error("Địa chỉ phải bắt đầu bằng rtsp:// hoặc rtsps://.");
    if (ws.readyState !== WebSocket.OPEN) throw new Error("Mất kết nối với máy xử lý. Hãy tải lại trang.");
    stopCam(); liveSource = "rtsp"; setPaused(false); recentAlerts.clear();
    ws.send(JSON.stringify({action:"start_live",source_type:"rtsp",url,calibration,conflict_mode:modeSelect.value,conf:+confSlider.value,fps:+fpsSlider.value}));
    liveStatus.textContent = "Đang kết nối RTSP…";
  } catch (error) { liveStatus.textContent = error.message; }
};
document.getElementById("stopLiveBtn").onclick = () => {
  stopCam(); liveSource = null;
  if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({action:"stop"}));
  liveStatus.textContent = "Đã dừng nguồn trực tiếp.";
  window.trafficUI?.setSourceMode('idle');
};

ws.onmessage = ev => {if(!replayMode)renderDashboardFrame(JSON.parse(ev.data));};
async function renderDashboardFrame(d) {
  if (d.action === "live_error") { stopCam(); liveSource = null; liveStatus.textContent = d.message; if (!replayOnly) window.trafficUI?.setSourceMode("idle"); return; }
  if (d.action === "live_ready") {
    liveStatus.textContent = d.calibrated ? "Đang chạy trực tiếp với hiệu chỉnh đã cung cấp." : "Đang chạy trực tiếp: chỉ phát hiện và theo dõi. Chưa có hiệu chỉnh, cảnh báo xung đột đã tắt.";
    if (d.source_type === "camera" && liveSource === "camera") {
      const v = document.getElementById("localCam"), c = document.getElementById("camCanvas");
      camTimer = setInterval(() => {
        if (!v.videoWidth || ws.readyState !== WebSocket.OPEN || cameraFrameInFlight || paused) return;
        c.width = 640; c.height = Math.round(640 * v.videoHeight / v.videoWidth);
        c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
        cameraFrameInFlight = true;
        ws.send(JSON.stringify({action:"frame",image_b64:c.toDataURL("image/jpeg",0.75),conf:+confSlider.value}));
      }, 150);
    }
    return;
  }
  cameraFrameInFlight = false;
  if(!d.image_b64)return;
  const src = "data:image/jpeg;base64," + d.image_b64;
  const version=++renderVersion;
  const decoded=new Image();decoded.src=src;
  await decoded.decode();if(version!==renderVersion)return;
  const visualization = !['zone_frame', 'gt_frame'].includes(d.action)
    ? window.trafficVisuals?.update(d, liveSource || document.getElementById('videoSelect').value) : null;
  if (d.map_site !== undefined) drawMap(d.map_site, d.map_tracks);
  const imgEl = document.getElementById("frameImg");
  imgEl.src = src;
  imgEl.style.display = "block";
  document.getElementById("stagePlaceholder").style.display = "none";
  window.trafficVisuals?.drawVideo();
  if (d.action === "zone_frame") {
    return;
  }
  if (d.action === "gt_frame") {
    if (d.gt_stats) {
      gtStatsBar.style.display = "block";
      gtStatsBar.textContent = d.gt_stats.available
        ? `GT Boxes: ${d.gt_stats.gt_boxes} | Pred Boxes: ${d.gt_stats.pred_boxes} | Frame IoU: ${d.gt_stats.mean_iou} | GT Conflicts: ${d.gt_stats.gt_conflicts}`
        : "Chưa tìm thấy file *_gt.json đi kèm video trong data/.";
    } else {
      gtStatsBar.style.display = "none";
    }
    return;
  }
      if (d.gt_conflict_count !== undefined) {
    nextConflictBtn.style.display = d.gt_conflict_count > 0 ? "inline-block" : "none";
  }
  document.getElementById("kpiFps").textContent = d.latency.fps;
  document.getElementById("kpiTotal").textContent = Number(d.latency.total).toFixed(1);
  document.getElementById("kpiTotal").title = `${d.latency.total} ms`;
  if (visualization?.discontinuity) latencyHistory.length = 0;
  if (visualization?.fresh) updateLatency(d.latency, d.action === 'replay_frame');
  document.getElementById("msTot").textContent = d.latency.total;
  document.getElementById("kpiTracks").textContent = d.tracks;
  document.getElementById("kpiConflicts").textContent = d.conflicts.length;
  document.getElementById("kpiConflictCard").classList.toggle("alert", d.conflicts.length > 0);
  window.trafficUI?.onFrame(d.action === 'replay_frame' ? {...d, playing: replayPlaying} : d);

  const tot = Math.max(d.latency.detect + d.latency.nms + d.latency.tracking + d.latency.conflict, 1e-3);
  for (const [k, id] of [["detect", "Det"], ["nms", "Nms"], ["tracking", "Trk"], ["conflict", "Cnf"]]) {
    document.getElementById("ms" + id).textContent = d.latency[k];
    document.getElementById("bar" + id).style.width = ((d.latency[k] / tot) * 100).toFixed(1) + "%";
  }

  const alerts = [
    ...(d.conflicts || []).map(c => ({
      label: `Frame #${d.frame_id} | #${c.id_a} ↔ #${c.id_b} | ${c.probability != null ? `ConflictNet score=${c.probability}` : `${d.mode === 'ttc_dgt' ? 'T dự đoán' : 'TTC'}=${c.ttc_s}s | v_close=${c.closing_mps} m/s`}`,
      crop_b64: c.crop_b64,
      isGt: false,
    })),
    ...(d.gt_conflicts || []).map(c => ({
      label: `Frame #${d.frame_id} | GT #${c.id_a} ↔ #${c.id_b} (${c.type})`,
      crop_b64: c.crop_b64,
      isGt: true,
    })),
  ];
  if (alerts.length > 0) {
    const list = document.getElementById("alertList");
    const emptyEl = document.getElementById("emptyAlerts");
    if (emptyEl) emptyEl.remove();
    for (const a of alerts) {
      const [idLo, idHi] = a.label.match(/#(\d+)\s*↔\s*#(\d+)/)?.slice(1).map(Number).sort((x, y) => x - y) || [0, 0];
      const pairKey = `${a.isGt ? "gt" : "pred"}:${idLo}-${idHi}`;
      const prev = recentAlerts.get(pairKey);
      if (prev && Math.abs(d.frame_id - prev.frameId) <= 20 && prev.el.isConnected) {
        prev.frameId = d.frame_id;
        prev.frame = d;
        prev.txt.textContent = a.label;
        if (a.crop_b64 && prev.img) prev.img.src = "data:image/jpeg;base64," + a.crop_b64;
        list.prepend(prev.el);
        continue;
      }
      const item = document.createElement("button");
      item.type = 'button';
      item.className = "alert-item";
      if (a.isGt) item.style.borderLeftColor = "#a855f7";
      const txt = document.createElement("div");
      txt.textContent = a.label;
      item.appendChild(txt);
      let cropImg = null;
      if (a.crop_b64) {
        cropImg = document.createElement("img");
        cropImg.src = "data:image/jpeg;base64," + a.crop_b64;
        cropImg.style.cssText = "width:100%; max-height:130px; object-fit:contain; border-radius:6px; margin-top:6px; border:1px solid rgba(239,68,68,0.45); background:#000;";
        item.appendChild(cropImg);
      }
      const entry = { frameId: d.frame_id, frame: d, el: item, txt, img: cropImg };
      item.onclick = () => {
        const frame = entry.frame;
        if(frame.action==='replay_frame'){sendReplay({action:'seek',index:frame.record_index});return;}
        setPaused(true); sendLive({ action: "pause" }); renderDashboardFrame(frame);
      };
      list.prepend(item);
      recentAlerts.set(pairKey, entry);
    }
    while (list.children.length > 20) list.removeChild(list.lastChild);
    list.scrollTop = 0;
  }
}
async function refreshReplayRecordings(){
  const requestId = ++recordingRequest;
  const response = await fetch('/api/recordings');
  if (!response.ok) throw new Error('Không tải được danh sách bản ghi.');
  const data = await response.json();
  if (requestId !== recordingRequest) return;
  replayCatalog = data.recordings; window.trafficUI?.onRecordings(data);
  const select=document.getElementById('replayRecording'),old=select.value;
  const source=document.getElementById('videoSelect').value;
  const matches=replayCatalog.filter(r=>r.source===source&&r.video_url).sort((a,b)=>b.bytes-a.bytes);
  select.replaceChildren();
  for(const row of matches){const option=document.createElement('option');option.value=row.id;option.textContent=`${row.backend} · ${row.id}`;select.append(option);}
  if(matches.some(r=>r.id===old))select.value=old;
  document.getElementById('replayStart').disabled=!matches.length;
  if(!replayMode)document.getElementById('replayStatus').textContent=matches.length?`${matches.length} lượt đã ghi cho video này. Bbox và latency lấy nguyên từ lượt được chọn.`:'Video này chưa có kết quả đã ghi. Chọn video có lượt NPU để replay.';
}
function sendReplay(message){if(replaySocket?.readyState===WebSocket.OPEN)replaySocket.send(JSON.stringify(message));}
function replayConfig(){sendReplay({action:'config',speed:+document.getElementById('replaySpeed').value,conf:+document.getElementById('replayConf').value,labels:document.getElementById('replayLabels').checked,boxes:document.getElementById('replayBoxes').checked,show_zone:showZone});}
function toggleReplayPause(){sendReplay({action:replayPlaying?'pause':'resume'});}
function setReplayPlaying(){
  document.getElementById('replayPause').textContent=replayPlaying?'Tạm dừng':'Tiếp tục';
  document.getElementById('pauseBtn').textContent=replayPlaying?'Tạm dừng':'Tiếp tục';
  if (replayMode) window.trafficUI?.setSourceMode(replayPlaying ? 'replay' : 'paused');
  updateReplayControls();
}
async function startRecordedReplay(startFrameId = null){
  const recording=document.getElementById('replayRecording').value;if(!recording)return;
  stopCam();sendLive({action:'stop'});liveSource=null;replayMode=true;renderVersion++;
  replayConflictFrames=0;updateReplayControls();
  document.getElementById('replayStatus').textContent='Đang mở bản ghi…';
  recentAlerts.clear();document.getElementById('alertList').replaceChildren();
  document.getElementById('gtStatsBar').style.display='none';document.getElementById('gtBtn').style.display='none';
  document.getElementById('replayPanel').classList.add('open');
  document.getElementById('runtimeBadge').textContent='Replay · kết quả đã ghi';
  if(replaySocket)replaySocket.close();
  const connection=new WebSocket(`${wsProto}://${location.host}/ws/replay`);replaySocket=connection;
  connection.onopen=()=>{
    if(connection!==replaySocket)return;
    const startMsg = {action:'start',recording,conf:+document.getElementById('replayConf').value,labels:document.getElementById('replayLabels').checked,boxes:document.getElementById('replayBoxes').checked,show_zone:showZone};
    if (startFrameId !== null && Number.isFinite(Number(startFrameId))) startMsg.start_frame_id = Math.max(0, Math.round(Number(startFrameId)));
    sendReplay(startMsg);
    replayConfig();
  };
  connection.onmessage=async event=>{
    if(connection!==replaySocket)return;
    const data=JSON.parse(event.data);
    if(data.action==='replay_error'){document.getElementById('replayStatus').textContent=data.message;replayPlaying=false;setReplayPlaying(); window.trafficUI?.notice(data.message); connection.close(); return;}
    if(data.action==='replay_ready'){
      replayPlaying=true;replayConflictFrames=data.conflict_frames||0;replayMeta=data;
      const bar=document.getElementById('replayTimelineBar'), scrubber=document.getElementById('replayScrubber');
      if (bar && scrubber) {
        bar.hidden = false;
        scrubber.min = 0;
        scrubber.max = Math.max(0, (data.available_frames || 1) - 1);
        scrubber.value = 0;
        drawConflictTicks(data);
      }
      setReplayPlaying();updateNextConflictVisibility();
      document.getElementById('liveStatus').textContent=`Replay ${data.backend} đã ghi · không gọi model trong lúc phát.`;return;
    }
    if(data.action==='replay_state'){replayPlaying=!!data.playing;setReplayPlaying();return;}
    if(data.action==='replay_end'){replayPlaying=false;setReplayPlaying();window.trafficUI?.setSourceMode('ended');document.getElementById('replayStatus').textContent+=` · Đã phát hết ${data.available_frames} frame đã có kết quả.`;return;}
    if(data.action==='replay_frame'){
      await renderDashboardFrame(data);if(connection!==replaySocket)return;
      const scrubber=document.getElementById('replayScrubber'), timeEl=document.getElementById('timelineTime');
      if (scrubber && !scrubberDragging) {
        scrubber.max = Math.max(0, (data.available_frames || 1) - 1);
        scrubber.value = data.record_index ?? 0;
      }
      if (timeEl) timeEl.textContent = `${clockTime((data.timestamp_ms || 0) / 1000)} / ${clockTime((data.last_timestamp_ms || 0) / 1000)} · #${data.frame_id}`;
      document.getElementById('runtimeBadge').textContent=`Replay · ${data.runtime}`;
      document.getElementById('replayStatus').textContent=`Frame ${data.frame_id} · ${(data.timestamp_ms/1000).toFixed(2)} / ${(data.last_timestamp_ms/1000).toFixed(2)} s đã ghi · ${data.tracks}/${data.saved_tracks} bbox hiển thị · epoch ${data.track_epoch} · RTT đã ghi ${data.roundtrip_ms?.toFixed(1)??'—'} ms`;
      sendReplay({action:'ack'});
    }
  };
  connection.onclose=()=>{if(connection===replaySocket){replayPlaying=false;setReplayPlaying();window.trafficUI?.setSourceMode('error');}};
}
document.getElementById('replayInferBtn').onclick=async()=>{
  document.getElementById('replayPanel').classList.add('open');
  try{
    await refreshReplayRecordings();
    if(document.getElementById('replayRecording').value)await startRecordedReplay(null);
  }catch(error){document.getElementById('replayStatus').textContent=`Không tải được bản ghi: ${error.message}`;}
};
document.getElementById('replayStart').onclick=()=>startRecordedReplay(null);
document.getElementById('replayPause').onclick=toggleReplayPause;
document.getElementById('replayStep').onclick=()=>sendReplay({action:'step',delta:1});
document.getElementById('replayNext').onclick=()=>sendReplay({action:'next_conflict'});
document.getElementById('stepBackBtn')?.addEventListener('click', ()=>sendReplay({action:'step',delta:-1}));
document.getElementById('stepFwdBtn')?.addEventListener('click', ()=>sendReplay({action:'step',delta:1}));
const scrubberEl = document.getElementById('replayScrubber');
if (scrubberEl) {
  scrubberEl.addEventListener('input', () => {
    scrubberDragging = true;
    const tEl = document.getElementById('timelineTime');
    if (tEl && replayMeta?.last_timestamp_ms && replayMeta?.available_frames > 1) {
      const approxS = (+scrubberEl.value / (replayMeta.available_frames - 1)) * (replayMeta.last_timestamp_ms / 1000);
      tEl.textContent = `${clockTime(approxS)} / ${clockTime(replayMeta.last_timestamp_ms / 1000)} · tua…`;
    }
  });
  scrubberEl.addEventListener('change', () => {
    scrubberDragging = false;
    if (replayMode) sendReplay({action:'seek', index:+scrubberEl.value});
  });
}
document.getElementById('replayRecording')?.addEventListener('change', () => {
  const selected = document.getElementById('videoSelect')?.selectedOptions[0];
  if (selected?.dataset.site) {
    window.trafficEngineering?.refresh({
      site: selected.dataset.site,
      video: selected.dataset.video,
      recording: document.getElementById('replayRecording').value,
      start: document.getElementById('analysisStart').value || '0',
      end: document.getElementById('analysisEnd').value || '',
    });
  }
});
window.addEventListener('keydown', event => {
  if (!replayMode) return;
  const tag = document.activeElement?.tagName;
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
  if (event.code === 'Space') { event.preventDefault(); toggleReplayPause(); }
  else if (event.code === 'ArrowLeft') { event.preventDefault(); sendReplay({action:'step', delta: event.shiftKey ? -50 : -1}); }
  else if (event.code === 'ArrowRight') { event.preventDefault(); sendReplay({action:'step', delta: event.shiftKey ? 50 : 1}); }
  else if (event.code === 'KeyN') { event.preventDefault(); sendReplay({action:'next_conflict'}); }
});
for(const id of ['replaySpeed','replayConf','replayLabels','replayBoxes'])document.getElementById(id).onchange=replayConfig;
window.trafficUI.seekRecordedEvent = async (videoPath, seekFrameId, preferredRecordingId = null) => {
  try {
    const sel = document.getElementById('videoSelect');
    if (sel.value !== videoPath) {
      sel.value = videoPath;
      await changeVideo();
    } else if (!replayCatalog.length) {
      await refreshReplayRecordings();
    }
    const matches = replayCatalog.filter(r => r.source === videoPath && r.video_url).sort((a, b) => b.bytes - a.bytes);
    if (!matches.length) {
      window.trafficUI.notice('Video này chưa có bản ghi JSONL để phát lại.');
      return;
    }
    const chosenId = (preferredRecordingId && matches.some(m => m.id === preferredRecordingId))
      ? preferredRecordingId
      : matches[0].id;
    document.getElementById('replayRecording').value = chosenId;
    window.trafficUI.setView('replay');
    if (replayMode && replaySocket?.readyState === WebSocket.OPEN && window.trafficUI.state.replay.recording === chosenId) {
      sendReplay({ action: 'seek_frame', frame_id: Math.max(0, Math.round(Number(seekFrameId || 0))) });
    } else {
      await startRecordedReplay(seekFrameId);
    }
  } catch (error) { window.trafficUI.notice(error.message); }
};
window.trafficUI.openRecording = async recording => {
  await window.trafficUI.seekRecordedEvent(recording.source, null, recording.id);
};
window.addEventListener('beforeunload',()=>{stopCam();if(replaySocket)replaySocket.close();});
