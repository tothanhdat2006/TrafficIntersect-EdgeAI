/* View routing and catalog state. Moving shared modules keeps player/WS identity intact. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const state = {
    view: 'operations', videos: [], recordings: [], jobs: [], runtime: '—',
    source: { path: '', mode: 'idle' }, replay: { recording: '', playing: false },
  };
  const views = {
    operations: ['Giám sát nút giao', 'Theo dõi video, vị trí đối tượng và cảnh báo xung đột.'],
    map: ['Bản đồ nút giao', 'Đối chiếu vị trí đối tượng với nền ảnh drone FLUID đã hiệu chỉnh.'],
    events: ['Sự kiện & xung đột', 'Tra cứu nhãn tham chiếu FLUID và cảnh báo của lượt đang phát.'],
    analytics: ['Phân tích giao thông', 'Lưu lượng, hướng rẽ và xung đột theo khoảng thời gian quan sát.'],
    replay: ['Replay inference', 'Phát lại video gốc cùng bbox và latency đã ghi trên thiết bị.'],
    system: ['System & jobs', 'Runtime của server, tiến độ batch và thư viện kết quả inference.'],
  };
  const placements = {
    operations: { playerModule: 'operationsPlayer', mapSection: 'operationsMap', eventsSection: 'operationsAlerts' },
    map: { mapSection: 'mapPrimary' },
    events: { eventsSection: 'eventsAlerts', analysisFilterModule: 'eventsFilters', referenceEventsModule: 'eventsReference' },
    analytics: { analysisFilterModule: 'analyticsFilters', referenceEventsModule: 'analyticsEvents' },
    replay: { replayPanel: 'replayControlsSlot', playerModule: 'replayPlayer', mapSection: 'replayMap', eventsSection: 'replayAlerts' },
    system: {},
  };
  const modules = ['playerModule', 'mapSection', 'eventsSection', 'replayPanel', 'analysisFilterModule', 'referenceEventsModule'];

  function setView(view, historyMode = 'push') {
    if (!views[view]) view = 'operations';
    state.view = view;
    for (const id of modules) $(placements[view][id] || 'sharedModules').append($(id));
    document.querySelectorAll('[data-view-section]').forEach(section => { section.hidden = section.dataset.viewSection !== view; });
    document.querySelectorAll('[data-view]').forEach(link => {
      const active = link.dataset.view === view;
      link.classList.toggle('active', active);
      if (active) link.setAttribute('aria-current', 'page'); else link.removeAttribute('aria-current');
    });
    $('viewTitle').textContent = views[view][0];
    $('viewDescription').textContent = views[view][1];
    $('frameMetrics').hidden = !['operations', 'map', 'replay'].includes(view);
    document.title = `${views[view][0]} · TrafficIntersect`;
    if (historyMode !== 'none') {
      const url = new URL(location.href);
      url.searchParams.set('view', view);
      if (url.href !== location.href) history[historyMode === 'replace' ? 'replaceState' : 'pushState']({}, '', url);
    }
    if (historyMode === 'push') window.scrollTo({ top: 0, behavior: 'instant' });
  }
  document.querySelectorAll('[data-view]').forEach(link => link.addEventListener('click', event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault(); setView(link.dataset.view);
  }));
  document.querySelectorAll('[data-go]').forEach(button => button.addEventListener('click', () => setView(button.dataset.go)));
  $('replayInferBtn')?.addEventListener('click', () => setView('replay'));
  window.addEventListener('popstate', () => setView(new URLSearchParams(location.search).get('view'), 'none'));

  function notice(message = '') { $('appNotice').textContent = message; $('appNotice').hidden = !message; }
  function setSourceMode(mode) {
    state.source.mode = mode;
    $('sourceState').textContent = ({ idle: 'IDLE', video: 'VIDEO INFERENCE', camera: 'LIVE CAMERA', rtsp: 'LIVE RTSP', replay: 'RECORDED REPLAY', paused: 'PAUSED', ended: 'REPLAY ENDED', error: 'DISCONNECTED' })[mode] || mode.toUpperCase();
  }
  function renderSources() {
    const selected = state.videos.find(v => v.path === $('videoSelect').value);
    state.source.path = selected?.path || '';
    $('selectedSite').textContent = selected?.site || 'LOCAL';
    $('siteSources').replaceChildren();
    const sameSite = state.videos.filter(v => selected?.site && v.site === selected.site);
    for (const video of sameSite) {
      const button = document.createElement('button');
      button.textContent = video.name;
      button.classList.toggle('current', video.path === selected.path);
      button.onclick = () => { $('videoSelect').value = video.path; $('videoSelect').dispatchEvent(new Event('change')); };
      $('siteSources').append(button);
    }
    if (!sameSite.length) $('siteSources').textContent = 'Nguồn này chưa được gắn với nút giao FLUID.';
  }
  function sourceChanged() {
    renderSources(); setSourceMode('idle');
    $('metricContext').textContent = 'Chưa có frame của nguồn mới';
    for (const id of ['kpiFps', 'kpiTotal', 'kpiTracks', 'kpiConflicts', 'msTot', 'msDet', 'msNms', 'msTrk', 'msCnf']) $(id).textContent = '—';
    $('monitorLatency').textContent = '—'; $('monitorLatencyContext').textContent = 'Chờ frame inference';
    for (const id of ['barDet', 'barNms', 'barTrk', 'barCnf']) $(id).style.width = '0%';
    $('kpiConflictCard').classList.remove('alert');
    $('framePosition').textContent = 'Chưa có frame';
    $('frameImg').style.display = 'none'; $('stagePlaceholder').style.display = 'block';
    $('monitorSource').textContent = $('videoSelect').selectedOptions[0]?.textContent || 'Chưa chọn nguồn';
  }
  function onCatalog(data) {
    state.videos = data.videos; state.runtime = data.runtime;
    $('catalogCount').textContent = `${state.videos.length} video`;
    $('siteCount').textContent = `${new Set(state.videos.map(v => v.site).filter(Boolean)).size} nút giao · local catalog`;
    $('systemRuntime').textContent = data.runtime;
    $('systemRuntimeNote').textContent = data.runtime === 'Replay only' ? 'Server phát lại · chưa nạp model. Backend NPU ở thư viện là backend của lượt đã ghi.' : 'Runtime server đã nạp. Trạng thái inference cập nhật khi có frame.';
    $('systemCatalog').textContent = `${state.videos.length} video`;
    $('systemCalibration').textContent = `${state.videos.filter(v => v.calibrated).length} video có hiệu chỉnh mặt đường.`;
    $('connectionDot').className = 'status-dot ready'; $('connectionText').textContent = 'Web server connected';
    renderSources();
  }
  function catalogError(message) {
    $('connectionDot').className = 'status-dot error'; $('connectionText').textContent = 'Server unavailable';
    notice(message);
  }
  function onRecordings(data) {
    state.recordings = data.recordings; state.jobs = data.jobs || [];
    $('systemRecordings').textContent = `${data.recordings.length} lượt đã lưu`;
    const rows = $('recordingRows'); rows.replaceChildren();
    for (const recording of data.recordings) {
      const row = document.createElement('tr');
      const cell = document.createElement('td');
      cell.textContent = recording.source?.split('/').pop() || 'Không rõ nguồn';
      const id = document.createElement('small'); id.className = 'recording-id'; id.textContent = recording.id; cell.append(id); row.append(cell);
      for (const value of [recording.backend || '—', `${(recording.bytes / 1024 / 1024).toFixed(2)} MB`]) { const td = document.createElement('td'); td.textContent = value; row.append(td); }
      const actions = document.createElement('td'), play = document.createElement('button'), download = document.createElement('a');
      play.textContent = 'Replay'; play.disabled = !recording.video_url || !state.videos.some(v => v.path === recording.source);
      play.onclick = () => window.trafficUI.openRecording?.(recording);
      download.href = `/api/recordings/${encodeURIComponent(recording.id)}/download`; download.textContent = 'JSONL ↓';
      actions.append(play, download); row.append(actions); rows.append(row);
    }
    if (!data.recordings.length) { const row = rows.insertRow(), cell = row.insertCell(); cell.colSpan = 4; cell.textContent = 'Chưa có kết quả inference. Mở player đầy đủ để tạo lượt streaming.'; }
    const jobs = $('jobsList'); jobs.replaceChildren();
    const statusLabels = { running: 'Đang chạy', waiting: 'Đang chờ kết nối thiết bị', done: 'Đã xong', failed: 'Có lỗi', stopped: 'Đã dừng' };
    for (const job of state.jobs) {
      const article = document.createElement('article'); article.className = 'job-row';
      const head = document.createElement('div'), title = document.createElement('strong'), status = document.createElement('span');
      title.textContent = job.id;
      const phase = job.phase === 'waiting' ? 'waiting' : job.status;
      status.className = `job-status ${phase}`; status.textContent = statusLabels[phase] || phase;
      head.append(title, status); article.append(head);
      const description = document.createElement('p');
      description.textContent = job.batch ? `${job.completed_videos || 0}/${job.total_videos} video hoàn tất · ${(job.frames_saved || 0).toLocaleString('vi-VN')}/${(job.total_frames || 0).toLocaleString('vi-VN')} frame đã lưu · ${job.source?.split('/').pop() || ''}` : (job.source?.split('/').pop() || job.recording);
      article.append(description);
      if (job.total_frames) { const progress = document.createElement('progress'); progress.max = job.total_frames; progress.value = job.frames_saved || 0; progress.setAttribute('aria-label', 'Tiến độ lưu frame'); article.append(progress); }
      jobs.append(article);
    }
    if (!state.jobs.length) { const p = document.createElement('p'); p.className = 'muted'; p.textContent = 'Chưa có batch hoặc streaming job được đăng ký.'; jobs.append(p); }
  }
  function barRows(id, entries) {
    const container = $(id); container.replaceChildren();
    const sorted = Object.entries(entries).sort((a, b) => b[1] - a[1]);
    const max = Math.max(1, ...sorted.map(([, value]) => value));
    for (const [label, value] of sorted) {
      const row = document.createElement('div'), name = document.createElement('span'), meter = document.createElement('div'), fill = document.createElement('i'), count = document.createElement('strong');
      row.className = 'direction-row'; name.textContent = label; meter.className = 'direction-meter'; fill.style.width = `${value / max * 100}%`; count.textContent = value;
      meter.append(fill); row.append(name, meter, count); container.append(row);
    }
    if (!sorted.length) container.textContent = 'Không có lượt xe trong khoảng này.';
  }
  function onAnalysis(data) {
    if (!data) { $('analysisTurns').replaceChildren(); return; }
    barRows('analysisDirections', data.summary.directions);
    barRows('analysisTurns', Object.fromEntries(Object.entries(data.summary.turns).map(([key, value]) => [({s:'Đi thẳng', l:'Rẽ trái', r:'Rẽ phải', t:'Quay đầu'})[key] || key, value])));
  }
  function onFrame(frame) {
    const recorded = frame.action === 'replay_frame';
    $('monitorSource').textContent = recorded ? (state.videos.find(v => v.path === state.source.path)?.name || frame.recording) : (state.source.mode === 'camera' ? 'Browser Cam' : state.source.mode === 'rtsp' ? 'RTSP camera' : $('videoSelect').selectedOptions[0]?.textContent || 'Video');
    $('metricContext').textContent = `${recorded ? 'RECORDED' : 'INFERENCE'} · ${frame.runtime || state.runtime} · frame #${frame.frame_id}`;
    $('latencyContext').textContent = recorded ? 'Latency gốc đã lưu trên thiết bị' : 'Thời gian xử lý của frame';
    $('framePosition').textContent = `#${frame.frame_id}${frame.timestamp_ms != null ? ' · ' + (frame.timestamp_ms / 1000).toFixed(2) + ' s' : ''}`;
    if (recorded) { state.replay.recording = frame.recording; state.replay.playing = frame.playing; setSourceMode(frame.playing ? 'replay' : 'paused'); }
  }
  const clock = () => { $('workspaceClock').textContent = new Intl.DateTimeFormat('vi-VN', { timeZone: 'Asia/Ho_Chi_Minh', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }).format(new Date()); };
  clock(); setInterval(clock, 1000);
  window.trafficUI = { state, setView, notice, onCatalog, catalogError, onRecordings, onAnalysis, onFrame, sourceChanged, setSourceMode };
  setView(new URLSearchParams(location.search).get('view') || 'operations', 'replace');
})();
