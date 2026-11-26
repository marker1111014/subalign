(() => {
  "use strict";

  const state = {
    capabilities: null,
    media: null,
    siblingSubtitles: [],
    subtitle: null,
    selectedCueIdx: 0,
    playheadMs: 0,
    previewMode: "wav", // "wav" | "mp4"
    clipStartMs: 0,
    clipEndMs: 0,
    directStreamActive: false,
    waveformWindowMs: 16000,
    waveformViewStartMs: 0,
    waveformData: null,
    waveformFetching: false,
    dragScope: "all", // "all" | "from_here" | "single"
    engine: "audio_vad", // "audio_vad" | "reference" | "whisper"
    rafId: null,
    pollTimer: null,
    fsKind: "video",
    fsCurrentPath: "",
    dragCue: null,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function formatMs(ms, showMillis = true) {
    const neg = ms < 0;
    const abs = Math.max(0, Math.round(Math.abs(ms)));
    const h = Math.floor(abs / 3600000);
    const m = Math.floor((abs % 3600000) / 60000);
    const s = Math.floor((abs % 60000) / 1000);
    const rem = abs % 1000;
    const pad2 = (n) => String(n).padStart(2, "0");
    const pad3 = (n) => String(n).padStart(3, "0");
    const base = `${pad2(h)}:${pad2(m)}:${pad2(s)}`;
    return (neg ? "-" : "") + (showMillis ? `${base}.${pad3(rem)}` : base);
  }

  function formatShortMs(ms) {
    const abs = Math.max(0, Math.round(ms));
    const h = Math.floor(abs / 3600000);
    const m = Math.floor((abs % 3600000) / 60000);
    const s = Math.floor((abs % 60000) / 1000);
    const pad2 = (n) => String(n).padStart(2, "0");
    return h > 0 ? `${h}:${pad2(m)}:${pad2(s)}` : `${pad2(m)}:${pad2(s)}`;
  }

  function formatBytes(bytes) {
    if (!bytes) return "";
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
    if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }

  function showToast(msg, type = "info") {
    const container = $("toast-container");
    while (container.children.length >= 2) {
      container.firstElementChild.remove();
    }
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    container.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 3000);
  }

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!resp.ok) {
      let detail = `請求失敗 (${resp.status})`;
      try {
        const j = await resp.json();
        detail = j.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return resp.json();
  }

  // Initialization
  async function init() {
    bindEvents();
    try {
      state.capabilities = await apiJson("/api/capabilities");
      populateFpsPresets();
      updateWhisperCapabilityUI();
    } catch (e) {
      showToast(e.message, "error");
    }
    await refreshFullState();
  }

  function populateFpsPresets() {
    const sel = $("select-fps-preset");
    sel.innerHTML = "";
    const presets = state.capabilities?.fps_presets || [];
    presets.forEach((p) => {
      if (Math.abs(p.scale - 1.0) < 1e-6) return;
      const opt = document.createElement("option");
      opt.value = String(p.scale);
      opt.textContent = p.label;
      sel.appendChild(opt);
    });
  }

  function updateWhisperCapabilityUI() {
    const w = state.capabilities?.whisper;
    const badge = $("whisper-status-text");
    if (!w) return;
    if (w.installed) {
      badge.textContent = `已就緒 (${w.cuda ? "CUDA GPU 加速" : "CPU int8"})`;
      badge.classList.add("ok");
    } else {
      badge.textContent = "未安裝 faster-whisper (可執行 pip install subalign[ai])";
      badge.classList.remove("ok");
    }
  }

  async function refreshFullState() {
    const data = await apiJson("/api/state");
    if (data.media) {
      applyMediaState(data.media, data.sibling_subtitles || []);
    }
    if (data.subtitle && data.subtitle.loaded) {
      applySubtitleState(data.subtitle);
    }
    updateWorkspaceVisibility();
  }

  function applyMediaState(media, siblings) {
    state.media = media;
    state.siblingSubtitles = siblings || [];
    $("pill-video-name").textContent = media.filename;
    $("drop-video").classList.add("loaded");
    const vSum = $("video-loaded-summary");
    vSum.classList.remove("hidden");
    vSum.textContent = `已載入：${media.filename} (${media.width}×${media.height} · ${formatShortMs(media.duration_ms)} · ${media.audio_streams.length} 音軌 · ${media.subtitle_streams.length} 內嵌字幕)`;

    // Populate audio tracks
    const audioSel = $("select-audio-track");
    audioSel.innerHTML = "";
    (media.audio_streams || []).forEach((a) => {
      const opt = document.createElement("option");
      opt.value = String(a.audio_index);
      opt.textContent = `#${a.audio_index} ${a.language || "und"} (${a.codec}${a.title ? " · " + a.title : ""})`;
      audioSel.appendChild(opt);
    });
    if (audioSel.options.length === 0) {
      const opt = document.createElement("option");
      opt.value = "0";
      opt.textContent = "預設音軌";
      audioSel.appendChild(opt);
    }

    // Populate reference subtitle options (embedded tracks + uploaded external)
    refreshReferenceDropdown();

    // Update scrubber range
    const dur = Math.max(1000, media.duration_ms || state.subtitle?.duration_ms || 600000);
    $("timeline-scrubber").max = String(dur);
    $("scrub-end").textContent = formatShortMs(dur);

    // Sibling subtitle suggestions on loader page
    renderSiblingSuggestions();
    state.waveformData = null;
  }

  function refreshReferenceDropdown() {
    const sel = $("select-ref-source");
    const prev = sel.value;
    sel.innerHTML = "";

    const mediaSubs = state.media?.subtitle_streams || [];
    mediaSubs.forEach((s) => {
      if (!s.is_text) return;
      const opt = document.createElement("option");
      opt.value = `embedded:${s.sub_index}`;
      opt.textContent = `內嵌軌道 #${s.sub_index} [${s.language || "und"}] ${s.title || s.codec}`;
      sel.appendChild(opt);
    });

    if (state.subtitle?.reference?.loaded) {
      const opt = document.createElement("option");
      opt.value = "external";
      opt.textContent = `外掛參考：${state.subtitle.reference.source_name} (${state.subtitle.reference.cue_count} 行)`;
      sel.appendChild(opt);
    }

    if (sel.options.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "無內嵌文字字幕（請載入外掛參考字幕）";
      sel.appendChild(opt);
    } else if (prev && [...sel.options].some((o) => o.value === prev)) {
      sel.value = prev;
    }
  }

  function renderSiblingSuggestions() {
    const box = $("sibling-list");
    box.innerHTML = "";
    const textTracks = (state.media?.subtitle_streams || []).filter((s) => s.is_text);
    if (state.siblingSubtitles.length === 0 && textTracks.length === 0) {
      box.classList.add("hidden");
      return;
    }
    box.classList.remove("hidden");
    const title = document.createElement("div");
    title.className = "sibling-title";
    title.textContent = "偵測到同資料夾或影片內嵌字幕，點擊即可快速載入：";
    box.appendChild(title);

    state.siblingSubtitles.slice(0, 5).forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sibling-item";
      btn.innerHTML = `<span>${escapeHtml(item.name)}</span><span class="fs-badge">本機字幕</span>`;
      btn.addEventListener("click", () => openSubtitleByPath(item.path));
      box.appendChild(btn);
    });

    textTracks.forEach((tr) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sibling-item";
      btn.innerHTML = `<span>擷取影片內嵌軌 #${tr.sub_index} (${escapeHtml(tr.language)})</span><span class="fs-badge">${escapeHtml(tr.codec)}</span>`;
      btn.addEventListener("click", () => loadEmbeddedAsTarget(tr.sub_index));
      box.appendChild(btn);
    });
  }

  function applySubtitleState(sub) {
    const prevLoaded = Boolean(state.subtitle?.loaded);
    state.subtitle = sub;

    $("pill-sub-name").textContent = sub.source_name || "已載入字幕";
    $("pill-sub-meta").textContent = `${sub.format.toUpperCase()} · ${sub.encoding}`;
    $("btn-undo").disabled = !sub.can_undo;
    $("btn-redo").disabled = !sub.can_redo;
    $("btn-open-export").disabled = false;

    $("drop-sub").classList.add("loaded");
    const sSum = $("sub-loaded-summary");
    sSum.classList.remove("hidden");
    sSum.textContent = `已載入：${sub.source_name}（偵測編碼：${sub.encoding} · 共 ${sub.cue_count} 行）`;

    if (sub.suggested_save_path) {
      $("export-save-path").value = sub.suggested_save_path;
    }

    if (!state.media && sub.duration_ms > 0) {
      $("timeline-scrubber").max = String(sub.duration_ms);
      $("scrub-end").textContent = formatShortMs(sub.duration_ms);
    }

    if (!prevLoaded && sub.cues.length > 0) {
      const firstDial = sub.cues.findIndex((c) => c.is_dialogue);
      state.selectedCueIdx = firstDial >= 0 ? firstDial : 0;
      const cue = sub.cues[state.selectedCueIdx];
      setPlayhead(cue.start_ms, true);
    }

    refreshReferenceDropdown();
    renderCueList();
    renderAnchors();
    renderDiagnostics();
    updateSubtitleOverlay();
    renderWaveform();
  }

  function updateWorkspaceVisibility() {
    const hasSub = Boolean(state.subtitle?.loaded);
    const hasMedia = Boolean(state.media);
    if (hasSub) {
      $("loader-stage").classList.add("hidden");
      $("studio-workspace").classList.remove("hidden");
      $("loader-footer").classList.add("hidden");
      if (!hasMedia) {
        $("vp-placeholder-title").textContent = "目前僅載入字幕（未載入影片）";
        $("vp-placeholder-sub").textContent = "可隨時點擊上方「影片」按鈕載入電影以啟用自動音訊對齊與試聽";
      } else {
        $("vp-placeholder-title").textContent = "點擊右側任意字幕或按下「播放片段」試聽對齊效果";
        $("vp-placeholder-sub").textContent = `${state.media.filename} · 支援即時波形拖曳微調`;
      }
      resizeWaveformCanvas();
    } else {
      $("loader-stage").classList.remove("hidden");
      $("studio-workspace").classList.add("hidden");
    }
  }

  // Cue list rendering
  function renderCueList() {
    const container = $("cue-list");
    container.innerHTML = "";
    const cues = state.subtitle?.cues || [];
    const q = $("cue-search").value.trim().toLowerCase();
    const filter = $("cue-filter").value;

    const frag = document.createDocumentFragment();
    for (let i = 0; i < cues.length; i++) {
      const c = cues[i];
      if (filter === "dialogue" && !c.is_dialogue) continue;
      if (filter === "shifted" && Math.abs(c.delta_ms) < 50) continue;
      if (q) {
        const hitText = c.text.toLowerCase().includes(q) || String(c.index) === q;
        if (!hitText) continue;
      }

      const row = document.createElement("div");
      row.className = `cue-item${i === state.selectedCueIdx ? " selected" : ""}${!c.is_dialogue ? " non-dialogue" : ""}`;
      row.dataset.idx = String(i);

      const deltaStr = c.delta_ms === 0 ? "±0ms" : `${c.delta_ms > 0 ? "+" : ""}${c.delta_ms}ms`;
      row.innerHTML = `
        <div class="cue-meta-row">
          <div class="cue-idx-time">
            <span>#${c.index}</span>
            <span>${formatMs(c.start_ms)} → ${formatMs(c.end_ms)}</span>
            <span class="cue-delta${c.delta_ms === 0 ? " zero" : ""}">${deltaStr}</span>
          </div>
          <div class="cue-actions">
            <button type="button" class="btn btn-ghost btn-xs cue-play-btn" title="從此行前 1.2 秒試聽">▶</button>
            <button type="button" class="btn btn-ghost btn-xs cue-pin-btn" title="將此行設為錨點">⚓</button>
          </div>
        </div>
        <div class="cue-text">${escapeHtml(c.text)}</div>
      `;

      row.addEventListener("click", (ev) => {
        if (ev.target.closest(".cue-play-btn")) {
          selectCueAndPlay(i);
          return;
        }
        if (ev.target.closest(".cue-pin-btn")) {
          state.selectedCueIdx = i;
          snapSelectedCueToPlayhead();
          return;
        }
        selectCue(i, true);
      });
      frag.appendChild(row);
    }
    container.appendChild(frag);
    $("manual-selected-idx").textContent = String((cues[state.selectedCueIdx]?.index) || 1);
  }

  function selectCue(idx, recenter = true) {
    const cues = state.subtitle?.cues || [];
    if (idx < 0 || idx >= cues.length) return;
    state.selectedCueIdx = idx;
    $("manual-selected-idx").textContent = String(cues[idx].index);

    document.querySelectorAll(".cue-item.selected").forEach((el) => el.classList.remove("selected"));
    const targetEl = document.querySelector(`.cue-item[data-idx="${idx}"]`);
    if (targetEl) {
      targetEl.classList.add("selected");
      targetEl.scrollIntoView({ block: "nearest" });
    }

    if (recenter) {
      setPlayhead(cues[idx].start_ms, true);
    } else {
      renderWaveform();
    }
  }

  async function selectCueAndPlay(idx) {
    selectCue(idx, true);
    const cue = state.subtitle?.cues?.[idx];
    if (!cue) return;
    const preRollMs = Math.max(0, cue.start_ms - 1200);
    await loadAndPlayPreview(preRollMs);
  }

  // Preview playback (WAV fast mode or MP4 video+audio mode)
  function getActiveMediaEl() {
    return state.previewMode === "mp4" ? $("preview-video") : $("preview-audio");
  }

  function stopPlayback() {
    $("preview-video").pause();
    $("preview-audio").pause();
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    $("btn-play-toggle").textContent = "▶ 播放片段";
  }

  async function loadAndPlayPreview(startMs) {
    if (!state.media) {
      showToast("請先載入影片檔案才能試聽預覽", "error");
      return;
    }
    stopPlayback();

    const rate = parseFloat($("select-playback-rate").value || "1");
    const audioIndex = parseInt($("select-audio-track").value || "0", 10);

    // If native browser-playable MP4/WebM & video mode, use range streaming directly!
    if (state.previewMode === "mp4" && state.media.browser_direct_play) {
      const vEl = $("preview-video");
      $("viewport-placeholder").classList.add("hidden");
      vEl.classList.remove("hidden");
      if (!state.directStreamActive) {
        vEl.src = "/api/media/stream";
        state.directStreamActive = true;
      }
      state.clipStartMs = 0;
      state.clipEndMs = state.media.duration_ms || 99999999;
      vEl.currentTime = startMs / 1000.0;
      vEl.playbackRate = rate;
      await vEl.play().catch(() => {});
      startPlayheadLoop();
      return;
    }

    state.directStreamActive = false;
    const endpoint = state.previewMode === "mp4" ? "/api/preview/mp4" : "/api/preview/wav";
    const durMs = state.previewMode === "mp4" ? 9000 : 12000;
    const url = `${endpoint}?start_ms=${Math.max(0, Math.round(startMs))}&duration_ms=${durMs}&audio_index=${audioIndex}`;

    try {
      $("btn-play-toggle").textContent = "載入中…";
      const resp = await fetch(url);
      if (!resp.ok) throw new Error("無法產生預覽片段");
      const actualStart = parseInt(resp.headers.get("X-Clip-Start-Ms") || String(startMs), 10);
      const blob = await resp.blob();
      const objUrl = URL.createObjectURL(blob);

      state.clipStartMs = actualStart;
      state.clipEndMs = actualStart + durMs;

      const el = getActiveMediaEl();
      if (el.dataset.objUrl) URL.revokeObjectURL(el.dataset.objUrl);
      el.dataset.objUrl = objUrl;
      el.src = objUrl;
      el.playbackRate = rate;

      if (state.previewMode === "mp4" && blob.type.startsWith("video/")) {
        $("viewport-placeholder").classList.add("hidden");
        $("preview-video").classList.remove("hidden");
      } else {
        $("viewport-placeholder").classList.remove("hidden");
      }

      await el.play();
      $("btn-play-toggle").textContent = "⏸ 暫停";
      startPlayheadLoop();
    } catch (e) {
      $("btn-play-toggle").textContent = "▶ 播放片段";
      if (e.name !== "AbortError") {
        showToast(e.message, "error");
      }
    }
  }

  function startPlayheadLoop() {
    if (state.rafId) cancelAnimationFrame(state.rafId);
    const tick = () => {
      const el = getActiveMediaEl();
      if (el.paused || el.ended) {
        $("btn-play-toggle").textContent = "▶ 播放片段";
        state.rafId = null;
        return;
      }
      const nowMs = state.clipStartMs + el.currentTime * 1000.0;
      setPlayhead(nowMs, false);
      state.rafId = requestAnimationFrame(tick);
    };
    state.rafId = requestAnimationFrame(tick);
  }

  function setPlayhead(ms, centerWaveform = true) {
    state.playheadMs = Math.max(0, Math.round(ms));
    $("playhead-readout").textContent = formatMs(state.playheadMs);
    $("timeline-scrubber").value = String(state.playheadMs);
    updateSubtitleOverlay();

    const win = state.waveformWindowMs;
    if (centerWaveform) {
      state.waveformViewStartMs = Math.max(0, state.playheadMs - Math.round(win * 0.35));
      fetchWaveformWindow();
    } else if (
      state.playheadMs < state.waveformViewStartMs ||
      state.playheadMs > state.waveformViewStartMs + win - 800
    ) {
      state.waveformViewStartMs = Math.max(0, state.playheadMs - Math.round(win * 0.25));
      fetchWaveformWindow();
    } else {
      renderWaveform();
    }
  }

  function updateSubtitleOverlay() {
    const overlay = $("subtitle-overlay");
    const cues = state.subtitle?.cues || [];
    const t = state.playheadMs;
    const active = cues.filter((c) => c.start_ms <= t && t <= c.end_ms);
    overlay.textContent = active.map((c) => c.text).join("\n");
  }

  // Waveform fetching & HiDPI Canvas rendering
  let wfDebounceTimer = null;
  function fetchWaveformWindow() {
    if (!state.media) {
      renderWaveform();
      return;
    }
    if (wfDebounceTimer) clearTimeout(wfDebounceTimer);
    wfDebounceTimer = setTimeout(async () => {
      const startMs = Math.max(0, Math.round(state.waveformViewStartMs));
      const endMs = startMs + state.waveformWindowMs;
      const canvas = $("waveform-canvas");
      const widthPx = Math.max(120, Math.min(1400, canvas.clientWidth || 700));
      const audioIndex = parseInt($("select-audio-track").value || "0", 10);
      try {
        const data = await apiJson(
          `/api/waveform?start_ms=${startMs}&end_ms=${endMs}&width_px=${widthPx}&audio_index=${audioIndex}`
        );
        state.waveformData = data;
        renderWaveform();
      } catch (_) {}
    }, 35);
  }

  function resizeWaveformCanvas() {
    const wrap = $("waveform-wrap");
    const canvas = $("waveform-canvas");
    if (!wrap || !canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(200, wrap.clientWidth);
    const h = Math.max(140, wrap.clientHeight);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    renderWaveform();
  }

  function renderWaveform() {
    const canvas = $("waveform-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.width / dpr;
    const h = canvas.height / dpr;
    if (w <= 0 || h <= 0) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const viewStart = state.waveformViewStartMs;
    const viewSpan = state.waveformWindowMs;
    const viewEnd = viewStart + viewSpan;
    const msToX = (ms) => ((ms - viewStart) / viewSpan) * w;

    // 1. Time ruler
    const rulerH = 22;
    ctx.fillStyle = "#14171c";
    ctx.fillRect(0, 0, w, rulerH);
    ctx.strokeStyle = "#282e37";
    ctx.beginPath();
    ctx.moveTo(0, rulerH);
    ctx.lineTo(w, rulerH);
    ctx.stroke();

    const stepMs = viewSpan <= 10000 ? 1000 : viewSpan <= 25000 ? 2000 : 5000;
    const firstTick = Math.ceil(viewStart / stepMs) * stepMs;
    ctx.font = '11px "JetBrains Mono", monospace';
    ctx.fillStyle = "#818a98";
    for (let t = firstTick; t <= viewEnd; t += stepMs) {
      const x = msToX(t);
      ctx.strokeStyle = "#2b313c";
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h - 52);
      ctx.stroke();
      ctx.fillText(formatShortMs(t), x + 4, 15);
    }

    // 2. Audio waveform + VAD speech activity strip
    const waveTop = rulerH + 4;
    const laneTop = h - 50;
    const waveMid = (waveTop + laneTop) * 0.5;
    const waveAmp = Math.max(16, (laneTop - waveTop) * 0.45);

    const wf = state.waveformData;
    if (wf && wf.maxs && wf.maxs.length > 0 && Math.abs(wf.start_ms - viewStart) < viewSpan) {
      const n = wf.maxs.length;
      const wfSpan = Math.max(1, wf.end_ms - wf.start_ms);
      // Speech detection ribbon
      for (let i = 0; i < n; i++) {
        const sp = wf.speech?.[i] || 0;
        if (sp > 0.25) {
          const x = msToX(wf.start_ms + (i / n) * wfSpan);
          const bw = Math.max(1.5, (wfSpan / n / viewSpan) * w);
          ctx.fillStyle = `rgba(53, 166, 151, ${Math.min(0.65, sp * 0.65)})`;
          ctx.fillRect(x, laneTop - 5, bw, 4);
        }
      }
      // Amplitude bars
      ctx.fillStyle = "#5c687a";
      for (let i = 0; i < n; i++) {
        const x = msToX(wf.start_ms + (i / n) * wfSpan);
        if (x < -2 || x > w + 2) continue;
        const yMax = waveMid - wf.maxs[i] * waveAmp;
        const yMin = waveMid - wf.mins[i] * waveAmp;
        const barH = Math.max(1, yMin - yMax);
        const bw = Math.max(1, (wfSpan / n / viewSpan) * w - 0.3);
        ctx.fillRect(x, yMax, bw, barH);
      }
    } else {
      ctx.fillStyle = "#4c5462";
      ctx.font = '12px "Noto Sans TC", sans-serif';
      ctx.fillText(state.media ? "載入波形中…" : "載入影片後顯示音訊波形", 16, waveMid);
    }

    // Center axis line
    ctx.strokeStyle = "rgba(255,255,255,0.05)";
    ctx.beginPath();
    ctx.moveTo(0, waveMid);
    ctx.lineTo(w, waveMid);
    ctx.stroke();

    // 3. Subtitle Cue Lane
    ctx.fillStyle = "#13161b";
    ctx.fillRect(0, laneTop, w, h - laneTop);
    ctx.strokeStyle = "#282e37";
    ctx.beginPath();
    ctx.moveTo(0, laneTop);
    ctx.lineTo(w, laneTop);
    ctx.stroke();

    const cues = state.subtitle?.cues || [];
    const blockY = laneTop + 7;
    const blockH = h - laneTop - 14;

    for (let i = 0; i < cues.length; i++) {
      const c = cues[i];
      // Draw ghost original cue outline if shifted
      if (Math.abs(c.delta_ms) >= 30 && c.orig_end_ms >= viewStart && c.orig_start_ms <= viewEnd) {
        const gx0 = msToX(c.orig_start_ms);
        const gx1 = msToX(c.orig_end_ms);
        ctx.save();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "rgba(255,255,255,0.22)";
        ctx.strokeRect(gx0, blockY, Math.max(3, gx1 - gx0), blockH);
        ctx.restore();
      }

      if (c.end_ms < viewStart || c.start_ms > viewEnd) continue;
      let sMs = c.start_ms;
      let eMs = c.end_ms;
      if (state.dragCue && state.dragCue.applyPreview) {
        if (
          state.dragScope === "all" ||
          (state.dragScope === "from_here" && i >= state.dragCue.cueIdx) ||
          (state.dragScope === "single" && i === state.dragCue.cueIdx)
        ) {
          sMs = Math.max(0, sMs + state.dragCue.deltaMs);
          eMs = Math.max(sMs + 50, eMs + state.dragCue.deltaMs);
        }
      }

      const x0 = msToX(sMs);
      const x1 = msToX(eMs);
      const bw = Math.max(5, x1 - x0);
      const isSelected = i === state.selectedCueIdx;

      ctx.fillStyle = isSelected ? "rgba(224, 163, 59, 0.28)" : "rgba(53, 166, 151, 0.22)";
      ctx.fillRect(x0, blockY, bw, blockH);
      ctx.strokeStyle = isSelected ? "#e0a33b" : "#35a697";
      ctx.lineWidth = isSelected ? 1.5 : 1;
      ctx.strokeRect(x0, blockY, bw, blockH);
      ctx.lineWidth = 1;

      if (bw > 28) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(x0 + 4, blockY, bw - 8, blockH);
        ctx.clip();
        ctx.fillStyle = "#eceff4";
        ctx.font = '11.5px "Noto Sans TC", sans-serif';
        ctx.fillText(c.text.replace(/\n/g, " "), x0 + 6, blockY + blockH * 0.62);
        ctx.restore();
      }
    }

    // 4. Playhead Cursor
    const px = msToX(state.playheadMs);
    if (px >= 0 && px <= w) {
      ctx.strokeStyle = "#e0a33b";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();
      ctx.fillStyle = "#e0a33b";
      ctx.beginPath();
      ctx.moveTo(px - 5, 0);
      ctx.lineTo(px + 5, 0);
      ctx.lineTo(px, 8);
      ctx.closePath();
      ctx.fill();
      ctx.lineWidth = 1;
    }

    ctx.restore();
  }

  // Anchors & Diagnostics rendering
  function renderAnchors() {
    const list = $("anchor-list");
    list.innerHTML = "";
    const anchors = state.subtitle?.anchors || [];
    const mode = state.subtitle?.anchor_mode || "linear_fit";
    document.querySelectorAll('input[name="anchor-mode"]').forEach((r) => {
      r.checked = r.value === mode;
    });

    if (anchors.length === 0) {
      list.innerHTML = '<div class="empty-note">尚未設定錨點。選取任意字幕並試聽後，點擊「對齊播放位置設為錨點」。</div>';
      return;
    }

    anchors.forEach((a, idx) => {
      const row = document.createElement("div");
      row.className = "anchor-row";
      const diff = a.target_ms - a.orig_ms;
      row.innerHTML = `
        <div class="anchor-top">
          <span>${escapeHtml(a.label || `錨點 #${idx + 1}`)}</span>
          <span class="mono">${formatMs(a.orig_ms)} → ${formatMs(a.target_ms)} (${diff >= 0 ? "+" : ""}${diff}ms)</span>
          <button type="button" class="btn btn-ghost btn-xs anchor-del-btn" data-aidx="${idx}">移除</button>
        </div>
      `;
      row.querySelector(".anchor-del-btn").addEventListener("click", async () => {
        const next = anchors.filter((_, j) => j !== idx);
        await submitAnchors(next);
      });
      list.appendChild(row);
    });
  }

  function renderDiagnostics() {
    const box = $("diag-summary-box");
    const kv = $("hygiene-kv");
    const segList = $("segment-list");
    const sub = state.subtitle;
    if (!sub) return;

    const al = sub.alignment;
    if (!al) {
      box.innerHTML = '<h3>校準診斷報告</h3><div class="diag-empty">執行自動對齊或手動錨點校準後，此處會顯示準確度指標、偵測到的 FPS 比例與分段剪輯資訊。</div>';
    } else {
      const warns = (al.warnings || []).map((w) => `<div class="diag-warn">⚠ ${escapeHtml(w)}</div>`).join("");
      box.innerHTML = `
        <h3>校準診斷報告</h3>
        <div class="diag-card">
          <div class="diag-summary">${escapeHtml(al.summary)}</div>
          <div class="kv-grid">
            <div class="kv-card"><div class="kv-k">信心度</div><div class="kv-v">${al.confidence.toFixed(1)}%</div></div>
            <div class="kv-card"><div class="kv-k">語音重疊 F1</div><div class="kv-v">${al.speech_overlap_f1.toFixed(1)}%</div></div>
            <div class="kv-card"><div class="kv-k">起始偏移</div><div class="kv-v">${al.offset_ms >= 0 ? "+" : ""}${Math.round(al.offset_ms)} ms</div></div>
            <div class="kv-card"><div class="kv-k">偵測倍速</div><div class="kv-v">${al.scale.toFixed(6)}x</div></div>
          </div>
          ${warns}
        </div>
      `;
    }

    const hyg = sub.hygiene || {};
    kv.innerHTML = `
      <div class="kv-card"><div class="kv-k">偵測編碼</div><div class="kv-v">${escapeHtml(sub.encoding)}</div></div>
      <div class="kv-card"><div class="kv-k">對話 / 總行數</div><div class="kv-v">${sub.dialogue_count} / ${sub.cue_count}</div></div>
      <div class="kv-card"><div class="kv-k">時間重疊行</div><div class="kv-v">${hyg.overlaps ?? 0}</div></div>
      <div class="kv-card"><div class="kv-k">過短行 (&lt;150ms)</div><div class="kv-v">${hyg.short_cues ?? 0}</div></div>
    `;

    segList.innerHTML = "";
    const segs = al?.segments || [];
    if (segs.length === 0) {
      segList.innerHTML = '<div class="empty-note">目前尚未產生分段列表。</div>';
    } else {
      segs.forEach((seg, idx) => {
        const row = document.createElement("div");
        row.className = "segment-row";
        row.innerHTML = `
          <div class="segment-top">
            <strong>${escapeHtml(seg.label || `片段 ${idx + 1}`)}</strong>
            <span class="mono">#${seg.start_cue_idx + 1}–#${seg.end_cue_idx} (${seg.cue_count} 行)</span>
            <button type="button" class="btn btn-ghost btn-xs seg-jump-btn">跳至開頭</button>
          </div>
          <div class="custom-shift-row">
            <input type="number" class="input-sm seg-off-input" value="${Math.round(seg.offset_ms)}" step="50" />
            <button type="button" class="btn btn-secondary btn-sm seg-apply-btn">套用此段偏移 (ms)</button>
          </div>
        `;
        row.querySelector(".seg-jump-btn").addEventListener("click", () => {
          selectCue(seg.start_cue_idx, true);
        });
        row.querySelector(".seg-apply-btn").addEventListener("click", async () => {
          const newVal = parseFloat(row.querySelector(".seg-off-input").value || "0");
          const updated = segs.map((s, j) => ({
            start_cue_idx: s.start_cue_idx,
            end_cue_idx: s.end_cue_idx,
            scale: s.scale,
            offset_ms: j === idx ? newVal : s.offset_ms,
            label: s.label,
          }));
          try {
            const subData = await apiJson("/api/edit/segments", {
              method: "POST",
              body: JSON.stringify({ segments: updated }),
            });
            applySubtitleState(subData);
            showToast(`已更新 ${seg.label} 偏移為 ${newVal} ms`, "success");
          } catch (e) {
            showToast(e.message, "error");
          }
        });
        segList.appendChild(row);
      });
    }
  }

  // Actions
  async function openMediaByPath(path) {
    try {
      const data = await apiJson("/api/media/open", {
        method: "POST",
        body: JSON.stringify({ path }),
      });
      applyMediaState(data.media, data.sibling_subtitles || []);
      updateWorkspaceVisibility();
      fetchWaveformWindow();
      showToast(`已載入影片：${data.media.filename}`, "success");
    } catch (e) {
      showToast(e.message, "error");
    }
  }

  async function openSubtitleByPath(path) {
    try {
      const sub = await apiJson("/api/subtitle/open", {
        method: "POST",
        body: JSON.stringify({ path }),
      });
      applySubtitleState(sub);
      updateWorkspaceVisibility();
      showToast(`已載入字幕：${sub.source_name} (${sub.encoding})`, "success");
    } catch (e) {
      showToast(e.message, "error");
    }
  }

  async function uploadSubtitleFile(file) {
    const fd = new FormData();
    fd.append("file", file);
    try {
      const resp = await fetch("/api/subtitle/upload", { method: "POST", body: fd });
      if (!resp.ok) throw new Error((await resp.json()).detail || "字幕讀取失敗");
      const sub = await resp.json();
      applySubtitleState(sub);
      updateWorkspaceVisibility();
      showToast(`已載入字幕：${sub.source_name} (${sub.encoding})`, "success");
    } catch (e) {
      showToast(e.message, "error");
    }
  }

  async function uploadMediaFile(file) {
    if (file.size > 700 * 1024 * 1024) {
      showToast("影片大於 700MB，建議改用「瀏覽本機影片」零複製秒開！正在背景上傳…", "info");
    } else {
      showToast(`正在載入影片 ${file.name}…`, "info");
    }
    const fd = new FormData();
    fd.append("file", file);
    try {
      const resp = await fetch("/api/media/upload", { method: "POST", body: fd });
      if (!resp.ok) throw new Error((await resp.json()).detail || "影片讀取失敗");
      const data = await resp.json();
      applyMediaState(data.media, []);
      updateWorkspaceVisibility();
      fetchWaveformWindow();
      showToast(`已載入影片：${data.media.filename}`, "success");
    } catch (e) {
      showToast(e.message, "error");
    }
  }

  async function loadEmbeddedAsTarget(subIdx) {
    try {
      const sub = await apiJson("/api/subtitle/load-embedded", {
        method: "POST",
        body: JSON.stringify({ sub_index: subIdx, role: "target" }),
      });
      applySubtitleState(sub);
      updateWorkspaceVisibility();
      showToast(`已擷取內嵌字幕軌道 #${subIdx}`, "success");
    } catch (e) {
      showToast(e.message, "error");
    }
  }

  async function startAlignment() {
    if (!state.subtitle?.loaded) return;
    const engine = state.engine;
    const audioIndex = parseInt($("select-audio-track").value || "0", 10);

    let refSubIndex = null;
    if (engine === "reference") {
      const refVal = $("select-ref-source").value;
      if (refVal.startsWith("embedded:")) {
        refSubIndex = parseInt(refVal.split(":")[1], 10);
      } else if (refVal !== "external") {
        showToast("請先選擇影片內嵌軌道或載入外掛參考字幕", "error");
        return;
      }
    }

    const payload = {
      engine,
      audio_index: audioIndex,
      ref_sub_index: refSubIndex,
      detect_fps: engine === "reference" ? $("chk-ref-fps").checked : $("chk-detect-fps").checked,
      detect_cuts: engine === "reference" ? $("chk-ref-cuts").checked : $("chk-detect-cuts").checked,
      whisper_model: $("select-whisper-model").value,
      whisper_scan: $("select-whisper-scan").value,
      whisper_lang: $("select-whisper-lang").value,
    };

    try {
      $("btn-run-align").disabled = true;
      $("btn-run-align-text").textContent = "校準中…";
      $("align-progress-wrap").classList.remove("hidden");
      $("align-progress-fill").style.width = "4%";
      $("align-progress-label").textContent = "啟動對齊引擎…";

      await apiJson("/api/align/start", {
        method: "POST",
        body: JSON.stringify(payload),
      });

      if (state.pollTimer) clearInterval(state.pollTimer);
      state.pollTimer = setInterval(pollAlignStatus, 220);
    } catch (e) {
      $("btn-run-align").disabled = false;
      $("btn-run-align-text").textContent = "一鍵智慧對齊";
      $("align-progress-wrap").classList.add("hidden");
      showToast(e.message, "error");
    }
  }

  async function pollAlignStatus() {
    try {
      const data = await apiJson("/api/align/status");
      const job = data.job || {};
      $("align-progress-fill").style.width = `${Math.max(4, job.progress || 0)}%`;
      $("align-progress-label").textContent = job.message || "處理中…";

      if (!job.running) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        $("btn-run-align").disabled = false;
        $("btn-run-align-text").textContent = "一鍵智慧對齊";

        if (job.error) {
          showToast(job.error, "error");
          return;
        }
        if (data.subtitle) {
          applySubtitleState(data.subtitle);
          const cue = data.subtitle.cues?.[state.selectedCueIdx];
          if (cue) setPlayhead(cue.start_ms, true);
          showToast(job.result?.summary || "智慧對齊完成！", "success");
        }
        setTimeout(() => {
          $("align-progress-wrap").classList.add("hidden");
        }, 900);
      }
    } catch (e) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      $("btn-run-align").disabled = false;
      $("btn-run-align-text").textContent = "一鍵智慧對齊";
    }
  }

  async function nudgeSubtitles(deltaMs, scopeOverride = null) {
    if (!state.subtitle?.loaded) return;
    const scope =
      scopeOverride ||
      document.querySelector('input[name="manual-scope"]:checked')?.value ||
      "all";
    const startIdx = scope === "from_here" ? state.selectedCueIdx : 0;
    try {
      const sub = await apiJson("/api/edit/nudge", {
        method: "POST",
        body: JSON.stringify({ delta_ms: Math.round(deltaMs), start_cue_idx: startIdx }),
      });
      applySubtitleState(sub);
    } catch (e) {
      showToast(e.message, "error");
    }
  }

  async function snapSelectedCueToPlayhead() {
    const cues = state.subtitle?.cues || [];
    const cue = cues[state.selectedCueIdx];
    if (!cue) return;
    const existing = [...(state.subtitle.anchors || [])].filter((a) => a.cue_index !== cue.index);
    existing.push({
      orig_ms: cue.orig_start_ms,
      target_ms: state.playheadMs,
      cue_index: cue.index,
      label: `錨點 #${cue.index}`,
    });
    await submitAnchors(existing);
    showToast(`已將第 #${cue.index} 句錨定於 ${formatMs(state.playheadMs)}`, "success");
  }

  async function submitAnchors(anchors) {
    const mode = document.querySelector('input[name="anchor-mode"]:checked')?.value || "linear_fit";
    try {
      const sub = await apiJson("/api/edit/anchors", {
        method: "POST",
        body: JSON.stringify({ anchors, mode }),
      });
      applySubtitleState(sub);
    } catch (e) {
      showToast(e.message, "error");
    }
  }

  // Native Dialog or Built-in File Browser
  async function pickFile(kind) {
    try {
      const res = await apiJson("/api/dialog/pick", {
        method: "POST",
        body: JSON.stringify({ kind }),
      });
      if (res.supported) {
        if (res.path) {
          if (kind === "video") await openMediaByPath(res.path);
          else if (kind === "subtitle") await openSubtitleByPath(res.path);
          else $("export-save-path").value = res.path;
        }
        return;
      }
    } catch (_) {}
    openFsModal(kind === "save" ? "subtitle" : kind);
  }

  async function openFsModal(kind) {
    state.fsKind = kind;
    $("fs-modal-title").textContent = kind === "video" ? "瀏覽本機影片檔案" : "瀏覽本機字幕檔案";
    $("modal-fs").classList.remove("hidden");

    const rootsData = await apiJson("/api/fs/roots");
    const rootsBox = $("fs-roots");
    rootsBox.innerHTML = "";
    (rootsData.roots || []).forEach((r) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "fs-root-btn";
      btn.textContent = r.label;
      btn.addEventListener("click", () => listFsDir(r.path));
      rootsBox.appendChild(btn);
    });

    const startDir = state.fsCurrentPath || rootsData.cwd;
    await listFsDir(startDir);
  }

  async function listFsDir(path) {
    try {
      const data = await apiJson(`/api/fs/list?path=${encodeURIComponent(path)}&filter_kind=${state.fsKind}`);
      state.fsCurrentPath = data.path;
      $("fs-current-path").value = data.path;
      $("btn-fs-up").disabled = !data.parent;
      $("btn-fs-up").dataset.parent = data.parent || "";

      const list = $("fs-entries");
      list.innerHTML = "";
      (data.dirs || []).forEach((d) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "fs-entry";
        btn.innerHTML = `<span class="fs-entry-name">📁 ${escapeHtml(d.name)}</span><span class="fs-badge">資料夾</span>`;
        btn.addEventListener("click", () => listFsDir(d.path));
        list.appendChild(btn);
      });
      (data.files || []).forEach((f) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "fs-entry";
        const icon = f.kind === "video" ? "🎬" : "📝";
        btn.innerHTML = `<span class="fs-entry-name">${icon} ${escapeHtml(f.name)}</span><span class="fs-badge">${formatBytes(f.size_bytes)}</span>`;
        btn.addEventListener("click", async () => {
          $("modal-fs").classList.add("hidden");
          if (state.fsKind === "video") await openMediaByPath(f.path);
          else await openSubtitleByPath(f.path);
        });
        list.appendChild(btn);
      });
      if (data.dirs.length === 0 && data.files.length === 0) {
        list.innerHTML = '<div class="empty-note" style="padding:16px">此資料夾沒有符合的檔案。</div>';
      }
    } catch (e) {
      showToast(e.message, "error");
    }
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Event Bindings
  function bindEvents() {
    window.addEventListener("resize", resizeWaveformCanvas);

    // Loader & topbar file buttons
    $("btn-browse-video").addEventListener("click", () => openFsModal("video"));
    $("btn-os-video").addEventListener("click", () => pickFile("video"));
    $("btn-browse-sub").addEventListener("click", () => openFsModal("subtitle"));
    $("btn-os-sub").addEventListener("click", () => pickFile("subtitle"));
    $("btn-pill-video").addEventListener("click", () => openFsModal("video"));
    $("btn-pill-sub").addEventListener("click", () => openFsModal("subtitle"));
    $("btn-enter-studio").addEventListener("click", updateWorkspaceVisibility);

    $("input-sub-file").addEventListener("change", (e) => {
      if (e.target.files?.[0]) uploadSubtitleFile(e.target.files[0]);
    });
    $("input-video-file").addEventListener("change", (e) => {
      if (e.target.files?.[0]) uploadMediaFile(e.target.files[0]);
    });

    // Drag & Drop Zones
    const setupDrop = (el, onFile) => {
      el.addEventListener("dragover", (e) => {
        e.preventDefault();
        el.classList.add("drag-over");
      });
      el.addEventListener("dragleave", () => el.classList.remove("drag-over"));
      el.addEventListener("drop", (e) => {
        e.preventDefault();
        el.classList.remove("drag-over");
        const f = e.dataTransfer?.files?.[0];
        if (f) onFile(f);
      });
    };
    setupDrop($("drop-video"), uploadMediaFile);
    setupDrop($("drop-sub"), uploadSubtitleFile);

    // Global drag-and-drop convenience in workspace too
    document.body.addEventListener("dragover", (e) => e.preventDefault());
    document.body.addEventListener("drop", (e) => {
      if (e.target.closest("#drop-video") || e.target.closest("#drop-sub")) return;
      e.preventDefault();
      const f = e.dataTransfer?.files?.[0];
      if (!f) return;
      const lower = f.name.toLowerCase();
      if (/\.(srt|ass|ssa|vtt)$/.test(lower)) uploadSubtitleFile(f);
      else if (/\.(mkv|mp4|avi|mov|wmv|ts|m2ts|webm|flv|m4v)$/.test(lower)) uploadMediaFile(f);
    });

    // Engine tabs
    document.querySelectorAll("[data-engine]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.engine = btn.dataset.engine;
        document.querySelectorAll("[data-engine]").forEach((b) => b.classList.toggle("active", b === btn));
        ["audio_vad", "reference", "whisper"].forEach((k) => {
          $(`opts-${k}`).classList.toggle("hidden", k !== state.engine);
        });
      });
    });

    $("btn-run-align").addEventListener("click", startAlignment);

    $("btn-upload-ref").addEventListener("click", () => $("input-ref-file").click());
    $("input-ref-file").addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      const fd = new FormData();
      fd.append("file", f);
      try {
        const resp = await fetch("/api/subtitle/reference-upload", { method: "POST", body: fd });
        if (!resp.ok) throw new Error("無法讀取參考字幕");
        const sub = await resp.json();
        applySubtitleState(sub);
        $("select-ref-source").value = "external";
        showToast(`已載入參考字幕：${f.name}`, "success");
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    // Preview transport
    $("btn-play-toggle").addEventListener("click", () => {
      const el = getActiveMediaEl();
      if (!el.paused && el.src) {
        stopPlayback();
      } else {
        loadAndPlayPreview(Math.max(0, state.playheadMs - 800));
      }
    });

    $("btn-jump-prev").addEventListener("click", () => selectCueAndPlay(Math.max(0, state.selectedCueIdx - 1)));
    $("btn-jump-next").addEventListener("click", () => {
      const maxIdx = Math.max(0, (state.subtitle?.cues?.length || 1) - 1);
      selectCueAndPlay(Math.min(maxIdx, state.selectedCueIdx + 1));
    });

    document.querySelectorAll("[data-preview]").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopPlayback();
        state.previewMode = btn.dataset.preview;
        document.querySelectorAll("[data-preview]").forEach((b) => b.classList.toggle("active", b === btn));
      });
    });

    $("select-playback-rate").addEventListener("change", () => {
      const r = parseFloat($("select-playback-rate").value || "1");
      $("preview-video").playbackRate = r;
      $("preview-audio").playbackRate = r;
    });

    $("btn-snap-anchor").addEventListener("click", snapSelectedCueToPlayhead);

    // Waveform toolbar & interactive canvas
    document.querySelectorAll("#drag-scope-group [data-scope]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.dragScope = btn.dataset.scope;
        document.querySelectorAll("#drag-scope-group [data-scope]").forEach((b) => b.classList.toggle("active", b === btn));
      });
    });

    $("waveform-zoom").addEventListener("input", (e) => {
      state.waveformWindowMs = parseInt(e.target.value, 10);
      setPlayhead(state.playheadMs, true);
    });

    $("btn-nudge-left").addEventListener("click", () => nudgeSubtitles(-100, "all"));
    $("btn-nudge-right").addEventListener("click", () => nudgeSubtitles(100, "all"));

    $("timeline-scrubber").addEventListener("input", (e) => {
      setPlayhead(parseInt(e.target.value, 10), true);
    });

    // Canvas mouse drag & click
    const canvas = $("waveform-canvas");
    canvas.addEventListener("mousedown", (ev) => {
      const rect = canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      const h = rect.height;
      const clickMs = state.waveformViewStartMs + (x / rect.width) * state.waveformWindowMs;

      if (y >= h - 50) {
        const cues = state.subtitle?.cues || [];
        const hitIdx = cues.findIndex((c) => clickMs >= c.start_ms - 80 && clickMs <= c.end_ms + 80);
        if (hitIdx >= 0) {
          state.selectedCueIdx = hitIdx;
          state.dragCue = {
            cueIdx: hitIdx,
            startX: x,
            deltaMs: 0,
            applyPreview: true,
          };
          renderCueList();
          renderWaveform();
          return;
        }
      }
      setPlayhead(clickMs, false);
    });

    window.addEventListener("mousemove", (ev) => {
      if (!state.dragCue) return;
      const rect = canvas.getBoundingClientRect();
      const dx = ev.clientX - rect.left - state.dragCue.startX;
      state.dragCue.deltaMs = Math.round((dx / Math.max(1, rect.width)) * state.waveformWindowMs);
      renderWaveform();
    });

    window.addEventListener("mouseup", async () => {
      if (!state.dragCue) return;
      const drag = state.dragCue;
      state.dragCue = null;
      if (Math.abs(drag.deltaMs) < 15) {
        renderWaveform();
        return;
      }
      const cue = state.subtitle?.cues?.[drag.cueIdx];
      if (!cue) return;
      const newS = Math.max(0, cue.start_ms + drag.deltaMs);
      const newE = Math.max(newS + 50, cue.end_ms + drag.deltaMs);
      try {
        const sub = await apiJson("/api/edit/cue", {
          method: "POST",
          body: JSON.stringify({
            index: cue.index,
            start_ms: newS,
            end_ms: newE,
            scope: state.dragScope,
          }),
        });
        applySubtitleState(sub);
      } catch (e) {
        showToast(e.message, "error");
        renderWaveform();
      }
    });

    canvas.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      if (ev.ctrlKey) {
        const nextZoom = Math.max(6000, Math.min(45000, state.waveformWindowMs + (ev.deltaY > 0 ? 2000 : -2000)));
        state.waveformWindowMs = nextZoom;
        $("waveform-zoom").value = String(nextZoom);
        setPlayhead(state.playheadMs, true);
      } else {
        const shift = Math.round((ev.deltaY > 0 ? 1 : -1) * state.waveformWindowMs * 0.2);
        state.waveformViewStartMs = Math.max(0, state.waveformViewStartMs + shift);
        fetchWaveformWindow();
      }
    });

    // Inspector Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const t = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        ["cues", "manual", "diagnostics"].forEach((k) => {
          $(`tab-${k}`).classList.toggle("hidden", k !== t);
        });
      });
    });

    $("cue-search").addEventListener("input", renderCueList);
    $("cue-filter").addEventListener("change", renderCueList);

    // Manual nudge & FPS controls
    document.querySelectorAll(".nudge-btn").forEach((btn) => {
      btn.addEventListener("click", () => nudgeSubtitles(parseInt(btn.dataset.ms, 10)));
    });

    $("btn-apply-custom-ms").addEventListener("click", () => {
      const v = parseInt($("input-custom-ms").value || "0", 10);
      if (!Number.isNaN(v) && v !== 0) nudgeSubtitles(v);
    });

    $("btn-apply-fps").addEventListener("click", async () => {
      const scale = parseFloat($("select-fps-preset").value || "1");
      try {
        const sub = await apiJson("/api/edit/affine", {
          method: "POST",
          body: JSON.stringify({ scale, offset_ms: 0, from_original: false }),
        });
        applySubtitleState(sub);
        showToast(`已套用速度倍率 ${scale.toFixed(6)}x`, "success");
      } catch (e) {
        showToast(e.message, "error");
      }
    });

    document.querySelectorAll('input[name="anchor-mode"]').forEach((r) => {
      r.addEventListener("change", () => {
        const anchors = state.subtitle?.anchors || [];
        if (anchors.length > 0) submitAnchors(anchors);
      });
    });

    $("btn-clear-anchors").addEventListener("click", () => submitAnchors([]));

    $("btn-fix-overlaps").addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/edit/fix-overlaps", {
          method: "POST",
          body: JSON.stringify({ min_gap_ms: 40, min_duration_ms: 200 }),
        });
        applySubtitleState(res);
        showToast(`已清理 ${res.fixed_count || 0} 處重疊或過短字幕`, "success");
      } catch (e) {
        showToast(e.message, "error");
      }
    });

    $("btn-reset-orig").addEventListener("click", async () => {
      try {
        const sub = await apiJson("/api/edit/reset", { method: "POST" });
        applySubtitleState(sub);
        showToast("已重設回原始字幕時間軸", "info");
      } catch (e) {
        showToast(e.message, "error");
      }
    });

    // Undo / Redo
    const doUndo = async () => {
      try {
        const sub = await apiJson("/api/edit/undo", { method: "POST" });
        applySubtitleState(sub);
      } catch (_) {}
    };
    const doRedo = async () => {
      try {
        const sub = await apiJson("/api/edit/redo", { method: "POST" });
        applySubtitleState(sub);
      } catch (_) {}
    };
    $("btn-undo").addEventListener("click", doUndo);
    $("btn-redo").addEventListener("click", doRedo);

    // Modals
    document.querySelectorAll("[data-close]").forEach((btn) => {
      btn.addEventListener("click", () => $(btn.dataset.close).classList.add("hidden"));
    });
    $("btn-shortcuts").addEventListener("click", () => $("modal-shortcuts").classList.remove("hidden"));
    $("btn-open-export").addEventListener("click", () => $("modal-export").classList.remove("hidden"));

    $("btn-fs-up").addEventListener("click", () => {
      const p = $("btn-fs-up").dataset.parent;
      if (p) listFsDir(p);
    });
    $("btn-fs-go").addEventListener("click", () => listFsDir($("fs-current-path").value));
    $("fs-current-path").addEventListener("keydown", (e) => {
      if (e.key === "Enter") listFsDir($("fs-current-path").value);
    });

    $("btn-export-pick").addEventListener("click", () => pickFile("save"));

    $("btn-export-save").addEventListener("click", async () => {
      const payload = {
        target_format: $("export-format").value,
        encoding: $("export-encoding").value,
        preserve_tags: $("export-preserve-tags").checked,
        save_path: $("export-save-path").value.trim(),
        create_backup: $("export-backup").checked,
      };
      try {
        const res = await apiJson("/api/export/save", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        $("modal-export").classList.add("hidden");
        showToast(`已成功儲存：${res.path}`, "success");
      } catch (e) {
        showToast(e.message, "error");
      }
    });

    $("btn-export-download").addEventListener("click", async () => {
      const payload = {
        target_format: $("export-format").value,
        encoding: $("export-encoding").value,
        preserve_tags: $("export-preserve-tags").checked,
      };
      try {
        const resp = await fetch("/api/export/download", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!resp.ok) throw new Error("匯出下載失敗");
        const blob = await resp.blob();
        const cd = resp.headers.get("Content-Disposition") || "";
        const m = cd.match(/filename\*=UTF-8''(.+)/);
        const filename = m ? decodeURIComponent(m[1]) : "synced.srt";
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = filename;
        a.click();
        URL.revokeObjectURL(a.href);
        $("modal-export").classList.add("hidden");
        showToast(`已匯出下載：${filename}`, "success");
      } catch (e) {
        showToast(e.message, "error");
      }
    });

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName || "")) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) doRedo();
        else doUndo();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        doRedo();
        return;
      }
      if (!state.subtitle?.loaded) return;

      if (e.code === "Space") {
        e.preventDefault();
        $("btn-play-toggle").click();
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        $("btn-jump-prev").click();
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        $("btn-jump-next").click();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        nudgeSubtitles(e.shiftKey ? -500 : -100, "all");
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        nudgeSubtitles(e.shiftKey ? 500 : 100, "all");
      } else if (e.key.toLowerCase() === "m") {
        e.preventDefault();
        snapSelectedCueToPlayhead();
      }
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
