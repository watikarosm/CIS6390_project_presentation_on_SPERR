(() => {
  "use strict";

  const state = {
    hardware: null,
    sourceMeta: null,
    currentRun: null,
    viewMode: "split",
    splitRatio: 0.5,
    frameIndex: 0,
    totalFrames: 0,
    playing: false,
    playTimer: null,
    origImg: null,
    reconImg: null,
    batchQueue: [],
    browseTarget: "source", // "source" | "batch" | "restore"
    browseCurrent: "",
    browseParent: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtBytes(n) {
    if (n === null || n === undefined) return "—";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let v = Number(n);
    let idx = 0;
    while (v >= 1024 && idx < units.length - 1) {
      v /= 1024;
      idx++;
    }
    return `${v.toFixed(idx === 0 ? 0 : 2)} ${units[idx]}`;
  }

  function fmtNum(v, digits = 4) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    const num = Number(v);
    if (Math.abs(num) > 0 && Math.abs(num) < 1e-3) return num.toExponential(3);
    return num.toFixed(digits);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        detail = j.detail || JSON.stringify(j);
      } catch (_) {}
      const err = new Error(detail);
      err.status = res.status;
      throw err;
    }
    const ct = res.headers.get("content-type") || "";
    return ct.includes("application/json") ? res.json() : res.text();
  }

  // ---------- Tabs ----------
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "history") loadHistory();
      if (btn.dataset.tab === "batch") updateBatchRoofline();
    });
  });

  // ---------- Health, Hardware & Settings ----------
  async function loadHealthAndHardware() {
    try {
      const [h, hw] = await Promise.all([api("/api/health"), api("/api/hardware")]);
      state.hardware = hw;
      $("hwBadge").textContent = `${hw.physical_cores}C/${hw.logical_cores}T • ${fmtBytes(hw.available_ram_bytes)} avail`;
      $("hwBadge").className = "pill pill-accent";

      $("sperrBadge").textContent = h.sperr3d_ok ? "sperr3d: ready" : "sperr3d: missing";
      $("sperrBadge").className = h.sperr3d_ok ? "pill pill-ok" : "pill pill-err";
      $("ffmpegBadge").textContent = h.ffmpeg_ok ? "ffmpeg: ready" : "ffmpeg: missing";
      $("ffmpegBadge").className = h.ffmpeg_ok ? "pill pill-ok" : "pill pill-warn";

      $("settingsSperrInput").value = h.sperr3d_path || "";
      $("settingsFfmpegInput").value = h.ffmpeg_path || "";
      updateSingleRoofline();
    } catch (e) {
      $("hwBadge").textContent = `Health error: ${e.message}`;
    }
  }

  $("openSettingsBtn").addEventListener("click", () => $("settingsModal").classList.remove("hidden"));
  $("closeSettingsBtn").addEventListener("click", () => $("settingsModal").classList.add("hidden"));
  $("saveSettingsBtn").addEventListener("click", async () => {
    try {
      await api("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sperr3d_path: $("settingsSperrInput").value.trim() || null,
          ffmpeg_path: $("settingsFfmpegInput").value.trim() || null,
        }),
      });
      $("settingsModal").classList.add("hidden");
      loadHealthAndHardware();
    } catch (e) {
      alert(`Failed to save settings: ${e.message}`);
    }
  });

  // ---------- Raw Geometry Helper ----------
  function getRawOverride() {
    if (!$("useRawOverride").checked) return null;
    const w = parseInt($("rawWidth").value, 10);
    const h = parseInt($("rawHeight").value, 10);
    if (!w || !h) return null;
    const bitDepth = parseInt($("rawBitDepth").value, 10);
    const stride = parseInt($("rawStride").value, 10);
    return {
      width: w,
      height: h,
      dtype: $("rawDtype").value,
      endianness: $("rawEndian").value,
      bit_depth: Number.isFinite(bitDepth) ? bitDepth : null,
      header_bytes: parseInt($("rawHeaderBytes").value, 10) || 0,
      frame_stride: Number.isFinite(stride) && stride > 0 ? stride : null,
      fps: parseFloat($("rawFps").value) || 30.0,
    };
  }

  // ---------- Inspect Source ----------
  async function inspectSourcePath(pathVal) {
    const path = (pathVal || $("sourcePathInput").value).trim();
    if (!path) return;
    $("sourcePathInput").value = path;
    try {
      const meta = await api("/api/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path, raw_override: getRawOverride() }),
      });
      state.sourceMeta = meta;
      renderSourceMeta(meta);
      updatePweHelper();
      updateSingleRoofline();
      updateRecommendation();
    } catch (e) {
      alert(`Inspect failed: ${e.message}`);
    }
  }

  async function updateRecommendation() {
    const m = state.sourceMeta;
    if (!m || m.needs_geometry) {
      $("recommendCard").classList.add("hidden");
      return;
    }
    try {
      const rec = await api("/api/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          path: m.path,
          band_tag: $("bandTagSelect").value,
          color_mode: $("colorModeSelect").value,
          priority: $("recPrioritySelect").value,
          raw_override: getRawOverride(),
        }),
      });
      state.lastRecommendation = rec;
      $("recommendCard").classList.remove("hidden");
      const badgeText =
        rec.source === "empirical"
          ? `LEARNED (${rec.sample_count} ${rec.match_level})`
          : "HEURISTIC";
      $("recSourcePill").textContent = badgeText;
      $("recSourcePill").className =
        rec.source === "empirical" ? "pill pill-ok" : "pill pill-accent";
      $("recSummaryText").textContent =
        `${rec.sperr_mode.toUpperCase()}=${rec.sperr_value}, chunk=${rec.chunk_size} — ${rec.rationale}`;
    } catch (_) {
      $("recommendCard").classList.add("hidden");
    }
  }

  $("recPrioritySelect").addEventListener("change", updateRecommendation);
  $("bandTagSelect").addEventListener("change", updateRecommendation);
  $("applyRecBtn").addEventListener("click", () => {
    const rec = state.lastRecommendation;
    if (!rec) return;
    $("sperrModeSelect").value = rec.sperr_mode;
    $("sperrValueInput").value = rec.sperr_value;
    $("chunkSizeInput").value = rec.chunk_size;
    $("normalize01Check").checked = !!rec.normalize_01;
    updatePweHelper();
    updateSingleRoofline();
  });

  function renderSourceMeta(meta) {
    $("sourceMetaCard").classList.remove("hidden");
    $("metaTypePill").textContent = meta.source_type.toUpperCase();
    if (meta.source_type.includes("seq")) {
      $("colorModeSelect").value = "grayscale";
      if (meta.needs_geometry) {
        $("rawGeomDetails").open = true;
        $("useRawOverride").checked = true;
      }
    }
    const rangeStr =
      meta.detected_min !== null && meta.detected_max !== null
        ? `${fmtNum(meta.detected_min, 1)} .. ${fmtNum(meta.detected_max, 1)}`
        : "—";
    $("sourceMetaGrid").innerHTML = `
      <span>Resolution</span><strong>${meta.width} × ${meta.height}</strong>
      <span>Frames / FPS</span><strong>${meta.frame_count} @ ${Number(meta.fps).toFixed(2)}</strong>
      <span>Depth / Dtype</span><strong>${meta.bit_depth}-bit (${meta.native_dtype})</strong>
      <span>Source Size</span><strong>${fmtBytes(meta.source_file_size)}</strong>
      <span>Est. f32 RAW</span><strong>${fmtBytes(meta.estimated_raw_float32_bytes)}</strong>
      <span>Frame Range</span><strong>${rangeStr}</strong>
    `;
    if (meta.needs_geometry) {
      $("sourceMetaGrid").innerHTML += `
        <span style="grid-column:1/-1;color:#fcd34d">Headerless .seq detected — enter Width/Height above and click Inspect again.</span>
      `;
    }
    const pf = meta.preflight;
    if (pf && pf.frames_sampled > 0) {
      const warns = (pf.warnings || [])
        .map((w) => `<div class="warn-banner">${escapeHtml(w)}</div>`)
        .join("");
      $("preflightBox").innerHTML = `
        <div class="helper-text">
          Pre-flight (${pf.frames_sampled}f): <strong>${pf.effective_bit_depth}-bit active</strong> •
          ${pf.is_integer_valued ? "discrete integers" : "continuous float"} •
          noise σ ≈ ${fmtNum(pf.estimated_noise_std, 2)} •
          Δframe ≈ ${fmtNum(pf.temporal_diff_mean, 2)}
          ${pf.suggested_pwe_exact_int ? ` • exact-int PWE=${pf.suggested_pwe_exact_int}` : ""}
        </div>
        ${warns}
      `;
      $("preflightBox").classList.remove("hidden");
    } else {
      $("preflightBox").classList.add("hidden");
    }
  }

  function updatePweHelper() {
    const mode = $("sperrModeSelect").value;
    const val = parseFloat($("sperrValueInput").value);
    const norm = $("normalize01Check").checked;
    if (mode !== "pwe") {
      $("pweHelperText").textContent =
        mode === "psnr"
          ? "Target PSNR in dB (higher = closer to original, larger stream)."
          : "Target Bits-Per-Pixel (lower = higher compression ratio).";
      return;
    }
    if (norm) {
      $("pweHelperText").textContent = `Normalized [0, 1] scale: PWE ${val} ≈ ${(val * 100).toFixed(4)}% of full scale.`;
      return;
    }
    const m = state.sourceMeta;
    if (m && m.detected_min !== null && m.detected_max !== null && m.detected_max > m.detected_min) {
      const span = m.detected_max - m.detected_min;
      const pct = (val / span) * 100;
      $("pweHelperText").textContent = `Detected range ${fmtNum(span, 1)}: PWE ${val} ≈ ${pct.toFixed(5)}% of signal range.`;
    } else {
      $("pweHelperText").textContent = "PWE bounds max |original - decompressed| in native float32 units.";
    }
  }

  $("inspectBtn").addEventListener("click", () => inspectSourcePath());
  ["sperrModeSelect", "sperrValueInput", "normalize01Check"].forEach((id) =>
    $(id).addEventListener("input", updatePweHelper)
  );
  ["chunkSizeInput", "colorModeSelect", "manualWorkersInput", "manualOmpInput"].forEach((id) =>
    $(id).addEventListener("input", updateSingleRoofline)
  );

  // ---------- Upload & Drag-Drop ----------
  async function uploadFiles(fileList) {
    if (!fileList || !fileList.length) return;
    const fd = new FormData();
    for (const f of fileList) fd.append("files", f);
    try {
      const res = await api("/api/upload", { method: "POST", body: fd });
      await inspectSourcePath(res.path);
    } catch (e) {
      alert(`Upload failed: ${e.message}`);
    }
  }

  $("uploadInput").addEventListener("change", (e) => uploadFiles(e.target.files));
  const dz = $("dropZone");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    uploadFiles(e.dataTransfer.files);
  });

  // ---------- Roofline Live Planning ----------
  async function updateSingleRoofline() {
    const m = state.sourceMeta;
    const chunkFrames = Math.max(1, parseInt($("chunkSizeInput").value, 10) || 100);
    const channels = $("colorModeSelect").value === "rgb" && (!m || m.channels >= 3) ? 3 : 1;
    const manW = parseInt($("manualWorkersInput").value, 10);
    const manOmp = parseInt($("manualOmpInput").value, 10);
    try {
      const res = await api("/api/roofline/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          num_tasks: 1,
          chunk_frames: chunkFrames,
          height: m && m.height ? m.height : 480,
          width: m && m.width ? m.width : 640,
          channels,
          manual_workers: Number.isFinite(manW) ? manW : null,
          manual_omp_threads: Number.isFinite(manOmp) ? manOmp : null,
        }),
      });
      const p = res.plan;
      $("rooflineSummary").textContent = `${p.workers} worker × ${p.omp_threads} OMP threads`;
      $("rooflineBottleneck").textContent = p.bottleneck;
      $("rooflineBottleneck").className =
        p.bottleneck === "memory-capacity-bound" ? "pill pill-warn" : "pill pill-accent";
      $("rooflineRamText").textContent = `Working set: ${fmtBytes(p.total_working_set_bytes)} / ${fmtBytes(p.ram_budget_bytes)} RAM budget`;
      if (p.ram_warning) {
        $("rooflineWarning").textContent = p.ram_warning;
        $("rooflineWarning").classList.remove("hidden");
      } else {
        $("rooflineWarning").classList.add("hidden");
      }
    } catch (_) {}
  }

  // ---------- Job Polling ----------
  async function pollJob(jobId, onProgress) {
    while (true) {
      const job = await api(`/api/jobs/${jobId}`);
      if (onProgress) onProgress(job);
      if (job.status === "completed") return job.result;
      if (job.status === "failed") throw new Error(job.error || "Job failed");
      await new Promise((r) => setTimeout(r, 250));
    }
  }

  // ---------- Single Run Execution ----------
  $("runPipelineBtn").addEventListener("click", async () => {
    const sourcePath = $("sourcePathInput").value.trim();
    if (!sourcePath) {
      alert("Select or upload a source file/folder first.");
      return;
    }
    const endFrameVal = parseInt($("endFrameInput").value, 10);
    const manW = parseInt($("manualWorkersInput").value, 10);
    const manOmp = parseInt($("manualOmpInput").value, 10);
    const payload = {
      source_path: sourcePath,
      band_tag: $("bandTagSelect").value,
      color_mode: $("colorModeSelect").value,
      start_frame: parseInt($("startFrameInput").value, 10) || 0,
      end_frame: Number.isFinite(endFrameVal) ? endFrameVal : null,
      chunk_size: parseInt($("chunkSizeInput").value, 10) || 100,
      sperr_mode: $("sperrModeSelect").value,
      sperr_value: parseFloat($("sperrValueInput").value) || 0.01,
      decompress_scope: $("decompScopeSelect").value,
      normalize_01: $("normalize01Check").checked,
      auto_purge_raw: $("autoPurgeCheck").checked,
      raw_override: getRawOverride(),
      manual_workers: Number.isFinite(manW) ? manW : null,
      manual_omp_threads: Number.isFinite(manOmp) ? manOmp : null,
      build_mp4: $("buildMp4Select").value === "true",
    };

    $("runPipelineBtn").disabled = true;
    $("progressCard").classList.remove("hidden");
    $("throughputPills").innerHTML = "";
    try {
      const start = await api("/api/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const manifest = await pollJob(start.job_id, (job) => {
        $("progressStage").textContent = job.stage;
        const pct = Math.round((job.progress || 0) * 100);
        $("progressPct").textContent = `${pct}%`;
        $("progressBar").style.width = `${pct}%`;
        $("progressMsg").textContent = job.message || "";
      });
      loadRunIntoInspector(manifest);
    } catch (e) {
      $("progressStage").textContent = "Failed";
      $("progressMsg").textContent = e.message;
      alert(`Pipeline failed: ${e.message}`);
    } finally {
      $("runPipelineBtn").disabled = false;
    }
  });

  // ---------- Load Run Into Inspector ----------
  function loadRunIntoInspector(manifest) {
    state.currentRun = manifest;
    const totalFrames = (manifest.chunks || []).reduce((acc, c) => acc + (c.decompressed ? c.frame_count : 0), 0);
    state.totalFrames = totalFrames;
    state.frameIndex = 0;

    // Throughput pills
    $("progressCard").classList.remove("hidden");
    $("progressStage").textContent = `Run ${manifest.run_id} (${manifest.band_tag})`;
    $("progressPct").textContent = "100%";
    $("progressBar").style.width = "100%";
    $("throughputPills").innerHTML = (manifest.stage_throughputs || [])
      .map((s) => `<span class="pill pill-neutral">${s.stage}: ${s.mb_per_sec} MB/s (${s.frames_per_sec} fps) • ${s.regime}</span>`)
      .join("");

    // KPIs
    const rm = manifest.raw_metrics;
    if (rm) {
      $("kpiRow").classList.remove("hidden");
      $("kpiRatio").textContent = `${rm.compression_ratio.toFixed(2)}:1`;
      $("kpiSizes").textContent = `${fmtBytes(rm.total_raw_size)} → ${fmtBytes(rm.total_stream_size)}`;
      $("kpiReduction").textContent = `${rm.size_reduction_pct.toFixed(2)}%`;
      $("kpiVsSource").textContent =
        rm.vs_source_reduction_pct !== null
          ? `vs source: ${rm.vs_source_reduction_pct.toFixed(1)}%`
          : `source: ${fmtBytes(rm.source_file_size)}`;
      $("kpiPsnr").textContent = rm.psnr_display;
      $("kpiRmse").textContent = `RMSE: ${fmtNum(rm.rmse, 5)} | MAE: ${fmtNum(rm.mae, 5)}`;
      $("kpiMaxAe").textContent = fmtNum(rm.maxae, 6);
      if (rm.pwe_passed === true) {
        $("kpiPweBadge").textContent = `PWE PASS (≤ ${rm.pwe_bound})`;
        $("kpiPweBadge").className = "pill pill-ok mt-xs";
      } else if (rm.pwe_passed === false) {
        $("kpiPweBadge").textContent = `PWE FAIL (> ${rm.pwe_bound})`;
        $("kpiPweBadge").className = "pill pill-err mt-xs";
      } else {
        $("kpiPweBadge").textContent = `${manifest.config.sperr_mode.toUpperCase()} = ${manifest.config.sperr_value}`;
        $("kpiPweBadge").className = "pill pill-accent mt-xs";
      }
    }

    // Metrics table & exports
    $("metricsCard").classList.remove("hidden");
    const rid = encodeURIComponent(manifest.run_id);
    $("expArchiveBtn").href = `/api/runs/${rid}/export/archive`;
    $("expMp4Btn").href = `/api/runs/${rid}/export/mp4`;
    $("expTiffBtn").href = `/api/runs/${rid}/export/tiff`;
    $("expCsvBtn").href = `/api/runs/${rid}/export/csv`;
    $("expJsonBtn").href = `/api/runs/${rid}/export/json`;

    const rows = [];
    if (rm) {
      rows.push(`
        <tr>
          <td><strong>SPERR-Only RAW (f32)</strong></td>
          <td>${fmtBytes(rm.total_raw_size)}</td>
          <td>${fmtBytes(rm.total_stream_size)}</td>
          <td>${rm.compression_ratio.toFixed(3)}:1</td>
          <td>${rm.size_reduction_pct.toFixed(2)}%</td>
          <td>${fmtNum(rm.mae, 6)}</td>
          <td>${fmtNum(rm.rmse, 6)}</td>
          <td>${fmtNum(rm.maxae, 6)}</td>
          <td>${rm.psnr_display}</td>
        </tr>
      `);
    }
    const vm = manifest.video_metrics;
    if (vm) {
      rows.push(`
        <tr>
          <td>End-to-End MP4 (H.264)</td>
          <td>${fmtBytes(vm.orig_mp4_size)}</td>
          <td>${fmtBytes(vm.recon_mp4_size)}</td>
          <td>—</td>
          <td>—</td>
          <td>${fmtNum(vm.mae, 4)}</td>
          <td>${fmtNum(vm.rmse, 4)}</td>
          <td>${fmtNum(vm.maxae, 4)}</td>
          <td>${vm.psnr_display}</td>
        </tr>
      `);
    }
    $("metricsSummaryBody").innerHTML = rows.join("");

    $("chunkMetricsBody").innerHTML = (manifest.chunk_metrics || [])
      .map(
        (c) => `
      <tr>
        <td>#${c.chunk_index}</td>
        <td>${c.channel}</td>
        <td>${c.frame_count}</td>
        <td>${c.raw_size}</td>
        <td>${c.stream_size}</td>
        <td>${c.compression_ratio.toFixed(2)}:1</td>
        <td>${fmtNum(c.mae, 6)}</td>
        <td>${fmtNum(c.maxae, 6)}</td>
        <td>${c.psnr_display}</td>
        <td>${c.pwe_passed === null ? "—" : c.pwe_passed ? "PASS" : "FAIL"}</td>
      </tr>`
      )
      .join("");

    $("commandLogPre").textContent = (manifest.commands || [])
      .map((c) => `[${c.stage}] (${c.elapsed_sec}s, rc=${c.returncode})\n$ ${c.command.join(" ")}`)
      .join("\n\n");

    // Slider & MP4 videos
    $("frameSlider").max = Math.max(0, totalFrames - 1);
    $("frameSlider").value = 0;
    $("viewerPlaceholder").classList.add("hidden");
    $("purgeRawBtn").classList.toggle("hidden", !!manifest.raw_purged);
    $("purgedBanner").classList.toggle("hidden", !manifest.raw_purged);

    if (manifest.orig_mp4 && manifest.recon_mp4) {
      $("origVideo").src = `/api/runs/${rid}/video/orig`;
      $("reconVideo").src = `/api/runs/${rid}/video/recon`;
    }

    if (manifest.raw_purged && manifest.orig_mp4) {
      setViewMode("mp4");
    } else {
      refreshCurrentFrame();
    }
  }

  // ---------- Viewer Controls & Canvas Rendering ----------
  function setViewMode(mode) {
    state.viewMode = mode;
    document.querySelectorAll("#viewModeGroup button").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === mode);
    });
    $("splitContainer").classList.toggle("hidden", mode !== "split");
    $("sideContainer").classList.toggle("hidden", mode !== "side");
    $("heatmapContainer").classList.toggle("hidden", mode !== "heatmap");
    $("mp4Container").classList.toggle("hidden", mode !== "mp4");
    if (state.currentRun && mode !== "mp4") refreshCurrentFrame();
  }

  document.querySelectorAll("#viewModeGroup button").forEach((btn) => {
    btn.addEventListener("click", () => setViewMode(btn.dataset.view));
  });

  function frameUrl(view) {
    const rid = encodeURIComponent(state.currentRun.run_id);
    const stretch = $("stretchSelect").value;
    const cmap = $("colormapSelect").value;
    let url = `/api/runs/${rid}/frame?index=${state.frameIndex}&view=${view}&stretch=${stretch}&colormap=${cmap}`;
    if (stretch === "manual") {
      const vmin = $("vminInput").value;
      const vmax = $("vmaxInput").value;
      if (vmin !== "" && vmax !== "") url += `&vmin=${encodeURIComponent(vmin)}&vmax=${encodeURIComponent(vmax)}`;
    }
    return url;
  }

  async function fetchImage(url) {
    const res = await fetch(url);
    if (res.status === 409) {
      $("purgedBanner").classList.remove("hidden");
      throw new Error("raw_files_purged");
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    return createImageBitmap(blob);
  }

  function drawSplitCanvas() {
    if (!state.origImg || !state.reconImg) return;
    const canvas = $("splitCanvas");
    const w = state.origImg.width;
    const h = state.origImg.height;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    const cut = Math.round(w * state.splitRatio);
    ctx.drawImage(state.reconImg, 0, 0);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, cut, h);
    ctx.clip();
    ctx.drawImage(state.origImg, 0, 0);
    ctx.restore();
    $("splitHandle").style.left = `${(state.splitRatio * 100).toFixed(1)}%`;
  }

  async function refreshCurrentFrame() {
    if (!state.currentRun || state.totalFrames <= 0) return;
    $("frameCounter").textContent = `Frame ${state.frameIndex + 1} / ${state.totalFrames}`;
    $("frameSlider").value = state.frameIndex;
    setViewModeVisible();

    try {
      if (state.viewMode === "heatmap") {
        const hm = await fetchImage(frameUrl("heatmap"));
        const c = $("heatmapCanvas");
        c.width = hm.width;
        c.height = hm.height;
        c.getContext("2d").drawImage(hm, 0, 0);
        return;
      }
      if (state.viewMode === "mp4") return;
      const [oImg, rImg] = await Promise.all([fetchImage(frameUrl("orig")), fetchImage(frameUrl("recon"))]);
      state.origImg = oImg;
      state.reconImg = rImg;
      $("purgedBanner").classList.add("hidden");
      if (state.viewMode === "split") {
        drawSplitCanvas();
      } else if (state.viewMode === "side") {
        const oc = $("origCanvas");
        oc.width = oImg.width; oc.height = oImg.height;
        oc.getContext("2d").drawImage(oImg, 0, 0);
        const rc = $("reconCanvas");
        rc.width = rImg.width; rc.height = rImg.height;
        rc.getContext("2d").drawImage(rImg, 0, 0);
      }
    } catch (e) {
      if (e.message !== "raw_files_purged") {
        $("pixelReadout").textContent = `Viewer error: ${e.message}`;
      }
    }
  }

  function setViewModeVisible() {
    $("splitContainer").classList.toggle("hidden", state.viewMode !== "split");
    $("sideContainer").classList.toggle("hidden", state.viewMode !== "side");
    $("heatmapContainer").classList.toggle("hidden", state.viewMode !== "heatmap");
    $("mp4Container").classList.toggle("hidden", state.viewMode !== "mp4");
  }

  // Split slider drag
  let draggingSplit = false;
  $("splitHandle").addEventListener("pointerdown", (e) => {
    draggingSplit = true;
    e.target.setPointerCapture(e.pointerId);
  });
  window.addEventListener("pointerup", () => { draggingSplit = false; });
  $("splitContainer").addEventListener("pointermove", (e) => {
    if (!draggingSplit) return;
    const rect = $("splitCanvas").getBoundingClientRect();
    state.splitRatio = Math.max(0.02, Math.min(0.98, (e.clientX - rect.left) / rect.width));
    drawSplitCanvas();
  });

  // Hover pixel readout
  let pixelTimer = null;
  function attachPixelHover(canvas) {
    canvas.addEventListener("mousemove", (e) => {
      if (!state.currentRun || state.currentRun.raw_purged || !canvas.width) return;
      const rect = canvas.getBoundingClientRect();
      const x = Math.floor(((e.clientX - rect.left) / rect.width) * canvas.width);
      const y = Math.floor(((e.clientY - rect.top) / rect.height) * canvas.height);
      clearTimeout(pixelTimer);
      pixelTimer = setTimeout(async () => {
        try {
          const rid = encodeURIComponent(state.currentRun.run_id);
          const p = await api(`/api/runs/${rid}/pixel?index=${state.frameIndex}&x=${x}&y=${y}`);
          const parts = Object.entries(p.channels).map(
            ([ch, v]) => `${ch}: orig=${fmtNum(v.orig, 3)} recon=${fmtNum(v.recon, 3)} |err|=${fmtNum(v.abs_err, 5)}`
          );
          $("pixelReadout").textContent = `(${p.x}, ${p.y})  ${parts.join("  |  ")}`;
        } catch (_) {}
      }, 45);
    });
  }
  [$("splitCanvas"), $("origCanvas"), $("reconCanvas"), $("heatmapCanvas")].forEach(attachPixelHover);

  $("frameSlider").addEventListener("input", (e) => {
    state.frameIndex = parseInt(e.target.value, 10) || 0;
    refreshCurrentFrame();
  });
  $("stretchSelect").addEventListener("change", () => {
    $("manualWindowGroup").classList.toggle("hidden", $("stretchSelect").value !== "manual");
    refreshCurrentFrame();
  });
  [$("colormapSelect"), $("vminInput"), $("vmaxInput")].forEach((el) =>
    el.addEventListener("change", refreshCurrentFrame)
  );

  $("playPauseBtn").addEventListener("click", () => {
    state.playing = !state.playing;
    $("playPauseBtn").textContent = state.playing ? "Pause" : "Play";
    if (state.playing) {
      state.playTimer = setInterval(() => {
        if (!state.totalFrames) return;
        state.frameIndex = (state.frameIndex + 1) % state.totalFrames;
        refreshCurrentFrame();
      }, 140);
    } else {
      clearInterval(state.playTimer);
    }
  });

  $("purgeRawBtn").addEventListener("click", async () => {
    if (!state.currentRun) return;
    try {
      const res = await api(`/api/runs/${encodeURIComponent(state.currentRun.run_id)}/purge-raw`, { method: "POST" });
      state.currentRun.raw_purged = true;
      $("purgeRawBtn").classList.add("hidden");
      $("purgedBanner").classList.remove("hidden");
      alert(`Purged temporary .raw files: reclaimed ${fmtBytes(res.bytes_reclaimed)}.`);
    } catch (e) {
      alert(`Purge failed: ${e.message}`);
    }
  });

  $("rehydrateBtn").addEventListener("click", async () => {
    if (!state.currentRun) return;
    $("rehydrateBtn").disabled = true;
    try {
      await api(`/api/runs/${encodeURIComponent(state.currentRun.run_id)}/rehydrate`, { method: "POST" });
      state.currentRun.raw_purged = false;
      $("purgedBanner").classList.add("hidden");
      $("purgeRawBtn").classList.remove("hidden");
      refreshCurrentFrame();
    } catch (e) {
      alert(`Rehydrate failed: ${e.message}`);
    } finally {
      $("rehydrateBtn").disabled = false;
    }
  });

  // ---------- Batch Pipeline (Roofline Multiprocessing) ----------
  function renderBatchQueue() {
    $("batchQueueBody").innerHTML = state.batchQueue
      .map(
        (item, idx) => `
      <tr>
        <td>${idx + 1}</td>
        <td>${escapeHtml(item.source_path)}</td>
        <td>${escapeHtml(item.band_tag)}</td>
        <td>${escapeHtml(item.color_mode)}</td>
        <td><button class="btn btn-secondary btn-sm" data-rm-batch="${idx}">Remove</button></td>
      </tr>`
      )
      .join("");
    document.querySelectorAll("[data-rm-batch]").forEach((b) => {
      b.addEventListener("click", () => {
        state.batchQueue.splice(parseInt(b.dataset.rmBatch, 10), 1);
        renderBatchQueue();
        updateBatchRoofline();
      });
    });
  }

  async function updateBatchRoofline() {
    const n = Math.max(1, state.batchQueue.length);
    const manW = parseInt($("batchManualWorkers").value, 10);
    const manOmp = parseInt($("batchManualOmp").value, 10);
    try {
      const res = await api("/api/roofline/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          num_tasks: n,
          chunk_frames: parseInt($("batchChunkSize").value, 10) || 100,
          height: 512,
          width: 640,
          channels: 1,
          max_io_workers: parseInt($("batchMaxIo").value, 10) || 4,
          manual_workers: Number.isFinite(manW) ? manW : null,
          manual_omp_threads: Number.isFinite(manOmp) ? manOmp : null,
        }),
      });
      const p = res.plan;
      $("batchRooflineText").textContent =
        `Queue: ${state.batchQueue.length} item(s) → ${p.workers} parallel worker(s) × ${p.omp_threads} OMP threads | Est. Working Set: ${fmtBytes(p.total_working_set_bytes)} / ${fmtBytes(p.ram_budget_bytes)}`;
      $("batchBottleneckPill").textContent = p.bottleneck;
      $("batchBottleneckPill").className =
        p.bottleneck === "memory-capacity-bound" ? "pill pill-warn" : "pill pill-accent";
    } catch (_) {}
  }

  $("batchAddCurrentBtn").addEventListener("click", () => {
    const p = $("sourcePathInput").value.trim();
    if (!p) return alert("Enter or browse a source path in the Compress tab first.");
    state.batchQueue.push({
      source_path: p,
      band_tag: $("bandTagSelect").value,
      color_mode: $("colorModeSelect").value,
      raw_override: getRawOverride(),
    });
    renderBatchQueue();
    updateBatchRoofline();
  });
  $("batchClearBtn").addEventListener("click", () => {
    state.batchQueue = [];
    renderBatchQueue();
    updateBatchRoofline();
  });
  ["batchChunkSize", "batchMaxIo", "batchManualWorkers", "batchManualOmp"].forEach((id) =>
    $(id).addEventListener("input", updateBatchRoofline)
  );

  $("runBatchBtn").addEventListener("click", async () => {
    if (!state.batchQueue.length) return alert("Add at least one file to the batch queue.");
    const mode = $("batchSperrMode").value;
    const val = parseFloat($("batchSperrValue").value) || 0.01;
    const chunkSize = parseInt($("batchChunkSize").value, 10) || 100;
    const buildMp4 = $("batchBuildMp4").checked;
    const autoPurge = $("batchAutoPurge").checked;
    const manW = parseInt($("batchManualWorkers").value, 10);
    const manOmp = parseInt($("batchManualOmp").value, 10);

    const payload = {
      items: state.batchQueue.map((q) => ({
        source_path: q.source_path,
        band_tag: q.band_tag,
        color_mode: q.color_mode,
        chunk_size: chunkSize,
        sperr_mode: mode,
        sperr_value: val,
        decompress_scope: "all",
        build_mp4: buildMp4,
        auto_purge_raw: autoPurge,
        raw_override: q.raw_override || null,
      })),
      max_io_workers: parseInt($("batchMaxIo").value, 10) || 4,
      manual_workers: Number.isFinite(manW) ? manW : null,
      manual_omp_threads: Number.isFinite(manOmp) ? manOmp : null,
    };

    $("runBatchBtn").disabled = true;
    $("batchProgressBox").classList.remove("hidden");
    try {
      const start = await api("/api/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const res = await pollJob(start.job_id, (job) => {
        const pct = Math.round((job.progress || 0) * 100);
        $("batchProgressPct").textContent = `${pct}%`;
        $("batchProgressBar").style.width = `${pct}%`;
        $("batchProgressMsg").textContent = job.message || "";
      });
      $("batchResultsBox").classList.remove("hidden");
      const agg = res.aggregate;
      const rp = res.roofline_plan;
      $("batchAggSummary").innerHTML = `
        <span class="pill pill-ok">Completed: ${res.completed} / ${res.completed + res.failed}</span>
        <span class="pill pill-accent">Ratio: ${agg.compression_ratio}:1 (${agg.size_reduction_pct}% saved)</span>
        <span class="pill pill-neutral">RAW ${fmtBytes(agg.total_raw_bytes)} → Stream ${fmtBytes(agg.total_stream_bytes)}</span>
        <span class="pill pill-neutral">Roofline: ${rp.workers}w × ${rp.omp_threads}t (${rp.bottleneck}) in ${agg.elapsed_sec}s</span>
      `;
      $("batchResultsBody").innerHTML = (res.items || [])
        .map((it) => {
          const rm = it.raw_metrics;
          return `
          <tr>
            <td>${escapeHtml(it.source_path.split(/[\\/]/).pop())}</td>
            <td>${escapeHtml(it.band_tag)}</td>
            <td>${escapeHtml(it.status)}${it.error ? `: ${escapeHtml(it.error)}` : ""}</td>
            <td>${rm ? `${rm.compression_ratio.toFixed(2)}:1` : "—"}</td>
            <td>${rm ? `${rm.size_reduction_pct.toFixed(2)}%` : "—"}</td>
            <td>${rm ? fmtNum(rm.maxae, 6) : "—"}</td>
            <td>${rm ? rm.psnr_display : "—"}</td>
            <td>${it.run_id ? `<button class="btn btn-secondary btn-sm" data-open-run="${escapeHtml(it.run_id)}">Open</button>` : "—"}</td>
          </tr>`;
        })
        .join("");
      bindOpenRunButtons();
    } catch (e) {
      alert(`Batch failed: ${e.message}`);
    } finally {
      $("runBatchBtn").disabled = false;
    }
  });

  // ---------- Accuracy Sweep ----------
  $("runSweepBtn").addEventListener("click", async () => {
    const path = ($("sweepPathInput").value || $("sourcePathInput").value).trim();
    if (!path) return alert("Enter a source path first.");
    const targets = $("sweepTargetsInput")
      .value.split(",")
      .map((s) => parseFloat(s.trim()))
      .filter((n) => Number.isFinite(n) && n > 0);
    if (!targets.length) return alert("Provide at least one positive numeric target.");

    $("runSweepBtn").disabled = true;
    $("sweepStatus").textContent = "Running sweep…";
    try {
      const start = await api("/api/sweep", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_path: path,
          band_tag: $("bandTagSelect").value,
          color_mode: $("colorModeSelect").value,
          chunk_size: parseInt($("sweepChunkInput").value, 10) || 50,
          sperr_mode: $("sweepModeSelect").value,
          targets,
          normalize_01: $("normalize01Check").checked,
          raw_override: getRawOverride(),
        }),
      });
      const res = await pollJob(start.job_id, (job) => {
        $("sweepStatus").textContent = job.message || "Running sweep…";
      });
      renderSweepResults(res);
    } catch (e) {
      $("sweepStatus").textContent = `Sweep failed: ${e.message}`;
    } finally {
      $("runSweepBtn").disabled = false;
    }
  });

  function renderSweepResults(res) {
    const pts = res.results || [];
    $("sweepTableWrap").classList.remove("hidden");
    $("sweepResultsBody").innerHTML = pts
      .map(
        (p) => `
      <tr>
        <td>${p.target}</td>
        <td>${fmtBytes(p.raw_size)}</td>
        <td>${fmtBytes(p.stream_size)}</td>
        <td>${p.compression_ratio}:1</td>
        <td>${p.size_reduction_pct}%</td>
        <td>${fmtNum(p.mae, 6)}</td>
        <td>${fmtNum(p.rmse, 6)}</td>
        <td>${fmtNum(p.maxae, 6)}</td>
        <td>${p.psnr_display}</td>
        <td>${p.pwe_passed === null ? "—" : p.pwe_passed ? "PASS" : "FAIL"}</td>
        <td><button class="btn btn-primary btn-sm" data-apply-target="${p.target}" data-apply-mode="${p.sperr_mode}">Apply</button></td>
      </tr>`
      )
      .join("");

    document.querySelectorAll("[data-apply-target]").forEach((b) => {
      b.addEventListener("click", () => {
        $("sperrModeSelect").value = b.dataset.applyMode;
        $("sperrValueInput").value = b.dataset.applyTarget;
        updatePweHelper();
        document.querySelector('.tab[data-tab="compress"]').click();
      });
    });

    // Inline SVG chart: Compression Ratio (X) vs PSNR dB (Y)
    const valid = pts.filter((p) => p.psnr_db !== null);
    if (valid.length >= 2) {
      const W = 680, H = 220, pad = 42;
      const xs = valid.map((p) => p.compression_ratio);
      const ys = valid.map((p) => p.psnr_db);
      const minX = Math.min(...xs), maxX = Math.max(...xs) || 1;
      const minY = Math.min(...ys), maxY = Math.max(...ys) || 1;
      const sx = (v) => pad + ((v - minX) / Math.max(1e-6, maxX - minX)) * (W - pad * 2);
      const sy = (v) => H - pad - ((v - minY) / Math.max(1e-6, maxY - minY)) * (H - pad * 2);
      const poly = valid.map((p) => `${sx(p.compression_ratio).toFixed(1)},${sy(p.psnr_db).toFixed(1)}`).join(" ");
      const dots = valid
        .map(
          (p) =>
            `<circle cx="${sx(p.compression_ratio).toFixed(1)}" cy="${sy(p.psnr_db).toFixed(1)}" r="5" fill="#38bdf8" />
             <text x="${(sx(p.compression_ratio) + 7).toFixed(1)}" y="${(sy(p.psnr_db) - 6).toFixed(1)}" fill="#e6edf8" font-size="11">${p.target} (${p.compression_ratio}:1)</text>`
        )
        .join("");
      $("sweepChartWrap").innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" width="100%" height="220">
          <line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="#283552" />
          <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${H - pad}" stroke="#283552" />
          <polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${poly}" />
          ${dots}
          <text x="${W / 2}" y="${H - 8}" fill="#93a4c3" font-size="11" text-anchor="middle">Compression Ratio (higher = smaller storage)</text>
          <text x="14" y="${H / 2}" fill="#93a4c3" font-size="11" text-anchor="middle" transform="rotate(-90 14 ${H / 2})">PSNR (dB)</text>
        </svg>`;
      $("sweepChartWrap").classList.remove("hidden");
    } else {
      $("sweepChartWrap").classList.add("hidden");
    }
  }

  // ---------- Restore Archive ----------
  $("runRestoreBtn").addEventListener("click", async () => {
    const manifestPath = $("restoreManifestInput").value.trim();
    if (!manifestPath) return alert("Enter a manifest.json or run folder path.");
    const fpsVal = parseFloat($("restoreFpsInput").value);
    $("runRestoreBtn").disabled = true;
    try {
      const start = await api("/api/restore", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          manifest_path: manifestPath,
          output_format: $("restoreFormatSelect").value,
          fps: Number.isFinite(fpsVal) ? fpsVal : null,
        }),
      });
      const res = await pollJob(start.job_id);
      $("restoreResultBox").classList.remove("hidden");
      const dlUrl = `/api/restore/download?path=${encodeURIComponent(res.output_path)}`;
      $("restoreResultBox").innerHTML = `
        <div class="row-between wrap-gap">
          <span>Restored <strong>${res.frames}</strong> frames as <strong>${res.format.toUpperCase()}</strong>: <code>${escapeHtml(res.output_path)}</code></span>
          <a class="btn btn-primary btn-sm" href="${dlUrl}">Download Restored Output</a>
        </div>`;
    } catch (e) {
      alert(`Restore failed: ${e.message}`);
    } finally {
      $("runRestoreBtn").disabled = false;
    }
  });

  // ---------- Run History ----------
  async function loadHistory() {
    try {
      const runs = await api("/api/runs");
      const bandFilter = $("historyBandFilter").value;
      const filtered = bandFilter ? runs.filter((r) => r.band_tag === bandFilter) : runs;
      $("historyBody").innerHTML = filtered
        .map((r) => {
          const rm = r.raw_metrics;
          return `
          <tr>
            <td>${escapeHtml(r.run_id)}</td>
            <td><span class="pill pill-accent">${escapeHtml(r.band_tag)}</span></td>
            <td>${escapeHtml(r.source_path.split(/[\\/]/).pop())}</td>
            <td>${r.width}×${r.height} (${r.frame_count}f)</td>
            <td>${r.sperr_mode}=${r.sperr_value}</td>
            <td>${rm ? `${rm.compression_ratio.toFixed(2)}:1` : "—"}</td>
            <td>${rm ? `${rm.size_reduction_pct.toFixed(2)}%` : "—"}</td>
            <td>${rm ? rm.psnr_display : "—"}</td>
            <td>${rm ? fmtNum(rm.maxae, 6) : "—"}</td>
            <td><button class="btn btn-secondary btn-sm" data-open-run="${escapeHtml(r.run_id)}">Inspect</button></td>
          </tr>`;
        })
        .join("");
      bindOpenRunButtons();
    } catch (e) {
      $("historyBody").innerHTML = `<tr><td colspan="10">Error: ${escapeHtml(e.message)}</td></tr>`;
    }
  }

  function bindOpenRunButtons() {
    document.querySelectorAll("[data-open-run]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          const m = await api(`/api/runs/${encodeURIComponent(btn.dataset.openRun)}`);
          loadRunIntoInspector(m);
          document.querySelector('.tab[data-tab="compress"]').click();
        } catch (e) {
          alert(`Failed to load run: ${e.message}`);
        }
      });
    });
  }

  $("refreshHistoryBtn").addEventListener("click", loadHistory);
  $("historyBandFilter").addEventListener("change", loadHistory);

  // ---------- Directory Browser Modal ----------
  async function openBrowser(target) {
    state.browseTarget = target;
    $("browseModal").classList.remove("hidden");
    await loadBrowseDir(state.browseCurrent || null);
  }

  async function loadBrowseDir(dirPath) {
    try {
      const q = dirPath ? `?path=${encodeURIComponent(dirPath)}` : "";
      const res = await api(`/api/fs/browse${q}`);
      state.browseCurrent = res.current;
      state.browseParent = res.parent;
      $("browseCurrentInput").value = res.current;
      $("browseList").innerHTML = res.entries
        .map(
          (e) => `
        <div class="browse-item" data-path="${encodeURIComponent(e.path)}" data-dir="${e.is_dir}">
          <span>${e.is_dir ? "📁" : "📄"} ${escapeHtml(e.name)}</span>
          <span class="mono helper-text">${e.is_dir ? "DIR" : fmtBytes(e.size)}</span>
        </div>`
        )
        .join("");
      document.querySelectorAll(".browse-item").forEach((el) => {
        el.addEventListener("click", () => {
          const p = decodeURIComponent(el.dataset.path);
          if (el.dataset.dir === "true") {
            loadBrowseDir(p);
          } else {
            applyBrowseSelection(p);
          }
        });
      });
    } catch (e) {
      alert(`Browse error: ${e.message}`);
    }
  }

  function applyBrowseSelection(path) {
    $("browseModal").classList.add("hidden");
    if (state.browseTarget === "source") {
      inspectSourcePath(path);
    } else if (state.browseTarget === "batch") {
      state.batchQueue.push({
        source_path: path,
        band_tag: $("bandTagSelect").value,
        color_mode: $("colorModeSelect").value,
        raw_override: getRawOverride(),
      });
      renderBatchQueue();
      updateBatchRoofline();
    } else if (state.browseTarget === "restore") {
      $("restoreManifestInput").value = path;
    }
  }

  $("browseSourceBtn").addEventListener("click", () => openBrowser("source"));
  $("batchBrowseAddBtn").addEventListener("click", () => openBrowser("batch"));
  $("browseRestoreBtn").addEventListener("click", () => openBrowser("restore"));
  $("closeBrowseBtn").addEventListener("click", () => $("browseModal").classList.add("hidden"));
  $("browseUpBtn").addEventListener("click", () => state.browseParent && loadBrowseDir(state.browseParent));
  $("browseGoBtn").addEventListener("click", () => loadBrowseDir($("browseCurrentInput").value.trim()));
  $("browseSelectDirBtn").addEventListener("click", () => applyBrowseSelection(state.browseCurrent));

  // ---------- Interactive Mouseover / Focus Tooltips ----------
  function initTooltips() {
    const tipEl = document.createElement("div");
    tipEl.id = "uiTooltip";
    tipEl.className = "ui-tooltip";
    tipEl.setAttribute("role", "tooltip");
    document.body.appendChild(tipEl);

    let activeTarget = null;

    function positionTooltip(target, clientX, clientY) {
      const margin = 10;
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const rect = tipEl.getBoundingClientRect();
      let left;
      let top;

      if (typeof clientX === "number" && typeof clientY === "number") {
        left = clientX + 14;
        top = clientY + 16;
      } else {
        const tr = target.getBoundingClientRect();
        left = tr.left + tr.width / 2 - rect.width / 2;
        top = tr.bottom + 8;
      }

      if (left + rect.width > vw - margin) {
        left = Math.max(margin, vw - rect.width - margin);
      }
      if (left < margin) left = margin;

      if (top + rect.height > vh - margin) {
        const tr = target.getBoundingClientRect();
        top = Math.max(margin, tr.top - rect.height - 8);
      }
      if (top < margin) top = margin;

      tipEl.style.left = `${Math.round(left)}px`;
      tipEl.style.top = `${Math.round(top)}px`;
    }

    function showTooltip(target, clientX, clientY) {
      const text = target && target.getAttribute("data-tip");
      if (!text) return;
      activeTarget = target;
      tipEl.textContent = text;
      tipEl.classList.add("visible");
      positionTooltip(target, clientX, clientY);
    }

    function hideTooltip() {
      activeTarget = null;
      tipEl.classList.remove("visible");
    }

    document.addEventListener("mouseover", (e) => {
      const el = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
      if (el) {
        showTooltip(el, e.clientX, e.clientY);
      } else if (activeTarget) {
        hideTooltip();
      }
    });

    document.addEventListener("mousemove", (e) => {
      if (activeTarget) {
        positionTooltip(activeTarget, e.clientX, e.clientY);
      }
    });

    document.addEventListener("mouseout", (e) => {
      if (!activeTarget) return;
      const related = e.relatedTarget && e.relatedTarget.closest ? e.relatedTarget.closest("[data-tip]") : null;
      if (related !== activeTarget) {
        hideTooltip();
      }
    });

    document.addEventListener("focusin", (e) => {
      const el = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
      if (el) showTooltip(el);
    });

    document.addEventListener("focusout", hideTooltip);
    document.addEventListener("scroll", hideTooltip, true);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") hideTooltip();
    });
  }

  // ---------- Init ----------
  initTooltips();
  loadHealthAndHardware();
})();