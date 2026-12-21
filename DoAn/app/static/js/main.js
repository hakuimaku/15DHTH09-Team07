/* Logic điều phối giao diện SPA 6 màn hình DA-07 (Minimalist Bootstrap 5 + Canvas 2D) */

(function () {
  "use strict";

  const state = {
    activeScreen: "screen-1",
    overview: null,
    chartMode: "sach",
    chartSort: "tong_giam",
    tableSearch: "",
    tableGroup: "tat_ca",
    tableSortKey: "lop",
    tableSortDir: "asc",
    selectedClass: "apple",
    sampleSplit: "train",
    sampleLimit: 12,
    sampleImgMode: "64",
    lastSamples: null,
    isLoadingOverview: false,
    isLoadingSamples: false,

    // Màn hình 2
    m2Loaded: false,
    m2Source: "dataset",
    m2Tap: "test",
    m2LopFilter: "tat_ca",
    m2Samples: [],
    m2SelectedIdx: null,
    m2UploadedFile: null,
    m2ReqSeq: 0,

    // Màn hình 3
    m3JobId: null,
    m3PollTimer: null,
    m3Running: false,
    m3HandledJobId: null,
    m3LastResult: null,
    m3History: [],
    m3F1SortKey: "f1",
    m3F1SortDir: "desc",

    // Màn hình 4
    m4Loaded: false,
    m4Data: null,
    m4Branch: "pixel",
    m4K: 20,
    m4F1Model: "tam_lop_tu_viet",
    m4ScatterAxes: "pc1_pc2",
    m4ScatterMode: "all",
    m4ScatterGroup: "tat_ca",
    m4SelectedColorPc: 1,
    m4ReconClass: "apple",
    m4ReconIdx: 0,
    m4ReconTimer: null,
    m4ReconSeq: 0,
    m4EigenRendered: false,

    // Màn hình 5
    m5Loaded: false,
    m5Data: null,
    m5View: "nhanh",
    m5Metric: "macro_f1",
    m5K: "toi_uu",
    m5Search: "",
    m5SortKey: null,
    m5SortDir: "desc",

    // Màn hình 6
    m6Loaded: false,
    m6Hierarchy: null,
    m6Tap: "test",
    m6Class: "pomegranate",
    m6Idx: 0,
    m6KPixel: 100,
    m6KColor: 93,
    m6ColorSpace: "hsv",
    m6ColorBins: 32,
    m6B8Mode: "hard",
    m6TreeBranch: "pixel",
    m6GroupFilter: "tat_ca",
    m6SelectedLeaf: null,
    m6ParallelTimer: null,
    m6LastParallel: null,
    m6ReqSeq: 0,
  };

  function el(id) {
    return document.getElementById(id);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showError(message) {
    const banner = el("error-banner");
    const msgEl = el("error-message");
    if (!banner || !msgEl) return;
    msgEl.textContent = message;
    banner.classList.remove("is-hidden");
  }

  function clearError() {
    const banner = el("error-banner");
    if (banner) {
      banner.classList.add("is-hidden");
    }
  }

  async function fetchJson(url, options) {
    const resp = await fetch(url, options || { headers: { Accept: "application/json" } });
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const body = await resp.json();
        if (body && body.detail) detail = `${detail} — ${body.detail}`;
      } catch (_err) {
        // Giữ thông báo HTTP mặc định.
      }
      throw new Error(detail);
    }
    return resp.json();
  }

  function bindSortableHeader(th, handler) {
    th.addEventListener("click", handler);
    th.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        handler();
      }
    });
  }

  function updateSortAria(tableSelector, activeKey, dir, attrName) {
    document.querySelectorAll(`${tableSelector} th[${attrName}]`).forEach((th) => {
      const key = th.getAttribute(attrName);
      if (key === activeKey) {
        th.setAttribute("aria-sort", dir === "asc" ? "ascending" : "descending");
      } else {
        th.setAttribute("aria-sort", "none");
      }
    });
  }

  function initTabs() {
    const buttons = document.querySelectorAll(".tab-btn[data-screen]");
    const panels = document.querySelectorAll(".screen-panel");

    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetId = btn.getAttribute("data-screen");
        state.activeScreen = targetId;
        clearError();
        buttons.forEach((b) => {
          const isCur = b === btn;
          b.classList.toggle("active", isCur);
          b.setAttribute("aria-selected", isCur ? "true" : "false");
        });
        panels.forEach((p) => p.classList.toggle("is-active", p.id === targetId));

        const sidebarEl = el("app-sidebar");
        if (sidebarEl && window.bootstrap && window.bootstrap.Offcanvas) {
          const oc = window.bootstrap.Offcanvas.getInstance(sidebarEl);
          if (oc) oc.hide();
        }

        requestAnimationFrame(() => {
          if (targetId === "screen-1" && state.overview) {
            renderChart();
          } else if (targetId === "screen-2" && !state.m2Loaded) {
            loadM2SampleList(false);
          } else if (targetId === "screen-3" && state.m3LastResult && window.DA07Charts) {
            window.DA07Charts.renderConfusionMatrix(
              el("m3-heatmap-canvas"),
              el("m3-heatmap-tooltip"),
              state.m3LastResult.cm_norm,
              state.m3LastResult.cm_raw,
              state.m3LastResult.ten_lop
            );
          } else if (targetId === "screen-4") {
            if (!state.m4Loaded) {
              loadM4Overview();
            } else {
              syncM4View(false);
            }
          } else if (targetId === "screen-5") {
            if (!state.m5Loaded) {
              loadM5Overview();
            } else {
              renderM5All();
            }
          } else if (targetId === "screen-6") {
            if (!state.m6Loaded) {
              loadM6Init();
            } else {
              renderM6Dendrogram();
              if (state.m6LastParallel) renderM6HsvChart(state.m6LastParallel);
            }
          }
        });
      });
    });
  }

  /* ==================== MÀN HÌNH 1 ==================== */
  function renderKpis(data) {
    const kpi = data.kpi;
    el("kpi-goc").textContent = kpi.tong_anh_goc.toLocaleString("vi-VN");
    el("kpi-goc-sub").textContent = `${kpi.kaggle_train_goc} / ${kpi.kaggle_val_goc} / ${kpi.kaggle_test_goc}`;

    el("kpi-loai").textContent = `-${kpi.tong_bi_loai.toLocaleString("vi-VN")} (${kpi.ty_le_bi_loai_phan_tram}%)`;
    el("kpi-loai-sub").textContent = `${kpi.trung_chinh_xac_loai} trùng · ${kpi.xung_dot_nhan_loai} xung đột`;

    el("kpi-sach").textContent = `${kpi.tong_anh_sach.toLocaleString("vi-VN")}`;
    el("kpi-sach-sub").textContent = `${kpi.so_lop} lớp · ${kpi.kich_thuoc_chuan}`;

    el("kpi-chia").textContent = `${kpi.train_sach.toLocaleString("vi-VN")} / ${kpi.val_sach} / ${kpi.test_sach}`;
    el("kpi-chia-sub").textContent = `${kpi.ty_le_chia_thuc_te.join("% / ")}%`;

    const btnGoc = el("btn-img-goc");
    if (btnGoc) {
      const coAnhGoc = Boolean(data.co_anh_goc);
      btnGoc.disabled = !coAnhGoc;
      btnGoc.title = coAnhGoc
        ? "Xem ảnh gốc đúng kích thước ban đầu"
        : "Không khả dụng vì thư mục data/raw chưa được tải về";
      if (!coAnhGoc && state.sampleImgMode === "goc") {
        state.sampleImgMode = "64";
        el("btn-img-64")?.classList.add("active");
        btnGoc.classList.remove("active");
      }
    }
  }

  function renderFilterOptions(data) {
    const groupSelect = el("filter-group");
    const classSelect = el("sample-class-select");
    const m2Filter = el("m2-lop-filter");

    if (groupSelect) {
      const current = groupSelect.value;
      groupSelect.innerHTML = `<option value="tat_ca">Tất cả ${data.ds_nhom_cha.length} nhóm</option>`;
      data.ds_nhom_cha.forEach((g) => {
        const opt = document.createElement("option");
        opt.value = g.ma_nhom;
        opt.textContent = `${g.ten_hien_thi} (${g.so_lop})`;
        groupSelect.appendChild(opt);
      });
      groupSelect.value = current || "tat_ca";
    }

    if (classSelect) {
      const currentClass = state.selectedClass;
      classSelect.innerHTML = `<option value="tat_ca">36 lớp (đại diện)</option>`;
      data.ds_lop.forEach((row) => {
        const opt = document.createElement("option");
        opt.value = row.lop;
        opt.textContent = `${row.lop} (${row.hop_le_duy_nhat})`;
        classSelect.appendChild(opt);
      });
      if (currentClass && data.ds_lop.some((r) => r.lop === currentClass)) {
        classSelect.value = currentClass;
      } else {
        state.selectedClass = data.ds_lop[0].lop;
        classSelect.value = state.selectedClass;
      }
    }

    if (m2Filter && m2Filter.options.length <= 1) {
      data.ds_lop.forEach((row) => {
        const opt = document.createElement("option");
        opt.value = row.lop;
        opt.textContent = row.lop;
        m2Filter.appendChild(opt);
      });
    }
  }

  function getSortedChartRows() {
    if (!state.overview) return [];
    const rows = [...state.overview.ds_lop];
    if (state.chartSort === "tong_giam") {
      rows.sort((a, b) => b.hop_le_duy_nhat - a.hop_le_duy_nhat || a.lop.localeCompare(b.lop));
    } else if (state.chartSort === "tong_tang") {
      rows.sort((a, b) => a.hop_le_duy_nhat - b.hop_le_duy_nhat || a.lop.localeCompare(b.lop));
    } else {
      rows.sort((a, b) => a.lop.localeCompare(b.lop));
    }
    return rows;
  }

  function renderChart() {
    if (!state.overview || !window.DA07Charts) return;
    const rows = getSortedChartRows();
    const series = window.DA07Charts.renderClassDistribution(
      el("class-dist-canvas"),
      el("class-dist-tooltip"),
      rows,
      {
        mode: state.chartMode,
        selectedClass: state.selectedClass,
        onSelectClass: (lop) => selectClassAndLoad(lop),
      }
    );

    const mm = state.overview.tom_tat_min_max;
    el("chart-summary-note").textContent =
      `Min: ${mm.it_nhat.lop} (${mm.it_nhat.hop_le_duy_nhat}) · Max: ${mm.nhieu_nhat.lop} (${mm.nhieu_nhat.hop_le_duy_nhat}) · Trung vị: ${mm.trung_vi_anh_sach}`;

    const legendEl = el("chart-legend");
    if (legendEl && Array.isArray(series)) {
      legendEl.innerHTML = series
        .map(
          (s) =>
            `<span class="d-inline-flex align-items-center gap-1"><span class="legend-swatch" style="background:${s.color};" aria-hidden="true"></span>${escapeHtml(s.label)}</span>`
        )
        .join("");
    }
  }

  function renderTable() {
    if (!state.overview) return;
    const kw = state.tableSearch.trim().toLowerCase();
    const groupFilter = state.tableGroup;

    const rows = state.overview.ds_lop.filter((r) => {
      const okGroup = groupFilter === "tat_ca" || r.nhom_cha === groupFilter;
      const okKw =
        !kw ||
        r.lop.toLowerCase().includes(kw) ||
        r.ten_nhom_cha.toLowerCase().includes(kw);
      return okGroup && okKw;
    });

    const key = state.tableSortKey;
    const dir = state.tableSortDir === "asc" ? 1 : -1;
    rows.sort((a, b) => {
      const va = a[key];
      const vb = b[key];
      if (typeof va === "number" && typeof vb === "number") {
        return (va - vb) * dir;
      }
      return String(va).localeCompare(String(vb)) * dir;
    });

    updateSortAria("#inventory-table", key, state.tableSortDir, "data-sort");
    el("table-count-note").textContent = `${rows.length}/${state.overview.ds_lop.length}`;

    const tbody = el("inventory-tbody");
    tbody.innerHTML = "";
    rows.forEach((r) => {
      const tr = document.createElement("tr");
      tr.className = "is-clickable";
      tr.tabIndex = 0;
      if (r.lop === state.selectedClass) {
        tr.classList.add("table-primary");
      }
      tr.innerHTML = `
        <td><strong>${escapeHtml(r.lop)}</strong></td>
        <td>${escapeHtml(r.ten_nhom_cha)}</td>
        <td class="text-end mono">${r.kaggle_tong_goc}</td>
        <td class="text-end mono">${r.tong_bi_loai}</td>
        <td class="text-end mono"><strong>${r.hop_le_duy_nhat}</strong></td>
        <td class="text-end mono">${r.train_sach}</td>
        <td class="text-end mono">${r.val_sach}</td>
        <td class="text-end mono">${r.test_sach}</td>
        <td class="text-end mono"><span class="swatch-dot" style="background:${r.mau_hex_trung_binh};" aria-hidden="true"></span>${r.h_trung_binh_do}° / ${r.s_trung_binh.toFixed(2)} / ${r.v_trung_binh.toFixed(2)}</td>
        <td class="mono">${escapeHtml(r.kich_thuoc_goc_trung_vi)}</td>
      `;
      tr.addEventListener("click", () => selectClassAndLoad(r.lop));
      tr.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          selectClassAndLoad(r.lop);
        }
      });
      tbody.appendChild(tr);
    });
  }

  function renderSamples(payload) {
    state.lastSamples = payload;
    const feat = payload.dac_trung_lop;

    el("mean-class-img").src = payload.anh_trung_binh_b64;
    el("mean-class-img").alt = `Ảnh trung bình lớp ${feat.lop}`;
    el("mean-class-title").textContent = feat.lop;
    el("mean-class-group").textContent = feat.ten_nhom_cha;

    const hsvText =
      feat.h_trung_binh_do !== null && feat.h_trung_binh_do !== undefined
        ? `${feat.h_trung_binh_do}° · S=${feat.s_trung_binh.toFixed(2)} · V=${feat.v_trung_binh.toFixed(2)}`
        : "36 lớp";

    el("mean-class-meta").innerHTML = `
      <div class="d-flex justify-content-between gap-2"><span class="text-secondary">Ảnh sạch:</span><span class="fw-semibold mono">${feat.hop_le_duy_nhat} (${feat.train_sach}/${feat.val_sach}/${feat.test_sach})</span></div>
      <div class="d-flex justify-content-between gap-2"><span class="text-secondary">HSV TB:</span><span class="fw-semibold mono"><span class="swatch-dot" style="background:${feat.mau_hex_trung_binh};" aria-hidden="true"></span>${hsvText}</span></div>
      <div class="d-flex justify-content-between gap-2"><span class="text-secondary">Cỡ gốc TV:</span><span class="fw-semibold mono">${escapeHtml(feat.kich_thuoc_goc_trung_vi)}</span></div>
    `;

    const grid = el("sample-grid");
    grid.innerHTML = "";
    payload.mau_anh.forEach((m) => {
      const col = document.createElement("div");
      col.className = "col";
      const srcImg = state.sampleImgMode === "goc" ? m.anh_goc_url : m.anh_64_b64;
      const sizeText = state.sampleImgMode === "goc" ? m.kich_thuoc_goc : `64×64 (${m.kich_thuoc_goc})`;

      col.innerHTML = `
        <div class="card h-100">
          <div class="sample-img-box">
            <img src="${srcImg}" alt="${escapeHtml(m.lop)}" loading="lazy" />
          </div>
          <div class="card-body p-2">
            <div class="small fw-semibold text-truncate">${escapeHtml(m.lop)}</div>
            <div class="text-secondary mono" style="font-size:0.78rem;">${escapeHtml(sizeText)}</div>
          </div>
        </div>
      `;
      grid.appendChild(col);
    });
  }

  function setControlsDisabled(disabled) {
    ["btn-refresh-samples", "sample-class-select", "sample-split-select", "sample-limit-select"].forEach(
      (id) => {
        const node = el(id);
        if (node) node.disabled = disabled;
      }
    );
  }

  async function loadSamples(randomOrder) {
    if (state.isLoadingSamples) return;
    state.isLoadingSamples = true;
    setControlsDisabled(true);
    try {
      const params = new URLSearchParams({
        lop: state.selectedClass || "tat_ca",
        tap: state.sampleSplit,
        so_luong: String(state.sampleLimit),
        ngau_nhien: randomOrder ? "true" : "false",
      });
      const payload = await fetchJson(`/api/du-lieu/mau-anh?${params.toString()}`);
      renderSamples(payload);
      clearError();
    } catch (err) {
      showError(err.message || "Không thể nạp ảnh mẫu.");
    } finally {
      state.isLoadingSamples = false;
      setControlsDisabled(false);
    }
  }

  async function loadOverview() {
    if (state.isLoadingOverview) return;
    state.isLoadingOverview = true;
    setControlsDisabled(true);
    try {
      const data = await fetchJson("/api/du-lieu/tong-quan");
      state.overview = data;
      renderKpis(data);
      renderFilterOptions(data);
      renderChart();
      renderTable();
      clearError();
      await loadSamples(false);
    } catch (err) {
      showError(err.message || "Không thể nạp tổng quan dữ liệu.");
    } finally {
      state.isLoadingOverview = false;
      setControlsDisabled(false);
    }
  }

  function selectClassAndLoad(lop) {
    state.selectedClass = lop;
    const sel = el("sample-class-select");
    if (sel) sel.value = lop;
    renderChart();
    renderTable();
    loadSamples(false);
  }

  /* ==================== MÀN HÌNH 2: PHÂN LOẠI ẢNH ==================== */
  async function loadM2SampleList(randomOrder) {
    try {
      const params = new URLSearchParams({
        tap: state.m2Tap,
        lop: state.m2LopFilter,
        so_luong: "24",
        ngau_nhien: randomOrder ? "true" : "false",
      });
      const data = await fetchJson(`/api/du-doan/danh-sach-mau?${params.toString()}`);
      state.m2Loaded = true;
      state.m2Samples = data.ds_mau || [];
      state.m2SelectedIdx = state.m2Samples.length > 0 ? state.m2Samples[0].chi_so : null;
      renderM2ThumbPicker();
      clearError();
      if (state.m2SelectedIdx !== null && state.m2Source === "dataset") {
        await runM2Predict(false);
      }
    } catch (err) {
      showError(err.message || "Không thể nạp mẫu dự đoán.");
    }
  }

  function renderM2ThumbPicker() {
    const picker = el("m2-thumb-picker");
    if (!picker) return;
    picker.innerHTML = "";
    state.m2Samples.forEach((m) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "thumb-btn";
      if (m.chi_so === state.m2SelectedIdx) {
        btn.classList.add("is-selected");
      }
      btn.innerHTML = `<img src="${m.anh_64_b64}" alt="${escapeHtml(m.lop)}" /><span class="thumb-label">${escapeHtml(m.lop)}</span>`;
      btn.addEventListener("click", () => {
        state.m2SelectedIdx = m.chi_so;
        renderM2ThumbPicker();
        runM2Predict(false);
      });
      picker.appendChild(btn);
    });
  }

  async function runM2Predict(forceRandom) {
    const reqSeq = ++state.m2ReqSeq;
    const btnRun = el("m2-btn-run");
    const btnRand = el("m2-btn-predict-random");
    const prevRunText = btnRun ? btnRun.textContent : "Dự đoán";
    if (btnRun) {
      btnRun.disabled = true;
      btnRun.textContent = "Đang dự đoán...";
    }
    if (btnRand) btnRand.disabled = true;
    if (forceRandom) {
      document.querySelectorAll("#m2-thumb-picker .thumb-btn").forEach((b) => b.classList.remove("is-selected"));
    }

    const nhanh = el("m2-nhanh-select").value;
    const moHinh = el("m2-mohinh-select").value;
    const cheDoB8 = el("m2-b8-chedo").value;

    try {
      let data;
      if (state.m2Source === "upload") {
        const file = state.m2UploadedFile;
        if (!file) {
          throw new Error("Chọn tệp ảnh trước khi dự đoán.");
        }
        if (file.size === 0) {
          throw new Error("Tệp ảnh tải lên bị rỗng.");
        }
        if (file.size > 10 * 1024 * 1024) {
          throw new Error("Ảnh tải lên vượt quá giới hạn 10 MB.");
        }
        if (file.type && !file.type.startsWith("image/")) {
          throw new Error("Tệp không phải định dạng ảnh.");
        }
        const fd = new FormData();
        fd.append("file", file);
        fd.append("nhanh", nhanh);
        fd.append("mo_hinh", moHinh);
        fd.append("che_do_b8", cheDoB8);
        data = await fetchJson("/api/du-doan/chay", { method: "POST", body: fd });
      } else {
        const payload = {
          nguon: "tap_du_lieu",
          tap: state.m2Tap,
          chi_so: forceRandom ? null : state.m2SelectedIdx,
          ngau_nhien: Boolean(forceRandom),
          nhanh,
          mo_hinh: moHinh,
          che_do_b8: cheDoB8,
        };
        data = await fetchJson("/api/du-doan/chay", {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "application/json" },
          body: JSON.stringify(payload),
        });
      }

      if (reqSeq !== state.m2ReqSeq) return;
      renderM2Result(data);
      clearError();
    } catch (err) {
      if (reqSeq !== state.m2ReqSeq) return;
      showError(err.message || "Lỗi dự đoán.");
    } finally {
      if (reqSeq === state.m2ReqSeq) {
        if (btnRun) {
          btnRun.disabled = false;
          btnRun.textContent = prevRunText === "Đang dự đoán..." ? "Dự đoán" : prevRunText;
        }
        if (btnRand) btnRand.disabled = false;
      }
    }
  }

  function renderM2Result(res) {
    const imgIn = el("m2-img-input");
    const imgPred = el("m2-img-pred-mean");
    imgIn.src = res.anh_dau_vao_64_b64;
    imgIn.alt = res.nhan_that ? `Ảnh 64×64 nhãn ${res.nhan_that}` : "Ảnh đầu vào 64×64";
    imgPred.src = res.anh_trung_binh_du_doan_b64;
    imgPred.alt = `Tâm lớp ${res.top1_lop}`;

    el("m2-label-input").textContent = res.nhan_that
      ? `${res.nhan_that} (${res.ten_nhom_nhan_that})`
      : `${res.kich_thuoc_goc} → 64×64`;
    el("m2-label-pred").textContent = `${res.top1_lop} (${(res.top1_xac_suat * 100).toFixed(1)}%)`;

    const badge = el("m2-verdict-badge");
    if (res.dung_top1 === true) {
      badge.className = "badge text-bg-success fs-6";
      badge.textContent = "Đúng Top-1";
    } else if (res.dung_top5 === true) {
      badge.className = "badge text-bg-warning text-dark fs-6";
      badge.textContent = "Đúng Top-5";
    } else if (res.dung_top1 === false) {
      badge.className = "badge text-bg-danger fs-6";
      badge.textContent = "Nhầm lớp";
    } else {
      badge.className = "badge text-bg-secondary fs-6";
      badge.textContent = res.top1_lop;
    }

    const b8Panel = el("m2-b8-panel");
    if (res.tang1_du_doan) {
      const t1 = res.tang1_du_doan;
      const top3Nhom = t1.ds_nhom
        .slice(0, 3)
        .map((g) => `${g.ten_hien_thi} (${(g.xac_suat * 100).toFixed(1)}%)`)
        .join(" · ");
      b8Panel.classList.remove("is-hidden");
      b8Panel.innerHTML = `<strong>Phân tầng 2 bậc — Tầng 1 (${escapeHtml(t1.che_do)}):</strong> ${escapeHtml(t1.ten_hien_thi)} (${(t1.xac_suat * 100).toFixed(1)}%) — <span class="text-secondary">${escapeHtml(top3Nhom)}</span>`;
    } else {
      b8Panel.classList.add("is-hidden");
    }

    const showDist = res.mo_hinh === "tam_lop_tu_viet";
    const top5Heading = el("m2-top5-heading");
    if (top5Heading) {
      top5Heading.textContent = showDist
        ? "Top-5 xác suất & khoảng cách Euclid"
        : "Top-5 xác suất dự đoán";
    }

    const top5El = el("m2-top5-list");
    top5El.innerHTML = res.top5
      .map((item, idx) => {
        const pct = Math.max(0, Math.min(100, item.xac_suat * 100));
        const metricText = showDist
          ? `${pct.toFixed(1)}% · d=${item.khoang_cach_euclid.toFixed(3)}`
          : `${pct.toFixed(1)}%`;
        return `
          <div class="p-2 surface-muted">
            <div class="d-flex justify-content-between align-items-center flex-wrap gap-1 mb-1">
              <span><strong>#${idx + 1} ${escapeHtml(item.lop)}</strong> <span class="small text-secondary">(${escapeHtml(item.ten_nhom_cha)})</span></span>
              <span class="mono">${metricText}</span>
            </div>
            <div class="progress" style="height: 8px;" role="progressbar" aria-label="Xác suất ${escapeHtml(item.lop)}" aria-valuenow="${pct.toFixed(0)}" aria-valuemin="0" aria-valuemax="100">
              <div class="progress-bar" style="width:${pct.toFixed(1)}%;"></div>
            </div>
          </div>
        `;
      })
      .join("");

    const cmpEl = el("m2-compare4-grid");
    cmpEl.innerHTML = (res.doi_chieu_4_mo_hinh || [])
      .map((m) => {
        let statusTag = "";
        if (m.dung_top1 === true) {
          statusTag = `<span class="badge text-bg-success">Đúng</span>`;
        } else if (m.dung_top1 === false) {
          statusTag = `<span class="badge text-bg-danger">Sai</span>`;
        }
        return `
          <div class="col">
            <div class="card h-100">
              <div class="card-body p-2">
                <div class="d-flex justify-content-between align-items-center gap-2 mb-1">
                  <strong>${escapeHtml(m.ten_mo_hinh)}</strong>
                  ${statusTag}
                </div>
                <div class="mono"><strong>${escapeHtml(m.top1_lop)}</strong> (${(m.top1_xac_suat * 100).toFixed(1)}%) · ${m.thoi_gian_ms} ms</div>
                <div class="small text-secondary">Top-3: ${escapeHtml(m.top3_lop.join(", "))}</div>
              </div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  /* ==================== MÀN HÌNH 3: HUẤN LUYỆN ==================== */
  function syncM3BranchBounds() {
    const nhanhEl = el("m3-nhanh");
    const heMauEl = el("m3-he-mau");
    const bEl = el("m3-khoang-b");
    const kEl = el("m3-k-pca");
    const kValEl = el("m3-k-val");
    if (!nhanhEl || !kEl) return;

    const isPixelOnly = nhanhEl.value === "pixel";
    if (!state.m3Running) {
      if (heMauEl) heMauEl.disabled = isPixelOnly;
      if (bEl) bEl.disabled = isPixelOnly;
    }
    const B = bEl ? Number(bEl.value) || 32 : 32;
    const maxK = nhanhEl.value === "bieu_do_mau" ? 3 * B - 3 : 200;
    kEl.max = String(maxK);
    if (Number(kEl.value) > maxK) {
      kEl.value = String(maxK);
    }
    if (kValEl) kValEl.textContent = kEl.value;
  }

  function setM3Running(running) {
    state.m3Running = running;
    el("m3-btn-start").disabled = running;
    el("m3-btn-stop").disabled = !running;
    ["m3-so-mau", "m3-nhanh", "m3-he-mau", "m3-khoang-b", "m3-k-pca", "m3-mo-hinh"].forEach((id) => {
      const node = el(id);
      if (node) node.disabled = running;
    });
    if (!running) syncM3BranchBounds();
    const pWrap = el("m3-progress-wrap");
    if (pWrap) pWrap.classList.toggle("is-hidden", !running);
    const tab3 = el("tab-screen-3");
    if (tab3) {
      let badge = tab3.querySelector(".m3-run-badge");
      if (running) {
        if (!badge) {
          badge = document.createElement("span");
          badge.className = "badge text-bg-warning text-dark ms-auto m3-run-badge";
          badge.textContent = "Đang chạy";
          tab3.appendChild(badge);
        }
      } else if (badge) {
        badge.remove();
      }
    }
  }

  function clearM3PollTimer() {
    if (state.m3PollTimer) {
      clearTimeout(state.m3PollTimer);
      state.m3PollTimer = null;
    }
  }

  async function startM3Training() {
    clearError();
    clearM3PollTimer();
    state.m3HandledJobId = null;

    const payload = {
      so_mau_train: Number(el("m3-so-mau").value),
      nhanh: el("m3-nhanh").value,
      he_mau: el("m3-he-mau").value,
      so_khoang_B: Number(el("m3-khoang-b").value),
      k_pca: Number(el("m3-k-pca").value),
      mo_hinh: el("m3-mo-hinh").value,
      che_do_b8: "hard",
    };

    const bar = el("m3-progress-bar");
    if (bar) {
      bar.style.width = "0%";
      bar.textContent = "0%";
      if (bar.parentElement) bar.parentElement.setAttribute("aria-valuenow", "0");
    }
    const statusEl = el("m3-status-text");
    if (statusEl) {
      statusEl.textContent = "Đang khởi chạy huấn luyện...";
      statusEl.classList.remove("is-hidden");
    }

    setM3Running(true);

    try {
      const started = await fetchJson("/api/huan-luyen/bat-dau", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(payload),
      });
      state.m3JobId = started.job_id;
      await pollM3Status(started.job_id);
    } catch (err) {
      setM3Running(false);
      if (statusEl) statusEl.classList.add("is-hidden");
      showError(err.message || "Không thể huấn luyện.");
    }
  }

  async function pollM3Status(expectedJobId) {
    const jobId = expectedJobId || state.m3JobId;
    if (!jobId || jobId !== state.m3JobId || state.m3HandledJobId === jobId) return;
    clearM3PollTimer();
    try {
      const st = await fetchJson(`/api/huan-luyen/trang-thai/${jobId}`);
      if (jobId !== state.m3JobId || state.m3HandledJobId === jobId) return;
      const pct = Math.max(0, Math.min(100, Number(st.phan_tram || 0)));
      const bar = el("m3-progress-bar");
      bar.style.width = `${pct}%`;
      bar.textContent = `${pct}%`;
      if (bar.parentElement) bar.parentElement.setAttribute("aria-valuenow", String(Math.round(pct)));

      const statusEl = el("m3-status-text");
      if (statusEl && Array.isArray(st.nhat_ky) && st.nhat_ky.length > 0) {
        statusEl.textContent = st.nhat_ky[st.nhat_ky.length - 1];
        statusEl.classList.remove("is-hidden");
      }

      if (st.trang_thai === "hoan_tat") {
        state.m3HandledJobId = jobId;
        setM3Running(false);
        renderM3Result(st.cau_hinh, st.ket_qua);
      } else if (st.trang_thai === "da_dung") {
        state.m3HandledJobId = jobId;
        setM3Running(false);
        if (statusEl) {
          statusEl.textContent = "Đã dừng huấn luyện theo yêu cầu.";
          statusEl.classList.remove("is-hidden");
        }
      } else if (st.trang_thai === "loi") {
        state.m3HandledJobId = jobId;
        setM3Running(false);
        showError(st.thong_bao_loi || "Huấn luyện thất bại.");
      } else {
        // Polling tuần tự mỗi 500 ms sau khi request trước kết thúc để tránh chồng lặp async.
        state.m3PollTimer = setTimeout(() => pollM3Status(jobId), 500);
      }
    } catch (err) {
      if (jobId !== state.m3JobId) return;
      state.m3HandledJobId = jobId;
      setM3Running(false);
      showError(err.message || "Mất kết nối khi lấy kết quả huấn luyện.");
    }
  }

  async function stopM3Training() {
    if (!state.m3JobId) return;
    const jobId = state.m3JobId;
    clearM3PollTimer();
    try {
      await fetchJson(`/api/huan-luyen/dung/${jobId}`, { method: "POST" });
      await pollM3Status(jobId);
    } catch (err) {
      showError(err.message || "Không thể dừng.");
    }
  }

  function renderM3Result(cfg, kq) {
    if (!kq) return;
    state.m3LastResult = kq;
    el("m3-kpi-f1").textContent = kq.macro_f1.toFixed(4);
    el("m3-kpi-acc").textContent = kq.accuracy.toFixed(4);
    el("m3-kpi-top3").textContent = kq.top3_accuracy.toFixed(4);
    el("m3-kpi-var").textContent = `${(kq.phuong_sai_tich_luy * 100).toFixed(1)}% · ${kq.thoi_gian_giay}s`;

    state.m3History.unshift({
      cau_hinh: `${cfg.nhanh} + ${cfg.mo_hinh} (${cfg.he_mau.toUpperCase()} B=${cfg.so_khoang_B})`,
      so_mau: kq.so_mau_train_thuc_te,
      k: kq.k_thuc_te,
      macro_f1: kq.macro_f1,
      top3: kq.top3_accuracy,
      thoi_gian: kq.thoi_gian_giay,
    });
    renderM3History();
    renderM3F1Table();

    if (window.DA07Charts) {
      window.DA07Charts.renderConfusionMatrix(
        el("m3-heatmap-canvas"),
        el("m3-heatmap-tooltip"),
        kq.cm_norm,
        kq.cm_raw,
        kq.ten_lop
      );
    }
  }

  function renderM3History() {
    const tbody = el("m3-history-tbody");
    if (!tbody) return;
    tbody.innerHTML = state.m3History
      .map(
        (h) => `
      <tr>
        <td>${escapeHtml(h.cau_hinh)}</td>
        <td class="text-end mono">${h.so_mau}</td>
        <td class="text-end mono">${h.k}</td>
        <td class="text-end mono"><strong>${h.macro_f1.toFixed(4)}</strong></td>
        <td class="text-end mono">${h.top3.toFixed(4)}</td>
        <td class="text-end mono">${h.thoi_gian}s</td>
      </tr>
    `
      )
      .join("");
  }

  function renderM3F1Table() {
    if (!state.m3LastResult) return;
    const rows = [...state.m3LastResult.f1_theo_lop];
    const key = state.m3F1SortKey;
    const dir = state.m3F1SortDir === "asc" ? 1 : -1;
    rows.sort((a, b) => {
      if (typeof a[key] === "number" && typeof b[key] === "number") {
        return (a[key] - b[key]) * dir;
      }
      return String(a[key]).localeCompare(String(b[key])) * dir;
    });

    updateSortAria("#m3-f1-table", key, state.m3F1SortDir, "data-m3-sort");
    el("m3-f1-tbody").innerHTML = rows
      .map(
        (r) => `
      <tr>
        <td><strong>${escapeHtml(r.lop)}</strong></td>
        <td>${escapeHtml(r.ten_nhom_cha)}</td>
        <td class="text-end mono">${r.so_mau_val}</td>
        <td class="text-end mono"><strong>${r.f1.toFixed(4)}</strong></td>
      </tr>
    `
      )
      .join("");
  }

  /* ==================== MÀN HÌNH 4: GIẢM CHIỀU PCA ==================== */
  async function loadM4Overview() {
    try {
      const data = await fetchJson("/api/giam-chieu/tong-quan");
      state.m4Data = data;
      state.m4Loaded = true;
      initM4Controls(data);
      syncM4View(true);
      clearError();
    } catch (err) {
      showError(err.message || "Không thể nạp dữ liệu PCA.");
    }
  }

  function initM4Controls(data) {
    const grpSel = el("m4-scatter-group");
    if (grpSel && grpSel.options.length <= 1) {
      data.scatter.ds_nhom.forEach((g) => {
        const opt = document.createElement("option");
        opt.value = String(g.nhom_id);
        opt.textContent = g.ten_hien_thi;
        grpSel.appendChild(opt);
      });
    }

    const reconSel = el("m4-recon-class");
    if (reconSel && reconSel.options.length === 0) {
      data.scatter.ten_lop.forEach((ten) => {
        const opt = document.createElement("option");
        opt.value = ten;
        opt.textContent = ten;
        reconSel.appendChild(opt);
      });
      reconSel.value = state.m4ReconClass;
    }

    const pcColorSel = el("m4-pc-color-select");
    if (pcColorSel && pcColorSel.options.length === 0) {
      data.thanh_phan_16.bieu_do_mau.forEach((pc) => {
        const opt = document.createElement("option");
        opt.value = String(pc.pc);
        opt.textContent = `PC${pc.pc} (${pc.evr_phan_tram}% · H:${pc.ty_trong_h}% S:${pc.ty_trong_s}% V:${pc.ty_trong_v}%)`;
        pcColorSel.appendChild(opt);
      });
    }

    const legendEl = el("m4-scatter-legend");
    if (legendEl) {
      const symMap = { circle: "●", triangle: "▲", square: "■", diamond: "◆", cross: "✚", star: "★" };
      legendEl.innerHTML = data.scatter.ds_nhom
        .map((g) => `<span class="d-inline-flex align-items-center gap-1"><strong style="color:${g.mau};" aria-hidden="true">${symMap[g.ky_hieu] || "●"}</strong> ${escapeHtml(g.ten_hien_thi)}</span>`)
        .join("");
    }

    const anglesTbody = el("m4-angles-tbody");
    if (anglesTbody) {
      const rowsM10 = data.goc_chinh.filter((r) => r.so_chieu_m === 10);
      anglesTbody.innerHTML = rowsM10
        .map(
          (r) => `
        <tr>
          <td>${r.nhanh === "pixel" ? "Điểm ảnh thô" : "Biểu đồ màu HSV"}</td>
          <td>${escapeHtml(r.ten_doi_sanh)}</td>
          <td class="text-end mono">${r.goc_min_do.toFixed(2)}°</td>
          <td class="text-end mono"><strong>${r.goc_tb_do.toFixed(2)}°</strong></td>
          <td class="text-end mono">${r.goc_max_do.toFixed(2)}°</td>
        </tr>
      `
        )
        .join("");
    }
  }

  function updateM4BranchBounds() {
    if (!state.m4Data) return;
    const maxK = state.m4Branch === "bieu_do_mau" ? state.m4Data.phuong_sai.tran_mau : state.m4Data.phuong_sai.k_max_pixel;
    if (state.m4K > maxK) state.m4K = maxK;
    const slider = el("m4-k-slider");
    if (slider) {
      slider.max = String(maxK);
      slider.value = String(state.m4K);
    }
    document.querySelectorAll("[data-m4-k]").forEach((btn) => {
      const kv = Number(btn.getAttribute("data-m4-k"));
      btn.disabled = kv > maxK;
      btn.classList.toggle("active", kv === state.m4K);
    });
  }

  function syncM4View(triggerRecon, redrawScatter = true) {
    if (!state.m4Data) return;
    updateM4BranchBounds();
    const pv = state.m4Data.phuong_sai;
    const k = state.m4K;
    const isColor = state.m4Branch === "bieu_do_mau";
    const D = isColor ? pv.chieu_goc_mau : pv.chieu_goc_pixel;
    const arrVar = isColor ? pv.cum_var_mau : pv.cum_var_pixel;
    const varPct = Number(arrVar[k - 1] || 0) * 100;
    const compPct = (1 - k / D) * 100;

    el("m4-k-display").textContent = `k = ${k}`;
    el("m4-kpi-k").textContent = `${k} / ${D.toLocaleString("vi-VN")}`;
    el("m4-kpi-k-sub").textContent = isColor ? `Trần hạng ${pv.tran_mau}d` : `2.025 mẫu Train`;
    el("m4-kpi-comp").textContent = `${compPct.toFixed(1)}%`;
    el("m4-kpi-comp-sub").textContent = `Giảm ${(D / k).toFixed(1)}×`;
    el("m4-kpi-var").textContent = `${varPct.toFixed(2)}%`;
    const moc = isColor ? pv.moc_mau : pv.moc_pixel;
    el("m4-kpi-var-sub").textContent = `90%: k=${moc.k90} · 95%: k=${moc.k95}`;

    const curve = ((state.m4Data.duong_cong_f1[state.m4F1Model] || {})[state.m4Branch]) || [];
    if (curve.length > 0) {
      const nearest = curve.reduce((best, pt) => (Math.abs(pt.k - k) < Math.abs(best.k - k) ? pt : best), curve[0]);
      el("m4-kpi-f1").textContent = nearest.macro_f1.toFixed(4);
      el("m4-kpi-f1-sub").textContent = `k=${nearest.k} · Top-3: ${nearest.top3.toFixed(4)}`;
    } else {
      el("m4-kpi-f1").textContent = "—";
      el("m4-kpi-f1-sub").textContent = "—";
    }

    if (window.DA07Charts) {
      window.DA07Charts.renderVarianceCurve(el("m4-var-canvas"), pv, state.m4Branch, k);
      window.DA07Charts.renderMacroF1Curve(el("m4-f1-canvas"), state.m4Data.duong_cong_f1, state.m4F1Model, state.m4Branch, k);
      if (redrawScatter) {
        window.DA07Charts.renderPcaScatter(el("m4-scatter-canvas"), el("m4-scatter-tooltip"), state.m4Data.scatter, {
          branch: state.m4Branch,
          axes: state.m4ScatterAxes,
          mode: state.m4ScatterMode,
          groupFilter: state.m4ScatterGroup,
        });
      }
    }

    renderM4Pc16(!redrawScatter);
    if (triggerRecon) {
      scheduleM4Reconstruction();
    }
  }

  function renderM4Pc16(kOnlyUpdate = false) {
    if (!state.m4Data) return;
    const isColor = state.m4Branch === "bieu_do_mau";
    el("m4-eigen-grid").classList.toggle("is-hidden", isColor);
    el("m4-color-pc-wrap").classList.toggle("is-hidden", !isColor);
    el("m4-pc-color-select").classList.toggle("is-hidden", !isColor);

    if (!isColor) {
      el("m4-pc16-title").textContent = "16 Eigenfruits đầu tiên";
      el("m4-pc16-sub").textContent = `Đang giữ ≤ k=${state.m4K}`;
      const gridEl = el("m4-eigen-grid");
      if (!state.m4EigenRendered || gridEl.children.length === 0) {
        const list = state.m4Data.thanh_phan_16.pixel;
        gridEl.innerHTML = list
          .map(
            (item) => `
          <div class="eigen-item ${item.pc <= state.m4K ? "is-included" : ""}" data-eigen-pc="${item.pc}">
            <img src="${item.anh_b64}" alt="PC${item.pc}" />
            <div class="eigen-caption mono">PC${item.pc} (${item.evr_phan_tram}%)</div>
          </div>
        `
          )
          .join("");
        state.m4EigenRendered = true;
      } else {
        gridEl.querySelectorAll(".eigen-item[data-eigen-pc]").forEach((node) => {
          const pcNum = Number(node.getAttribute("data-eigen-pc"));
          node.classList.toggle("is-included", pcNum <= state.m4K);
        });
      }
    } else if (!kOnlyUpdate) {
      const pcObj = state.m4Data.thanh_phan_16.bieu_do_mau.find((x) => x.pc === state.m4SelectedColorPc) || state.m4Data.thanh_phan_16.bieu_do_mau[0];
      el("m4-pc16-title").textContent = `Trọng số PC${pcObj.pc} (HSV 96d)`;
      el("m4-pc16-sub").textContent = `Phương sai: ${pcObj.evr_phan_tram}% (tích lũy ${pcObj.cum_phan_tram}%)`;
      if (window.DA07Charts) {
        window.DA07Charts.renderColorPcWeights(el("m4-color-pc-canvas"), pcObj, state.m4Data.thanh_phan_16.so_khoang_B);
      }
    }
  }

  function scheduleM4Reconstruction() {
    if (state.m4ReconTimer) clearTimeout(state.m4ReconTimer);
    state.m4ReconTimer = setTimeout(loadM4Reconstruction, 90);
  }

  async function loadM4Reconstruction() {
    const reqSeq = ++state.m4ReconSeq;
    const metricsEl = el("m4-recon-metrics");
    if (metricsEl) {
      metricsEl.innerHTML = `<span class="text-secondary">Đang tái tạo ở k=${state.m4K}...</span>`;
    }
    try {
      const params = new URLSearchParams({
        nhanh: state.m4Branch,
        k: String(state.m4K),
        tap: "test",
        lop: state.m4ReconClass,
        chi_so: String(state.m4ReconIdx),
      });
      const res = await fetchJson(`/api/giam-chieu/tai-tao?${params.toString()}`);
      if (reqSeq !== state.m4ReconSeq) return;
      const isColor = res.nhanh === "bieu_do_mau";

      el("m4-recon-pixel-box").classList.toggle("is-hidden", isColor);
      el("m4-recon-color-box").classList.toggle("is-hidden", !isColor);

      if (!isColor) {
        el("m4-img-orig").src = res.anh_goc_64_b64;
        el("m4-img-orig").alt = `Gốc ${res.nhan_that}`;
        el("m4-img-recon").src = res.anh_tai_tao_b64;
        el("m4-img-recon").alt = `Tái tạo k=${res.k_thuc_te}`;
        el("m4-img-resid").src = res.anh_phan_du_b64;
        el("m4-img-resid").alt = "Phần dư tái tạo";
        el("m4-title-recon").textContent = `k=${res.k_thuc_te} PC`;
        el("m4-lbl-orig").textContent = `${res.nhan_that}`;
        el("m4-lbl-recon").textContent = `${(res.phuong_sai_tich_luy * 100).toFixed(1)}% PV`;
        el("m4-lbl-resid").textContent = `Sai số ${(res.sai_so_tuong_doi * 100).toFixed(1)}%`;
      } else {
        const renderer = window.DA07Canvas || window.DA07Charts;
        if (renderer) {
          renderer.renderColorReconstruction(
            el("m4-recon-color-canvas"),
            res.hist_goc,
            res.hist_tai_tao,
            state.m4Data.thanh_phan_16.so_khoang_B,
            "hsv"
          );
        }
      }

      const top3Str = res.top3_tai_k.map((t, i) => `#${i + 1} ${t.lop} (${(t.xac_suat * 100).toFixed(1)}%)`).join(" · ");
      if (metricsEl) {
        metricsEl.innerHTML = `
          <strong>${escapeHtml(res.nhan_that)}</strong> · <span class="mono">RMSE=${res.rmse.toFixed(4)}</span> ·
          Tâm lớp (k=${res.k_thuc_te}): <span class="badge ${res.dung_top1_tai_k ? "text-bg-success" : "text-bg-danger"}">${res.dung_top1_tai_k ? "Đúng" : "Sai"}</span>
          <span class="mono ms-1">${escapeHtml(top3Str)}</span>
        `;
      }
      clearError();
    } catch (err) {
      if (reqSeq !== state.m4ReconSeq) return;
      showError(err.message || "Lỗi tái tạo PCA.");
    }
  }

  /* ==================== MÀN HÌNH 5: KẾT QUẢ THỰC NGHIỆM ==================== */
  async function loadM5Overview() {
    try {
      const data = await fetchJson("/api/ket-qua/tong-quan");
      state.m5Data = data;
      state.m5Loaded = true;
      renderM5All();
      clearError();
    } catch (err) {
      showError(err.message || "Không thể nạp dữ liệu kết quả.");
    }
  }

  function formatBranchLabel(code) {
    const map = {
      pixel: "● N1: Điểm ảnh",
      pixel_khong_pca: "● N1: Pixel gốc",
      bieu_do_mau: "■ N2: Màu HSV",
      ghep_chuan_hoa: "▲ N3: Ghép chuẩn hóa",
      ghep_tho: "Ghép thô",
      b8_pixel: "● Phân tầng: Pixel + LDA",
      b8_bieu_do_mau: "■ Phân tầng: HSV + LDA",
      b8_ghep_chuan_hoa: "▲ Phân tầng: Ghép + LDA",
    };
    return map[code] || code;
  }

  function formatModelLabel(code) {
    const map = {
      tam_lop_tu_viet: "Tâm lớp",
      knn_sklearn: "k-NN (k=5)",
      logreg_sklearn: "LogReg",
      phan_tang_pca_lda_rieng_hard: "Phân tầng (Hard)",
    };
    return map[code] || code;
  }

  function renderM5Kpis() {
    const d = state.m5Data;
    if (!d) return;
    const bestTest = d.test_cuoi.reduce((best, r) => ((r.test_macro_f1 || 0) > (best.test_macro_f1 || 0) ? r : best), d.test_cuoi[0]);
    el("m5-kpi-best-test").textContent = `${bestTest.test_macro_f1.toFixed(4)}`;
    el("m5-kpi-best-sub").textContent = `${formatBranchLabel(bestTest.nhanh)} + ${formatModelLabel(bestTest.mo_hinh)}`;

    const tlPx = d.test_cuoi.find((r) => r.nhanh === "pixel" && r.mo_hinh === "tam_lop_tu_viet");
    const tlFu = d.test_cuoi.find((r) => r.nhanh === "ghep_chuan_hoa" && r.mo_hinh === "tam_lop_tu_viet");
    const lrFu = d.test_cuoi.find((r) => r.nhanh === "ghep_chuan_hoa" && r.mo_hinh === "logreg_sklearn");
    const lrPx = d.test_cuoi.find((r) => r.nhanh === "pixel" && r.mo_hinh === "logreg_sklearn");
    if (tlPx && tlFu) {
      const gain = tlFu.test_macro_f1 - tlPx.test_macro_f1;
      const sign = gain >= 0 ? "+" : "";
      el("m5-kpi-fusion-gain").textContent = `${sign}${gain.toFixed(4)} F1`;
      let sub = `Tâm lớp: ${tlPx.test_macro_f1.toFixed(3)} → ${tlFu.test_macro_f1.toFixed(3)}`;
      if (lrFu && lrPx) {
        const lrGain = lrFu.test_macro_f1 - lrPx.test_macro_f1;
        const lrSign = lrGain >= 0 ? "+" : "";
        sub += ` · LogReg: ${lrSign}${lrGain.toFixed(3)}`;
      }
      el("m5-kpi-fusion-sub").textContent = sub;
    }

    const b8Fu = d.test_cuoi.find((r) => r.nhanh === "b8_ghep_chuan_hoa");
    if (b8Fu && tlFu) {
      const gainB8 = b8Fu.test_macro_f1 - tlFu.test_macro_f1;
      el("m5-kpi-b8-gain").textContent = `+${gainB8.toFixed(4)} F1`;
      el("m5-kpi-b8-sub").textContent = `Tâm lớp: ${tlFu.test_macro_f1.toFixed(3)} → ${b8Fu.test_macro_f1.toFixed(3)}`;
    }

    const sigCount = d.kiem_dinh.filter((r) => r.y_nghia_005_wilcoxon || r.y_nghia_005_mcnemar).length;
    el("m5-kpi-sig-tests").textContent = `${sigCount} / ${d.kiem_dinh.length} cặp`;
    el("m5-kpi-sig-sub").textContent = "Wilcoxon / McNemar";
  }

  function renderM5MainChart() {
    if (!state.m5Data || !window.DA07Charts) return;
    const d = state.m5Data;
    const view = state.m5View;
    const metric = state.m5Metric;
    const kChoice = state.m5K;
    const legendEl = el("m5-main-legend");
    const metricLabel = metric === "macro_f1" ? "macro-F1" : metric === "accuracy" ? "Accuracy" : "Top-3";

    if (view === "nhanh" || view === "kiem_dinh") {
      const models = ["tam_lop_tu_viet", "knn_sklearn", "logreg_sklearn"];
      const branches = ["pixel", "bieu_do_mau", "ghep_chuan_hoa"];
      const meanKey = metric === "macro_f1" ? "macro_f1_mean" : metric === "accuracy" ? "accuracy_mean" : "top3_mean";
      const stdKey = metric === "macro_f1" ? "macro_f1_std" : metric === "accuracy" ? "accuracy_std" : "top3_std";

      const groups = models.map((mh) => {
        const values = {};
        branches.forEach((nh) => {
          const candidates = d.hai_nhanh.filter((r) => r.mo_hinh === mh && r.nhanh === nh && r[meanKey] !== null);
          let chosen = null;
          if (kChoice === "toi_uu") {
            chosen = candidates.reduce((b, r) => (!b || r[meanKey] > b[meanKey] ? r : b), null);
          } else if (kChoice === "93") {
            const targetK = nh === "bieu_do_mau" ? 93 : 100;
            chosen = candidates.find((r) => r.k === targetK) || candidates[candidates.length - 1];
          } else {
            chosen = candidates.find((r) => r.k === Number(kChoice)) || candidates[0];
          }
          if (chosen) {
            values[nh] = { mean: chosen[meanKey], std: chosen[stdKey] || 0, extra: `k=${chosen.k}` };
          }
        });
        return { label: formatModelLabel(mh), subLabel: "Val", values };
      });

      el("m5-main-chart-title").textContent = `3 nhánh trên Validation — ${metricLabel}`;
      const series = [
        { key: "pixel", label: "● N1: Điểm ảnh", color: "#1b4965", shape: "circle" },
        { key: "bieu_do_mau", label: "■ N2: Màu HSV", color: "#9c4a1a", shape: "square" },
        { key: "ghep_chuan_hoa", label: "▲ N3: Ghép chuẩn hóa", color: "#1b5e3a", shape: "triangle" },
      ];
      window.DA07Charts.renderGroupedComparisonChart(el("m5-main-canvas"), el("m5-main-tooltip"), groups, {
        series,
        yLabel: metricLabel,
      });
      legendEl.innerHTML = series
        .map((s) => `<span class="d-inline-flex align-items-center gap-1"><span class="legend-swatch" style="background:${s.color};" aria-hidden="true"></span>${escapeHtml(s.label)}</span>`)
        .join("");
    } else if (view === "test") {
      const models = ["tam_lop_tu_viet", "knn_sklearn", "logreg_sklearn"];
      const branches = ["pixel", "bieu_do_mau", "ghep_chuan_hoa"];
      const testKey = metric === "macro_f1" ? "test_macro_f1" : metric === "accuracy" ? "test_accuracy" : "test_top3_accuracy";
      const groups = models.map((mh) => {
        const values = {};
        branches.forEach((nh) => {
          const row = d.test_cuoi.find((r) => r.mo_hinh === mh && r.nhanh === nh);
          if (row) values[nh] = { mean: row[testKey], std: 0, extra: `k=${row.k_chon_tu_val}` };
        });
        return { label: formatModelLabel(mh), subLabel: "Test", values };
      });
      const b8GroupValues = {};
      [["b8_pixel", "pixel"], ["b8_bieu_do_mau", "bieu_do_mau"], ["b8_ghep_chuan_hoa", "ghep_chuan_hoa"]].forEach(([src, dst]) => {
        const row = d.test_cuoi.find((r) => r.nhanh === src);
        if (row) b8GroupValues[dst] = { mean: row[testKey], std: 0, extra: `k=${row.k_chon_tu_val}` };
      });
      groups.push({ label: "Phân tầng (LDA)", subLabel: "Test", values: b8GroupValues });

      el("m5-main-chart-title").textContent = `Kết quả tập Test — ${metricLabel}`;
      const series = [
        { key: "pixel", label: "● N1: Điểm ảnh", color: "#1b4965", shape: "circle" },
        { key: "bieu_do_mau", label: "■ N2: Màu HSV", color: "#9c4a1a", shape: "square" },
        { key: "ghep_chuan_hoa", label: "▲ N3: Ghép chuẩn hóa", color: "#1b5e3a", shape: "triangle" },
      ];
      window.DA07Charts.renderGroupedComparisonChart(el("m5-main-canvas"), el("m5-main-tooltip"), groups, {
        series,
        yLabel: metricLabel,
      });
      legendEl.innerHTML = series
        .map((s) => `<span class="d-inline-flex align-items-center gap-1"><span class="legend-swatch" style="background:${s.color};" aria-hidden="true"></span>${escapeHtml(s.label)}</span>`)
        .join("");
    } else if (view === "kich_thuoc") {
      const sizes = [32, 64, 96];
      const branches = ["pixel", "bieu_do_mau", "ghep_chuan_hoa"];
      const keyName = metric === "macro_f1" ? "macro_f1" : metric === "accuracy" ? "accuracy" : "top3_accuracy";
      const groups = sizes.map((sz) => {
        const values = {};
        branches.forEach((nh) => {
          const rows = d.kich_thuoc.filter((r) => r.kich_thuoc === sz && r.nhanh === nh);
          const best = rows.reduce((b, r) => (!b || (r[keyName] || 0) > (b[keyName] || 0) ? r : b), null);
          if (best) values[nh] = { mean: best[keyName], std: 0, extra: `k=${best.k} · SVD=${best.thoi_gian_svd_giay}s` };
        });
        return { label: `${sz}×${sz}`, subLabel: `${sz * sz * 3}d`, values };
      });
      el("m5-main-chart-title").textContent = `Cỡ ảnh 32 / 64 / 96 — ${metricLabel}`;
      const series = [
        { key: "pixel", label: "● N1: Điểm ảnh", color: "#1b4965", shape: "circle" },
        { key: "bieu_do_mau", label: "■ N2: Màu HSV", color: "#9c4a1a", shape: "square" },
        { key: "ghep_chuan_hoa", label: "▲ N3: Ghép chuẩn hóa", color: "#1b5e3a", shape: "triangle" },
      ];
      window.DA07Charts.renderGroupedComparisonChart(el("m5-main-canvas"), el("m5-main-tooltip"), groups, {
        series,
        yLabel: metricLabel,
      });
      legendEl.innerHTML = series
        .map((s) => `<span class="d-inline-flex align-items-center gap-1"><span class="legend-swatch" style="background:${s.color};" aria-hidden="true"></span>${escapeHtml(s.label)}</span>`)
        .join("");
    } else if (view === "bieu_do_mau") {
      const bins = [8, 16, 32];
      const keyName = metric === "macro_f1" ? "macro_f1" : metric === "accuracy" ? "accuracy" : "top3_accuracy";
      const groups = bins.map((b) => {
        const values = {};
        ["rgb", "hsv"].forEach((he) => {
          const rows = d.bieu_do_mau.filter((r) => r.so_khoang_B === b && r.he_mau === he);
          const best = rows.reduce((bestR, r) => (!bestR || (r[keyName] || 0) > (bestR[keyName] || 0) ? r : bestR), null);
          if (best) values[he] = { mean: best[keyName], std: 0, extra: `${best.che_do}` };
        });
        return { label: `B=${b}`, subLabel: `${3 * b}d`, values };
      });
      el("m5-main-chart-title").textContent = `RGB vs HSV — ${metricLabel}`;
      const series = [
        { key: "rgb", label: "● RGB", color: "#1b4965", shape: "circle" },
        { key: "hsv", label: "■ HSV", color: "#9c4a1a", shape: "square" },
      ];
      window.DA07Charts.renderGroupedComparisonChart(el("m5-main-canvas"), el("m5-main-tooltip"), groups, {
        series,
        yLabel: metricLabel,
      });
      legendEl.innerHTML = series
        .map((s) => `<span class="d-inline-flex align-items-center gap-1"><span class="legend-swatch" style="background:${s.color};" aria-hidden="true"></span>${escapeHtml(s.label)}</span>`)
        .join("");
    } else if (view === "b8") {
      const b8MetricKey = metric === "macro_f1" ? "end2end_macro_f1" : metric === "accuracy" ? "end2end_acc" : "end2end_top3";
      const branches = ["pixel", "bieu_do_mau", "ghep_chuan_hoa"];
      const archSpecs = [
        { kien_truc: "phang", che_do: "flat", label: "Phẳng" },
        { kien_truc: "pca_chung", che_do: "hard", label: "PCA chung" },
        { kien_truc: "pca_rieng", che_do: "hard", label: "PCA riêng" },
        { kien_truc: "pca_lda_rieng", che_do: "hard", label: "PCA+LDA (Hard)" },
        { kien_truc: "pca_lda_rieng", che_do: "soft", label: "PCA+LDA (Soft)" },
      ];
      const rowsB8 = d.mo_rong_phan_tang || [];
      const groups = archSpecs.map((arch) => {
        const values = {};
        branches.forEach((nh) => {
          const candidates = rowsB8.filter(
            (r) => r.kien_truc === arch.kien_truc && r.che_do === arch.che_do && r.nhanh === nh && r[b8MetricKey] !== null
          );
          let chosen = null;
          if (kChoice === "toi_uu") {
            chosen = candidates.reduce((b, r) => (!b || r[b8MetricKey] > b[b8MetricKey] ? r : b), null);
          } else if (kChoice === "93") {
            const targetK = nh === "bieu_do_mau" ? 93 : 100;
            chosen = candidates.find((r) => r.k === targetK) || candidates[candidates.length - 1];
          } else {
            chosen = candidates.find((r) => r.k === Number(kChoice)) || candidates[0];
          }
          if (chosen) {
            values[nh] = {
              mean: chosen[b8MetricKey],
              std: 0,
              extra: `k=${chosen.k} · Lỗi PC=${Number(chosen.loi_phan_cap || 0).toFixed(2)}`,
            };
          }
        });
        return { label: arch.label, subLabel: "Val", values };
      });
      el("m5-main-chart-title").textContent = `Phân tầng 2 bậc (Validation) — ${metricLabel}`;
      const series = [
        { key: "pixel", label: "● N1: Điểm ảnh", color: "#1b4965", shape: "circle" },
        { key: "bieu_do_mau", label: "■ N2: Màu HSV", color: "#9c4a1a", shape: "square" },
        { key: "ghep_chuan_hoa", label: "▲ N3: Ghép chuẩn hóa", color: "#1b5e3a", shape: "triangle" },
      ];
      window.DA07Charts.renderGroupedComparisonChart(el("m5-main-canvas"), el("m5-main-tooltip"), groups, {
        series,
        yLabel: metricLabel,
      });
      legendEl.innerHTML = series
        .map((s) => `<span class="d-inline-flex align-items-center gap-1"><span class="legend-swatch" style="background:${s.color};" aria-hidden="true"></span>${escapeHtml(s.label)}</span>`)
        .join("");
    }
  }

  function renderM5DeltaChart() {
    if (!state.m5Data || !window.DA07Charts) return;
    const rows = state.m5Data.f1_theo_lop || [];
    const nColor = rows.filter((r) => r.nhanh_thang === "bieu_do_mau").length;
    const nPixel = rows.filter((r) => r.nhanh_thang === "pixel").length;
    const nHoa = rows.filter((r) => r.nhanh_thang === "hoa").length;
    el("m5-delta-summary").textContent = `HSV thắng ${nColor} · Pixel thắng ${nPixel} · Hòa ${nHoa}`;
    window.DA07Charts.renderClassDeltaChart(el("m5-delta-canvas"), el("m5-delta-tooltip"), rows);
  }

  function getM5TableSpec() {
    const d = state.m5Data;
    const view = state.m5View;
    if (view === "b8") {
      return {
        title: "Phân tầng 2 bậc (Validation)",
        cols: [
          { key: "nhanh", label: "Nhánh", num: false, fmt: (v) => formatBranchLabel(v) },
          { key: "kien_truc", label: "Kiến trúc", num: false },
          { key: "che_do", label: "Chế độ", num: false },
          { key: "k", label: "k", num: true },
          { key: "tang1_acc", label: "Tầng 1 Acc", num: true, dec: 4 },
          { key: "oracle_tang2_macro_f1", label: "Oracle T2", num: true, dec: 4 },
          { key: "end2end_macro_f1", label: "End2End F1", num: true, dec: 4, bold: true },
          { key: "end2end_top3", label: "Top-3", num: true, dec: 4 },
          { key: "loi_phan_cap", label: "Lỗi PC", num: true, dec: 3 },
          { key: "so_mau_soft_cuu_duoc", label: "Soft cứu", num: true },
        ],
        rows: d.mo_rong_phan_tang || [],
      };
    }
    if (view === "test") {
      return {
        title: "Đánh giá cuối (Test)",
        cols: [
          { key: "nhanh", label: "Nhánh", num: false, fmt: (v) => formatBranchLabel(v) },
          { key: "mo_hinh", label: "Mô hình", num: false, fmt: (v) => formatModelLabel(v) },
          { key: "k_chon_tu_val", label: "k", num: true },
          { key: "val_macro_f1", label: "Val F1", num: true, dec: 4 },
          { key: "test_macro_f1", label: "Test F1", num: true, dec: 4, bold: true },
          { key: "test_accuracy", label: "Test Acc", num: true, dec: 4 },
          { key: "test_top3_accuracy", label: "Test Top-3", num: true, dec: 4 },
          { key: "thoi_gian_giay", label: "Giây", num: true, dec: 4 },
        ],
        rows: d.test_cuoi,
      };
    }
    if (view === "kich_thuoc") {
      return {
        title: "Cỡ ảnh 32 / 64 / 96",
        cols: [
          { key: "kich_thuoc", label: "Cỡ", num: true, fmt: (v) => `${v}×${v}` },
          { key: "so_chieu_pixel", label: "Chiều", num: true },
          { key: "nhanh", label: "Nhánh", num: false, fmt: (v) => formatBranchLabel(v) },
          { key: "k", label: "k", num: true },
          { key: "macro_f1", label: "Val F1", num: true, dec: 4, bold: true },
          { key: "accuracy", label: "Acc", num: true, dec: 4 },
          { key: "top3_accuracy", label: "Top-3", num: true, dec: 4 },
          { key: "thoi_gian_svd_giay", label: "SVD (s)", num: true, dec: 2 },
        ],
        rows: d.kich_thuoc,
      };
    }
    if (view === "kiem_dinh") {
      return {
        title: "Wilcoxon & McNemar",
        cols: [
          { key: "cap_so_sanh", label: "Cặp so sánh", num: false },
          { key: "macro_f1_a", label: "F1 A", num: true, dec: 4 },
          { key: "macro_f1_b", label: "F1 B", num: true, dec: 4 },
          { key: "wilcoxon_p", label: "Wilcoxon p", num: true, dec: 6 },
          {
            key: "y_nghia_005_wilcoxon",
            label: "Wilcoxon",
            num: false,
            fmtHtml: (v) => (v ? `<span class="badge text-bg-success">p&lt;0.05</span>` : `<span class="badge text-bg-secondary">Không</span>`),
          },
          { key: "mcnemar_p", label: "McNemar p", num: true, dec: 6 },
          {
            key: "y_nghia_005_mcnemar",
            label: "McNemar",
            num: false,
            fmtHtml: (v) => (v ? `<span class="badge text-bg-success">p&lt;0.05</span>` : `<span class="badge text-bg-secondary">Không</span>`),
          },
        ],
        rows: d.kiem_dinh,
      };
    }
    if (view === "bieu_do_mau") {
      return {
        title: "RGB vs HSV",
        cols: [
          { key: "he_mau", label: "Hệ màu", num: false, fmt: (v) => String(v).toUpperCase() },
          { key: "so_khoang_B", label: "B", num: true },
          { key: "so_chieu_goc", label: "Chiều", num: true },
          { key: "che_do", label: "PCA", num: false },
          { key: "k_pca", label: "k", num: true },
          { key: "phuong_sai_tich_luy", label: "PV", num: true, dec: 4 },
          { key: "macro_f1", label: "Val F1", num: true, dec: 4, bold: true },
          { key: "top3_accuracy", label: "Top-3", num: true, dec: 4 },
        ],
        rows: d.bieu_do_mau,
      };
    }
    return {
      title: "Quét k trên Validation",
      cols: [
        { key: "nhanh", label: "Nhánh", num: false, fmt: (v) => formatBranchLabel(v) },
        { key: "mo_hinh", label: "Mô hình", num: false, fmt: (v) => formatModelLabel(v) },
        { key: "k", label: "k", num: true },
        { key: "phuong_sai_tich_luy", label: "PV", num: true, dec: 4 },
        {
          key: "macro_f1_mean",
          label: "macro-F1 (± std)",
          num: true,
          bold: true,
          fmt: (v, r) => `${Number(v).toFixed(4)} ± ${Number(r.macro_f1_std || 0).toFixed(4)}`,
        },
        { key: "accuracy_mean", label: "Accuracy", num: true, dec: 4 },
        { key: "top3_mean", label: "Top-3", num: true, dec: 4 },
        { key: "thoi_gian_giay", label: "Giây", num: true, dec: 4 },
      ],
      rows: d.hai_nhanh.filter((r) => r.macro_f1_mean !== null),
    };
  }

  function renderM5Table() {
    if (!state.m5Data) return;
    const spec = getM5TableSpec();
    const kw = state.m5Search.trim().toLowerCase();
    let rows = spec.rows.filter((r) => {
      if (!kw) return true;
      const rawMatch = Object.values(r).some((val) => String(val ?? "").toLowerCase().includes(kw));
      if (rawMatch) return true;
      return spec.cols.some((c) => {
        const raw = r[c.key];
        if (raw === null || raw === undefined) return false;
        const formatted = c.fmt ? String(c.fmt(raw, r)) : String(raw);
        return formatted.toLowerCase().includes(kw);
      });
    });

    const sortKey = state.m5SortKey && spec.cols.some((c) => c.key === state.m5SortKey)
      ? state.m5SortKey
      : spec.cols.find((c) => c.bold)?.key || spec.cols[0].key;
    const dir = state.m5SortDir === "asc" ? 1 : -1;

    rows = [...rows].sort((a, b) => {
      const va = a[sortKey];
      const vb = b[sortKey];
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      if (typeof va === "number" && typeof vb === "number") return (va - vb) * dir;
      if (typeof va === "boolean" && typeof vb === "boolean") return (Number(va) - Number(vb)) * dir;
      return String(va).localeCompare(String(vb)) * dir;
    });

    el("m5-table-title").textContent = spec.title;
    el("m5-table-sub").textContent = `${rows.length}/${spec.rows.length}`;
    const btnCsv = el("m5-btn-download-csv");
    if (btnCsv) {
      btnCsv.href = `/api/ket-qua/tai-csv?bang=${encodeURIComponent(state.m5View)}`;
    }

    const thead = el("m5-results-thead");
    thead.innerHTML = `<tr>${spec.cols
      .map((c) => {
        const align = c.num ? "text-end" : "";
        const ariaSort = c.key === sortKey ? (state.m5SortDir === "asc" ? "ascending" : "descending") : "none";
        return `<th class="is-sortable ${align}" tabindex="0" role="button" aria-sort="${ariaSort}" data-m5-sort="${c.key}">${escapeHtml(c.label)} <span aria-hidden="true">↑↓</span></th>`;
      })
      .join("")}</tr>`;

    thead.querySelectorAll("th[data-m5-sort]").forEach((th) => {
      bindSortableHeader(th, () => {
        const key = th.getAttribute("data-m5-sort");
        if (state.m5SortKey === key) {
          state.m5SortDir = state.m5SortDir === "asc" ? "desc" : "asc";
        } else {
          state.m5SortKey = key;
          const colMeta = spec.cols.find((c) => c.key === key);
          state.m5SortDir = colMeta && colMeta.num ? "desc" : "asc";
        }
        renderM5Table();
      });
    });

    const tbody = el("m5-results-tbody");
    tbody.innerHTML = rows
      .map(
        (r) =>
          `<tr>${spec.cols
            .map((c) => {
              const raw = r[c.key];
              if (c.fmtHtml) {
                return `<td>${c.fmtHtml(raw, r)}</td>`;
              }
              let txt;
              if (raw === null || raw === undefined) {
                txt = "N/A";
              } else if (c.fmt) {
                txt = escapeHtml(c.fmt(raw, r));
              } else if (typeof raw === "number" && c.dec !== undefined) {
                txt = raw.toFixed(c.dec);
              } else {
                txt = escapeHtml(String(raw));
              }
              const cls = c.num ? "text-end mono" : "";
              const inner = c.bold ? `<strong>${txt}</strong>` : txt;
              return `<td class="${cls}">${inner}</td>`;
            })
            .join("")}</tr>`
      )
      .join("");
  }

  function renderM5All() {
    renderM5Kpis();
    renderM5MainChart();
    renderM5DeltaChart();
    renderM5Table();
  }

  /* ==================== MÀN HÌNH 6: SONG SONG & CÂY PHẢ HỆ ==================== */
  async function loadM6Init() {
    try {
      const hData = await fetchJson("/api/ket-qua/phan-cap");
      state.m6Hierarchy = hData;
      state.m6Loaded = true;
      initM6Controls(hData);
      renderM6GroupTable(hData);
      renderM6Dendrogram();
      await loadM6ParallelSample();
      clearError();
    } catch (err) {
      showError(err.message || "Không thể nạp dữ liệu cây phả hệ.");
    }
  }

  function initM6Controls(hData) {
    const clsSel = el("m6-class-select");
    if (clsSel && clsSel.options.length === 0) {
      const lops = Object.keys(hData.lop_info || {}).sort();
      lops.forEach((ten) => {
        const info = hData.lop_info[ten];
        const opt = document.createElement("option");
        opt.value = ten;
        opt.textContent = `${ten} (${info.ten_nhom_cha})`;
        clsSel.appendChild(opt);
      });
      clsSel.value = state.m6Class;
    }

    const grpSel = el("m6-group-filter");
    if (grpSel && grpSel.options.length <= 1) {
      (hData.ds_nhom || []).forEach((g) => {
        const opt = document.createElement("option");
        opt.value = String(g.nhom_id);
        opt.textContent = `${g.ten_hien_thi} (${g.so_lop})`;
        grpSel.appendChild(opt);
      });
    }

    const legendEl = el("m6-tree-legend");
    if (legendEl) {
      const symMap = { circle: "●", triangle: "▲", square: "■", diamond: "◆", cross: "✚", star: "★" };
      legendEl.innerHTML = (hData.ds_nhom || [])
        .map((g) => `<span class="d-inline-flex align-items-center gap-1"><strong style="color:${g.mau};" aria-hidden="true">${symMap[g.ky_hieu] || "●"}</strong> ${escapeHtml(g.ten_hien_thi)}</span>`)
        .join("");
    }
  }

  function scheduleM6Parallel() {
    if (state.m6ParallelTimer) clearTimeout(state.m6ParallelTimer);
    state.m6ParallelTimer = setTimeout(loadM6ParallelSample, 90);
  }

  function setM6Loading(loading) {
    const statusEl = el("m6-loading-status");
    const cardsRow = el("m6-cards-row");
    if (statusEl) statusEl.classList.toggle("is-hidden", !loading);
    if (cardsRow) cardsRow.classList.toggle("is-loading-dim", loading);
  }

  async function loadM6ParallelSample() {
    const reqSeq = ++state.m6ReqSeq;
    setM6Loading(true);
    try {
      const params = new URLSearchParams({
        tap: state.m6Tap,
        lop: state.m6Class,
        chi_so: String(state.m6Idx),
        k_pixel: String(state.m6KPixel),
        k_color: String(state.m6KColor),
        he_mau: state.m6ColorSpace,
        so_khoang_B: String(state.m6ColorBins),
        che_do_b8: state.m6B8Mode,
      });
      const res = await fetchJson(`/api/ket-qua/song-song-anh?${params.toString()}`);
      if (reqSeq !== state.m6ReqSeq) return;
      state.m6LastParallel = res;
      renderM6ParallelResult(res);
      clearError();
    } catch (err) {
      if (reqSeq !== state.m6ReqSeq) return;
      showError(err.message || "Không thể tính phân tích song song.");
    } finally {
      if (reqSeq === state.m6ReqSeq) setM6Loading(false);
    }
  }

  function renderM6HsvChart(res) {
    const renderer = window.DA07Canvas || window.DA07Charts;
    if (!renderer || !res || !res.nhanh_mau) return;
    renderer.renderColorReconstruction(
      el("m6-hsv-canvas"),
      res.nhanh_mau.hist_goc,
      res.nhanh_mau.hist_tai_tao,
      res.nhanh_mau.so_khoang_B,
      res.nhanh_mau.he_mau || state.m6ColorSpace
    );
  }

  function renderM6Top3List(ds, nhanThat) {
    return ds
      .map((item, idx) => {
        const isTrue = item.lop === nhanThat;
        const pct = (item.xac_suat * 100).toFixed(1);
        return `
          <div class="d-flex justify-content-between align-items-center px-2 py-1 rounded ${isTrue ? "bg-success-subtle" : "surface-muted"}">
            <span>#${idx + 1} <strong>${escapeHtml(item.lop)}</strong></span>
            <span class="mono">${pct}%</span>
          </div>
        `;
      })
      .join("");
  }

  function renderM6ParallelResult(res) {
    el("m6-sample-badge").textContent =
      `${res.nhan_that} · ${res.ten_nhom_that} · Gốc ${res.kich_thuoc_goc} (${res.chi_so_trong_bo_loc + 1}/${res.tong_anh_trong_bo_loc})`;
    const prevBtn = el("m6-btn-prev");
    if (prevBtn) prevBtn.disabled = res.chi_so_trong_bo_loc <= 0;

    const px = res.nhanh_pixel;
    el("m6-img-orig").src = res.anh_goc_64_b64;
    el("m6-img-orig").alt = `Gốc ${res.nhan_that}`;
    el("m6-img-orig-meta").textContent = res.nhan_that;
    el("m6-img-recon").src = px.anh_tai_tao_b64;
    el("m6-img-recon").alt = `Tái tạo k=${px.k}`;
    el("m6-img-recon-meta").textContent = `${(px.phuong_sai_tich_luy * 100).toFixed(1)}% PV`;
    el("m6-img-resid").src = px.anh_phan_du_b64;
    el("m6-img-resid").alt = "Phần dư pixel";
    el("m6-img-resid-meta").textContent = `RMSE ${px.rmse.toFixed(3)}`;

    const pxBadge = el("m6-px-verdict");
    pxBadge.className = `badge ${px.dung_top1 ? "text-bg-success" : "text-bg-danger"}`;
    pxBadge.textContent = px.dung_top1 ? "Đúng" : px.top3[0].lop;
    el("m6-px-top3").innerHTML = renderM6Top3List(px.top3, res.nhan_that);

    const mau = res.nhanh_mau;
    const csUpper = String(mau.he_mau || state.m6ColorSpace).toUpperCase();
    const tranK = mau.tran_k_mau || 3 * mau.so_khoang_B - 3;
    renderM6HsvChart(res);
    el("m6-hsv-meta").textContent = `${csUpper} B=${mau.so_khoang_B} (${3 * mau.so_khoang_B}d) · k=${mau.k}/${tranK} · ${(mau.phuong_sai_tich_luy * 100).toFixed(1)}% PV · RMSE=${mau.rmse.toFixed(4)}`;
    const cTitle = el("m6-color-card-title");
    if (cTitle) cTitle.innerHTML = `<span aria-hidden="true">■</span> Nhánh 2: Màu ${csUpper}`;
    const cBadge = el("m6-color-verdict");
    cBadge.className = `badge ${mau.dung_top1 ? "text-bg-success" : "text-bg-danger"}`;
    cBadge.textContent = mau.dung_top1 ? "Đúng" : mau.top3[0].lop;
    el("m6-color-top3").innerHTML = renderM6Top3List(mau.top3, res.nhan_that);

    const b8 = res.quyet_dinh_b8;
    const activeB8 = b8.che_do_chon === "soft" ? b8.b8_soft : b8.b8_hard;
    const b8Badge = el("m6-b8-verdict");
    b8Badge.className = `badge ${activeB8.dung_top1 ? "text-bg-success" : "text-bg-danger"}`;
    b8Badge.textContent = activeB8.dung_top1 ? `Phân tầng (${b8.che_do_chon.toUpperCase()}) Đúng` : `Phân tầng (${b8.che_do_chon.toUpperCase()}) Sai`;

    const t1Bars = b8.tang1.ds_nhom
      .slice(0, 3)
      .map((g) => {
        const pct = (g.xac_suat * 100).toFixed(1);
        const isTrueGroup = g.ma_nhom === res.ma_nhom_that;
        return `
          <div class="mb-1">
            <div class="d-flex justify-content-between">
              <span>${escapeHtml(g.ten_hien_thi)} ${isTrueGroup ? '<span class="badge text-bg-success">Thật</span>' : ""}</span>
              <span class="mono">${pct}%</span>
            </div>
            <div class="progress" style="height:6px;"><div class="progress-bar ${isTrueGroup ? "bg-success" : "bg-secondary"}" style="width:${pct}%;"></div></div>
          </div>
        `;
      })
      .join("");

    el("m6-b8-decision-box").innerHTML = `
      <div class="p-2 surface-muted">
        <div class="fw-semibold mb-1">Phẳng (Ghép chuẩn hóa)</div>
        <div class="d-flex justify-content-between">
          <span>Tâm lớp: <strong>${escapeHtml(b8.flat_tam_lop.top1_lop)}</strong></span>
          <span class="badge ${b8.flat_tam_lop.dung_top1 ? "text-bg-success" : "text-bg-danger"}">${b8.flat_tam_lop.dung_top1 ? "✓" : "✗"} ${(b8.flat_tam_lop.xac_suat * 100).toFixed(1)}%</span>
        </div>
        <div class="d-flex justify-content-between mt-1">
          <span>LogReg: <strong>${escapeHtml(b8.flat_logreg.top1_lop)}</strong></span>
          <span class="badge ${b8.flat_logreg.dung_top1 ? "text-bg-success" : "text-bg-danger"}">${b8.flat_logreg.dung_top1 ? "✓" : "✗"} ${(b8.flat_logreg.xac_suat * 100).toFixed(1)}%</span>
        </div>
      </div>

      <div class="p-2 surface-muted">
        <div class="d-flex justify-content-between align-items-center mb-1">
          <strong>Phân tầng — Tầng 1</strong>
          <span class="badge ${b8.tang1.dung_nhom ? "text-bg-success" : "text-bg-danger"}">${b8.tang1.dung_nhom ? "✓ Đúng nhóm" : "✗ Nhầm nhóm"}</span>
        </div>
        ${t1Bars}
      </div>

      <div class="p-2 surface-muted">
        <div class="fw-semibold mb-1">Phân tầng — Tầng 2</div>
        <div class="d-flex justify-content-between">
          <span>Hard: <strong>${escapeHtml(b8.b8_hard.top1_lop)}</strong></span>
          <span class="badge ${b8.b8_hard.dung_top1 ? "text-bg-success" : "text-bg-danger"}">${b8.b8_hard.dung_top1 ? "✓" : "✗"} ${(b8.b8_hard.xac_suat * 100).toFixed(1)}%</span>
        </div>
        <div class="d-flex justify-content-between mt-1">
          <span>Soft: <strong>${escapeHtml(b8.b8_soft.top1_lop)}</strong></span>
          <span class="badge ${b8.b8_soft.dung_top1 ? "text-bg-success" : "text-bg-danger"}">${b8.b8_soft.dung_top1 ? "✓" : "✗"} ${(b8.b8_soft.xac_suat * 100).toFixed(1)}%</span>
        </div>
      </div>
    `;
  }

  function renderM6Dendrogram() {
    const renderer = window.DA07Canvas || window.DA07Charts;
    if (!state.m6Hierarchy || !renderer) return;
    renderer.renderDendrogram(
      el("m6-dendrogram-canvas"),
      el("m6-dendrogram-tooltip"),
      state.m6Hierarchy,
      {
        branch: state.m6TreeBranch,
        groupFilter: state.m6GroupFilter,
        selectedClass: state.m6SelectedLeaf,
        onSelectLeaf: (lop, info) => {
          state.m6SelectedLeaf = lop;
          state.m6Class = lop;
          state.m6Idx = 0;
          const clsSel = el("m6-class-select");
          if (clsSel) clsSel.value = lop;
          renderM6GroupDetail(info.nhom_id, lop);
          renderM6Dendrogram();
          loadM6ParallelSample();
        },
      }
    );
  }

  function renderM6GroupDetail(nhomId, selectedLop) {
    if (!state.m6Hierarchy) return;
    const h = state.m6Hierarchy;
    const body = el("m6-group-detail-body");
    if (nhomId === null || nhomId === undefined || nhomId === "tat_ca") {
      body.innerHTML = `<p class="mb-0 text-secondary">Chọn một lớp trên cây để xem đối chiếu Phân tầng (Hard) vs (Soft).</p>`;
      return;
    }
    const gSum = (h.tom_tat_theo_nhom || []).find((x) => String(x.nhom_id) === String(nhomId));
    const gMeta = (h.ds_nhom || []).find((x) => String(x.nhom_id) === String(nhomId));
    if (!gSum || !gMeta) return;

    const pairsHtml = gSum.cap_nham_noi_nhom.length
      ? gSum.cap_nham_noi_nhom.map((p) => `<li class="mono">${escapeHtml(p.that)} → ${escapeHtml(p.du_doan)} (${p.so_lan})</li>`).join("")
      : `<li class="text-secondary">—</li>`;

    const lopRow = selectedLop && h.lop_info[selectedLop] ? h.lop_info[selectedLop] : null;
    const lopHtml = lopRow
      ? `
      <div class="p-2 bg-white rounded">
        <div class="fw-semibold">${escapeHtml(lopRow.lop)}</div>
        <div class="small mono mt-1">Pixel: ${Number(lopRow.f1_pixel || 0).toFixed(3)} · HSV: ${Number(lopRow.f1_color || 0).toFixed(3)} · Ghép: ${Number(lopRow.f1_ghep || 0).toFixed(3)}</div>
        <div class="small text-secondary mt-1">Đã nạp ảnh mẫu lớp ${escapeHtml(lopRow.lop)} ở khung so sánh phía trên.</div>
      </div>`
      : "";

    body.innerHTML = `
      <div>
        <span class="badge mb-1" style="background:${gMeta.mau};">${escapeHtml(gMeta.ten_hien_thi)}</span>
        <div class="small text-secondary mono">${escapeHtml(gMeta.ds_lop.join(", "))}</div>
      </div>
      ${lopHtml}
      <div class="p-2 bg-white rounded">
        <div class="fw-semibold mb-1">Test (${gSum.so_mau_test} ảnh)</div>
        <div class="d-flex justify-content-between"><span>Tầng 1:</span><strong class="mono">${(gSum.b8_tang1_acc * 100).toFixed(1)}%</strong></div>
        <div class="d-flex justify-content-between"><span>Phẳng:</span><strong class="mono">${(gSum.flat_acc * 100).toFixed(1)}%</strong></div>
        <div class="d-flex justify-content-between"><span>Phân tầng (Hard):</span><strong class="mono text-primary">${(gSum.b8_hard_acc * 100).toFixed(1)}%</strong></div>
        <div class="d-flex justify-content-between"><span>Phân tầng (Soft):</span><strong class="mono">${(gSum.b8_soft_acc * 100).toFixed(1)}%</strong></div>
      </div>
      <div>
        <div class="fw-semibold mb-1">Nhầm nội nhóm (Hard):</div>
        <ul class="small mb-0 ps-3">${pairsHtml}</ul>
      </div>
    `;
  }

  function renderM6GroupTable(hData) {
    const tbody = el("m6-b8-group-tbody");
    if (!tbody) return;
    tbody.innerHTML = (hData.tom_tat_theo_nhom || [])
      .map((g) => {
        const pairs = g.cap_nham_noi_nhom.length
          ? g.cap_nham_noi_nhom.slice(0, 2).map((p) => `${p.that}→${p.du_doan} (${p.so_lan})`).join("; ")
          : "—";
        return `
          <tr>
            <td><span class="swatch-dot" style="background:${g.mau};" aria-hidden="true"></span><strong>${escapeHtml(g.ten_hien_thi)}</strong></td>
            <td class="text-end mono">${g.so_lop}</td>
            <td class="text-end mono">${g.so_mau_test}</td>
            <td class="text-end mono">${(g.b8_tang1_acc * 100).toFixed(1)}%</td>
            <td class="text-end mono">${(g.flat_acc * 100).toFixed(1)}%</td>
            <td class="text-end mono"><strong>${(g.b8_hard_acc * 100).toFixed(1)}%</strong></td>
            <td class="text-end mono">${(g.b8_soft_acc * 100).toFixed(1)}%</td>
            <td class="small text-secondary">${escapeHtml(pairs)}</td>
          </tr>
        `;
      })
      .join("");
  }

  /* ==================== GẮN SỰ KIỆN ==================== */
  function bindEvents() {
    el("btn-dismiss-error").addEventListener("click", clearError);
    el("btn-retry-load").addEventListener("click", () => {
      clearError();
      if (state.activeScreen === "screen-2") {
        if (state.m2Source === "upload" || state.m2SelectedIdx !== null) {
          runM2Predict(false);
        } else {
          loadM2SampleList(false);
        }
      } else if (state.activeScreen === "screen-3") {
        if (!state.m3Running) startM3Training();
      } else if (state.activeScreen === "screen-4") {
        loadM4Overview();
      } else if (state.activeScreen === "screen-5") {
        loadM5Overview();
      } else if (state.activeScreen === "screen-6") {
        if (state.m6Loaded) loadM6ParallelSample();
        else loadM6Init();
      } else {
        loadOverview();
      }
    });

    document.querySelectorAll("[data-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.chartMode = btn.getAttribute("data-mode");
        document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        renderChart();
      });
    });

    el("chart-sort-select").addEventListener("change", (ev) => {
      state.chartSort = ev.target.value;
      renderChart();
    });

    el("search-class").addEventListener("input", (ev) => {
      state.tableSearch = ev.target.value;
      renderTable();
    });

    el("filter-group").addEventListener("change", (ev) => {
      state.tableGroup = ev.target.value;
      renderTable();
    });

    document.querySelectorAll("#inventory-table th[data-sort]").forEach((th) => {
      bindSortableHeader(th, () => {
        const key = th.getAttribute("data-sort");
        if (state.tableSortKey === key) {
          state.tableSortDir = state.tableSortDir === "asc" ? "desc" : "asc";
        } else {
          state.tableSortKey = key;
          state.tableSortDir = key === "lop" || key === "ten_nhom_cha" ? "asc" : "desc";
        }
        renderTable();
      });
    });

    el("sample-class-select").addEventListener("change", (ev) => {
      selectClassAndLoad(ev.target.value);
    });

    el("sample-split-select").addEventListener("change", (ev) => {
      state.sampleSplit = ev.target.value;
      loadSamples(false);
    });

    el("sample-limit-select").addEventListener("change", (ev) => {
      state.sampleLimit = Number(ev.target.value) || 12;
      loadSamples(false);
    });

    el("btn-refresh-samples").addEventListener("click", () => loadSamples(true));

    document.querySelectorAll("[data-img-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        state.sampleImgMode = btn.getAttribute("data-img-mode");
        document.querySelectorAll("[data-img-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.lastSamples) {
          renderSamples(state.lastSamples);
        }
      });
    });

    // Sự kiện Màn hình 2
    document.querySelectorAll("[data-m2-src]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.m2Source = btn.getAttribute("data-m2-src");
        document.querySelectorAll("[data-m2-src]").forEach((b) => b.classList.toggle("active", b === btn));
        el("m2-dataset-box").classList.toggle("is-hidden", state.m2Source !== "dataset");
        el("m2-upload-box").classList.toggle("is-hidden", state.m2Source !== "upload");
      });
    });

    el("m2-tap-select").addEventListener("change", (ev) => {
      state.m2Tap = ev.target.value;
      loadM2SampleList(false);
    });
    el("m2-lop-filter").addEventListener("change", (ev) => {
      state.m2LopFilter = ev.target.value;
      loadM2SampleList(false);
    });
    el("m2-btn-random-list").addEventListener("click", () => loadM2SampleList(true));
    el("m2-btn-predict-random").addEventListener("click", () => runM2Predict(true));
    el("m2-file-input").addEventListener("change", (ev) => {
      state.m2UploadedFile = ev.target.files && ev.target.files[0] ? ev.target.files[0] : null;
      if (state.m2UploadedFile) {
        runM2Predict(false);
      }
    });
    el("m2-mohinh-select").addEventListener("change", (ev) => {
      el("m2-b8-mode-group").classList.toggle("is-hidden", ev.target.value !== "phan_tang_b8");
      if ((state.m2Source === "dataset" && state.m2SelectedIdx !== null) || state.m2UploadedFile) {
        runM2Predict(false);
      }
    });
    el("m2-nhanh-select").addEventListener("change", () => {
      if ((state.m2Source === "dataset" && state.m2SelectedIdx !== null) || state.m2UploadedFile) {
        runM2Predict(false);
      }
    });
    el("m2-b8-chedo").addEventListener("change", () => {
      if ((state.m2Source === "dataset" && state.m2SelectedIdx !== null) || state.m2UploadedFile) {
        runM2Predict(false);
      }
    });
    el("m2-btn-run").addEventListener("click", () => runM2Predict(false));

    // Sự kiện Màn hình 3
    el("m3-so-mau").addEventListener("input", (ev) => {
      el("m3-so-mau-val").textContent = ev.target.value;
    });
    el("m3-nhanh").addEventListener("change", syncM3BranchBounds);
    el("m3-khoang-b").addEventListener("change", syncM3BranchBounds);
    el("m3-k-pca").addEventListener("input", (ev) => {
      el("m3-k-val").textContent = ev.target.value;
    });
    el("m3-btn-start").addEventListener("click", startM3Training);
    el("m3-btn-stop").addEventListener("click", stopM3Training);
    document.querySelectorAll("#m3-f1-table th[data-m3-sort]").forEach((th) => {
      bindSortableHeader(th, () => {
        const key = th.getAttribute("data-m3-sort");
        if (state.m3F1SortKey === key) {
          state.m3F1SortDir = state.m3F1SortDir === "asc" ? "desc" : "asc";
        } else {
          state.m3F1SortKey = key;
          state.m3F1SortDir = key === "lop" || key === "ten_nhom_cha" ? "asc" : "desc";
        }
        renderM3F1Table();
      });
    });

    // Sự kiện Màn hình 4
    document.querySelectorAll("[data-m4-branch]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.m4Branch = btn.getAttribute("data-m4-branch");
        document.querySelectorAll("[data-m4-branch]").forEach((b) => b.classList.toggle("active", b === btn));
        syncM4View(true);
      });
    });

    el("m4-k-slider").addEventListener("input", (ev) => {
      state.m4K = Number(ev.target.value);
      syncM4View(true, false);
    });

    document.querySelectorAll("[data-m4-k]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.m4K = Number(btn.getAttribute("data-m4-k"));
        syncM4View(true, false);
      });
    });

    el("m4-f1-model").addEventListener("change", (ev) => {
      state.m4F1Model = ev.target.value;
      syncM4View(false);
    });
    el("m4-scatter-axes").addEventListener("change", (ev) => {
      state.m4ScatterAxes = ev.target.value;
      syncM4View(false);
    });
    el("m4-scatter-mode").addEventListener("change", (ev) => {
      state.m4ScatterMode = ev.target.value;
      syncM4View(false);
    });
    el("m4-scatter-group").addEventListener("change", (ev) => {
      state.m4ScatterGroup = ev.target.value;
      syncM4View(false);
    });
    el("m4-pc-color-select").addEventListener("change", (ev) => {
      state.m4SelectedColorPc = Number(ev.target.value);
      renderM4Pc16();
    });
    el("m4-recon-class").addEventListener("change", (ev) => {
      state.m4ReconClass = ev.target.value;
      state.m4ReconIdx = 0;
      loadM4Reconstruction();
    });
    el("m4-btn-next-sample").addEventListener("click", () => {
      state.m4ReconIdx += 1;
      loadM4Reconstruction();
    });

    // Sự kiện Màn hình 5
    document.querySelectorAll("[data-m5-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.m5View = btn.getAttribute("data-m5-view");
        state.m5SortKey = null;
        document.querySelectorAll("[data-m5-view]").forEach((b) => b.classList.toggle("active", b === btn));
        renderM5MainChart();
        renderM5Table();
      });
    });
    el("m5-metric-select").addEventListener("change", (ev) => {
      state.m5Metric = ev.target.value;
      renderM5MainChart();
    });
    el("m5-k-select").addEventListener("change", (ev) => {
      state.m5K = ev.target.value;
      renderM5MainChart();
    });
    el("m5-table-search").addEventListener("input", (ev) => {
      state.m5Search = ev.target.value;
      renderM5Table();
    });

    // Sự kiện Màn hình 6
    el("m6-tap-select").addEventListener("change", (ev) => {
      state.m6Tap = ev.target.value;
      state.m6Idx = 0;
      loadM6ParallelSample();
    });
    el("m6-class-select").addEventListener("change", (ev) => {
      state.m6Class = ev.target.value;
      state.m6SelectedLeaf = ev.target.value;
      state.m6Idx = 0;
      if (state.m6Hierarchy && state.m6Hierarchy.lop_info[state.m6Class]) {
        renderM6GroupDetail(state.m6Hierarchy.lop_info[state.m6Class].nhom_id, state.m6Class);
      }
      renderM6Dendrogram();
      loadM6ParallelSample();
    });
    el("m6-btn-prev").addEventListener("click", () => {
      state.m6Idx = Math.max(0, state.m6Idx - 1);
      loadM6ParallelSample();
    });
    el("m6-btn-next").addEventListener("click", () => {
      state.m6Idx += 1;
      loadM6ParallelSample();
    });
    el("m6-btn-random").addEventListener("click", () => {
      state.m6Idx = Math.floor(Math.random() * 100);
      loadM6ParallelSample();
    });
    el("m6-k-pixel").addEventListener("input", (ev) => {
      state.m6KPixel = Number(ev.target.value);
      el("m6-k-pixel-val").textContent = String(state.m6KPixel);
      scheduleM6Parallel();
    });
    el("m6-k-color").addEventListener("input", (ev) => {
      state.m6KColor = Number(ev.target.value);
      el("m6-k-color-val").textContent = String(state.m6KColor);
      scheduleM6Parallel();
    });
    el("m6-color-space").addEventListener("change", (ev) => {
      state.m6ColorSpace = ev.target.value;
      const lbl = el("m6-k-color-label");
      if (lbl) lbl.innerHTML = `${state.m6ColorSpace.toUpperCase()} k: <span id="m6-k-color-val" class="mono">${state.m6KColor}</span>`;
      loadM6ParallelSample();
    });
    el("m6-color-bins").addEventListener("change", (ev) => {
      state.m6ColorBins = Number(ev.target.value) || 32;
      const maxK = 3 * state.m6ColorBins - 3;
      const slider = el("m6-k-color");
      if (state.m6KColor > maxK) state.m6KColor = maxK;
      if (slider) {
        slider.max = String(maxK);
        slider.value = String(state.m6KColor);
      }
      const valSpan = el("m6-k-color-val");
      if (valSpan) valSpan.textContent = String(state.m6KColor);
      loadM6ParallelSample();
    });
    el("m6-b8-mode").addEventListener("change", (ev) => {
      state.m6B8Mode = ev.target.value;
      loadM6ParallelSample();
    });
    document.querySelectorAll("[data-m6-tree]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.m6TreeBranch = btn.getAttribute("data-m6-tree");
        document.querySelectorAll("[data-m6-tree]").forEach((b) => b.classList.toggle("active", b === btn));
        renderM6Dendrogram();
      });
    });
    el("m6-group-filter").addEventListener("change", (ev) => {
      state.m6GroupFilter = ev.target.value;
      renderM6GroupDetail(state.m6GroupFilter, state.m6SelectedLeaf);
      renderM6Dendrogram();
    });

    window.addEventListener("resize", () => {
      if (state.overview && state.activeScreen === "screen-1") {
        renderChart();
      }
      if (state.m3LastResult && state.activeScreen === "screen-3" && window.DA07Charts) {
        window.DA07Charts.renderConfusionMatrix(
          el("m3-heatmap-canvas"),
          el("m3-heatmap-tooltip"),
          state.m3LastResult.cm_norm,
          state.m3LastResult.cm_raw,
          state.m3LastResult.ten_lop
        );
      }
      if (state.m4Loaded && state.activeScreen === "screen-4") {
        syncM4View(false);
      }
      if (state.m5Loaded && state.activeScreen === "screen-5") {
        renderM5MainChart();
        renderM5DeltaChart();
      }
      if (state.m6Loaded && state.activeScreen === "screen-6") {
        renderM6Dendrogram();
        if (state.m6LastParallel) renderM6HsvChart(state.m6LastParallel);
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initTabs();
    bindEvents();
    syncM3BranchBounds();
    loadOverview();
  });
})();
