/* Biểu đồ Canvas 2D thuần (0 phụ thuộc CDN) cho DA-07 */

(function () {
  "use strict";

  const CHART_STATE = new WeakMap();
  const HEATMAP_STATE = new WeakMap();
  const SCATTER_STATE = new WeakMap();

  function renderClassDistribution(canvas, tooltipEl, rows, options) {
    if (!canvas) return [];
    const mode = (options && options.mode) || "sach";
    const selectedClass = (options && options.selectedClass) || null;
    const onSelectClass = (options && options.onSelectClass) || null;

    const container = canvas.parentElement;
    const cssWidth = Math.max(container ? container.clientWidth : 800, 320);
    const cssHeight = 360;
    const dpr = window.devicePixelRatio || 1;

    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    canvas.style.width = `${cssWidth}px`;
    canvas.style.height = `${cssHeight}px`;

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssWidth, cssHeight);

    const pad = { top: 22, right: 16, bottom: 92, left: 48 };
    const plotW = Math.max(cssWidth - pad.left - pad.right, 100);
    const plotH = Math.max(cssHeight - pad.top - pad.bottom, 100);

    if (!rows || rows.length === 0) {
      ctx.fillStyle = "#525854";
      ctx.font = "14px Roboto, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Không có dữ liệu lớp phù hợp.", cssWidth / 2, cssHeight / 2);
      return [];
    }

    const series =
      mode === "loc"
        ? [
            { key: "hop_le_duy_nhat", label: "Ảnh sạch hợp lệ", color: "#1B5E3A" },
            { key: "trung_chinh_xac_loai", label: "Trùng chính xác bị loại", color: "#9C4A1A" },
            { key: "xung_dot_nhan_loai", label: "Xung đột nhãn bị loại", color: "#B91C1C" },
          ]
        : [
            { key: "train_sach", label: "Train sạch (~70%)", color: "#1B4965" },
            { key: "val_sach", label: "Validation sạch (~15%)", color: "#9C4A1A" },
            { key: "test_sach", label: "Test sạch (~15%)", color: "#1B5E3A" },
          ];

    const totals = rows.map((r) =>
      series.reduce((acc, s) => acc + Number(r[s.key] || 0), 0)
    );
    const maxVal = Math.max(...totals, 10);
    const yMax = Math.ceil(maxVal / 20) * 20;

    const ticks = 5;
    ctx.font = "12px Roboto, system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= ticks; i += 1) {
      const val = Math.round((yMax * i) / ticks);
      const y = pad.top + plotH - (val / yMax) * plotH;
      ctx.strokeStyle = i === 0 ? "#334155" : "#E5E8E3";
      ctx.lineWidth = i === 0 ? 1.2 : 1.0;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();

      ctx.fillStyle = "#525854";
      ctx.fillText(String(val), pad.left - 8, y);
    }

    ctx.save();
    ctx.translate(14, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillStyle = "#1C1F1E";
    ctx.font = "600 13px Roboto, system-ui, sans-serif";
    ctx.fillText("Số ảnh", 0, 0);
    ctx.restore();

    const step = plotW / rows.length;
    const barW = Math.max(Math.min(step * 0.72, 26), 5);
    const barBoxes = [];

    rows.forEach((row, idx) => {
      const cx = pad.left + step * (idx + 0.5);
      const bx = cx - barW / 2;
      let acc = 0;

      series.forEach((s) => {
        const v = Number(row[s.key] || 0);
        if (v <= 0) return;
        const yBottom = pad.top + plotH - (acc / yMax) * plotH;
        const hBar = (v / yMax) * plotH;
        const yTop = yBottom - hBar;
        ctx.fillStyle = s.color;
        ctx.fillRect(bx, yTop, barW, hBar);
        acc += v;
      });

      const totalTop = pad.top + plotH - (acc / yMax) * plotH;
      if (selectedClass && row.lop === selectedClass) {
        ctx.strokeStyle = "#1C1F1E";
        ctx.lineWidth = 2.2;
        ctx.strokeRect(bx - 1.5, totalTop - 1.5, barW + 3, pad.top + plotH - totalTop + 2);
      }

      ctx.save();
      ctx.translate(cx, pad.top + plotH + 7);
      ctx.rotate(-Math.PI / 3.4);
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.font = selectedClass === row.lop ? "700 12px Roboto, system-ui, sans-serif" : "13px Roboto, system-ui, sans-serif";
      ctx.fillStyle = selectedClass === row.lop ? "#1B4965" : "#1C1F1E";
      ctx.fillText(row.lop, 0, 0);
      ctx.restore();

      barBoxes.push({
        x1: cx - step / 2,
        x2: cx + step / 2,
        y1: pad.top,
        y2: pad.top + plotH + 80,
        row,
      });
    });

    CHART_STATE.set(canvas, { barBoxes, series, mode, onSelectClass, tooltipEl });

    if (!canvas.dataset.boundChartEvents) {
      canvas.dataset.boundChartEvents = "1";

      canvas.addEventListener("mousemove", (ev) => {
        const st = CHART_STATE.get(canvas);
        if (!st || !st.tooltipEl) return;
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const my = ev.clientY - rect.top;
        const hit = st.barBoxes.find((b) => mx >= b.x1 && mx <= b.x2 && my >= b.y1 && my <= b.y2);
        if (!hit) {
          st.tooltipEl.classList.add("is-hidden");
          return;
        }
        const r = hit.row;
        const lines =
          st.mode === "loc"
            ? [
                `<strong>${r.lop}</strong> (${r.ten_nhom_cha})`,
                `Gốc Kaggle: ${r.kaggle_tong_goc} | Sạch: ${r.hop_le_duy_nhat}`,
                `Trùng lặp loại: ${r.trung_chinh_xac_loai} | Xung đột loại: ${r.xung_dot_nhan_loai}`,
              ]
            : [
                `<strong>${r.lop}</strong> (${r.ten_nhom_cha})`,
                `Tổng sạch: ${r.hop_le_duy_nhat} (Gốc: ${r.kaggle_tong_goc})`,
                `Train: ${r.train_sach} | Val: ${r.val_sach} | Test: ${r.test_sach}`,
              ];
        st.tooltipEl.innerHTML = lines.join("<br />");
        st.tooltipEl.classList.remove("is-hidden");
        const left = Math.min(Math.max(mx + 12, 8), rect.width - 250);
        const top = Math.max(my - 48, 8);
        st.tooltipEl.style.left = `${left}px`;
        st.tooltipEl.style.top = `${top}px`;
      });

      canvas.addEventListener("mouseleave", () => {
        const st = CHART_STATE.get(canvas);
        if (st && st.tooltipEl) {
          st.tooltipEl.classList.add("is-hidden");
        }
      });

      canvas.addEventListener("click", (ev) => {
        const st = CHART_STATE.get(canvas);
        if (!st || typeof st.onSelectClass !== "function") return;
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const my = ev.clientY - rect.top;
        const hit = st.barBoxes.find((b) => mx >= b.x1 && mx <= b.x2 && my >= b.y1 && my <= b.y2);
        if (hit) {
          st.onSelectClass(hit.row.lop);
        }
      });
    }

    return series;
  }

  function renderConfusionMatrix(canvas, tooltipEl, cmNorm, cmRaw, labels) {
    if (!canvas) return;
    const n = (labels && labels.length) || 36;
    const container = canvas.parentElement;
    const availW = Math.max(container ? container.clientWidth : 740, 560);
    const pad = { top: 14, right: 24, bottom: 112, left: 118 };
    const cell = Math.max(Math.min(Math.floor((availW - pad.left - pad.right) / n), 20), 12);
    const gridPx = cell * n;
    const cssWidth = pad.left + gridPx + pad.right;
    const cssHeight = pad.top + gridPx + pad.bottom;
    const dpr = window.devicePixelRatio || 1;

    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    canvas.style.width = `${cssWidth}px`;
    canvas.style.height = `${cssHeight}px`;

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssWidth, cssHeight);

    if (!cmNorm || cmNorm.length !== n) {
      ctx.fillStyle = "#525854";
      ctx.font = "14px Roboto, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Chưa có dữ liệu ma trận nhầm lẫn. Hãy chạy một lần huấn luyện.", cssWidth / 2, cssHeight / 2);
      HEATMAP_STATE.delete(canvas);
      return;
    }

    for (let i = 0; i < n; i += 1) {
      for (let j = 0; j < n; j += 1) {
        const val = Math.max(0, Math.min(1, Number(cmNorm[i][j] || 0)));
        const r = Math.round(243 - val * (243 - 31));
        const g = Math.round(245 - val * (245 - 78));
        const b = Math.round(242 - val * (242 - 95));
        const x = pad.left + j * cell;
        const y = pad.top + i * cell;
        ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
        ctx.fillRect(x, y, cell, cell);
        ctx.strokeStyle = "#E5E8E3";
        ctx.lineWidth = 0.5;
        ctx.strokeRect(x, y, cell, cell);

        if (val >= 0.28 && cell >= 13) {
          ctx.fillStyle = val >= 0.73 ? "#FFFFFF" : "#000000";
          ctx.font = "600 8px Roboto, system-ui, sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(String(Math.round(val * 100)), x + cell / 2, y + cell / 2);
        }
      }
    }

    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1.2;
    ctx.strokeRect(pad.left, pad.top, gridPx, gridPx);

    // Nhãn trục Y (nhãn thật) và trục X (nhãn dự đoán)
    ctx.fillStyle = "#1C1F1E";
    ctx.font = "9.5px Roboto, system-ui, sans-serif";
    for (let i = 0; i < n; i += 1) {
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(labels[i], pad.left - 6, pad.top + (i + 0.5) * cell);

      ctx.save();
      ctx.translate(pad.left + (i + 0.5) * cell, pad.top + gridPx + 6);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(labels[i], 0, 0);
      ctx.restore();
    }

    ctx.fillStyle = "#1C1F1E";
    ctx.font = "600 12px Roboto, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText("Nhãn dự đoán", pad.left + gridPx / 2, cssHeight - 4);

    ctx.save();
    ctx.translate(14, pad.top + gridPx / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("Nhãn thật", 0, 0);
    ctx.restore();

    HEATMAP_STATE.set(canvas, { pad, cell, n, cmNorm, cmRaw, labels, tooltipEl });

    if (!canvas.dataset.boundHeatmapEvents) {
      canvas.dataset.boundHeatmapEvents = "1";

      canvas.addEventListener("mousemove", (ev) => {
        const st = HEATMAP_STATE.get(canvas);
        if (!st || !st.tooltipEl) return;
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const my = ev.clientY - rect.top;
        const j = Math.floor((mx - st.pad.left) / st.cell);
        const i = Math.floor((my - st.pad.top) / st.cell);
        if (i < 0 || i >= st.n || j < 0 || j >= st.n) {
          st.tooltipEl.classList.add("is-hidden");
          return;
        }
        const rawCount = st.cmRaw && st.cmRaw[i] ? st.cmRaw[i][j] : 0;
        const pct = (Number(st.cmNorm[i][j] || 0) * 100).toFixed(1);
        st.tooltipEl.innerHTML = [
          `Nhãn thật: <strong>${st.labels[i]}</strong>`,
          `Dự đoán: <strong>${st.labels[j]}</strong>`,
          `Số ảnh: ${rawCount} (${pct}% theo hàng)`,
        ].join("<br />");
        st.tooltipEl.classList.remove("is-hidden");
        const left = Math.min(Math.max(mx + 14, 8), rect.width - 230);
        const top = Math.max(my - 48, 8);
        st.tooltipEl.style.left = `${left}px`;
        st.tooltipEl.style.top = `${top}px`;
      });

      canvas.addEventListener("mouseleave", () => {
        const st = HEATMAP_STATE.get(canvas);
        if (st && st.tooltipEl) {
          st.tooltipEl.classList.add("is-hidden");
        }
      });
    }
  }

  function _setupHiDpiCanvas(canvas, defaultHeight) {
    const container = canvas.parentElement;
    const cssWidth = Math.max(container ? container.clientWidth : 640, 320);
    const cssHeight = defaultHeight || 310;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    canvas.style.width = `${cssWidth}px`;
    canvas.style.height = `${cssHeight}px`;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssWidth, cssHeight);
    return { ctx, cssWidth, cssHeight };
  }

  function _drawSymbol(ctx, shape, x, y, r, fill, stroke, lineWidth) {
    ctx.beginPath();
    if (shape === "square") {
      ctx.rect(x - r, y - r, 2 * r, 2 * r);
    } else if (shape === "triangle") {
      ctx.moveTo(x, y - r * 1.15);
      ctx.lineTo(x + r * 1.05, y + r * 0.9);
      ctx.lineTo(x - r * 1.05, y + r * 0.9);
      ctx.closePath();
    } else if (shape === "diamond") {
      ctx.moveTo(x, y - r * 1.2);
      ctx.lineTo(x + r * 1.1, y);
      ctx.lineTo(x, y + r * 1.2);
      ctx.lineTo(x - r * 1.1, y);
      ctx.closePath();
    } else if (shape === "cross") {
      const t = r * 0.45;
      ctx.moveTo(x - t, y - r);
      ctx.lineTo(x + t, y - r);
      ctx.lineTo(x + t, y - t);
      ctx.lineTo(x + r, y - t);
      ctx.lineTo(x + r, y + t);
      ctx.lineTo(x + t, y + t);
      ctx.lineTo(x + t, y + r);
      ctx.lineTo(x - t, y + r);
      ctx.lineTo(x - t, y + t);
      ctx.lineTo(x - r, y + t);
      ctx.lineTo(x - r, y - t);
      ctx.lineTo(x - t, y - t);
      ctx.closePath();
    } else if (shape === "star") {
      for (let i = 0; i < 10; i += 1) {
        const ang = (Math.PI / 5) * i - Math.PI / 2;
        const rad = i % 2 === 0 ? r * 1.25 : r * 0.55;
        const px = x + Math.cos(ang) * rad;
        const py = y + Math.sin(ang) * rad;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
    } else {
      ctx.arc(x, y, r, 0, Math.PI * 2);
    }
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth || 1;
      ctx.stroke();
    }
  }

  function renderVarianceCurve(canvas, pvData, currentBranch, currentK) {
    if (!canvas || !pvData) return;
    const { ctx, cssWidth, cssHeight } = _setupHiDpiCanvas(canvas, 310);
    const pad = { top: 24, right: 20, bottom: 44, left: 66 };
    const plotW = Math.max(cssWidth - pad.left - pad.right, 100);
    const plotH = Math.max(cssHeight - pad.top - pad.bottom, 100);

    const kMaxLog = 200;
    const xMap = (k) => pad.left + (Math.log10(Math.max(k, 1)) / Math.log10(kMaxLog)) * plotW;
    const yMap = (pct) => pad.top + plotH - ((pct - 30) / 75) * plotH;

    ctx.save();
    ctx.translate(14, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = "#1C1F1E";
    ctx.font = "600 12px Roboto, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("Phương sai tích lũy (%)", 0, 0);
    ctx.restore();

    // Lưới Y (%)
    ctx.font = "12px Roboto, system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    [40, 60, 80, 90, 95, 100].forEach((pct) => {
      const y = yMap(pct);
      const isMilestone = pct === 90 || pct === 95;
      ctx.strokeStyle = pct === 90 ? "#1B5E3A" : pct === 95 ? "#B91C1C" : "#E5E8E3";
      ctx.lineWidth = isMilestone ? 1.1 : 1.0;
      if (isMilestone) ctx.setLineDash([5, 4]);
      else ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = isMilestone ? ctx.strokeStyle : "#525854";
      ctx.fillText(`${pct}%`, pad.left - 7, y);
    });

    // Ticks X (thang log)
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    [1, 2, 5, 10, 20, 50, 93, 200].forEach((kv) => {
      const x = xMap(kv);
      ctx.strokeStyle = "#EFF1ED";
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + plotH);
      ctx.stroke();
      ctx.fillStyle = "#525854";
      ctx.fillText(String(kv), x, pad.top + plotH + 7);
    });
    ctx.fillStyle = "#1C1F1E";
    ctx.font = "600 13px Roboto, system-ui, sans-serif";
    ctx.fillText("Số chiều PCA k (thang log)", pad.left + plotW / 2, pad.top + plotH + 25);

    const drawSeries = (arr, color, dashed, lw) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      if (dashed) ctx.setLineDash([6, 4]);
      else ctx.setLineDash([]);
      ctx.beginPath();
      arr.forEach((v, idx) => {
        const x = xMap(idx + 1);
        const y = yMap(v * 100);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    };

    drawSeries(pvData.cum_var_pixel, "#1B4965", false, currentBranch === "pixel" ? 2.8 : 1.7);
    drawSeries(pvData.cum_var_mau, "#9C4A1A", true, currentBranch === "bieu_do_mau" ? 2.8 : 1.7);

    // Vạch đứng tại k đang chọn
    const kEff = currentBranch === "bieu_do_mau" ? Math.min(currentK, pvData.tran_mau) : Math.min(currentK, pvData.k_max_pixel);
    const activeArr = currentBranch === "bieu_do_mau" ? pvData.cum_var_mau : pvData.cum_var_pixel;
    const pctVal = Number(activeArr[kEff - 1] || 0) * 100;
    const xCur = xMap(kEff);
    const yCur = yMap(pctVal);

    ctx.strokeStyle = "#1C1F1E";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(xCur, pad.top);
    ctx.lineTo(xCur, pad.top + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = currentBranch === "bieu_do_mau" ? "#9C4A1A" : "#1B4965";
    ctx.beginPath();
    ctx.arc(xCur, yCur, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    const lbl = `k=${kEff}: ${pctVal.toFixed(1)}%`;
    ctx.font = "700 12px Roboto, system-ui, sans-serif";
    const boxW = ctx.measureText(lbl).width + 12;
    const boxX = Math.min(Math.max(xCur - boxW / 2, pad.left + 4), pad.left + plotW - boxW - 4);
    const boxY = Math.max(yCur - 26, pad.top + 4);
    ctx.fillStyle = "#1C1F1E";
    ctx.fillRect(boxX, boxY, boxW, 20);
    ctx.fillStyle = "#FFFFFF";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(lbl, boxX + boxW / 2, boxY + 10);

    // Chú giải nhỏ góc dưới phải
    ctx.font = "12px Roboto, system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillStyle = "#1B4965";
    ctx.fillText("━━ Pixel (12.288d)", pad.left + plotW - 220, pad.top + plotH - 28);
    ctx.fillStyle = "#9C4A1A";
    ctx.fillText("┄┄ HSV B=32 (96d)", pad.left + plotW - 220, pad.top + plotH - 12);
  }

  function renderMacroF1Curve(canvas, f1ByModel, currentModel, currentBranch, currentK) {
    if (!canvas || !f1ByModel) return;
    const { ctx, cssWidth, cssHeight } = _setupHiDpiCanvas(canvas, 310);
    const pad = { top: 34, right: 20, bottom: 44, left: 66 };
    const plotW = Math.max(cssWidth - pad.left - pad.right, 100);
    const plotH = Math.max(cssHeight - pad.top - pad.bottom, 100);

    ctx.save();
    ctx.translate(14, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = "#1C1F1E";
    ctx.font = "600 12px Roboto, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("Val macro-F1", 0, 0);
    ctx.restore();

    const modelData = f1ByModel[currentModel] || {};
    const branches = [
      { key: "pixel", label: "● Pixel", color: "#1B4965", dash: [] },
      { key: "bieu_do_mau", label: "■ Màu HSV", color: "#9C4A1A", dash: [6, 4] },
      { key: "ghep_chuan_hoa", label: "▲ Ghép chuẩn hóa", color: "#1B5E3A", dash: [8, 3, 2, 3] },
    ];

    let maxF1 = 0.22;
    branches.forEach((b) => {
      (modelData[b.key] || []).forEach((pt) => {
        if (pt.macro_f1 > maxF1) maxF1 = pt.macro_f1;
      });
    });
    const yMax = Math.ceil((maxF1 + 0.03) * 20) / 20;

    const xMap = (k) => pad.left + (Math.log10(Math.max(k, 1)) / Math.log10(200)) * plotW;
    const yMap = (v) => pad.top + plotH - (v / yMax) * plotH;

    ctx.font = "12px Roboto, system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 5; i += 1) {
      const val = (yMax * i) / 5;
      const y = yMap(val);
      ctx.strokeStyle = i === 0 ? "#334155" : "#E5E8E3";
      ctx.lineWidth = i === 0 ? 1.2 : 1.0;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillStyle = "#525854";
      ctx.fillText(val.toFixed(2), pad.left - 7, y);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    [1, 2, 5, 10, 20, 50, 93, 200].forEach((kv) => {
      const x = xMap(kv);
      ctx.fillStyle = "#525854";
      ctx.fillText(String(kv), x, pad.top + plotH + 7);
    });
    ctx.fillStyle = "#1C1F1E";
    ctx.font = "600 13px Roboto, system-ui, sans-serif";
    ctx.fillText("Số chiều PCA k (thang log)", pad.left + plotW / 2, pad.top + plotH + 25);

    branches.forEach((b) => {
      const pts = modelData[b.key] || [];
      if (pts.length === 0) return;
      ctx.strokeStyle = b.color;
      ctx.lineWidth = b.key === currentBranch ? 2.6 : 1.7;
      ctx.setLineDash(b.dash);
      ctx.beginPath();
      pts.forEach((p, idx) => {
        const x = xMap(p.k);
        const y = yMap(p.macro_f1);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      pts.forEach((p) => {
        const shape = b.key === "pixel" ? "circle" : b.key === "bieu_do_mau" ? "square" : "triangle";
        _drawSymbol(ctx, shape, xMap(p.k), yMap(p.macro_f1), 3.6, b.color, "#FFFFFF", 1);
      });
    });

    const kEff = currentBranch === "bieu_do_mau" ? Math.min(currentK, 93) : Math.min(currentK, 200);
    const xCur = xMap(kEff);
    ctx.strokeStyle = "#1C1F1E";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(xCur, pad.top);
    ctx.lineTo(xCur, pad.top + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.font = "600 11.5px Roboto, system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    let lx = pad.left;
    branches.forEach((b) => {
      ctx.fillStyle = b.color;
      ctx.fillText(b.label, lx, 14);
      lx += ctx.measureText(b.label).width + 14;
    });
  }

  function renderPcaScatter(canvas, tooltipEl, scatterData, options) {
    if (!canvas || !scatterData) return;
    const { ctx, cssWidth, cssHeight } = _setupHiDpiCanvas(canvas, 360);
    const branch = (options && options.branch) || "pixel";
    const axes = (options && options.axes) || "pc1_pc2";
    const mode = (options && options.mode) || "all";
    const groupFilter = (options && options.groupFilter) || "tat_ca";

    const ptsRaw = scatterData[branch] || [];
    const centroids = branch === "bieu_do_mau" ? scatterData.tam_lop_mau : scatterData.tam_lop_pixel;
    const idxY = axes === "pc1_pc3" ? 2 : 1;
    const axisYKey = axes === "pc1_pc3" ? "pc3" : "pc2";

    let xMin = Infinity;
    let xMax = -Infinity;
    let yMin = Infinity;
    let yMax = -Infinity;

    const consider = (x, y) => {
      if (x < xMin) xMin = x;
      if (x > xMax) xMax = x;
      if (y < yMin) yMin = y;
      if (y > yMax) yMax = y;
    };

    if (mode === "all") {
      ptsRaw.forEach((p, idx) => {
        const nid = scatterData.lop_sang_nhom[scatterData.y_train[idx]];
        if (groupFilter === "tat_ca" || String(nid) === groupFilter) {
          consider(p[0], p[idxY]);
        }
      });
    }
    centroids.forEach((c) => {
      if (groupFilter === "tat_ca" || String(c.nhom_id) === groupFilter) {
        consider(c.pc1, c[axisYKey]);
      }
    });

    if (!Number.isFinite(xMin)) {
      xMin = -1;
      xMax = 1;
      yMin = -1;
      yMax = 1;
    }
    const dx = Math.max(xMax - xMin, 0.1) * 0.08;
    const dy = Math.max(yMax - yMin, 0.1) * 0.08;
    xMin -= dx;
    xMax += dx;
    yMin -= dy;
    yMax += dy;

    const pad = { top: 20, right: 20, bottom: 48, left: 66 };
    const plotW = Math.max(cssWidth - pad.left - pad.right, 100);
    const plotH = Math.max(cssHeight - pad.top - pad.bottom, 100);

    const xMap = (v) => pad.left + ((v - xMin) / (xMax - xMin)) * plotW;
    const yMap = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

    // Lưới nhạt và vạch chia số trên hai trục PC
    const fmtTick = (v) => (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
    ctx.font = "11.5px Roboto, system-ui, sans-serif";
    ctx.fillStyle = "#525854";
    for (let i = 0; i <= 4; i += 1) {
      const xv = xMin + ((xMax - xMin) * i) / 4;
      const sx = xMap(xv);
      ctx.strokeStyle = "#EEF0EC";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(sx, pad.top);
      ctx.lineTo(sx, pad.top + plotH);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(fmtTick(xv), sx, pad.top + plotH + 6);

      const yv = yMin + ((yMax - yMin) * i) / 4;
      const sy = yMap(yv);
      ctx.beginPath();
      ctx.moveTo(pad.left, sy);
      ctx.lineTo(pad.left + plotW, sy);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(fmtTick(yv), pad.left - 6, sy);
    }

    // Trục 0 và khung
    ctx.strokeStyle = "#CBD5E1";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.left, pad.top, plotW, plotH);
    if (xMin < 0 && xMax > 0) {
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(xMap(0), pad.top);
      ctx.lineTo(xMap(0), pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (yMin < 0 && yMax > 0) {
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.left, yMap(0));
      ctx.lineTo(pad.left + plotW, yMap(0));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.fillStyle = "#1C1F1E";
    ctx.font = "600 12.5px Roboto, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("Thành phần chính PC1 (tọa độ chiếu)", pad.left + plotW / 2, pad.top + plotH + 25);
    ctx.save();
    ctx.translate(14, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(
      axes === "pc1_pc3" ? "Thành phần chính PC3 (tọa độ chiếu)" : "Thành phần chính PC2 (tọa độ chiếu)",
      0,
      0
    );
    ctx.restore();

    const hitItems = [];
    if (mode === "all") {
      ctx.globalAlpha = 0.48;
      ptsRaw.forEach((p, idx) => {
        const cid = scatterData.y_train[idx];
        const nid = scatterData.lop_sang_nhom[cid];
        if (groupFilter !== "tat_ca" && String(nid) !== groupFilter) return;
        const nhom = scatterData.ds_nhom[nid];
        const sx = xMap(p[0]);
        const sy = yMap(p[idxY]);
        _drawSymbol(ctx, nhom.ky_hieu, sx, sy, 2.7, nhom.mau, null, 0);
        hitItems.push({
          sx,
          sy,
          r: 5,
          isCentroid: false,
          lop: scatterData.ten_lop[cid],
          nhom: nhom.ten_hien_thi,
          pc1: p[0],
          pcOther: p[idxY],
        });
      });
      ctx.globalAlpha = 1.0;
    }

    centroids.forEach((c) => {
      if (groupFilter !== "tat_ca" && String(c.nhom_id) !== groupFilter) return;
      const nhom = scatterData.ds_nhom[c.nhom_id];
      const sx = xMap(c.pc1);
      const sy = yMap(c[axisYKey]);
      _drawSymbol(ctx, nhom.ky_hieu, sx, sy, 6.2, nhom.mau, "#1C1F1E", 1.5);
      if (mode === "centroids") {
        ctx.fillStyle = "#1C1F1E";
        ctx.font = "600 13px Roboto, system-ui, sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(c.lop, sx + 8, sy);
      }
      hitItems.push({
        sx,
        sy,
        r: 9,
        isCentroid: true,
        lop: c.lop,
        nhom: nhom.ten_hien_thi,
        pc1: c.pc1,
        pcOther: c[axisYKey],
      });
    });

    SCATTER_STATE.set(canvas, { hitItems, tooltipEl, axisLabel: axes === "pc1_pc3" ? "PC3" : "PC2" });

    if (!canvas.dataset.boundScatterEvents) {
      canvas.dataset.boundScatterEvents = "1";
      canvas.addEventListener("mousemove", (ev) => {
        const st = SCATTER_STATE.get(canvas);
        if (!st || !st.tooltipEl) return;
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const my = ev.clientY - rect.top;

        let best = null;
        let bestD2 = Infinity;
        for (let i = st.hitItems.length - 1; i >= 0; i -= 1) {
          const item = st.hitItems[i];
          const d2 = (mx - item.sx) ** 2 + (my - item.sy) ** 2;
          if (d2 <= item.r * item.r && d2 < bestD2) {
            best = item;
            bestD2 = d2;
            if (item.isCentroid) break;
          }
        }
        if (!best) {
          st.tooltipEl.classList.add("is-hidden");
          return;
        }
        st.tooltipEl.innerHTML = [
          `<strong>${best.isCentroid ? "Tâm lớp: " : ""}${best.lop}</strong>`,
          `Nhóm: ${best.nhom}`,
          `PC1 = ${Number(best.pc1).toFixed(3)} | ${st.axisLabel} = ${Number(best.pcOther).toFixed(3)}`,
        ].join("<br />");
        st.tooltipEl.classList.remove("is-hidden");
        st.tooltipEl.style.left = `${Math.min(Math.max(mx + 12, 8), rect.width - 230)}px`;
        st.tooltipEl.style.top = `${Math.max(my - 48, 8)}px`;
      });
      canvas.addEventListener("mouseleave", () => {
        const st = SCATTER_STATE.get(canvas);
        if (st && st.tooltipEl) st.tooltipEl.classList.add("is-hidden");
      });
    }
  }

  function renderColorPcWeights(canvas, pcItem, B) {
    if (!canvas || !pcItem) return;
    const { ctx, cssWidth, cssHeight } = _setupHiDpiCanvas(canvas, 310);
    const wArr = pcItem.trong_so_96 || [];
    const pad = { top: 28, right: 16, bottom: 44, left: 62 };
    const plotW = Math.max(cssWidth - pad.left - pad.right, 100);
    const plotH = Math.max(cssHeight - pad.top - pad.bottom, 100);

    ctx.save();
    ctx.translate(12, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = "#1C1F1E";
    ctx.font = "600 12px Roboto, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("Trọng số PC", 0, 0);
    ctx.restore();
    const maxAbs = Math.max(...wArr.map((x) => Math.abs(x)), 0.1);
    const yZero = pad.top + plotH / 2;

    const kenh = [
      { ten: `Kênh H (${pcItem.ty_trong_h}%)`, start: 0, end: B, color: "#1B4965" },
      { ten: `Kênh S (${pcItem.ty_trong_s}%)`, start: B, end: 2 * B, color: "#9C4A1A" },
      { ten: `Kênh V (${pcItem.ty_trong_v}%)`, start: 2 * B, end: 3 * B, color: "#1B5E3A" },
    ];

    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(pad.left, yZero);
    ctx.lineTo(pad.left + plotW, yZero);
    ctx.stroke();

    const step = plotW / Math.max(wArr.length, 1);
    kenh.forEach((kInfo, idx) => {
      if (idx > 0) {
        const xDiv = pad.left + kInfo.start * step;
        ctx.strokeStyle = "#CBD5E1";
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(xDiv, pad.top);
        ctx.lineTo(xDiv, pad.top + plotH);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.fillStyle = kInfo.color;
      ctx.font = "700 12px Roboto, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(kInfo.ten, pad.left + ((kInfo.start + kInfo.end) / 2) * step, pad.top - 10);

      for (let i = kInfo.start; i < kInfo.end; i += 1) {
        const v = Number(wArr[i] || 0);
        const bh = (Math.abs(v) / maxAbs) * (plotH * 0.45);
        const y = v >= 0 ? yZero - bh : yZero;
        ctx.fillStyle = kInfo.color;
        ctx.fillRect(pad.left + i * step + 0.5, y, Math.max(step - 1, 1.5), bh);
      }
    });

    ctx.fillStyle = "#525854";
    ctx.font = "12px Roboto, system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(`+${maxAbs.toFixed(2)}`, pad.left - 6, pad.top + 8);
    ctx.fillText("0.00", pad.left - 6, yZero);
    ctx.fillText(`-${maxAbs.toFixed(2)}`, pad.left - 6, pad.top + plotH - 8);

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.font = "11px Roboto, system-ui, sans-serif";
    ctx.fillStyle = "#525854";
    [0, B, 2 * B, 3 * B].forEach((idxTick) => {
      const tx = pad.left + Math.min(idxTick, wArr.length) * step;
      ctx.fillText(String(idxTick), tx, pad.top + plotH + 4);
    });
    ctx.fillStyle = "#1C1F1E";
    ctx.font = "600 12px Roboto, system-ui, sans-serif";
    ctx.fillText(
      `Chỉ số khoang biểu đồ màu HSV (H: 0–${B - 1} · S: ${B}–${2 * B - 1} · V: ${2 * B}–${3 * B - 1})`,
      pad.left + plotW / 2,
      pad.top + plotH + 22
    );
  }

  function renderGroupedComparisonChart(canvas, tooltipEl, groups, options) {
    if (!canvas) return;
    const { ctx, cssWidth, cssHeight } = _setupHiDpiCanvas(canvas, 310);
    const seriesMeta = (options && options.series) || [
      { key: "pixel", label: "● Điểm ảnh thô (N1)", color: "#1B4965", shape: "circle" },
      { key: "bieu_do_mau", label: "■ Biểu đồ màu HSV (N2)", color: "#9C4A1A", shape: "square" },
      { key: "ghep_chuan_hoa", label: "▲ Ghép chuẩn hóa (N3)", color: "#1B5E3A", shape: "triangle" },
    ];
    const yLabel = (options && options.yLabel) || "macro-F1";

    if (!groups || groups.length === 0) {
      ctx.fillStyle = "#525854";
      ctx.font = "14px Roboto, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Không có dữ liệu so sánh.", cssWidth / 2, cssHeight / 2);
      return;
    }

    const pad = { top: 24, right: 16, bottom: 54, left: 58 };
    const plotW = Math.max(cssWidth - pad.left - pad.right, 100);
    const plotH = Math.max(cssHeight - pad.top - pad.bottom, 100);

    let maxVal = 0.2;
    groups.forEach((g) => {
      seriesMeta.forEach((s) => {
        const cell = g.values && g.values[s.key];
        if (cell && cell.mean !== null && cell.mean !== undefined) {
          const top = Number(cell.mean) + Number(cell.std || 0);
          if (top > maxVal) maxVal = top;
        }
      });
    });
    const yMax = Math.ceil((maxVal + 0.04) * 20) / 20;
    const yMap = (v) => pad.top + plotH - (Math.max(0, v) / yMax) * plotH;

    ctx.font = "12px Roboto, system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 5; i += 1) {
      const val = (yMax * i) / 5;
      const y = yMap(val);
      ctx.strokeStyle = i === 0 ? "#1C1F1E" : "#E5E8E3";
      ctx.lineWidth = i === 0 ? 1.2 : 1.0;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillStyle = "#525854";
      ctx.fillText(val.toFixed(2), pad.left - 7, y);
    }

    ctx.save();
    ctx.translate(14, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillStyle = "#1C1F1E";
    ctx.font = "600 13px Roboto, system-ui, sans-serif";
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    const groupW = plotW / groups.length;
    const nSeries = seriesMeta.length;
    const barW = Math.min(Math.max((groupW * 0.72) / nSeries, 8), 34);
    const totalBarsW = nSeries * barW + (nSeries - 1) * 4;
    const hitBoxes = [];

    groups.forEach((g, gi) => {
      const gx = pad.left + gi * groupW + (groupW - totalBarsW) / 2;
      seriesMeta.forEach((s, si) => {
        const cell = g.values && g.values[s.key];
        if (!cell || cell.mean === null || cell.mean === undefined) return;
        const mean = Number(cell.mean);
        const std = Number(cell.std || 0);
        const bx = gx + si * (barW + 4);
        const by = yMap(mean);
        const bh = Math.max(pad.top + plotH - by, 1);

        ctx.fillStyle = s.color;
        ctx.fillRect(bx, by, barW, bh);

        if (std > 0) {
          const yTop = yMap(mean + std);
          const yBot = yMap(Math.max(0, mean - std));
          const cx = bx + barW / 2;
          ctx.strokeStyle = "#1C1F1E";
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(cx, yTop);
          ctx.lineTo(cx, yBot);
          ctx.moveTo(cx - 4, yTop);
          ctx.lineTo(cx + 4, yTop);
          ctx.moveTo(cx - 4, yBot);
          ctx.lineTo(cx + 4, yBot);
          ctx.stroke();
        }

        _drawSymbol(ctx, s.shape, bx + barW / 2, Math.max(pad.top + 8, by - 7), 3.2, s.color, "#ffffff", 1);

        hitBoxes.push({
          x: bx,
          y: pad.top,
          w: barW,
          h: plotH,
          groupLabel: g.label,
          seriesLabel: s.label,
          mean,
          std,
          extra: cell.extra || "",
        });
      });

      const compactLabel = groups.length >= 5 && cssWidth < 520;
      ctx.fillStyle = "#1C1F1E";
      ctx.font = compactLabel ? "600 11px Roboto, system-ui, sans-serif" : "600 12px Roboto, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(g.label, pad.left + (gi + 0.5) * groupW, pad.top + plotH + 10);
      if (g.subLabel) {
        ctx.fillStyle = "#525854";
        ctx.font = compactLabel ? "11px Roboto, system-ui, sans-serif" : "12.5px Roboto, system-ui, sans-serif";
        ctx.fillText(g.subLabel, pad.left + (gi + 0.5) * groupW, pad.top + plotH + 26);
      }
    });

    CHART_STATE.set(canvas, { hitBoxes, tooltipEl, cssWidth });
    if (!canvas.dataset.m5Bound) {
      canvas.dataset.m5Bound = "1";
      canvas.addEventListener("mousemove", (ev) => {
        const st = CHART_STATE.get(canvas);
        if (!st || !st.tooltipEl) return;
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const my = ev.clientY - rect.top;
        const hit = st.hitBoxes.find((b) => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h);
        if (!hit) {
          st.tooltipEl.classList.add("is-hidden");
          return;
        }
        const stdStr = hit.std > 0 ? ` ± ${hit.std.toFixed(4)}` : "";
        st.tooltipEl.innerHTML = [
          `<strong>${hit.groupLabel}</strong>`,
          `<div>${hit.seriesLabel}</div>`,
          `<div class="mono">${hit.mean.toFixed(4)}${stdStr}</div>`,
          hit.extra ? `<div class="opacity-75">${hit.extra}</div>` : "",
        ].join("");
        st.tooltipEl.classList.remove("is-hidden");
        const left = Math.min(mx + 12, st.cssWidth - 230);
        st.tooltipEl.style.left = `${Math.max(8, left)}px`;
        st.tooltipEl.style.top = `${Math.max(8, my - 24)}px`;
      });
      canvas.addEventListener("mouseleave", () => {
        const st = CHART_STATE.get(canvas);
        if (st && st.tooltipEl) st.tooltipEl.classList.add("is-hidden");
      });
    }
  }

  function renderClassDeltaChart(canvas, tooltipEl, rows) {
    if (!canvas) return;
    const { ctx, cssWidth, cssHeight } = _setupHiDpiCanvas(canvas, 310);
    if (!rows || rows.length === 0) return;

    const sorted = [...rows].sort((a, b) => (b.delta_color_tru_pixel || 0) - (a.delta_color_tru_pixel || 0));
    const pad = { top: 36, right: 14, bottom: 88, left: 64 };
    const plotW = Math.max(cssWidth - pad.left - pad.right, 100);
    const plotH = Math.max(cssHeight - pad.top - pad.bottom, 100);

    ctx.save();
    ctx.translate(12, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = "#1C1F1E";
    ctx.font = "600 12px Roboto, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("ΔF1 (Màu − Pixel)", 0, 0);
    ctx.restore();

    const maxAbs = Math.max(
      ...sorted.map((r) => Math.abs(Number(r.delta_color_tru_pixel || 0))),
      0.35
    );
    const yBound = Math.ceil(maxAbs * 10) / 10;
    const yZero = pad.top + plotH / 2;
    const yMap = (v) => yZero - (v / yBound) * (plotH / 2);

    ctx.font = "12px Roboto, system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    [-yBound, -yBound / 2, 0, yBound / 2, yBound].forEach((val) => {
      const y = yMap(val);
      ctx.strokeStyle = Math.abs(val) < 1e-6 ? "#1C1F1E" : "#E5E8E3";
      ctx.lineWidth = Math.abs(val) < 1e-6 ? 1.2 : 1.0;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillStyle = "#525854";
      ctx.fillText((val > 0 ? "+" : "") + val.toFixed(2), pad.left - 6, y);
    });

    const step = plotW / sorted.length;
    const barW = Math.max(Math.min(step * 0.72, 22), 5);
    const boxes = [];

    sorted.forEach((r, idx) => {
      const d = Number(r.delta_color_tru_pixel || 0);
      const cx = pad.left + (idx + 0.5) * step;
      const bx = cx - barW / 2;
      const yVal = yMap(d);
      const yTop = d >= 0 ? yVal : yZero;
      const bh = Math.max(Math.abs(yZero - yVal), 1.5);
      ctx.fillStyle = d > 0.001 ? "#9C4A1A" : d < -0.001 ? "#1B4965" : "#adb5bd";
      ctx.fillRect(bx, yTop, barW, bh);

      ctx.save();
      ctx.translate(cx, pad.top + plotH + 6);
      ctx.rotate(-Math.PI / 3.2);
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.font = "12px Roboto, system-ui, sans-serif";
      ctx.fillStyle = "#1C1F1E";
      ctx.fillText(r.lop, 0, 0);
      ctx.restore();

      boxes.push({ x: bx - 2, y: pad.top, w: barW + 4, h: plotH, row: r });
    });

    // Đặt chú giải phía trên vùng vẽ để cột dương cao nhất (pomegranate) không đè chữ.
    ctx.font = "600 11.5px Roboto, system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const lblColorWin = "▲ Màu HSV thắng (Δ > 0)";
    const lblPixelWin = "▼ Điểm ảnh thắng (Δ < 0)";
    ctx.fillStyle = "#9C4A1A";
    ctx.fillText(lblColorWin, pad.left, 14);
    ctx.fillStyle = "#1B4965";
    ctx.fillText(lblPixelWin, pad.left + ctx.measureText(lblColorWin).width + 18, 14);

    SCATTER_STATE.set(canvas, { boxes, tooltipEl, cssWidth });
    if (!canvas.dataset.deltaBound) {
      canvas.dataset.deltaBound = "1";
      canvas.addEventListener("mousemove", (ev) => {
        const st = SCATTER_STATE.get(canvas);
        if (!st || !st.tooltipEl) return;
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const my = ev.clientY - rect.top;
        const hit = st.boxes.find((b) => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h);
        if (!hit) {
          st.tooltipEl.classList.add("is-hidden");
          return;
        }
        const r = hit.row;
        st.tooltipEl.innerHTML = [
          `<strong>${r.lop}</strong> (${r.ten_nhom_cha})`,
          `<div class="mono">Pixel: ${Number(r.f1_pixel).toFixed(3)} • HSV: ${Number(r.f1_color).toFixed(3)} • Ghép: ${Number(r.f1_ghep).toFixed(3)}</div>`,
          `<div class="mono">Δ(HSV − Pixel): ${Number(r.delta_color_tru_pixel) >= 0 ? "+" : ""}${Number(r.delta_color_tru_pixel).toFixed(4)}</div>`,
        ].join("");
        st.tooltipEl.classList.remove("is-hidden");
        st.tooltipEl.style.left = `${Math.max(8, Math.min(mx + 12, st.cssWidth - 250))}px`;
        st.tooltipEl.style.top = `${Math.max(8, my - 24)}px`;
      });
      canvas.addEventListener("mouseleave", () => {
        const st = SCATTER_STATE.get(canvas);
        if (st && st.tooltipEl) st.tooltipEl.classList.add("is-hidden");
      });
    }
  }

  window.DA07Charts = Object.assign(window.DA07Charts || {}, {
    renderClassDistribution,
    renderConfusionMatrix,
    renderVarianceCurve,
    renderMacroF1Curve,
    renderPcaScatter,
    renderColorPcWeights,
    renderGroupedComparisonChart,
    renderClassDeltaChart,
  });
})();
