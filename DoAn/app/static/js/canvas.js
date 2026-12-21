/* Canvas 2D chuyên biệt cho Màn hình 6 DA-07: Biểu đồ 3 kênh màu (RGB/HSV) & Cây phả hệ 36 lớp */

(function () {
  "use strict";

  const TREE_STATE = new WeakMap();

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

  function renderColorReconstruction(canvas, histOrig, histRecon, B, colorSpace) {
    if (!canvas || !histOrig || !histRecon) return;
    const { ctx, cssWidth, cssHeight } = _setupHiDpiCanvas(canvas, 250);
    const pad = { top: 26, right: 14, bottom: 44, left: 58 };
    const plotW = Math.max(cssWidth - pad.left - pad.right, 100);
    const plotH = Math.max(cssHeight - pad.top - pad.bottom, 80);

    ctx.save();
    ctx.translate(10, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = "#1C1F1E";
    ctx.font = "600 11.5px Roboto, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("Tỷ lệ điểm ảnh", 0, 0);
    ctx.restore();
    const maxV = Math.max(...histOrig, ...histRecon, 0.05);

    const step = plotW / Math.max(histOrig.length, 1);
    const yMap = (v) => pad.top + plotH - (Math.max(0, v) / maxV) * plotH;

    ctx.strokeStyle = "#334155";
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top + plotH);
    ctx.lineTo(pad.left + plotW, pad.top + plotH);
    ctx.stroke();

    const isRgb = String(colorSpace || "hsv").toLowerCase() === "rgb";
    // Màu cột đạt tương phản phi văn bản ≥ 3,5:1 trên nền #FFFFFF (WCAG 2.1 SC 1.4.11).
    const colors = isRgb ? ["#B85B5B", "#4A8B68", "#4B7F9A"] : ["#4B7F9A", "#B56A36", "#4A8B68"];
    const names = isRgb ? ["Kênh R", "Kênh G", "Kênh B"] : ["Kênh H", "Kênh S", "Kênh V"];
    for (let c = 0; c < 3; c += 1) {
      if (c > 0) {
        const xDiv = pad.left + c * B * step;
        ctx.strokeStyle = "#CBD5E1";
        ctx.beginPath();
        ctx.moveTo(xDiv, pad.top);
        ctx.lineTo(xDiv, pad.top + plotH);
        ctx.stroke();
      }
      ctx.fillStyle = "#1C1F1E";
      ctx.font = "600 12px Roboto, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(names[c], pad.left + (c + 0.5) * B * step, pad.top - 10);

      for (let i = c * B; i < (c + 1) * B; i += 1) {
        const yO = yMap(histOrig[i]);
        ctx.fillStyle = colors[c];
        ctx.fillRect(pad.left + i * step + 0.4, yO, Math.max(step - 0.8, 1.5), pad.top + plotH - yO);
      }
    }

    ctx.strokeStyle = "#1C1F1E";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    histRecon.forEach((v, i) => {
      const x = pad.left + (i + 0.5) * step;
      const y = yMap(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = "#525854";
    ctx.font = "12px Roboto, system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(maxV.toFixed(2), pad.left - 6, pad.top + 8);
    ctx.fillText("0.00", pad.left - 6, pad.top + plotH);

    ctx.textAlign = "center";
    ctx.fillStyle = "#1C1F1E";
    ctx.font = "600 11.5px Roboto, system-ui, sans-serif";
    ctx.fillText(`Khoang màu (1–${B} mỗi kênh · ${3 * B}d)`, pad.left + plotW / 2, pad.top + plotH + 15);
    ctx.fillStyle = "#525854";
    ctx.font = "11.5px Roboto, system-ui, sans-serif";
    ctx.fillText("Cột: Gốc  |  Đường đen: Tái tạo k PC", pad.left + plotW / 2, pad.top + plotH + 31);
  }

  function renderDendrogram(canvas, tooltipEl, payload, options) {
    if (!canvas || !payload || !payload.cay) return;
    const { ctx, cssWidth, cssHeight } = _setupHiDpiCanvas(canvas, 460);
    const branch = (options && options.branch) || "pixel";
    const groupFilter = (options && options.groupFilter) || "tat_ca";
    const selectedClass = (options && options.selectedClass) || null;
    const onSelectLeaf = (options && options.onSelectLeaf) || null;

    const tenLop = payload.cay.ten_lop || [];
    const nLeaves = tenLop.length;
    const linkage = (payload.cay[branch] && payload.cay[branch].linkage) || [];
    if (nLeaves === 0 || linkage.length === 0) return;

    const leafOrder = [];
    function collectLeaves(nodeId) {
      if (nodeId < nLeaves) {
        leafOrder.push(nodeId);
        return;
      }
      const row = linkage[nodeId - nLeaves];
      collectLeaves(Math.round(row[0]));
      collectLeaves(Math.round(row[1]));
    }
    collectLeaves(nLeaves + linkage.length - 1);

    const pad = { top: 24, right: 18, bottom: 112, left: 56 };
    const plotW = Math.max(cssWidth - pad.left - pad.right, 160);
    const plotH = Math.max(cssHeight - pad.top - pad.bottom, 160);
    const stepX = plotW / nLeaves;

    let maxDist = 0;
    linkage.forEach((row) => {
      if (row[2] > maxDist) maxDist = row[2];
    });
    const yMax = Math.max(maxDist * 1.08, 1e-3);
    const yMap = (d) => pad.top + plotH - (d / yMax) * plotH;

    ctx.font = "12px Roboto, system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 5; i += 1) {
      const val = (yMax * i) / 5;
      const y = yMap(val);
      ctx.strokeStyle = i === 0 ? "#adb5bd" : "#E5E8E3";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillStyle = "#525854";
      ctx.fillText(val.toFixed(2), pad.left - 6, y);
    }

    ctx.save();
    ctx.translate(14, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillStyle = "#1C1F1E";
    ctx.font = "600 12px Roboto, system-ui, sans-serif";
    ctx.fillText("Khoảng cách gộp (Average Linkage)", 0, 0);
    ctx.restore();

    const nodePos = new Map();
    const leafHits = [];
    leafOrder.forEach((leafId, posIdx) => {
      const x = pad.left + (posIdx + 0.5) * stepX;
      const y = yMap(0);
      nodePos.set(leafId, { x, y });
    });

    const nodeHits = [];
    linkage.forEach((row, idx) => {
      const leftId = Math.round(row[0]);
      const rightId = Math.round(row[1]);
      const dist = Number(row[2]);
      const count = Math.round(row[3]);
      const pL = nodePos.get(leftId);
      const pR = nodePos.get(rightId);
      const yMerge = yMap(dist);
      const xMid = (pL.x + pR.x) / 2;

      ctx.strokeStyle = "#495057";
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(pL.x, pL.y);
      ctx.lineTo(pL.x, yMerge);
      ctx.lineTo(pR.x, yMerge);
      ctx.lineTo(pR.x, pR.y);
      ctx.stroke();

      nodePos.set(nLeaves + idx, { x: xMid, y: yMerge });
      nodeHits.push({ x: xMid, y: yMerge, dist, count });
    });

    const lopInfo = payload.lop_info || {};
    leafOrder.forEach((leafId) => {
      const lop = tenLop[leafId];
      const info = lopInfo[lop] || {};
      const pos = nodePos.get(leafId);
      const inFilter = groupFilter === "tat_ca" || String(info.nhom_id) === String(groupFilter);
      const isSelected = selectedClass && selectedClass === lop;
      const color = inFilter ? (info.mau || "#1B4965") : "#cbd5e1";

      _drawSymbol(
        ctx,
        info.ky_hieu || "circle",
        pos.x,
        pos.y,
        isSelected ? 5.2 : 3.8,
        color,
        isSelected ? "#1C1F1E" : "#ffffff",
        isSelected ? 1.8 : 1.0
      );

      ctx.save();
      ctx.translate(pos.x, pos.y + 10);
      ctx.rotate(-Math.PI / 2.6);
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.font = isSelected
        ? "700 12px Roboto, system-ui, sans-serif"
        : inFilter
        ? "500 12.5px Roboto, system-ui, sans-serif"
        : "400 12px Roboto, system-ui, sans-serif";
      // #6c757d đạt 4,69:1 trên #ffffff (WCAG 2.1 AA) cho lá lọc mờ vẫn click được.
      ctx.fillStyle = isSelected ? "#1B4965" : inFilter ? "#1C1F1E" : "#6c757d";
      ctx.fillText(lop, 0, 0);
      ctx.restore();

      leafHits.push({
        x: pos.x - stepX / 2,
        y: pos.y - 12,
        w: stepX,
        h: pad.bottom,
        cx: pos.x,
        cy: pos.y,
        lop,
        info,
      });
    });

    const hitLeafAt = (hits, mx, my) => {
      // Dịch tọa độ X theo góc xoay nhãn (-pi/2.6) khi trỏ vào vùng chữ dưới trục lá.
      const slopeX = Math.tan(Math.PI / 2 - Math.PI / 2.6);
      return hits.find((b) => {
        if (my < b.y || my > b.y + b.h) return false;
        const dy = Math.max(0, my - (b.cy + 10));
        const adjX = mx + dy * slopeX;
        return adjX >= b.x && adjX <= b.x + b.w;
      });
    };

    TREE_STATE.set(canvas, { leafHits, nodeHits, tooltipEl, cssWidth, onSelectLeaf, hitLeafAt });
    if (!canvas.dataset.dendroBound) {
      canvas.dataset.dendroBound = "1";
      canvas.addEventListener("mousemove", (ev) => {
        const st = TREE_STATE.get(canvas);
        if (!st || !st.tooltipEl) return;
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const my = ev.clientY - rect.top;
        const leaf = st.hitLeafAt(st.leafHits, mx, my);
        if (leaf) {
          canvas.style.cursor = "pointer";
          const i = leaf.info;
          st.tooltipEl.innerHTML = [
            `<strong>${leaf.lop}</strong>`,
            `<div>${i.ten_nhom_cha || ""}</div>`,
            `<div class="mono">F1 Pixel: ${i.f1_pixel !== null && i.f1_pixel !== undefined ? Number(i.f1_pixel).toFixed(3) : "—"} • HSV: ${i.f1_color !== null && i.f1_color !== undefined ? Number(i.f1_color).toFixed(3) : "—"}</div>`,
            `<div class="opacity-75">Bấm để xem chi tiết nhóm &amp; nạp ảnh mẫu</div>`,
          ].join("");
          st.tooltipEl.classList.remove("is-hidden");
          st.tooltipEl.style.left = `${Math.max(8, Math.min(mx + 12, st.cssWidth - 250))}px`;
          st.tooltipEl.style.top = `${Math.max(8, my - 36)}px`;
          return;
        }
        canvas.style.cursor = "default";
        const mergeNode = st.nodeHits.find((n) => Math.hypot(mx - n.x, my - n.y) <= 8);
        if (mergeNode) {
          st.tooltipEl.innerHTML = `<strong>Nút gộp cụm (${mergeNode.count} lớp)</strong><div class="mono">Khoảng cách gộp: ${mergeNode.dist.toFixed(4)}</div>`;
          st.tooltipEl.classList.remove("is-hidden");
          st.tooltipEl.style.left = `${Math.max(8, Math.min(mx + 12, st.cssWidth - 220))}px`;
          st.tooltipEl.style.top = `${Math.max(8, my - 28)}px`;
          return;
        }
        st.tooltipEl.classList.add("is-hidden");
      });
      canvas.addEventListener("mouseleave", () => {
        canvas.style.cursor = "default";
        const st = TREE_STATE.get(canvas);
        if (st && st.tooltipEl) st.tooltipEl.classList.add("is-hidden");
      });
      canvas.addEventListener("click", (ev) => {
        const st = TREE_STATE.get(canvas);
        if (!st || !st.onSelectLeaf) return;
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const my = ev.clientY - rect.top;
        const leaf = st.hitLeafAt(st.leafHits, mx, my);
        if (leaf) st.onSelectLeaf(leaf.lop, leaf.info);
      });
    }
  }

  window.DA07Canvas = {
    renderColorReconstruction,
    renderDendrogram,
  };
  window.DA07Charts = Object.assign(window.DA07Charts || {}, window.DA07Canvas);
})();
