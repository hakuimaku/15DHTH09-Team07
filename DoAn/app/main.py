"""Điểm khởi chạy ứng dụng web FastAPI minh họa 6 màn hình cho đề tài DA-07."""

from __future__ import annotations

from pathlib import Path
import sys

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

_THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(_THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(_THU_MUC_GOC))

from app.api.du_doan import router as du_doan_router
from app.api.du_lieu import router as du_lieu_router
from app.api.giam_chieu import router as giam_chieu_router
from app.api.huan_luyen import router as huan_luyen_router
from app.api.ket_qua import router as ket_qua_router

THU_MUC_STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="DA-07 — Hai không gian, một tấm ảnh (36 loại nông sản)",
    description="Ứng dụng web minh họa nghiên cứu học máy chạy hoàn toàn cục bộ, không phụ thuộc CDN.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(THU_MUC_STATIC)), name="static")
app.include_router(du_lieu_router)
app.include_router(du_doan_router)
app.include_router(huan_luyen_router)
app.include_router(giam_chieu_router)
app.include_router(ket_qua_router)


@app.get("/", include_in_schema=False)
def trang_chu() -> FileResponse:
    """Phục vụ giao diện SPA một trang của ứng dụng."""
    return FileResponse(THU_MUC_STATIC / "index.html")


@app.get("/api/suc-khoe")
def kiem_tra_suc_khoe() -> dict[str, str]:
    """Endpoint kiểm tra nhanh trạng thái máy chủ API."""
    return {"trang_thai": "san_sang", "ung_dung": "DA-07"}
