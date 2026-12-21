# Ứng dụng Web minh họa DA-07 (6 màn hình)

Ứng dụng web tương tác cho đề tài **DA-07** (*Phân loại 36 loại nông sản trên hai không gian giảm chiều song song: Điểm ảnh thô vs Biểu đồ màu*). Toàn bộ tài nguyên giao diện (`Bootstrap 5`, font `Roboto .woff2`, đồ thị `Canvas 2D`) và mô hình huấn luyện sẵn đều được lưu cục bộ trong dự án để có thể trình diễn ổn định kể cả khi không có Internet.

---

## 1. Kiến trúc tổng quan

- **Backend (`app/main.py`)**: Sử dụng **FastAPI**, gọi trực tiếp các module tiền xử lý, trích chọn đặc trưng và thuật toán tự viết trong `data/` và `models/`, đồng thời đọc các bảng kết quả đã chạy từ `results/` và kho mô hình nén `app/models/mo_hinh_da_huan_luyen.npz`.
- **Frontend (`app/static/`)**: Ứng dụng một trang (`index.html`), tách phần giao diện và vẽ biểu đồ bằng JavaScript thuần:
  - `js/main.js`: Điều phối 6 màn hình, quản lý trạng thái, gọi API và cập nhật tiến độ chạy nền ở màn hình huấn luyện.
  - `js/charts.js`: Vẽ các biểu đồ phân bố lớp, ma trận nhầm lẫn $36\times 36$, phương sai tích lũy, đường cong `macro-F1`, Scatter 2D PCA, trọng số màu và so sánh `mean ± std` / $\Delta\text{F1}$.
  - `js/canvas.js`: Vẽ biểu đồ phổ màu 3 kênh (`HSV`/`RGB`) kèm đường tái tạo PCA và cây phân cấp `UPGMA` 36 lớp tương tác.
  - `vendor/`: Chứa bản cục bộ của Bootstrap 5 và font Roboto.

### Danh sách 6 màn hình và API tương ứng

| Màn hình | Chức năng chính | Endpoint API |
| :--- | :--- | :--- |
| **1. Tổng quan & Dữ liệu** | Xem KPI làm sạch (`3.825 → 2.896` ảnh), phân bố 36 lớp, bảng kiểm kê và khám phá ảnh mẫu (`64×64` hoặc ảnh gốc nếu có `data/raw/`). | `/api/du-lieu/tong-quan`, `/api/du-lieu/mau-anh`, `/api/du-lieu/anh-goc` |
| **2. Thử mô hình** | Dự đoán trực tiếp ảnh `Test`/`Val` hoặc ảnh tải lên; đối chiếu kết quả và Top-5 xác suất giữa 4 mô hình trên 3 nhánh. | `/api/du-doan/danh-sach-mau`, `/api/du-doan/chay` |
| **3. Huấn luyện nhanh** | Huấn luyện mẫu con (`180–2.025` ảnh) chạy nền, theo dõi tiến độ trực tiếp, hỗ trợ dừng giữa chừng và xem Heatmap $36\times 36$. | `/api/huan-luyen/bat-dau`, `/api/huan-luyen/trang-thai/{job_id}`, `/api/huan-luyen/dung/{job_id}` |
| **4. Giảm chiều CLO1** | Điều chỉnh số chiều `k` bằng thanh trượt hoặc nút mốc nhanh để xem phương sai tích lũy, `macro-F1`, Scatter 2D, 16 Eigenfruits, trọng số H/S/V và ảnh tái tạo ngược. | `/api/giam-chieu/tong-quan`, `/api/giam-chieu/tai-tao` |
| **5. So sánh kết quả** | Duyệt các bảng CSV từ `results/`, tìm kiếm, sắp xếp, xem biểu đồ `mean ± std` / $\Delta\text{F1}$ và tải tệp CSV gốc. | `/api/ket-qua/tong-quan`, `/api/ket-qua/tai-csv` |
| **6. Song song & Cây phả hệ** | Tinh chỉnh riêng `k` cho từng nhánh (`Pixel` vs `HSV`/`RGB` $B\in\{8,16,32\}$) trên cùng 1 ảnh, đối chiếu mô hình Phẳng vs phân tầng 2 bậc và tương tác trên cây `UPGMA`. | `/api/ket-qua/phan-cap`, `/api/ket-qua/song-song-anh` |

---

## 2. Khởi chạy máy chủ cục bộ

Đứng tại thư mục gốc `HocMay_DoAn_Nhom07_15DHTH09/`:

1. Cài đặt thư viện (nếu chưa cài trước đó):
   ```bash
   pip install -r requirements.txt
   ```
2. Kiểm tra hoặc tự động khởi tạo tệp mô hình `app/models/mo_hinh_da_huan_luyen.npz`:
   ```bash
   python -c "from app.models.kho_mo_hinh import lay_kho_mo_hinh; lay_kho_mo_hinh()"
   ```
3. Bật máy chủ FastAPI:
   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
   Mở trình duyệt tại `http://127.0.0.1:8000` (hoặc `http://127.0.0.1:8000/docs` để xem tài liệu Swagger UI khi có mạng).

---

## 3. Kiểm tra hoạt động khi không có Internet

1. Mở trình duyệt tại `http://127.0.0.1:8000`, nhấn `F12` → thẻ **Network** → chọn chế độ **Offline** rồi tải lại trang: mọi tệp giao diện và lời gọi API cục bộ đều phải tải đầy đủ, không phát sinh lỗi kết nối ra ngoài mạng. *(Lưu ý: riêng trang `/docs` Swagger UI mặc định của FastAPI tải giao diện từ CDN nên chỉ dùng kiểm tra API khi có mạng; ứng dụng chính tại `/` chạy hoàn toàn ngoại tuyến.)*
2. Có thể kiểm tra nhanh trong các tệp giao diện chính bằng dòng lệnh:
   ```bash
   grep -rnE "https?://" app/static/index.html app/static/css/style.css app/static/js/main.js app/static/js/charts.js app/static/js/canvas.js
   ```

---

## 4. Wireframe & Ảnh chụp 06 màn hình thực tế

Bản phác thảo wireframe 6 màn hình, đoạn mô tả đối tượng người dùng (5 câu theo Bước A1 tài liệu `07b`) và bảng màu chuẩn WCAG 2.1 AA được lưu tại [A1_wireframe_va_mo_ta_nguoi_dung.md](../docs/A1_wireframe_va_mo_ta_nguoi_dung.md). Bộ đầy đủ 14 ảnh chụp màn hình nằm tại thư mục `docs/anh_giao_dien/`:

![Wireframe 6 màn hình DA-07](../docs/anh_giao_dien/00_wireframe_6_man_hinh.png)

| Màn hình | Ảnh chụp minh họa |
| :--- | :--- |
| **M1 — Tổng quan & Ba nhánh biểu diễn** | ![Màn hình 1](../docs/anh_giao_dien/01a_du_lieu_tong_quan.png) |
| **M2 — Thử mô hình trực tiếp (4 mô hình)** | ![Màn hình 2](../docs/anh_giao_dien/02a_phan_loai_ket_qua.png) |
| **M3 — Huấn luyện nhanh chạy nền & Heatmap 36×36** | ![Màn hình 3](../docs/anh_giao_dien/03a_huan_luyen_ma_tran.png) |
| **M4 — Phân tích giảm chiều PCA (CLO1)** | ![Màn hình 4](../docs/anh_giao_dien/04a_pca_kpi_duong_cong.png) |
| **M5 — So sánh kết quả thực nghiệm & ΔF1** | ![Màn hình 5](../docs/anh_giao_dien/05a_ket_qua_tong_quan.png) |
| **M6 — Song song hai nhánh & Cây phả hệ 36 lớp** | ![Màn hình 6](../docs/anh_giao_dien/06a_song_song_3_nhanh.png) |
