# Máy nhìn thấy gì trong quầy rau củ? (Đề tài DA-07)

Dự án đồ án cuối môn **Học máy** — Lớp **15DHTH09** (HK1, 2026–2027), thực hiện bởi **Nhóm 07**:
- **Nguyễn Hoàng Dũng** (`2001240095`) — Nhóm trưởng
- **Võ Châu Bảo Tiến** (`2001240499`)
- **Đinh Thị Quỳnh** (`2045230080`)

Đề tài khảo sát bài toán phân loại **36 loại nông sản** từ ảnh màu qua hai không gian biểu diễn song song: **điểm ảnh thô** (`64×64`) và **biểu đồ màu** (`RGB`/`HSV`), kết hợp các thuật toán tự cài đặt bằng NumPy (`PCA` qua SVD/Gram, bộ phân lớp tâm lớp gần nhất, gom cụm phân cấp `UPGMA`, `Fisher LDA` và mô hình phân tầng hai bậc 6 nhóm cha). Sau khi kiểm kê và khử trùng lặp bộ ảnh gốc từ `3.825` xuống còn `2.896` ảnh sạch không rò rỉ giữa `train / validation / test`, toàn bộ kết quả được đóng gói thành một ứng dụng web trực quan gồm 6 màn hình chạy cục bộ.

---

## 1. Cài đặt môi trường & Dữ liệu

Mở terminal tại thư mục gốc của dự án (`HocMay_DoAn_Nhom07_15DHTH09/`):

```bash
pip install -r requirements.txt
```

### Về dữ liệu ảnh gốc (`data/raw/`)

Bộ ảnh gốc trên Kaggle nặng khoảng `2,1 GB` nên không được đóng gói sẵn trong thư mục nộp bài. Thay vào đó, kho mã đã đính kèm sẵn các tệp dữ liệu đã tiền xử lý sạch (`data/cache_32.npz`, `data/cache_64.npz`, `data/cache_96.npz`), số liệu thực nghiệm trong `results/` và bộ tham số đã huấn luyện tại `app/models/mo_hinh_da_huan_luyen.npz`. Nhờ vậy, bạn có thể chạy lại thực nghiệm, kiểm thử và mở ứng dụng web ngay mà không cần tải lại ảnh gốc.

Trong trường hợp muốn tái tạo quy trình đọc ảnh, kiểm tra mã băm trùng lặp (`PIXEL_SHA256` / `dHash`) và tạo lại cache từ đầu — hoặc muốn xem ảnh gốc đúng kích thước ban đầu trên ứng dụng web — bạn cần tải bộ dữ liệu **Fruits and Vegetables Image Recognition Dataset**:

1. Tải dữ liệu từ Kaggle: https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition
2. Giải nén vào `data/raw/` sao cho có đủ 3 thư mục tách sẵn 36 lớp:
   ```text
   data/raw/
   ├── train/
   ├── validation/
   └── test/
   ```
3. Chạy lại bước nạp và làm sạch dữ liệu (chỉ cần thiết khi muốn dựng lại từ `data/raw/`):
   ```bash
   python data/nap.py
   ```

---

## 2. Chạy thực nghiệm, vẽ hình & kiểm thử

Từ thư mục gốc `HocMay_DoAn_Nhom07_15DHTH09/`:

- **Chạy toàn bộ thực nghiệm** (lưu bảng `.csv` và mảng `.npz` ra `results/`):
  ```bash
  python experiments/chay.py --tat-ca
  ```
- **Vẽ lại toàn bộ biểu đồ báo cáo** từ kết quả đã chạy (xuất ra `results/hinh/`):
  ```bash
  python analysis/ve_hinh.py
  ```
- **Chạy bộ kiểm thử tự động** (đối chiếu các module NumPy tự viết với `scikit-learn`/`SciPy` và kiểm tra chống rò rỉ dữ liệu):
  ```bash
  pytest -v
  ```

---

## 3. Ứng dụng Web minh họa

Ứng dụng sử dụng **FastAPI** (`app/main.py`) làm backend, tái sử dụng trực tiếp các module xử lý và mô hình trong `data/` và `models/`, kết hợp giao diện web tĩnh tại `app/static/` (`HTML/CSS/JS` thuần, Bootstrap 5, font Roboto và đồ thị Canvas 2D lưu cục bộ nên vẫn chạy bình thường khi không có Internet).

### Khởi chạy ứng dụng

Đứng tại thư mục gốc `HocMay_DoAn_Nhom07_15DHTH09/`:

1. Cài đặt thư viện (bỏ qua nếu đã chạy ở mục 1):
   ```bash
   pip install -r requirements.txt
   ```
2. Kiểm tra hoặc tạo sẵn tệp mô hình nén `app/models/mo_hinh_da_huan_luyen.npz` (nếu tệp đã có sẵn, lệnh này chỉ kiểm tra):
   ```bash
   python -c "from app.models.kho_mo_hinh import lay_kho_mo_hinh; lay_kho_mo_hinh()"
   ```
3. Khởi động máy chủ cục bộ:
   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

Sau khi máy chủ chạy, truy cập các địa chỉ sau trên trình duyệt:
- **Giao diện ứng dụng:** `http://127.0.0.1:8000`
- **Tài liệu API tương tác (Swagger UI):** `http://127.0.0.1:8000/docs`
- **Kiểm tra nhanh trạng thái máy chủ:** `http://127.0.0.1:8000/api/suc-khoe`

### Hướng dẫn nhanh 6 màn hình

1. **Tổng quan & Dữ liệu** (`/api/du-lieu/*`)  
   Xem thống kê quá trình làm sạch dữ liệu (`3.825 → 2.896` ảnh), phân bố số ảnh của 36 lớp và bảng kiểm kê chi tiết. Có thể lọc theo từng loại nông sản hoặc tập (`train / val / test`) để xem ảnh mẫu `64×64`, ảnh trung bình của lớp và sắc độ HSV đại diện.  
   *(Lưu ý: nếu không có thư mục `data/raw/`, chế độ chuyển sang xem ảnh gốc nguyên kích thước sẽ không tải được file ảnh gốc, còn ảnh mẫu `64×64` vẫn hiển thị đầy đủ.)*

2. **Thử mô hình** (`/api/du-doan/*`)  
   Chọn một ảnh từ tập `Test` / `Val` hoặc tải ảnh từ máy tính lên (`PNG`/`JPG`) để dự đoán thử. Giao diện trả về kết quả phân lớp và xác suất Top-5 của 4 mô hình trên cả 3 nhánh đặc trưng (Điểm ảnh thô, Biểu đồ màu HSV, Ghép chuẩn hóa) để dễ đối chiếu trường hợp nào đoán đúng/sai.

3. **Huấn luyện nhanh** (`/api/huan-luyen/*`)  
   Cho phép chọn quy mô tập con huấn luyện (`180` đến `2.025` ảnh) và mô hình muốn thử để chạy huấn luyện trực tiếp trong luồng nền. Có thể theo dõi tiến trình theo thời gian thực, bấm dừng giữa chừng hoặc xem ma trận nhầm lẫn `36×36` và F1 từng lớp sau khi chạy xong.

4. **Phân tích giảm chiều (CLO1)** (`/api/giam-chieu/*`)  
   Kéo thanh trượt số chiều `k` (hoặc bấm nhanh các mốc `2, 5, 10, 20, 50, 93, 100, 200`) để quan sát trực tiếp sự thay đổi của phương sai tích lũy, đường cong `macro-F1`, biểu đồ phân tán 2D, 16 thành phần chính đầu tiên (*Eigenfruits*), trọng số đóng góp trên các kênh màu H/S/V và hình ảnh được tái tạo ngược khi thay đổi `k`.

5. **So sánh kết quả** (`/api/ket-qua/tong-quan`, `/api/ket-qua/tai-csv`)  
   Tổng hợp toàn bộ các bảng kết quả thực nghiệm từ `results/*.csv` kèm thanh tìm kiếm, sắp xếp theo cột, biểu đồ `mean ± std` và biểu đồ chênh lệch $\Delta\mathrm{F1}$ giữa các nhánh. Mỗi bảng đều có nút tải trực tiếp tệp `.csv` gốc về máy.

6. **Song song & Cây phả hệ** (`/api/ket-qua/phan-cap`, `/api/ket-qua/song-song-anh`)  
   Quan sát cùng một tấm ảnh đi qua hai nhánh biểu diễn cùng lúc: tinh chỉnh độc lập `k_pixel`, `k_color`, hệ màu (`HSV`/`RGB`), số khoang màu `B ∈ {8, 16, 32}`; so sánh kết quả giữa phân lớp phẳng 36 lớp và mô hình phân tầng 2 bậc (`Hard`/`Soft`); đồng thời nhấn vào các nhánh trên cây phân cấp `UPGMA` để xem những nhóm nông sản nào dễ nhầm lẫn với nhau.

Xem thêm mô tả kiến trúc frontend/backend và cách kiểm tra chế độ offline tại [app/README_APP.md](app/README_APP.md).

---

## 4. Cấu trúc dự án

```text
HocMay_DoAn_Nhom07_15DHTH09/
├── README.md
├── requirements.txt
├── data/
│   ├── nap.py                      # Nạp ảnh gốc, khử trùng lặp SHA-256 / dHash, chia 70/15/15
│   ├── tien_xu_ly.py               # Chuẩn hóa không rò rỉ dữ liệu & nạp cache .npz
│   ├── dac_trung.py                # Trích chọn biểu đồ màu RGB / HSV (3B chiều)
│   ├── cache_32.npz                # Dữ liệu sạch đã thu nhỏ kích thước 32×32
│   ├── cache_64.npz                # Dữ liệu sạch kích thước chuẩn 64×64
│   ├── cache_96.npz                # Dữ liệu sạch kích thước 96×96
│   └── raw/                        # (Không đóng gói sẵn — xem Mục 1 để tải khi cần)
├── models/
│   ├── phan_cap.py                 # Gom cụm phân cấp UPGMA tự cài đặt bằng NumPy
│   ├── tam_lop.py                  # Bộ phân lớp tâm lớp gần nhất
│   ├── giam_chieu.py               # PCA (SVD rút gọn & mẹo ma trận Gram N < D)
│   ├── mo_rong_phan_tang.py        # Fisher LDA & mô hình phân tầng hai bậc (B8)
│   └── doi_chieu.py                # Bản đối chiếu thư viện scikit-learn
├── experiments/
│   ├── cau_hinh.py                 # Tập trung hạt giống ngẫu nhiên và siêu tham số
│   └── chay.py                     # Chạy toàn bộ thực nghiệm B1–B8, xuất kết quả ra results/
├── analysis/
│   ├── kham_pha.py                 # Sinh 6 biểu đồ khám phá dữ liệu (EDA)
│   └── ve_hinh.py                  # Sinh 9 biểu đồ thực nghiệm từ tệp trong results/
├── tests/                          # Bộ kiểm thử đối chiếu scikit-learn/SciPy & chống rò rỉ
├── results/                        # Bảng số liệu (.csv, .npz) và thư mục hình vẽ hinh/
└── app/
    ├── main.py                     # Khởi tạo ứng dụng FastAPI & gắn các router
    ├── api/                        # Định tuyến API cho 6 màn hình
    ├── models/
    │   ├── kho_mo_hinh.py          # Nạp/lưu kho mô hình huấn luyện sẵn
    │   └── mo_hinh_da_huan_luyen.npz
    ├── static/                     # Giao diện HTML, CSS, JS & thư viện cục bộ
    └── README_APP.md
```

---

## 5. Danh mục tệp kết quả & Hình ảnh trong `results/`

### Số liệu thực nghiệm (`results/*.csv`, `results/*.npz`)

- **Kiểm kê & làm sạch dữ liệu (`B1`)**: `kiem_ke_lop.csv`, `kiem_ke_trung_lap.csv`
- **Baseline & khảo sát đặc trưng (`B3`, `B6`, `B7`)**: `baseline_khong_giam_chieu.csv`, `khao_sat_bieu_do_mau.csv`, `khao_sat_kich_thuoc.csv`
- **Thực nghiệm hai nhánh song song & kiểm định (`B6`, `B7`)**: `hai_nhanh.csv`, `f1_theo_lop.csv`, `so_sanh_f1_theo_lop.csv`, `kiem_dinh_thong_ke.csv`, `pca_thanh_phan.npz`, `cay_phan_cap_36_lop.npz`
- **Đánh giá cuối cùng trên tập Test (`B7`)**: `ket_qua_test_cuoi_cung.csv`, `ma_tran_nham_lan_test.npz`
- **Mở rộng phân tầng hai bậc (`B8`)**: `goc_chinh_pca_nhanh.csv`, `mo_rong_phan_tang.csv`, `ket_qua_test_mo_rong_b8.csv`

### 15 hình vẽ báo cáo (`results/hinh/`)

**6 hình khám phá dữ liệu (`EDA`, sinh bởi `analysis/kham_pha.py`):**
1. `eda_01_luoi_anh_36_lop.png` — Ảnh mẫu đại diện 36 lớp nông sản (`64×64`).
2. `eda_02_so_anh_theo_lop.png` — Phân bố số ảnh sạch theo lớp ở `train / validation / test`.
3. `eda_03_anh_trung_binh.png` — Ảnh trung bình trên `train` của 9 lớp tiêu biểu.
4. `eda_04_mau_trung_binh_hsv.png` — Đặc trưng màu `HSV` trung bình của 36 lớp trên `train`.
5. `eda_05_phan_bo_kich_thuoc_goc.png` — Phân bố kích thước ảnh gốc trước khi thu nhỏ về `64×64`.
6. `eda_06_scatter_pca_2d.png` — Chiếu `PCA 2D` nhánh điểm ảnh thô theo 5 nhóm nông sản.

**9 hình kết quả thực nghiệm (sinh bởi `analysis/ve_hinh.py`):**
1. `fig_01_phuong_sai_va_eigenfruits.png` — Phương sai tích lũy PCA (`Pixel` vs `HSV`) và lưới 16 "rau củ riêng" đầu tiên.
2. `fig_02_duong_cong_macro_f1_theo_k.png` — Đường cong `Validation macro-F1` theo `k` trên 4 nhánh và 3 mô hình.
3. `fig_03_khao_sat_bieu_do_mau.png` — So sánh hệ màu `RGB` vs `HSV` qua số khoang `B ∈ {8, 16, 32}` (có/không PCA).
4. `fig_04_so_sanh_f1_theo_lop.png` — Biểu đồ phân kỳ $\Delta\mathrm{F1}$ (Top 10 lớp nhánh Màu thắng vs Top 10 lớp Pixel thắng).
5. `fig_05_khao_sat_kich_thuoc_anh.png` — Ảnh hưởng kích thước thu nhỏ (`32×32`, `64×64`, `96×96`) tới `macro-F1` và thời gian SVD.
6. `fig_06_cay_phan_cap_36_lop.png` — Dendrogram UPGMA 36 tâm lớp trên không gian PCA Điểm ảnh vs Biểu đồ màu HSV.
7. `fig_07_ma_tran_nham_lan_test.png` — Ma trận nhầm lẫn chuẩn hóa theo hàng trên tập `Test` (Tâm lớp ghép chuẩn hóa vs Mô hình vô địch Val).
8. `fig_08_mo_rong_phan_tang_b8.png` — Đường cong `end2end_macro_f1` theo `k`, lỗi phân cấp và phân rã lỗi nội/xuyên nhóm ở Bước B8.
9. `fig_09_goc_chinh_va_tong_ket_test.png` — Góc chính giữa không gian PCA chung/riêng (`B8`) và tổng kết kết quả trên tập `Test` (`B3–B8`).
