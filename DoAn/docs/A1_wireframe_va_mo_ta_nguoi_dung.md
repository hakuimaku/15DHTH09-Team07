# Thiết kế giao diện & Wireframe 6 màn hình (Bước A1 — Đề tài DA-07)

- **Đề tài**: `DA-07` — *Máy nhìn thấy gì trong quầy rau củ? Phân loại 36 loại nông sản trên hai không gian giảm chiều song song và mở rộng phân lớp theo tầng hai bậc*
- **Nhóm thực hiện**: Nhóm 07 — Lớp `15DHTH09` (Nguyễn Hoàng Dũng, Võ Châu Bảo Tiến, Đinh Thị Quỳnh)

---

## 1. Mô tả đối tượng người dùng (5 câu theo Bước A1 tài liệu `07b`)

1. **Đối tượng sử dụng** của ứng dụng là giảng viên chấm đồ án, sinh viên học phần Học máy và người nghiên cứu cần kiểm chứng trực quan bài toán phân loại 36 loại nông sản trên hai không gian đặc trưng song song.
2. **Mục đích sử dụng** là theo dõi toàn bộ vòng đời thực nghiệm từ dữ liệu sạch không rò rỉ (2.896 ảnh), dự đoán trực tiếp ảnh mới, huấn luyện thử trên tập con, đến giải phẫu giảm chiều PCA (CLO1) và cây phả hệ 36 lớp.
3. **Thao tác cốt lõi** bao gồm chọn/tải ảnh để đối chiếu 4 mô hình trên 3 nhánh, kéo thanh trượt số chiều `k` để quan sát sự biến thiên của phương sai tích lũy, `macro-F1`, 16 Eigenfruits và ảnh tái tạo, cũng như thay đổi hệ màu (`HSV`/`RGB`) và số khoang `B ∈ {8, 16, 32}`.
4. **Quyết định rút ra** giúp người dùng xác định ngưỡng `k` tối ưu cho từng nhánh (`k90 = 15` cho HSV so với `k90 = 170` cho điểm ảnh thô), nhận diện rõ khi nào đặc trưng màu thắng (ví dụ `pomegranate`, `corn`) hay hình dạng/kết cấu thắng, và đánh giá hiệu quả của phân lớp phân tầng 2 bậc (B8) so với phân lớp phẳng.
5. **Yêu cầu triển khai** bảo đảm giao diện hoạt động hoàn toàn cục bộ không cần Internet (`0` liên kết CDN), đáp ứng tốt cả màn hình chuẩn `1920×1080 px` lẫn cửa sổ chia sẻ Zoom `768×1024 px` và đạt chuẩn tương phản WCAG 2.1 AA (`≥ 4,5:1`).

---

## 2. Sơ đồ Wireframe 6 màn hình

![Wireframe 6 màn hình ứng dụng Web DA-07](anh_giao_dien/00_wireframe_6_man_hinh.png)

### Kiến trúc điều hướng & đáp ứng
- **Màn hình rộng (`≥ 992px`, kiểm thử `1920×1080 px`)**: Thanh điều hướng dọc cố định bên trái (`#app-sidebar`, rộng `256px`, nền `#1f4e5f`) + vùng nội dung linh hoạt (`flex: 1`, Bootstrap 5 Grid).
- **Màn hình hẹp (`< 992px`, kiểm thử `768×1024 px`)**: Thanh điều hướng tự thu gọn thành ngăn kéo trượt (`Offcanvas`) kèm thanh tiêu đề rút gọn phía trên; mọi bảng dữ liệu bọc `.table-responsive` và ma trận nhầm lẫn bọc `.heatmap-wrap` (`overflow-x: auto`).

---

## 3. Bảng màu chuẩn Palette P1 & Ký hiệu hình học (WCAG 2.1 AA)

| Thành phần | Mã màu chính / nền | Ký hiệu đi kèm | Tỉ lệ tương phản WCAG 2.1 |
| :--- | :--- | :---: | :---: |
| Chữ chính / Nền thẻ | `#1c1f1e` trên `#ffffff` (`#f3f5f2`) | — | `16,61:1` (`15,15:1`) |
| Chữ phụ / Nền thẻ | `#525854` trên `#ffffff` (`#f6f7f5`) | — | `7,28:1` (`6,78:1`) |
| Nhấn chủ đạo / Sidebar | `#ffffff` trên `#1f4e5f` | — | `9,08:1` |
| Nhánh 1 — Điểm ảnh thô | `#1b4965` trên `#e5eff4` (`#ffffff`) | `●` (tròn, nét liền) | `8,22:1` (`9,60:1`) |
| Nhánh 2 — Biểu đồ màu HSV | `#9c4a1a` trên `#faede2` (`#ffffff`) | `■` (vuông, nét đứt) | `5,36:1` (`6,16:1`) |
| Nhánh 3 — Ghép & Phân tầng | `#1b5e3a` trên `#e5f1ea` (`#ffffff`) | `▲` (tam giác, gạch-chấm) | `6,68:1` (`7,75:1`) |
| 6 Nhóm cha (Scatter & Cây) | `#1D4ED8`, `#B45309`, `#0F766E`, `#6D28D9`, `#B91C1C`, `#334155` | `● ▲ ■ ◆ ✚ ★` | `5,02:1 – 10,35:1` |
| Nhãn lá lọc mờ (Cây phả hệ) | `#6c757d` trên `#ffffff` | — | `4,69:1` |
| Khung lỗi & Nút đóng lỗi | `#58151c` / `#7a1c24` trên `#f8d7da` | Nhãn chữ + `✓` / `✗` | `10,22:1` / `7,79:1` |
