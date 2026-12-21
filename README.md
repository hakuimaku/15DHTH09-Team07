# Học máy — Nhóm 07 · Lớp 15DHTH09 (HK1 2026–2027)

Kho lưu trữ tổng hợp toàn bộ sản phẩm nộp cuối kỳ học phần **Học máy** (Trường Đại học Công Thương TP.HCM — Khoa Công nghệ Thông tin).

## Thành viên Nhóm 07
- **Nguyễn Hoàng Dũng** (`2001240095`) — Nhóm trưởng
- **Võ Châu Bảo Tiến** (`2001240499`)
- **Đinh Thị Quỳnh** (`2045230080`)

## Cấu trúc thư mục

| Thư mục | Nội dung |
| :--- | :--- |
| [`BTCN_VoChauBaoTien/`](BTCN_VoChauBaoTien/) | Bài tập cá nhân — **Võ Châu Bảo Tiến** (`2001240499`): notebook, dữ liệu `BTCN_2001240499.csv`, báo cáo PDF/DOCX. |
| [`BTN/`](BTN/) | Bài tập nhóm (Nhóm 07): mã nguồn notebook & `requirements.txt`, dữ liệu kiểm kê, báo cáo PDF, biên bản họp và bảng phân công. |
| [`GD1/`](GD1/) | Hồ sơ Đồ án Giai đoạn 1 (`HR05`): mã nguồn tái lập thực nghiệm, kết quả biểu đồ/CSV, video minh họa và báo cáo. |
| [`DoAn/`](DoAn/) | Đồ án cuối môn (Giai đoạn 2 — Đề tài `DA-07`): mã nguồn NumPy tự cài đặt, kiểm thử `tests/`, ứng dụng web `app/`, kết quả `results/`, báo cáo PDF, slide bảo vệ, video demo và hồ sơ hành chính. |
| [`Câu trả lời câu hỏi thảo luận - Nhóm 7 - Machine Learning.docx`](Câu%20trả%20lời%20câu%20hỏi%20thảo%20luận%20-%20Nhóm%207%20-%20Machine%20Learning.docx) | Tổng hợp câu trả lời câu hỏi thảo luận của Nhóm 07. |

## Lưu ý khi clone (Git LFS)

Hai tệp dữ liệu tiền xử lý kích thước lớn trong `DoAn/data/` (`cache_64.npz` và `cache_96.npz`) được lưu bằng **Git LFS**. Để tải đầy đủ các tệp này khi clone, cần cài đặt `git-lfs` trước:

```bash
git lfs install
git clone https://github.com/hakuimaku/15DHTH09-Team07.git
```

Xem hướng dẫn cài đặt và chạy chi tiết bên trong từng thư mục con (ví dụ: [`DoAn/README.md`](DoAn/README.md), [`GD1/README.md`](GD1/README.md)).
