# HocMay_GD1_Nhom07_15DHTH09 — Đề tài HR-05: Meta Motivo

## 1. Thông tin chung
- **Trường:** Đại học Công Thương TP. Hồ Chí Minh (HUIT) — Khoa Công nghệ Thông tin
- **Học phần:** Học máy (Machine Learning) — Báo cáo Giai đoạn 1
- **Lớp học phần:** `15DHTH09` — **Nhóm thực hiện:** Nhóm 07
- **Nhóm trưởng:** Nguyễn Hoàng Dũng (MSSV: `2001240095`)
- **Đề tài:** **HR-05 — Meta Motivo: Điều khiển toàn thân không cần huấn luyện lại cho từng nhiệm vụ**
- **Công trình gốc:** *Zero-Shot Whole-Body Humanoid Control via Behavioral Foundation Models* (`arXiv:2504.11054`, Meta FAIR)

## 2. Tuyên bố bản quyền & Giấy phép (CC BY-NC)
Kho mã nguồn `facebookresearch/metamotivo` và mô hình huấn luyện sẵn `facebook/metamotivo-S-1` được phát hành theo giấy phép **Creative Commons Attribution-NonCommercial (CC BY-NC)**. Toàn bộ mã nguồn và kết quả thực nghiệm trong gói nộp bài này chỉ phục vụ mục đích học tập, nghiên cứu học thuật và kiểm chứng tái lập, tuyệt đối không sử dụng cho mục đích thương mại.

## 3. Cấu trúc thư mục
```text
HocMay_GD1_Nhom07_15DHTH09/
├── BaoCao_GD1_Nhom07_HR05.docx       # Báo cáo học thuật Giai đoạn 1 đầy đủ
├── README.md                         # Hướng dẫn cài đặt và chạy thực nghiệm
├── requirements.txt                  # Danh sách thư viện phụ thuộc
├── code/
│   ├── HocMay_GD1_Nhom07_HR05.ipynb  # Notebook chạy trực tiếp trên Google Colab
│   ├── step1_reproduce_paper.py      # Tái lập & đánh giá Zero-Shot đa hạt giống
│   ├── step2_sim2sim_sweep.py        # Khảo sát độ bền vững Sim2Sim (mass, friction, damping)
│   ├── step3_custom_tasks.py         # Suy luận Zero-Shot cho 3 nhiệm vụ ngoài tập gốc (OOD)
│   ├── step4_render_videos.py        # Xuất video minh họa thực nghiệm (.mp4)
│   ├── step5_plot_charts.py          # Vẽ biểu đồ phân tích độ phân giải cao (300 DPI)
│   └── run_all.sh                    # Kịch bản chạy tự động toàn bộ quy trình
├── results/                          # Thư mục lưu tệp CSV và biểu đồ PNG đầu ra
└── videos/                           # Thư mục lưu 5 video mô phỏng MuJoCo (.mp4)
```

## 4. Hướng dẫn chạy nhanh (Google Colab hoặc Linux/Windows)
1. Cài đặt thư viện:
   ```bash
   pip install -r requirements.txt
   ```
2. Chạy tuần tự các kịch bản thực nghiệm (có thể chạy hoàn toàn trên CPU, không bắt buộc GPU):
   ```bash
   bash code/run_all.sh
   ```
   Hoặc mở tệp `code/HocMay_GD1_Nhom07_HR05.ipynb` trên Google Colab và chọn **Runtime -> Run all**.
