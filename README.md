<div align="center">

# 🏸 Badminton Court Analytics Studio
### Xây dựng Heatmap Vùng Hoạt Động Toàn Thân VĐV Cầu Lông Trên Nửa Sân Gần Camera

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Pure%20CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.10%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Speed](https://img.shields.io/badge/Full%20CPU-%E2%89%A5%2024%20FPS-10B981)](#10-results--kết-quả-thực-nghiệm)
[![Model Size](https://img.shields.io/badge/Model-4.09%20MB-0284C7)](#7-model-download--link-tải-model)
[![Compliance](https://img.shields.io/badge/Runtime-0%25%20YOLO%20%7C%200%25%20MediaPipe-0F172A)](#1-project-overview--giới-thiệu-dự-án)

**Đồ án Cuối kỳ — Môn Nhập môn Trí tuệ Nhân tạo (HCMUTE)**  
*Khoa Cơ khí Chế tạo máy • Bộ môn Cơ điện tử • GVHD: TS. Bùi Hà Đức*

[Giới thiệu](#1-project-overview--giới-thiệu-dự-án) •
[Tính năng](#2-features--các-chức-năng) •
[Kiến trúc](#3-system-architecture--kiến-trúc-hệ-thống) •
[Cài đặt](#5-installation--cài-đặt) •
[Sử dụng](#6-usage--hướng-dẫn-sử-dụng) •
[Kết quả](#10-results--kết-quả-thực-nghiệm) •
[Thành viên](#12-authors--thành-viên-thực-hiện)

</div>

---

## 1. Project Overview — Giới thiệu dự án

Dự án xây dựng hệ thống thị giác máy tính hoàn chỉnh nhằm **nhận diện toàn bộ cơ thể vận động viên cầu lông ở nửa sân gần camera nhất** (kích thước chuẩn BWF **6,10 m × 6,70 m**, tính từ đường lưới đến biên cuối sân), khử méo góc quay nghiêng về hệ tọa độ mét thực và tích lũy thành **bản đồ nhiệt (Heatmap) vùng hoạt động trong 10 phút thi đấu**.

Hệ thống được thiết kế tuân thủ tuyệt đối các yêu cầu học thuật của đề bài:
- **Nhận diện nguyên cơ thể VĐV** (bề rộng vai, sải tay vươn, bước xoạc cứu cầu) thay vì chỉ lấy một điểm đáy khung chữ nhật.
- **0% MediaPipe / thư viện pose dựng sẵn** và **0% YOLO trong suốt quá trình chạy nhận diện tạo heatmap**.
- **Chạy 100% trên CPU thông thường (0% GPU)** đạt tốc độ thời gian thực ổn định.
- **Khử triệt để lỗi "tràn lưới" phối cảnh 3D** nhờ phép chiếu bóng thẳng đứng toàn thân xuống mặt phẳng sàn (`z = 0`), giảm tỷ lệ tràn ngoài nửa sân gần từ **~47% xuống chỉ còn ~1%**.

---

## 2. Features — Các chức năng

- **Tách hình dáng toàn thân siêu nhẹ trên CPU:** Mạng CNN tự thiết kế `MobileV3Small-UNet` (PyTorch thuần, `0,984M` tham số, `4,09 MB`), đạt **66,8 FPS** suy luận đơn khung và **42 – 55 FPS** toàn tuyến 10 phút trên 100% CPU.
- **Hiệu chuẩn 4 góc sân chuẩn BWF linh hoạt:** Tự động tạo ảnh sân trống trung vị (25 khung hình) xóa VĐV để dò 4 góc sân đôi (`6,10 × 13,40 m`), kèm cửa sổ **“Chấm 4 góc sân”** thủ công hỗ trợ mọi góc quay mới lạ.
- **Lọc cảnh quay phụ & chống dính bóng hai VĐV:** Tự động bỏ qua các đoạn cận mặt, quay chậm (replay), bảng tỷ số và tự tách phần đối thủ ở sân xa khi hai VĐV đứng thẳng hàng sát lưới.
- **Ứng dụng Desktop chuyên nghiệp (`app.py`):**
  - Hỗ trợ nạp **file video cục bộ** (kèm sẵn video mẫu 30 giây test nhanh) lẫn **link YouTube / URL trực tiếp** (tự tải bằng `yt-dlp`).
  - Hiển thị song song **video tách toàn thân** và **Heatmap 2D cộng dồn trực tiếp** đúng tốc độ thời gian thực.
  - Tích hợp **công tắc ghi lại video quá trình chạy (`.mp4`)** trên luồng nền riêng và tự động xuất **ảnh Heatmap cuối 300 DPI (`.png`)** khi kết thúc.
- **Khởi chạy 1 cú nhấp đúp (`CHAY_UNG_DUNG.bat`):** Tự tạo môi trường ảo `.venv`, tự cài PyTorch bản CPU nhẹ (~200 MB) và tương thích mọi phiên bản PyTorch cũ/mới trên Windows.

---

## 3. System Architecture — Kiến trúc hệ thống

```mermaid
flowchart LR
    A["Video đầu vào<br/>(File / YouTube URL)"] --> B["1. Hiệu chuẩn 4 góc sân<br/>Ảnh trung vị → Homography H"]
    B --> C["2. Lọc góc máy chính<br/>Loại replay / cận mặt"]
    C --> D["3. CNN MobileV3Small-UNet<br/>Tách toàn thân (320×192, CPU)"]
    D --> E["4. Cô lập VĐV sân gần<br/>Tách chồng lấp & Chiếu bóng z=0"]
    E --> F["5. Heatmap cộng dồn 2D<br/>Ảnh 300 DPI (.png) & Video (.mp4)"]
```

<p align="center">
  <img src="results/figures/pipeline_architecture.png" alt="Kiến trúc tổng thể 5 giai đoạn" width="92%"/>
</p>

| Giai đoạn | Mô tả ngắn gọn | Thành phần cốt lõi |
| :--- | :--- | :--- |
| **1. Hiệu chuẩn sân** | Tạo ảnh sân trống trung vị (25 khung), tìm 4 góc ngoài sân đôi chuẩn BWF `6,10 × 13,40 m` | `src/03_calibrate_court.py` |
| **2. Lọc góc máy chính** | Kiểm tra tỷ lệ nền xanh mặt sân & độ tương đồng ảnh chuẩn (< 0,3 ms/khung) | `src/04_track_and_project.py` |
| **3. Phân đoạn toàn thân** | Mạng CNN dạng Encoder–Decoder `MobileV3Small-UNet` chạy 100% CPU | `src/02_train_mobileunet.py` |
| **4. Cô lập & Chiếu `z=0`** | Chọn duy nhất VĐV nửa sân gần (`Y ∈ [6,70; 13,40] m`), tách dính bóng & chiếu bóng thẳng xuống sàn | `src/04_track_and_project.py` |
| **5. Heatmap & Xuất file** | Cộng dồn mật độ 10 phút, làm mượt Gaussian (`σ = 0,18 m`), xuất ảnh 300 DPI & video MP4 | `src/05_generate_heatmaps.py`, `app.py` |

---

## 4. Technologies Used — Công nghệ sử dụng

| Nhóm công nghệ | Thư viện / Công cụ | Vai trò trong dự án |
| :--- | :--- | :--- |
| **Ngôn ngữ & Deep Learning** | Python 3.10+, PyTorch (CPU), TorchVision | Thiết kế, huấn luyện và suy luận mạng CNN `MobileV3Small-UNet` (gộp `Conv+BN` thuần PyTorch) |
| **Thị giác máy tính & Hình học** | OpenCV, NumPy, SciPy | Tính ảnh trung vị, biến đổi Homography, tách cụm *Connected Components*, lọc Gaussian |
| **Giao diện & Tải video** | CustomTkinter, Pillow, `yt-dlp`, FFmpeg | Xây dựng ứng dụng desktop trực quan, tải video YouTube/URL và đóng gói MP4 H.264 |
| **Trực quan hóa & Thống kê** | Matplotlib, Pandas | Vẽ bản đồ nhiệt chuẩn sân BWF 300 DPI và xuất dữ liệu quỹ đạo `.csv` |
| **Chuẩn bị dữ liệu (Offline)** | SAM 2.1 *(chỉ dùng 1 lần lúc tạo nhãn)* | Chuyển đổi dữ liệu bounding box gốc sang mặt nạ toàn thân (không dùng lúc chạy) |

---

## 5. Installation — Cài đặt

### Cách 1: Tự động bằng 1 cú nhấp đúp *(Khuyên dùng trên Windows)*
1. Tải mã nguồn về máy (Clone repo hoặc giải nén file `.zip`).
2. Đảm bảo máy đã cài **Python 3.10 – 3.13** *(khi cài nhớ tick chọn **"Add python.exe to PATH"**)*.
3. **Nhấp đúp vào tệp `CHAY_UNG_DUNG.bat`** — kịch bản sẽ tự tạo `.venv`, tự cài PyTorch bản CPU nhẹ (~200 MB) cùng toàn bộ thư viện trong `requirements.txt` rồi tự mở ứng dụng.

### Cách 2: Cài đặt thủ công qua Terminal
```bash
# 1. Clone repository
git clone <LINK_GITHUB_CUA_NHOM>
cd Badminton_Heatmap

# 2. Tạo và kích hoạt môi trường ảo
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

# 3. Cài PyTorch bản CPU nhẹ (~200 MB) và các thư viện cần thiết
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

## 6. Usage — Hướng dẫn sử dụng

### Chạy Ứng dụng Desktop (Khuyên dùng)
- Nhấp đúp **`CHAY_UNG_DUNG.bat`** *(hoặc mở thư mục bằng **VS Code** rồi bấm **`F5`**)*, hoặc chạy lệnh:
```bash
python app.py
```
- **Thao tác trong ứng dụng:**
  1. Chọn **Mẫu nhanh 30s** có sẵn, bấm **Browse** chọn video trận cầu lông bất kỳ, hoặc chuyển tab **Link YouTube / URL** dán link trận đấu.
  2. Chương trình tự nhận 4 góc sân (nếu gặp góc quay lạ, bấm **Chấm 4 góc sân** để chọn 4 góc trong 5 giây).
  3. Bật/tắt công tắc **Ghi lại video quá trình chạy (.mp4)** rồi bấm **BẮT ĐẦU PHÂN TÍCH (FULL CPU)**.
  4. Kết quả ảnh **Heatmap 300 DPI (`.png`)** và video (`.mp4`) tự động lưu trong thư mục `results/app_exports/`.

### Chạy bằng dòng lệnh (CLI — Tái lập thí nghiệm 10 phút)
```bash
# 1. Hiệu chuẩn 4 góc sân chuẩn BWF
python src/03_calibrate_court.py --video videos/validation/self_match_003.mp4

# 2. Chạy theo dõi toàn thân 10 phút @ 100% Full CPU
python src/04_track_and_project.py --video videos/validation/self_match_003.mp4 --calib results/calibration/self_match_003_calibration.json --target-fps 24 --max-minutes 10

# 3. Xuất Heatmap 300 DPI nửa sân gần camera
python src/05_generate_heatmaps.py --npz results/tracking/self_match_003_heatmaps_raw.npz --csv results/tracking/self_match_003_trajectories.csv --stats results/tracking/self_match_003_stats.json
```

## Project Resources

All project resources are available on Google Drive.

| Resource | Description | Link |
|---|---|---|
| Trained Model | MobileUNet trained model (.pth) | [Download Model](https://drive.google.com/file/d/1PqtGVgU6WPJIIeKaUVzx2nkoEH5bG6g-/view?usp=sharing) |
| Demo Video | Badminton Heatmap demonstration | [Watch Demo](https://drive.google.com/file/d/1Fc2oVG1zM652Y-M1qfgfWZgUsmJGARl1/view?usp=sharing) |
| Project Report | Complete project report (.pdf) | [Download Report](https://drive.google.com/file/d/1SWCClEFlQ80Fzq5vpB4SWkATr3sIi7ZP/view?usp=sharing) |

**Google Drive:** [Access All Project Resources](https://drive.google.com/drive/folders/1_uP_awU573FQoTT2tQ8QAJEtw8McyBD-?usp=sharing)

---

## 7. Model Download — Link tải model

Mô hình đã huấn luyện rất gọn nhẹ (**4,09 MB**) nên được lưu trực tiếp ngay trong repository (không cần tải ngoài hay Git LFS):

- **Trọng số PyTorch:** [`models/badminton_mobileunet_best.pth`](models/badminton_mobileunet_best.pth) (`4,09 MB`)
- **Kiến trúc:** `MobileV3Small-UNet` (`0,984M` tham số, đầu vào `320 × 192` tỷ lệ 16:9, thuần PyTorch)
- **Huấn luyện:** 40 epoch trên 100% CPU (~30,4 phút), hàm mất mát `BCEWithLogits (pos_weight = 4.0) + Soft Dice`, lưu trọng số tốt nhất tại **epoch 24** trên bộ dữ liệu **1.389 ảnh / 2.748 mặt nạ toàn thân** tách độc lập theo từng trận đấu.

---

## 8. Demo Video — Link xem video

- **Video Demo trong repository (< 2 phút, 1280×720, 24 FPS, H.264):** [`videos/demo/badminton_heatmap_demo.mp4`](videos/demo/badminton_heatmap_demo.mp4) (`68 giây`, `9,11 MB`)
- **Video mẫu ngắn test nhanh ứng dụng:** [`videos/sample_match_30s.mp4`](videos/sample_match_30s.mp4) (`30 giây`, `2,01 MB`)
- **Link xem trực tuyến (Google Drive / YouTube):** *[Cập nhật link Drive/YouTube tại đây]*

---

## 9. Project Report — Link báo cáo

Báo cáo cuối kỳ (≤ 10 trang, chuẩn mẫu HCMUTE) được nhóm nộp riêng kèm đồ án:
- **Link xem / tải Báo cáo PDF:** *[Cập nhật link Google Drive báo cáo của nhóm tại đây]*

---

## 10. Results — Kết quả thực nghiệm

### Hiệu năng mô hình & Kiểm thử 10 phút trên 100% Full CPU

| Hạng mục kiểm chứng | Kết quả đạt được | Ghi chú |
| :--- | :--- | :--- |
| **Tập kiểm thử độc lập (131 ảnh BWF)** | **Mean Image Dice = 90,5%** • **Global Dice = 89,5%** • **IoU = 81,0%** | Precision `87,0%` • Recall `92,1%` |
| **Tốc độ suy luận đơn khung (100% CPU)** | **66,8 FPS** (`14,98 ms/khung`, 0% GPU) | Vượt **2,78×** chuẩn 24 FPS |
| **Trận 1 — Lee Zii Jia vs J. Christie (10 phút)** | Phát hiện **99,8%** • Tốc độ toàn tuyến **55,6 FPS** | Tràn lưới giảm `46,4% → 1,2%` *(−97,5%)* |
| **Trận 2 — V. Axelsen vs Lee Zii Jia (10 phút)** | Phát hiện **99,2%** • Tốc độ toàn tuyến **42,6 FPS** | Tràn lưới giảm `48,2% → 0,7%` *(−98,5%)* |
| **Ứng dụng Desktop trực tiếp + Ghi MP4** | Khóa nhịp ổn định **~24,3 FPS** (tốc độ thực 1:1) | CPU mát, không giật, không tua nhanh |

### Minh họa trực quan kết quả

<table>
  <tr>
    <td align="center" width="54%">
      <img src="results/calibration/self_match_003_corners_overlay.jpg" alt="Hiệu chuẩn 4 góc sân BWF" width="100%"/><br/>
      <sub><b>Hình 1.</b> Hiệu chuẩn 4 góc sân chuẩn BWF — 13 vạch sân chiếu ngược khớp sát vạch thật.</sub>
    </td>
    <td align="center" width="46%">
      <img src="results/heatmaps/self_match_003_heatmap_main.png" alt="Heatmap 10 phút nửa sân gần camera" width="92%"/><br/>
      <sub><b>Hình 2.</b> Heatmap vùng hoạt động toàn thân 10 phút trên nửa sân gần camera (6,10 × 6,70 m).</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="results/heatmaps/self_match_003_heatmap_ablation.png" alt="So sánh chiếu 2D thô vs chiếu bóng z=0" width="92%"/><br/>
  <sub><b>Hình 3.</b> Đối chứng: chiếu 2D thô gây tràn lưới (~46,4%) so với chiếu bóng thẳng đứng xuống mặt sàn <code>z = 0</code> (chỉ còn ~1,2%).</sub>
</p>

---

## 11. Project Structure — Cấu trúc thư mục

```text
Badminton_Heatmap/
├── CHAY_UNG_DUNG.bat                 # ★ Nhấp đúp để tự cài CPU venv & mở ứng dụng
├── DONG_GOI_GUI_NHOM.bat             # Đóng gói file .zip gọn nhẹ chia sẻ nhóm
├── app.py                            # Ứng dụng Desktop (CustomTkinter + PyTorch CPU + yt-dlp)
├── requirements.txt                  # Danh sách thư viện chạy trên CPU (0% YOLO / 0% MediaPipe)
├── README.md                         # Tài liệu giới thiệu & hướng dẫn dự án
├── models/
│   └── badminton_mobileunet_best.pth # Trọng số MobileV3Small-UNet đã huấn luyện (4,09 MB)
├── src/
│   ├── config.py                     # Cấu hình sân BWF & đường dẫn tương đối tự nhận diện
│   ├── 01_build_seg_dataset.py       # Chuẩn bị bộ dữ liệu mặt nạ toàn thân (offline)
│   ├── 02_train_mobileunet.py        # Kiến trúc & huấn luyện MobileV3Small-UNet trên CPU
│   ├── 03_calibrate_court.py         # Hiệu chuẩn Homography 4 góc sân chuẩn BWF
│   ├── 04_track_and_project.py       # Tách VĐV sân gần, tách chồng lấp & chiếu bóng z = 0
│   ├── 05_generate_heatmaps.py       # Tạo ảnh Heatmap 300 DPI & thống kê vùng hoạt động
│   ├── 06_make_demo_video.py         # Xuất video demo 24 FPS (< 2 phút)
│   ├── make_pipeline_diagram.py      # Vẽ sơ đồ kiến trúc tổng thể 5 giai đoạn
│   └── run_live_preview.py           # Xem trực tiếp bằng cửa sổ OpenCV thuần
├── results/
│   ├── calibration/                  # File hiệu chuẩn 4 góc sân & ảnh kiểm chứng
│   ├── figures/                      # Sơ đồ kiến trúc & đường cong huấn luyện
│   ├── heatmaps/                     # Ảnh Heatmap 300 DPI & kết quả đối chứng
│   ├── metrics/                      # Kết quả đánh giá định lượng trên Val / Test
│   └── app_exports/                  # Nơi ứng dụng tự lưu ảnh PNG & video MP4 khi chạy
└── videos/
    ├── sample_match_30s.mp4          # Video mẫu ngắn 30 giây tích hợp sẵn để test nhanh
    └── demo/
        └── badminton_heatmap_demo.mp4 # Video demo chính thức nộp bài (68 giây, 24 FPS)
```

---

## 12. Authors — Thành viên thực hiện

**Trường Đại học Công nghệ Kỹ thuật TP. Hồ Chí Minh (HCMUTE)**  
**Khoa Cơ khí Chế tạo máy — Bộ môn Cơ điện tử**  
**Môn học:** Nhập môn Trí tuệ Nhân tạo • **GVHD:** TS. Bùi Hà Đức

| STT | Họ và tên sinh viên | MSSV | Vai trò chính |
| :---: | :--- | :---: | :--- |
| 1 | *[Nguyễn Anh Đức]* | *[25134018]* | Chuẩn bị dữ liệu & huấn luyện mô hình `MobileV3Small-UNet` |
| 2 | *[Đinh Công Hậu]* | *[25134025]* | Hiệu chuẩn 4 góc sân BWF & lọc cảnh quay chính |
| 3 | *[Nguyễn Minh Hiếu]* | *[25134029]* | Chiếu bóng toàn thân `z = 0`, tách chồng lấp & vẽ Heatmap |
| 4 | *[Trần Nguyễn Duy Khang]* | *[25134043]* | Đóng gói ứng dụng Desktop Full CPU, kiểm thử 10 phút & video demo |
