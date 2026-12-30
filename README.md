# 🏸 Badminton Court Analytics Studio — Heatmap Nửa Sân Gần Camera

Ứng dụng tạo **Heatmap mật độ hoạt động toàn thân của VĐV cầu lông trên nửa sân gần camera (6,10 m × 6,70 m)** chạy **100% Full CPU ≥ 24 FPS**, dùng mạng nhẹ tự huấn luyện `MobileV3Small-UNet` (PyTorch thuần, **4,09 MB**) — **0% YOLO & 0% MediaPipe khi chạy**.

---

## ⚡ Cách chạy cực nhanh (dành cho thành viên trong nhóm)

1. **Giải nén** toàn bộ file `Badminton_Heatmap_GuiNhom.zip` ra một thư mục bất kỳ (ví dụ: `Desktop\Badminton_Heatmap` hoặc `D:\Badminton_Heatmap`).
2. **Nhấp đúp vào file `CHAY_UNG_DUNG.bat`**.
   - *Lần chạy đầu tiên trên máy mới:* Chương trình sẽ tự động tạo môi trường `.venv` sạch và cài PyTorch bản CPU nhẹ (~200 MB) cùng các thư viện cần thiết (chỉ cần máy đã cài **Python 3.10–3.13**, tick `Add python.exe to PATH`).
   - *Từ lần chạy thứ 2 trở đi:* Mở ứng dụng ngay lập tức!
3. Trong ứng dụng:
   - Chọn **Mẫu nhanh 30s** có sẵn (hoặc bấm **Browse** chọn video trận cầu lông bất kỳ, hoặc chuyển sang tab **Link YouTube / URL** dán link trận đấu).
   - Bấm **BẮT ĐẦU PHÂN TÍCH (FULL CPU)** để xem trực tiếp và tự động lưu ảnh **Heatmap 300 DPI (.png)** + **Video quá trình chạy (.mp4)** vào `results/app_exports/`.

*(Nếu muốn mở chạy trong VS Code: mở thư mục `Badminton_Heatmap` bằng VS Code rồi bấm **`F5`**).*

---

## 📁 Cấu trúc thư mục gọn gàng

| File / Thư mục | Công dụng |
| :--- | :--- |
| **`CHAY_UNG_DUNG.bat`** | **★ File chạy chính — Nhấp đúp để mở ứng dụng** |
| **`DONG_GOI_GUI_NHOM.bat`** | Nhấp đúp để tự nén file `Badminton_Heatmap_GuiNhom.zip` gọn nhẹ gửi bạn bè |
| `app.py` | Mã nguồn ứng dụng desktop (`CustomTkinter` + Pure PyTorch + OpenCV) |
| `models/badminton_mobileunet_best.pth` | Trọng số mô hình AI đã huấn luyện (**4,09 MB**) |
| `src/` | Mã nguồn lõi (hiệu chuẩn sân, theo dõi, chiếu bóng `z=0`, tạo heatmap, ghép video demo) |
| `videos/demo/badminton_heatmap_demo.mp4` | Video demo nộp bài (68 giây, 24 FPS) |
| `videos/sample_match_30s.mp4` | Video mẫu ngắn 30 giây tích hợp sẵn để nhóm chạy thử ngay |
