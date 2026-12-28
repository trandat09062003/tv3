# Kết quả chạy thử nghiệm Pipeline TSD -> TSC trên video thực tế

- **Video đầu vào:** `19548-303403937.mp4` (1920x1080, 30.0 FPS, 1,006 frames)
- **Script thực thi:** `test_tsd_tsc_local.py` (Python ONNX Runtime, CPU tuần tự)
- **Mô hình:**
  - TSD: `ylv8n_best.onnx` (YOLOv8n)
  - TSC: `mbv3s.onnx` (MobileNetV3-Small, input `112x112`)
- **Kết quả đo được:**
  - Tổng số frame xử lý: `1,006 frames`
  - Thời gian thực thi: `7,789.83 s` (`0.13 FPS`)
  - Tổng số lượt phát hiện biển báo: `314`
- **Video đầu ra:** `output_19548_tsd_tsc.mp4` (236.7 MB, lưu cục bộ do vượt giới hạn 100 MB của GitHub)
