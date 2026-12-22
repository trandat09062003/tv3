# TV3 — Song song hóa bằng OpenMP (Kiến trúc A, B & Thí nghiệm Q3)

Tổng hợp sản phẩm bàn giao của **Thành viên 3 (TV3)** cho đồ án *Pipeline nhận diện biển báo thời gian thực TSD → TSC chạy song song* (YOLOv8n + MobileNetV3-Small trên CPU đa nhân).

## Cấu trúc thư mục

| Tệp / Thư mục | Nội dung |
| --- | --- |
| `BAO_CAO_TV3.docx` | Báo cáo Word hoàn chỉnh (Cơ sở lý thuyết, Thiết kế & Cài đặt A/B, Phân tích Amdahl/Karp–Flatt, E4 & trả lời Q3) |
| `BAO_CAO_TV3.md` | Phiên bản Markdown của báo cáo TV3 |
| `SLIDE_TV3.pptx` | Bộ 6 slide PowerPoint 16:9 (kèm speaker notes tiếng Việt) |
| `SLIDE_TV3.md` | Nội dung tóm tắt slide TV3 |
| `benchmark_summary_tv3.csv` | Bảng số liệu tổng hợp từ `benchmark_results.txt` (1.006 frame `traffic_03.mp4`, Ryzen 7 7445HS) |
| `e4_python_results.csv` | Số liệu thí nghiệm E4 (`static`, `dynamic`, `guided`) đo trực tiếp trên `mbv3s.onnx` |
| `tsc_classes_vntsdb46.yaml` | Cấu hình tiền xử lý ImageNet và 46 lớp thật trích xuất từ `training-classify-mobilenetv3-small.ipynb` |
| `run_e4.ps1` | Script PowerShell chạy đối chứng E4 trên bản C++/OpenMP (`traffic_sign.exe`) |
| `figures/` | 5 biểu đồ Matplotlib dùng trong báo cáo và slide |

## Lưu ý kỹ thuật quan trọng

- Tập 46 lớp thật của `VNTSDB46` gồm `1xx` (25), `2xx` (12), `3xx` (3), `4xx` (6) và **`other` (0 lớp)**.
- Hàm `validate_groups()` tại `src/tsc_labels.cpp` (repo chính) hiện bắt buộc cả 5 nhóm YOLO đều phải có ít nhất 1 lớp MobileNet, cần chỉnh sửa trước khi nạp `tsc_classes_vntsdb46.yaml`.
