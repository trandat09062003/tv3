# NỘI DUNG SLIDE PHẦN TV3 (OPENMP: KIẾN TRÚC A, B & THÍ NGHIỆM Q3)

> Dùng để ghép vào bộ slide thuyết trình 12–15 trang của nhóm (gồm 4 slide gợi ý cho TV3).

---

## Slide 1 — Kiến trúc A & B bằng OpenMP
- **Mục tiêu:** Khai thác song song trên CPU đa nhân bằng mô hình **fork-join** của OpenMP (`include/frame_team.hpp`, `src/frame_team.cpp`).
- **Kiến trúc A (`--mode intra-frame`):**
  - YOLO chạy tuần tự từng frame; OpenMP chia **các ROI** cho đội worker phân loại bằng MobileNetV3-Small.
  - Hỗ trợ 3 lịch: `--schedule static | dynamic | guided` (chunk tối thiểu = 1, tương thích OpenMP 2.0 trên MSVC).
- **Kiến trúc B (`--mode frame` & `--mode frame-chunk`):**
  - Mỗi worker OpenMP xử lý trọn vẹn **1 frame** (hoặc 1 lô `chunk = 4` frame liên tiếp) từ tiền xử lý YOLO → TSC.
  - Luồng chính giữ `read` / `write` / CSV theo đúng `frame_id` để đảm bảo **không mất frame, không sai thứ tự**.
- **Nguyên tắc thiết kế:** Mỗi worker giữ 1 session ONNX Runtime riêng (`intra_op=1, inter_op=1`), ghim **CPU Affinity** (1 LP/lõi vật lý trước khi dùng SMT).

---

## Slide 2 — Nút thắt Amdahl: Vì sao Kiến trúc A khó tăng tốc?
- **Chèn hình:** `figures/tv3_serial_breakdown.png`
- **Phân rã bản `serial` (`traffic_03.mp4`, 1.006 frame, 97,09 s, 10,36 FPS):**
  - YOLO Inference: **83,77%** (81,33 s)
  - Read (decode): **8,33%** | Write (encode): **5,93%**
  - **Toàn bộ TSC (`crop + pre + inf`): chỉ 0,41% (0,40 s)**
- **Hệ quả theo định luật Amdahl:**
  - Kiến trúc A (chỉ song song TSC): $S_{\max}(\infty) = \frac{1}{0,99588} \approx \mathbf{1,0041\times}$
  - Kiến trúc B (tuần tự `read + draw + write`): $S_{\max}(\infty) = \frac{1}{0,1449} \approx \mathbf{6,90\times}$

---

## Slide 3 — Kết quả Kiến trúc A & B so với Serial và Pipeline
- **Chèn hình:** `figures/tv3_fps_vs_workers.png` và `figures/tv3_speedup_amdahl.png`
- **Kiến trúc A (`intra-frame`):**
  - FPS đi ngang ở `9,64–10,45 FPS` ($p \le 6$), tụt xuống `5,85 FPS` ở $p = 12$ ($e = 1,84$).
  - Ưu điểm: **độ trễ (~96 ms) và RAM (~139–196 MiB) thấp nhất**.
- **Kiến trúc B (`frame` & `frame-chunk`):**
  - Tại **4 lõi**: `19,90–20,34 FPS` (**1,92–1,96×**) — vượt xa `pipeline` 4 luồng (`9,00 FPS`).
  - Tại **6 lõi**: `frame` đạt **21,21 FPS (2,05×)**; `frame-chunk (c=4)` đạt **23,48 FPS (2,27×)** — vượt mục tiêu `2×`!
  - Đánh đổi `frame-chunk`: độ trễ trung vị tăng `241 ms → 852 ms` (gấp 3,5×).
  - **SMT ($p = 8, 10, 12$):** giảm FPS, tăng RAM lên tới **1.105 MiB** do tranh chấp cache/tài nguyên lõi vật lý.

---

## Slide 4 — Thí nghiệm E4 & Trả lời Câu hỏi Q3
- **Chèn hình:** `figures/tv3_e4_roi_scheduling.png`
- **Câu hỏi Q3:** Phân loại ROI trong 1 frame nên dùng `static`, `dynamic` hay `guided`?
- **Kết quả đo thực tế trên `mbv3s.onnx` (ORT `intra_op=1`):**
  - Mật độ thấp (`traffic_03_like`, 0–4 ROI/frame): **0,67×–1,03×** — overhead đồng bộ lấn át lợi ích.
  - Nội thành nhiều biển (`4–16 ROI/frame`): **`guided` tốt nhất ở `p=2` (1,90×) và `p=4` (2,41×)**; `static` nhỉnh hơn ở `p=6` (2,45×).
  - Mật độ rất cao (`24 ROI/frame`): `dynamic` tốt nhất ở `p=4` (3,18×); **`static` đạt đỉnh ở `p=6` (3,47×)** do chia đều 4 ROI/luồng.
- **Khuyến nghị kiến trúc:** ưu tiên song song cấp **frame (B)** hoặc **pipeline (C)** thay vì chỉ song song cấp ROI (A).

