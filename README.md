# TV3 — Song song hóa pipeline TSD → TSC bằng OpenMP

Repo này lưu toàn bộ phần việc của **Thành viên 3 (TV3)** trong đề tài cuối kỳ môn Lập trình song song: *Pipeline nhận diện biển báo thời gian thực TSD → TSC chạy song song trên CPU đa nhân*.



---

## 1. Phạm vi công việc của TV3

Theo phân công đề tài:
- **Kiến trúc A (`intra-frame`):** giữ bước phát hiện YOLOv8n tuần tự trên từng frame, dùng OpenMP chia song song bước phân loại các vùng biển (ROI) bằng MobileNetV3-Small với ba chế độ lập lịch `--schedule static | dynamic | guided`.
- **Kiến trúc B (`frame` và `frame-chunk`):** dùng OpenMP chia song song nhiều frame cùng lúc (hoặc theo từng cụm `chunk` frame liên tiếp). Luồng chính đọc theo lô và ghi đầu ra theo đúng thứ tự `frame_id`.
- **Phân tích & thí nghiệm:**
  - Tổng hợp lý thuyết liên quan (phân rã dữ liệu/tác vụ, OpenMP, CPU affinity, Amdahl, Karp–Flatt).
  - Đánh giá throughput (FPS), độ trễ (median, p95), speedup, efficiency, Karp–Flatt và mức dùng RAM từ log thực nghiệm `traffic_03.mp4` (1.006 frame).
  - Thực hiện thí nghiệm **E4** để trả lời câu hỏi nghiên cứu **Q3**: phân loại ROI trong một frame nên dùng `static`, `dynamic` hay `guided`?

---

## 2. Cấu trúc thư mục

```text
.
├── README.md                       # Tài liệu tổng hợp phần việc & kết quả TV3
├── docs/
│   ├── BAO_CAO_TV3.docx            # Báo cáo phần TV3 (đầy đủ bảng biểu và hình minh họa)
│   └── SLIDE_TV3.pptx              # 6 slide 16:9 dùng ghép vào bài thuyết trình chung
├── data/
│   ├── benchmark_summary_tv3.csv   # Số liệu tổng hợp từ benchmark_results.txt (1.006 frame)
│   ├── e4_python_results.csv       # Số liệu thí nghiệm E4 đo trên mbv3s.onnx
│   └── ket_qua_so_sanh_19548.txt   # Log đối chứng C++ (Tuần tự, Kiến trúc A, Kiến trúc B) trên 19548-303403937.mp4
├── scripts/
│   ├── run_e4.ps1                  # Script PowerShell chạy đối chứng E4 trên bản C++/OpenMP
│   ├── test_tsd_tsc_local.py       # Script Python chạy tuần tự TSD -> TSC bằng ONNX Runtime
│   └── tsc_classes_vntsdb46.yaml   # Tiền xử lý ImageNet + 46 lớp trích xuất từ notebook huấn luyện
└── figures/
    ├── tv3_serial_breakdown.png
    ├── tv3_fps_vs_workers.png
    ├── tv3_speedup_amdahl.png
    ├── tv3_latency_memory.png
    └── tv3_e4_roi_scheduling.png
```

---

## 3. Tóm tắt cài đặt trong repo chính

Phần điều phối OpenMP nằm ở ba file:
- `include/frame_team.hpp`
- `src/frame_team.cpp`
- `src/traffic_sign.cpp`

Một số điểm kỹ thuật chính:
1. **Tương thích OpenMP 2.0 trên MSVC (`_OPENMP=200203`):** ba chiến lược `static`, `dynamic`, `guided` được tách thành ba khối `#pragma omp for` riêng biệt với `chunk = 1` thay vì dùng `schedule(runtime)`.
2. **Cô lập phiên suy luận:** mỗi worker giữ một `Ort::Session` và bộ tensor riêng, cấu hình `intra_op_num_threads = 1`, `inter_op_num_threads = 1`, OpenCV 1 luồng để tránh oversubscription và tranh chấp khóa bên trong thư viện.
3. **Ghim CPU affinity:** từng worker gọi `SetThreadGroupAffinity`, sau đó đọc lại bằng `GetThreadGroupAffinity` và `GetCurrentProcessorNumberEx` để xác minh đúng lõi được cấp. Trên CPU 6 lõi / 12 LP, chương trình ưu tiên cấp 1 LP trên mỗi lõi vật lý (`0, 2, 4, 6, 8, 10`) trước khi dùng SMT (`1, 3, 5, 7, 9, 11`).
4. **Giữ thứ tự frame và xử lý lỗi:** `VideoCapture`, `VideoWriter` và ghi CSV đều nằm ở luồng chính. Ngoại lệ trong vùng OpenMP được lưu vào mảng `failures[worker]` (`std::exception_ptr` + vị trí frame/ROI), đợi join xong mới rethrow kèm ngữ cảnh cụ thể.

Các lệnh chạy chính:

```powershell
# Kiến trúc A (song song theo ROI)
build\release\traffic_sign.exe --input data/normalized/traffic_03.mp4 --output out_a.mp4 `
  --mode intra-frame --tsc-class-id-only --cores 4 --threads 4 --schedule guided

# Kiến trúc B (song song theo frame)
build\release\traffic_sign.exe --input data/normalized/traffic_03.mp4 --output out_b.mp4 `
  --mode frame --tsc-class-id-only --cores 6 --threads 6

# Kiến trúc B (song song theo cụm 4 frame)
build\release\traffic_sign.exe --input data/normalized/traffic_03.mp4 --output out_bc.mp4 `
  --mode frame-chunk --tsc-class-id-only --cores 6 --threads 6 --chunk-size 4
```

---

## 4. Kết quả thực nghiệm chính

### 4.1. Phân rã bản tuần tự (`traffic_03.mp4`, 1.006 frame, AMD Ryzen 7 7445HS)

Bản `serial` mất **97,090 s** (**10,362 FPS**), độ trễ trung vị **95,980 ms** (p95: **99,738 ms**), RAM đỉnh **139,320 MiB**.

| Công đoạn | Thời gian (ms) | Tỉ lệ | Ghi chú |
| --- | ---: | ---: | --- |
| YOLO Inference (`ylv8n_best.onnx`) | 81.330,8 | 83,77% | Nút thắt chính |
| Read (giải mã video) | 8.085,2 | 8,33% | Tuần tự ở A và B |
| Write (mã hóa video) | 5.758,0 | 5,93% | Tuần tự ở A và B |
| YOLO Preprocess (letterbox) | 1.032,7 | 1,06% | Song song được ở B |
| TSC Total (`crop` + `pre` + `inf`) | 400,4 | 0,41% | Phần duy nhất song song được ở A |
| Draw | 225,8 | 0,23% | Tuần tự ở A và B |
| Postprocess / NMS | 24,1 | 0,02% | Không đáng kể |

![Phân rã thời gian bản tuần tự](figures/tv3_serial_breakdown.png)

Theo định luật Amdahl:
- **Kiến trúc A** chỉ song song hóa được 0,412% thời gian (`f_A = 99,588%`) nên giới hạn lý thuyết chỉ là **1,0041×**.
- **Kiến trúc B** giữ tuần tự `read + draw + write` (`f_B = 14,49%`), giới hạn lý thuyết khi `p → ∞` là **6,90×** (tại `p = 4` là **2,79×**, tại `p = 6` là **3,48×**).

### 4.2. So sánh các kiến trúc (chi tiết đầy đủ trong `benchmark_summary_tv3.csv`)

| Chế độ | Lõi / `p` | Time (s) | FPS | Med (ms) | p95 (ms) | Speedup | Efficiency | Karp–Flatt `e` | RAM (MiB) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `serial` | 1 / 1 | 97,090 | 10,362 | 96,0 | 99,7 | 1,000 | 1,000 | — | 139,3 |
| `intra-frame` (static) | 4 / 4 | 99,469 | 10,114 | 96,9 | 112,9 | 0,976 | 0,244 | 1,0327 | 173,0 |
| `intra-frame` (static) | 6 / 6 | 97,208 | 10,349 | 95,9 | 102,7 | 0,999 | 0,166 | 1,0015 | 195,7 |
| `intra-frame` (static) | 6 / 12 | 171,874 | 5,853 | 174,6 | 198,5 | 0,565 | 0,047 | 1,8403 | 262,1 |
| `frame` | 4 / 4 | 50,545 | 19,903 | 178,5 | 191,1 | 1,921 | 0,480 | 0,3608 | 374,5 |
| `frame` | **6 / 6** | **47,428** | **21,211** | 241,4 | 281,8 | **2,047** | 0,341 | 0,3862 | 535,5 |
| `frame` | 6 / 12 | 63,619 | 15,813 | 618,8 | 652,2 | 1,526 | 0,127 | 0,6239 | 1.007,6 |
| `frame-chunk` (`c=4`) | 4 / 4 | 49,464 | 20,338 | 676,4 | 726,0 | 1,963 | 0,491 | 0,3460 | 408,2 |
| `frame-chunk` (`c=4`) | **6 / 6** | **42,845** | **23,480** | 852,4 | 934,4 | **2,266** | 0,378 | 0,3296 | 583,5 |
| `frame-chunk` (`c=4`) | 6 / 12 | 60,367 | 16,665 | 2.301,7 | 2.464,1 | 1,608 | 0,134 | 0,5874 | 1.105,0 |
| `pipeline` (`q=4`) | 4 / 4 | 111,809 | 8,997 | 655,5 | 726,2 | 0,868 | 0,217 | 1,2021 | 156,6 |
| `pipeline` (`q=4`) | 6 / 6 | 41,452 | 24,269 | 342,4 | 377,1 | 2,342 | 0,390 | 0,3123 | 293,5 |
| `pipeline` (`q=4`) | **6 / 10** | **29,655** | **33,924** | 452,0 | 502,5 | **3,274** | 0,327 | 0,2283 | 571,2 |

![So sánh FPS theo số luồng](figures/tv3_fps_vs_workers.png)

![Speedup so với đường Amdahl](figures/tv3_speedup_amdahl.png)

![Độ trễ trung vị và bộ nhớ đỉnh](figures/tv3_latency_memory.png)

Nhận xét và phân tích so sánh chi tiết **Kiến trúc A (`intra-frame`)** vs **Kiến trúc B (`frame` và `frame-chunk`)**:

| Tiêu chí đánh giá | Kiến trúc A (`intra-frame`) | Kiến trúc B — `frame` | Kiến trúc B — `frame-chunk` (`c = 4`) |
| --- | --- | --- | --- |
| **Độ hạt phân rã (Granularity)** | Mịn: từng ROI biển báo trong cùng 1 frame | Trung bình: mỗi worker xử lý trọn 1 frame | Thô: mỗi worker xử lý cụm 4 frame liên tiếp |
| **Phần song song / tuần tự `f`** | Chỉ tầng TSC (`0,41%`); `f_A = 99,59%` (`S_max = 1,004×`) | YOLO + NMS + TSC (`85,51%`); `f_B = 14,49%` (`S_max = 6,90×`) | YOLO + NMS + TSC (`85,51%`); `f_B = 14,49%` (`S_max = 6,90×`) |
| **Tần suất đồng bộ (Barrier)** | 1 barrier/frame có ROI (~1.006 lần); tải mỗi lần quá nhỏ | 1 barrier/lô `p` frame (~168 lần ở `p=6`) | 1 barrier/lô `p×4` frame (~42 lần ở `p=6`, giảm `4×` barrier) |
| **Phiên `Ort::Session` & Đệm ảnh** | 1 YOLO + `p` TSC; chỉ giữ 1 frame giải mã | `p` YOLO + `p` TSC; giữ `p` frame giải mã | `p` YOLO + `p` TSC; giữ `p×4` frame giải mã |
| **FPS đỉnh (`traffic_03`, 720p)** | `10,35 FPS` (`p=6`, `0,999×`) | `21,21 FPS` (`p=6`, `2,047×`) | **`23,48 FPS`** (`p=6`, **`2,266×`**) |
| **Độ trễ `med / p95` (`p=6`)** | **`95,9 / 102,7 ms`** (`≈ serial`) | `241,4 / 281,8 ms` (`2,5× serial`) | `852,4 / 934,4 ms` (`8,9× serial`) |
| **RAM đỉnh (`p=4 → 6 → 12`)** | **`173 → 196 → 262 MiB`** | `375 → 535 → 1.008 MiB` | `408 → 583 → 1.105 MiB` |
| **Karp–Flatt `e` & `E` (`p=4 / 6`)** | `e = 1,033 / 1,001`; `E = 24,4% / 16,6%` | `e = 0,361 / 0,386`; `E = 48,0% / 34,1%` | **`e = 0,346 / 0,330`**; **`E = 49,1% / 37,8%`** |

1. **Vì sao Kiến trúc A không tăng tốc được trên video thực tế:** Trên bản `serial` (`97,090 s`), YOLOv8n chiếm `81,331 s` (`83,77%`), còn toàn bộ tầng TSC chỉ tốn `400,4 ms` (`0,412%`). Vì Kiến trúc A giữ YOLO tuần tự (`f_A = 99,588%`), trần Amdahl bị khóa cứng ở `1,0041×`. Thực tế ở `p = 2` thậm chí chậm hơn `serial` (`9,64 FPS`, `0,930×`, `e = 1,151`) do chi phí vào/ra barrier OpenMP lớn hơn thời gian chạy MobileNetV3-Small trên 0–1 ROI/frame. Bù lại, A giữ độ trễ (`~95,9 ms`) và RAM (`195,7 MiB` ở `p=6`) thấp nhất.
2. **Vì sao Kiến trúc B tăng tốc > 2× nhưng vẫn thấp hơn đường Amdahl (`2,27×` vs `3,48×` tại `p=6`):** Phân rã cột tổng CPU-time suy luận (`inf_ms` trong `data/benchmark_summary_tv3.csv`) cho thấy tổng thời gian YOLO cộng dồn trên các worker tăng từ `81.331 ms` (`serial`) lên `108.944 ms` (`+34%` ở `p=2`), `130.374 ms` (`+60%` ở `p=4`) và `170.420 ms` (`+109,5%` ở `p=6` với `frame`); tương tự `pre_ms` tăng từ `1.033 ms` lên `6.928 ms`. Khi nhiều lõi chạy đồng thời các lớp Conv2D/GEMM của YOLO, mỗi lõi chậm đi gần gấp đôi do tranh chấp băng thông RAM, xung đột L3 cache và hạ xung All-Core Boost của CPU laptop — khiến Karp–Flatt thực đo `e = 0,330–0,386` cao hơn đáng kể so với `f_B = 0,145`.
3. **Đánh đổi giữa `frame` và `frame-chunk` (`c=4`) trong Kiến trúc B:** Tại `6/6`, `frame-chunk` nhanh hơn `frame` `+10,7%` (`23,48` vs `21,21 FPS`) nhờ giảm `4×` số barrier (~42 vs ~168 lô), trung bình hóa dao động straggler và cải thiện cache locality (`inf_ms` giảm `10,9%`, `pre_ms` giảm `34,5%`). Đổi lại, lô `24` frame làm độ trễ trung vị vọt gấp `3,53×` (`241,4 ms → 852,4 ms`) và tăng RAM thêm `48 MiB`.
4. **Ngưỡng suy thoái SMT (`p = 8, 10, 12`) và so sánh với Kiến trúc C (`pipeline`):** Khi vượt 6 lõi vật lý, các lệnh vector AVX2/FMA của ONNX Runtime đã bão hòa FPU lõi vật lý, nên chạy 2 worker/lõi làm `inf_ms` vọt lên `401–417 s` (`5× serial`), RAM vượt `1 GiB` và `e` nhảy lên `0,587–0,743`. Ở ngân sách ít luồng (`4/4`), Kiến trúc B (`19,90–20,34 FPS`) vượt gấp đôi `pipeline` (`9,00 FPS`) vì toàn bộ 4 luồng đều chạy YOLO; chỉ khi ngân sách lớn (`6/10` với 7 worker YOLO) `pipeline` mới vượt lên (`33,92 FPS`).
5. **Khuyến nghị chọn kiến trúc:** Dùng **A** chỉ khi RAM bị bó cứng `< 200 MiB`, cần độ trễ `< 100 ms` và mật độ biển rất cao; dùng **B (`frame`, `p = số lõi vật lý`)** cho hệ thống gần thời gian thực cần cân bằng FPS và độ trễ; dùng **B (`frame-chunk`, `c = 4`, `p = số lõi vật lý`)** cho xử lý video offline cần thông lượng cao nhất.

---

## 5. Thí nghiệm E4 và trả lời câu hỏi Q3

Do máy không có sẵn MSVC/CMake để biên dịch lại `traffic_sign.exe`, thí nghiệm E4 được đo trực tiếp trên file mô hình thật `mbv3s.onnx` bằng ONNX Runtime 1.30.0 CPU (`intra_op=1, inter_op=1`, mỗi worker một session riêng, trung vị 5 lần lặp). Toàn bộ số liệu nằm trong `e4_python_results.csv`.

![Thí nghiệm E4 lập lịch ROI](figures/tv3_e4_roi_scheduling.png)

| Kịch bản mật độ ROI | Serial (ms) | `p` | `static` (ms / S) | `dynamic` (ms / S) | `guided` (ms / S) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `traffic_03_like` (0–4 ROI/frame) | 157,48 | 2 | 167,41 (0,941×) | 155,74 (1,011×) | 195,46 (0,806×) |
| `traffic_03_like` (0–4 ROI/frame) | 157,48 | 4 | 209,87 (0,750×) | 235,08 (0,670×) | 152,62 (1,032×) |
| `traffic_03_like` (0–4 ROI/frame) | 157,48 | 6 | 152,99 (1,029×) | 168,70 (0,933×) | 198,74 (0,792×) |
| `dense_urban_4_16` (4–16 ROI/frame) | 441,55 | 2 | 385,86 (1,144×) | 266,87 (1,655×) | **232,69 (1,898×)** |
| `dense_urban_4_16` (4–16 ROI/frame) | 441,55 | 4 | 188,40 (2,344×) | 187,39 (2,356×) | **183,58 (2,405×)** |
| `dense_urban_4_16` (4–16 ROI/frame) | 441,55 | 6 | **180,52 (2,446×)** | 211,83 (2,084×) | 213,35 (2,070×) |
| `high_density_24` (24 ROI/frame) | 797,24 | 2 | 423,15 (1,884×) | 430,20 (1,853×) | **370,47 (2,152×)** |
| `high_density_24` (24 ROI/frame) | 797,24 | 4 | 331,40 (2,406×) | **251,06 (3,175×)** | 260,27 (3,063×) |
| `high_density_24` (24 ROI/frame) | 797,24 | 6 | **230,09 (3,465×)** | 235,51 (3,385×) | 267,25 (2,983×) |

Kết luận cho **Q3**:
- Với video giao thông mật độ thấp (giống `traffic_03`, phần lớn frame chỉ có 0–1 ROI), không nên song song hóa ở tầng ROI vì overhead đồng bộ lấn át thời gian suy luận.
- Với ảnh nội thành nhiều biển và phân bố không đều (4–16 ROI/frame), **`guided`** cho hiệu quả tốt nhất ở `p = 2` và `p = 4`; khi số luồng tiến sát số ROI trung bình (`p = 6`), **`static`** lợi hơn do ít chi phí điều phối.
- Với kịch bản mật độ rất cao và chia đều (`24 ROI/frame, p = 6`), **`static`** đạt tốc độ cao nhất (`3,465×`).

Để chạy đối chứng lại E4 trên bản C++/OpenMP ở máy có Visual Studio + CMake + `.deps/`:

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\run_e4.ps1
```

---

## 6. Lưu ý đối chiếu với notebook huấn luyện MobileNetV3-Small

Khi đọc `training-classify-mobilenetv3-small.ipynb`, có hai điểm khác so với cấu hình thử nghiệm đang dùng trong `benchmark_results.txt`:
1. **Tiền xử lý:** log benchmark hiện ghi dùng `BGR stretch/255` (chưa xác thực), còn notebook dùng **RGB**, `Resize((112, 112))`, `ToTensor()` (`/ 255.0`) và chuẩn hóa ImageNet (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
2. **Phân bố 46 lớp thật (`tsc_classes_vntsdb46.yaml`):** `1xx` có 25 lớp, `2xx` có 12 lớp, `3xx` có 3 lớp, `4xx` có 6 lớp và **`other` không có lớp nào (0 lớp)**. Hiện hàm `validate_groups()` trong `src/tsc_labels.cpp` (repo chính) đang kiểm tra bắt buộc cả 5 nhóm đều phải có ít nhất 1 lớp, nên cần sửa điều kiện này trước khi truyền `--tsc-config tsc_classes_vntsdb46.yaml` cho `traffic_sign.exe`.

---

## 7. Chạy thử nghiệm đối chứng trên video thực tế (`19548-303403937.mp4`)

Để kiểm tra chất lượng nhận diện và đối chứng trực tiếp hiệu năng các kiến trúc song song trên video đường phố Việt Nam độ phân giải Full HD (`1920x1080`, `30.0 FPS`, `1.006 frame`), nhóm đã:
1. Chạy script Python tuần tự (`test_tsd_tsc_local.py`, `ylv8n_best.onnx` $\to$ `mbv3s.onnx` `112x112`, ONNX Runtime CPU): mất **`7.789,83 s` (`0,13 FPS`)**, phát hiện **`314` lượt biển báo** (`output_19548_tsd_tsc.mp4`, 236,7 MB).
2. Biên dịch bản C++/OpenMP (`traffic_sign.exe`, MSVC 19.44, OpenCV 4.10.0, ONNX Runtime 1.20.1) và chạy so sánh **5 chế độ** trên cùng video `19548-303403937.mp4` với cấu hình **4 lõi vật lý / 4 luồng** (log chi tiết trong `ket_qua_so_sanh_19548.txt`):

| Chế độ | Lõi / `p` | Time (s) | FPS | Med (ms) | p95 (ms) | Speedup | RAM (MiB) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `serial` (Tuần tự Baseline) | 1 / 1 | 175,751 | 5,724 | 169,9 | 194,5 | 1,000× | 167,5 |
| `intra-frame` (Kiến trúc A, `guided`) | 4 / 4 | 177,281 | 5,675 | 169,0 | 205,8 | 0,991× | 199,9 |
| **`frame` (Kiến trúc B)** | **4 / 4** | **79,416** | **12,667** | 246,2 | 292,5 | **2,213×** | 427,0 |
| `frame-chunk` (Kiến trúc B, `c=4`) | 4 / 4 | 88,092 | 11,420 | 1.024,8 | 1.158,4 | 1,995× | 497,8 |

**Phân tích kết quả:**
- **C++ `serial` (`5,724 FPS`) nhanh hơn Python (`0,13 FPS`) ~`44×`:** Do loại bỏ overhead của vòng lặp Python và tối ưu cấp phát bộ nhớ khi `letterbox`/suy luận trên ảnh Full HD.
- **Kiến trúc B `frame` (4c/4t) đạt hiệu năng cao nhất (`12,667 FPS`, Speedup `2,213×`):** Cả 4 luồng cùng chạy song song bước YOLO inference nặng nhất, vượt trội hoàn toàn so với Kiến trúc A `intra-frame` (`0,991×`, chỉ song song hóa bước TSC chiếm `0,49 s`).
- **Kiến trúc B `frame-chunk` (`c=4`) chậm hơn `frame` một chút (`11,420 FPS` vs `12,667 FPS`) và tăng độ trễ p95 lên `1.158,4 ms`:** Vì video Full HD tốn nhiều thời gian giải mã/ghi đĩa (`read ≈ 24,0 s`, `write ≈ 22,9 s`) nên việc gom lô 16 frame làm tăng độ trễ chờ đợi và áp lực băng thông RAM (`497,8 MiB`).
