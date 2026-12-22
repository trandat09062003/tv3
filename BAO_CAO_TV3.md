# BÁO CÁO PHẦN TV3 — SONG SONG HÓA BẰNG OPENMP (KIẾN TRÚC A, B & THÍ NGHIỆM Q3)

> **Vai trò theo kế hoạch đề tài:** TV3 – Song song bằng OpenMP  
> **Phụ trách chính:** Kiến trúc A (`intra-frame`: song song trong frame theo ROI), Kiến trúc B (`frame` và `frame-chunk`: song song nhiều frame cùng lúc, giữ thứ tự đầu ra).  
> **Phần trong báo cáo:** Cơ sở lý thuyết (khung ban đầu từ slide Phần 1–8), Thiết kế & Cài đặt Kiến trúc A/B, Phân tích thực nghiệm và trả lời **Q3**.  
> **Nguồn dữ liệu kiểm chứng:** Repo [`parallel-traffic-sign-recognition`](https://github.com/toilaTien11/parallel-traffic-sign-recognition), log thực nghiệm [benchmark_results.txt](../benchmark_results.txt) (`traffic_03.mp4`, 1.006 frame, CPU AMD Ryzen 7 7445HS — 6 lõi vật lý / 12 bộ xử lý logic), và notebook huấn luyện [training-classify-mobilenetv3-small.ipynb](../training-classify-mobilenetv3-small.ipynb).

---

## 1. Cơ sở lý thuyết (Phần 1–8)

### 1.1. Phân rã bài toán và đồ thị phụ thuộc dữ liệu
Trong hệ thống nhận diện biển báo hai tầng **TSD → TSC** trên video:
- **Phân rã theo tác vụ (Task Decomposition):** Chia mỗi frame thành chuỗi công đoạn có phụ thuộc nhân quả:
  $$\text{Read (Decode)} \rightarrow \text{YOLO Preprocess} \rightarrow \text{YOLO Inference (TSD)} \rightarrow \text{NMS} \rightarrow \text{Crop ROI} \rightarrow \text{TSC Preprocess} \rightarrow \text{MobileNet Inference (TSC)} \rightarrow \text{Draw} \rightarrow \text{Write (Encode)}$$
- **Phụ thuộc dữ liệu:** Bước phân loại các vùng biển (TSC) của frame $i$ phụ thuộc trực tiếp vào kết quả hộp bao (bounding box) từ YOLOv8n (TSD) của chính frame $i$. Ngược lại, **các frame khác nhau hoàn toàn độc lập với nhau** và **các ROI trong cùng một frame hoàn toàn độc lập với nhau** sau bước NMS.
- **Phân rã theo dữ liệu (Data Decomposition):**
  - *Trong một frame (Kiến trúc A):* Sau khi TSD phát hiện ra $M$ ROI, ta song song hóa việc cắt/tiền xử lý/phân loại $M$ ROI độc lập.
  - *Giữa các frame (Kiến trúc B):* Mỗi luồng xử lý trọn vẹn một frame (hoặc một dãy `chunk` các frame liên tiếp) từ tiền xử lý YOLO tới phân loại TSC.

### 1.2. OpenMP và các chiến lược lập lịch (`schedule`)
OpenMP sử dụng mô hình **fork-join** trên bộ nhớ chia sẻ. Các mệnh đề chính dùng trong đề tài:
- `#pragma omp parallel num_threads(p)`: khởi tạo đội $p$ luồng.
- `#pragma omp for schedule(kind, chunk)`: phân chia các vòng lặp độc lập cho đội luồng:
  - **`static`**: Chia vòng lặp thành các khối kích thước cố định trước khi vào vòng lặp. Chi phí điều phối (overhead) thấp nhất, tính cục bộ dữ liệu tốt, nhưng dễ mất cân bằng tải khi khối lượng việc từng phần tử không đều.
  - **`dynamic`**: Mỗi luồng khi xong việc sẽ xin thêm một khối tiếp theo từ hàng đợi động. Cân bằng tải tốt khi số lượng/chi phí ROI khác nhau, nhưng tăng chi phí đồng bộ (synchronization overhead).
  - **`guided`**: Kích thước khối giảm dần theo hàm mũ về mức tối thiểu (`chunk=1`), cân bằng giữa chi phí điều phối thấp của `static` và khả năng cân bằng tải của `dynamic`.

### 1.3. An toàn luồng, tránh Race Condition và tính cục bộ dữ liệu
- **Cô lập trạng thái (No shared mutable state):** Trong bài toán này, mỗi worker giữ một **phiên ONNX Runtime (session) và bộ tensor riêng**, đồng thời đặt `intra_op_num_threads = 1`, `inter_op_num_threads = 1`, OpenCV 1 luồng. Điều này tránh **oversubscription** (nhiều lớp đa luồng chồng lên nhau) và tránh tranh chấp khóa bên trong thư viện.
- **Ghim luồng vào nhân vật lý (CPU Affinity):** Hệ điều hành có thể di chuyển luồng giữa các lõi gây trượt cache (cache miss). Việc ghim từng worker vào một Logical Processor (LP) xác định giúp đo đạc ổn định và kiểm soát rõ ranh giới **6 lõi vật lý** so với **SMT (8, 10, 12 LP)**.
- **Giữ thứ tự đầu ra & tránh lỗi ghi song song:** Các thao tác `VideoCapture::read`, `VideoWriter::write` và ghi CSV được giữ ở **luồng chính** (hoặc tầng tuần tự) để đảm bảo **không mất frame, không sai thứ tự và không phát sinh data race**.

### 1.4. Các chỉ số đánh giá hiệu năng song song
- **Speedup:** $S = \dfrac{T_1}{T_p}$
- **Efficiency:** $E = \dfrac{S}{p}$
- **Định luật Amdahl:** Với $f$ là tỉ lệ thời gian tuần tự bắt buộc ($0 \le f \le 1$):
  $$S_{\text{Amdahl}}(p) = \frac{1}{f + \dfrac{1 - f}{p}}, \qquad S_{\max} = \lim_{p \to \infty} S_{\text{Amdahl}}(p) = \frac{1}{f}$$
- **Chỉ số Karp–Flatt ($e$):** Đo thực nghiệm phần tuần tự hiệu dụng (kèm chi phí song song):
  $$e = \frac{1/S - 1/p}{1 - 1/p} \quad (p > 1)$$
  - Nếu $e$ **gần như không đổi** khi tăng $p$: hiệu năng bị chặn bởi **phần tuần tự**.
  - Nếu $e$ **tăng** khi tăng $p$: nguyên nhân chính là **chi phí song song** (overhead OpenMP, tranh chấp khóa, băng thông bộ nhớ/cache, SMT).

---

## 2. Thiết kế và cài đặt (Kiến trúc A & Kiến trúc B)

Toàn bộ phần điều phối OpenMP được đóng gói thống nhất trong module dùng chung:
- Header: `include/frame_team.hpp`
- Cài đặt: `src/frame_team.cpp`
- Tích hợp CLI: `src/traffic_sign.cpp`

### 2.1. Kiến trúc A — Song song trong frame (`--mode intra-frame`)
- **Luồng thực thi:**
  1. Luồng chính đọc 1 frame, chạy tiền xử lý YOLO, suy luận YOLOv8n (`ylv8n_best.onnx`) và NMS **tuần tự**.
  2. Nếu frame có $M > 0$ ROI hợp lệ, gọi `run_roi_team(processors, M, frame_id, schedule, process)`.
  3. Đội OpenMP gồm $p$ worker phân chia $M$ ROI theo `--schedule static|dynamic|guided` (kích thước chunk tối thiểu là `1` để tương thích OpenMP 2.0 trên MSVC). Mỗi worker dùng session MobileNetV3-Small (`mbv3s.onnx`, batch 1) riêng để phân loại ROI được giao.
  4. Sau khi đội luồng hội tụ (join barrier), luồng chính vẽ hộp, ghi video và CSV theo đúng thứ tự `frame_id` và `roi_id`.
- **Tham số dòng lệnh:**
  ```powershell
  build\release\traffic_sign.exe --input data/normalized/traffic_03.mp4 --output out.mp4 `
    --mode intra-frame --tsc-class-id-only --cores 4 --threads 4 --schedule guided
  ```

### 2.2. Kiến trúc B — Song song nhiều frame (`--mode frame` và `--mode frame-chunk`)
- **Chế độ `frame`:**
  1. Luồng chính đọc một lô tối đa $p$ frame (giới hạn ngân sách ảnh giải mã 128 MiB) và gán sẵn `frame_id` tăng dần.
  2. Gọi `run_frame_team(processors, batch.size(), first_frame_id, process)` với `#pragma omp for schedule(static, 1)`. Mỗi worker xử lý trọn vẹn YOLO + TSC cho một frame bằng session riêng.
  3. Sau barrier, luồng chính ghi video và CSV theo đúng thứ tự `frame_id` của cả lô.
- **Chế độ `frame-chunk`:**
  1. Mở rộng của `frame`, cho phép gom $C$ frame liên tiếp thành một mục công việc OpenMP (`--chunk-size 1|2|4|8|16`, trong thực nghiệm dùng `C = 4`).
  2. Gọi `run_frame_chunks(...)`: worker nhận một dãy `chunk` và xử lý tuần tự từng frame bên trong dãy (batch suy luận ONNX vẫn là `1`).
  3. Mục đích: giảm tần suất lập lịch/barrier OpenMP và tăng tính cục bộ dữ liệu theo chuỗi frame liên tiếp, nhưng đổi lại làm tăng độ trễ mỗi frame do phải chờ đủ cả lô.
- **Tham số dòng lệnh:**
  ```powershell
  # Kiến trúc B (frame)
  build\release\traffic_sign.exe --input data/normalized/traffic_03.mp4 --output out.mp4 `
    --mode frame --tsc-class-id-only --cores 6 --threads 6

  # Kiến trúc B (frame-chunk)
  build\release\traffic_sign.exe --input data/normalized/traffic_03.mp4 --output out.mp4 `
    --mode frame-chunk --tsc-class-id-only --cores 6 --threads 6 --chunk-size 4
  ```

### 2.3. Quản lý CPU Affinity và bắt lỗi an toàn luồng trong `src/frame_team.cpp`
- **Ghim affinity xác minh qua Windows API:** Trong mỗi vùng `#pragma omp parallel num_threads(requested)`, từng worker gọi `SetThreadGroupAffinity` để ghim vào `processors[worker]`, sau đó kiểm tra lại bằng `GetThreadGroupAffinity` và `GetCurrentProcessorNumberEx`. Với CPU 6 lõi / 12 LP (group 0), thuật toán ưu tiên **1 LP mỗi lõi vật lý trước** (`0, 2, 4, 6, 8, 10`), sau đó mới cấp LP anh em SMT (`1, 3, 5, 7, 9, 11`).
- **Tương thích OpenMP 2.0 trên MSVC:** Vì MSVC cung cấp OpenMP 2.0 (`_OPENMP=200203`), các chế độ `static`, `dynamic`, `guided` được tách thành ba khối `#pragma omp for` riêng biệt thay vì dùng biến `runtime`.
- **Truyền ngoại lệ an toàn:** Không ném exception xuyên qua ranh giới OpenMP. Mỗi worker lưu `Failure { std::exception_ptr error; int slot; }` vào slot riêng `failures[worker]` (không tranh chấp ghi giữa các worker). Sau khi join, luồng chính kiểm tra và rethrow ngoại lệ đầu tiên kèm ngữ cảnh worker và `frame_id` / `roi_id`.

### 2.4. Phát hiện quan trọng từ notebook huấn luyện MobileNetV3-Small
Khi đối chiếu `training-classify-mobilenetv3-small.ipynb` với cấu hình thử nghiệm trong `benchmark_results.txt`:
- Log `benchmark_results.txt` ghi rõ: *"TSC Class ID: global argmax; BGR stretch/255 test preprocessing (unverified)."*
- Trong khi đó, notebook huấn luyện sử dụng **RGB** (PIL/torchvision `ImageFolder`), `Resize((112, 112))`, `ToTensor()` (`/ 255.0`), và chuẩn hóa ImageNet `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`, với **46 lớp sắp xếp theo thứ tự từ điển (`ImageFolder`)** từ `102` đến `443`.
- Về mặt **hiệu năng tính toán**, phép trừ `mean` / chia `std` và đổi BGR→RGB không làm thay đổi đáng kể thời gian tổng thể (toàn bộ `tsc_pre` chỉ chiếm `20.4 ms / 97.090 ms = 0.021%`), nhưng **cần cập nhật `--tsc-config` chính thức** khi đánh giá độ chính xác phân loại 46 lớp.

---

## 3. Phân tích thực nghiệm (từ `benchmark_results.txt`)

### 3.1. Phân rã thời gian bản tuần tự và giới hạn Amdahl
Bản `serial` trên `traffic_03.mp4` (1.006 frame, 1 lõi / 1 luồng, ORT intra/inter-op=1, OpenCV=1) đạt:
- **Tổng thời gian:** $T_1 = 97{,}090\text{ s}$ (**10,362 FPS**)
- **Độ trễ:** trung vị **95,980 ms**, p95 **99,738 ms**
- **Peak Working Set:** **139,320 MiB**

| Công đoạn (Serial) | Tổng thời gian (ms) | Tỉ lệ (%) | Ghi chú |
| --- | ---: | ---: | --- |
| YOLO Inference (`ylv8n_best.onnx`) | 81.330,8 | **83,77%** | Nút thắt chính |
| Read (giải mã video) | 8.085,2 | **8,33%** | Tuần tự ở A & B |
| Write (mã hóa video) | 5.758,0 | **5,93%** | Tuần tự ở A & B |
| YOLO Preprocess (letterbox) | 1.032,7 | 1,06% | Song song được ở B |
| TSC Total (`crop` + `pre` + `inf`) | 400,4 | **0,41%** | Phần duy nhất song song được ở A |
| Draw | 225,8 | 0,23% | Tuần tự ở A & B |
| Postprocess / NMS | 24,1 | 0,02% | Không đáng kể |

![Phân rã thời gian Serial](figures/tv3_serial_breakdown.png)

Từ bảng trên, định luật Amdahl dự đoán ngay hai giới hạn rất khác nhau:
- **Kiến trúc A (`intra-frame`, chỉ song song TSC):**
  $$f_A \approx 99{,}588\% \implies S_{A,\max}(\infty) = \frac{1}{0{,}99588} \approx \mathbf{1{,}0041\times}$$
- **Kiến trúc B (`frame` / `frame-chunk`, tuần tự `read + draw + write`):**
  $$f_B \approx 14{,}49\% \implies S_{B,\max}(\infty) = \frac{1}{0{,}1449} \approx \mathbf{6{,}90\times}$$
  Tại $p = 4$: $S_{B,\text{Amdahl}}(4) \approx 2{,}79\times$. Tại $p = 6$: $S_{B,\text{Amdahl}}(6) \approx 3{,}48\times$.

### 3.2. Bảng tổng hợp kết quả (`serial`, A, B, B-chunk, C)

| Chế độ | Lõi | Worker/Luồng ($p$) | Thời gian (s) | FPS | Med (ms) | p95 (ms) | Speedup $S$ | Efficiency $E$ | Karp–Flatt $e$ | RAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `serial` | 1 | 1 | 97,090 | 10,362 | 96,0 | 99,7 | 1,000 | 1,000 | — | 139,3 |
| `intra-frame` (static) | 1 | 1 | 96,288 | 10,448 | 95,5 | 98,4 | 1,008 | 1,008 | — | 139,7 |
| `intra-frame` (static) | 2 | 2 | 104,398 | 9,636 | 99,5 | 125,4 | 0,930 | 0,465 | 1,1505 | 150,5 |
| `intra-frame` (static) | 4 | 4 | 99,469 | 10,114 | 96,9 | 112,9 | 0,976 | 0,244 | 1,0327 | 173,0 |
| `intra-frame` (static) | 6 | 6 | 97,208 | 10,349 | 95,9 | 102,7 | 0,999 | 0,166 | 1,0015 | 195,7 |
| `intra-frame` (static) | 6 | 8 | 122,590 | 8,206 | 102,6 | 183,4 | 0,792 | 0,099 | 1,3002 | 217,5 |
| `intra-frame` (static) | 6 | 10 | 155,633 | 6,464 | 169,8 | 193,3 | 0,624 | 0,062 | 1,6700 | 239,4 |
| `intra-frame` (static) | 6 | 12 | 171,874 | 5,853 | 174,6 | 198,5 | 0,565 | 0,047 | 1,8403 | 262,1 |
| `frame` | 1 | 1 | 96,727 | 10,400 | 95,9 | 99,0 | 1,004 | 1,004 | — | 139,1 |
| `frame` | 2 | 2 | 78,771 | 12,771 | 146,7 | 161,4 | 1,233 | 0,616 | 0,6227 | 217,9 |
| `frame` | 4 | 4 | 50,545 | 19,903 | 178,5 | 191,1 | 1,921 | 0,480 | 0,3608 | 374,5 |
| `frame` | **6** | **6** | **47,428** | **21,211** | **241,4** | **281,8** | **2,047** | **0,341** | **0,3862** | **535,5** |
| `frame` | 6 | 8 | 75,257 | 13,368 | 492,9 | 608,4 | 1,290 | 0,161 | 0,7430 | 691,3 |
| `frame` | 6 | 10 | 51,926 | 19,374 | 437,7 | 458,7 | 1,870 | 0,187 | 0,4831 | 851,3 |
| `frame` | 6 | 12 | 63,619 | 15,813 | 618,8 | 652,2 | 1,526 | 0,127 | 0,6239 | 1.007,6 |
| `frame-chunk` (`c=4`) | 1 | 1 | 99,121 | 10,149 | 360,0 | 377,3 | 0,980 | 0,980 | — | 146,4 |
| `frame-chunk` (`c=4`) | 2 | 2 | 77,868 | 12,919 | 563,6 | 610,8 | 1,247 | 0,623 | 0,6041 | 233,0 |
| `frame-chunk` (`c=4`) | 4 | 4 | 49,464 | 20,338 | 676,4 | 726,0 | 1,963 | 0,491 | 0,3460 | 408,2 |
| `frame-chunk` (`c=4`) | **6** | **6** | **42,845** | **23,480** | **852,4** | **934,4** | **2,266** | **0,378** | **0,3296** | **583,5** |
| `frame-chunk` (`c=4`) | 6 | 8 | 65,669 | 15,319 | 1.695,6 | 1.835,2 | 1,478 | 0,185 | 0,6301 | 757,2 |
| `frame-chunk` (`c=4`) | 6 | 10 | 46,823 | 21,485 | 1.581,3 | 1.695,8 | 2,074 | 0,207 | 0,4247 | 931,1 |
| `frame-chunk` (`c=4`) | 6 | 12 | 60,367 | 16,665 | 2.301,7 | 2.464,1 | 1,608 | 0,134 | 0,5874 | 1.105,0 |
| `pipeline` (`q=4`) | 4 | 4 | 111,809 | 8,997 | 655,5 | 726,2 | 0,868 | 0,217 | 1,2021 | 156,6 |
| `pipeline` (`q=4`) | 6 | 6 | 41,452 | 24,269 | 342,4 | 377,1 | 2,342 | 0,390 | 0,3123 | 293,5 |
| `pipeline` (`q=4`) | 6 | 8 | 34,979 | 28,760 | 369,2 | 403,0 | 2,776 | 0,347 | 0,2689 | 425,0 |
| `pipeline` (`q=4`) | **6** | **10** | **29,655** | **33,924** | **452,0** | **502,5** | **3,274** | **0,327** | **0,2283** | **571,2** |
| `pipeline` (`q=4`) | 6 | 12 | 34,935 | 28,796 | 519,1 | 582,7 | 2,779 | 0,232 | 0,3016 | 696,9 |

![So sánh FPS theo số luồng](figures/tv3_fps_vs_workers.png)
![Speedup so với Amdahl](figures/tv3_speedup_amdahl.png)
![Độ trễ trung vị và bộ nhớ đỉnh](figures/tv3_latency_memory.png)

### 3.3. Nhận xét chính cho Kiến trúc A và B
1. **Kiến trúc A (`intra-frame`) xác nhận đúng giới hạn Amdahl:** Vì YOLO chiếm `83,77%` còn TSC chỉ chiếm `0,41%`, song song hóa ROI không thể cải thiện throughput. Đổi lại, Kiến trúc A giữ **độ trễ thấp nhất (~95,5–99,5 ms ở $p \le 6$)** và **RAM thấp nhất (~139–196 MiB)**.
2. **Kiến trúc B (`frame` và `frame-chunk`) tăng tốc rõ rệt đến hết 6 nhân vật lý:**
   - Tại $p = 4$: `frame` đạt **19,903 FPS (`1,921×`)**, `frame-chunk` đạt **20,338 FPS (`1,963×`)**, **vượt xa `pipeline` 4 luồng (8,997 FPS)** vì cả 4 luồng OpenMP đều chạy YOLO (trong khi `pipeline` 4 tầng chỉ có 1 worker YOLO).
   - Tại $p = 6$: `frame` đạt **21,211 FPS (`2,047×`)**, `frame-chunk` đạt **23,480 FPS (`2,266×`, nhanh hơn `frame` +10,7%)** — cả hai đều vượt mốc mục tiêu `2×` của đề tài.
   - Đánh đổi của `frame-chunk`: vì mỗi worker nhận 4 frame và phải đợi cả lô hoàn tất trước khi ghi, **độ trễ trung vị tăng 3,5×** (`241,4 ms` → `852,4 ms`).
3. **SMT ($p = 8, 10, 12$) làm giảm hiệu năng OpenMP:** Trên CPU 6 nhân vật lý, vượt quá 6 worker gây tranh chấp ALU/cache/băng thông bộ nhớ giữa các phiên ONNX Runtime và đẩy RAM lên tới **1.105 MiB** (`frame-chunk` ở $p=12$). Chỉ số Karp–Flatt $e$ tăng rõ rệt từ `0,330` ($p=6$) lên `0,587–0,743` ($p=8..12$), chứng minh đây là **chi phí song song / tranh chấp tài nguyên**, không phải phần tuần tự.
4. **So với Kiến trúc C (`pipeline`):** Khi đủ luồng ($p \ge 6$), `pipeline` đạt đỉnh **33,924 FPS (`3,274×`)** ở `6/10` (`reader=1, YOLO=7, TSC=1, writer=1`) nhờ chồng lấp `read/write` với `YOLO` và loại bỏ barrier theo lô.

---

## 4. Trả lời Câu hỏi nghiên cứu Q3 & Trạng thái Thí nghiệm E4

> **Q3:** *Phân loại các vùng biển (ROI) trong một frame: chia `static`, chia `dynamic` hay gom thành `batch`?*

### Trả lời dựa trên số liệu thực tế hiện có:
- Trên tập `traffic_03.mp4` (1.006 frame, 333 ROI trên 296 frame — trung bình chỉ **~1,13 ROI/frame có biển**, **0,33 ROI/frame tổng thể**), toàn bộ tầng **TSC chỉ chiếm 0,400 s / 97,090 s = 0,41% thời gian chạy tuần tự** (`crop` = 0,8 ms, `pre` = 20,4 ms, `inf` = 379,2 ms).
- Do số ROI mỗi frame rất nhỏ và không đều (70,6% frame không có ROI), **chi phí đồng bộ của `dynamic` hoặc barrier OpenMP trong `intra-frame` có thể lớn ngang hoặc vượt thời gian suy luận 1 ROI (~1,14 ms/ROI)** — điều này thể hiện ngay ở việc ngay cả `static` cũng tụt xuống `9,64 FPS` tại $p=2$ và chỉ còn `5,85 FPS` tại $p=12$ (`e` tăng từ `1,00` lên `1,84`).
- **Kết luận sơ bộ cho Q3:**
  - Nếu mục tiêu là **throughput trên video giao thông thực tế**, không nên song song hóa theo ROI bằng OpenMP mà nên chuyển sang **song song theo frame (Kiến trúc B)** hoặc **pipeline (Kiến trúc C)**.
  - Trong trường hợp bắt buộc chạy trong một frame với số ROI rất nhiều (ảnh mật độ cao), **`guided` hoặc gom `batch` nhỏ** về mặt lý thuyết cân bằng tải tốt hơn `static` mà overhead thấp hơn `dynamic`.

### Trạng thái Thí nghiệm E4 — Kết quả đo thực tế trên `mbv3s.onnx`
Đã chạy thực nghiệm E4 trực tiếp trên **`mbv3s.onnx`** (ONNX Runtime 1.30.0 CPU, `intra_op=1, inter_op=1`, mỗi worker 1 session độc lập, máy 20 luồng logic, trung vị 5 lần lặp) cho 3 kịch bản phân bố ROI. Dữ liệu gốc: [e4_python_results.csv](e4_python_results.csv).

![Thí nghiệm E4 - Lập lịch phân loại ROI](figures/tv3_e4_roi_scheduling.png)

| Kịch bản (mật độ ROI) | Serial (ms) | $p$ | `static` (ms / $S$) | `dynamic` (ms / $S$) | `guided` (ms / $S$) | Lịch tốt nhất |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `traffic_03_like` (0–4 ROI/frame, 61 ROI / 70 frame) | 157,48 | 2 | 167,41 (0,941×) | 155,74 (1,011×) | 195,46 (0,806×) | ≈ Serial |
| `traffic_03_like` | 157,48 | 4 | 209,87 (0,750×) | 235,08 (0,670×) | 152,62 (1,032×) | ≈ Serial |
| `traffic_03_like` | 157,48 | 6 | 152,99 (1,029×) | 168,70 (0,933×) | 198,74 (0,792×) | ≈ Serial |
| `dense_urban_4_16` (4–16 ROI/frame, 147 ROI / 16 frame) | 441,55 | 2 | 385,86 (1,144×) | 266,87 (1,655×) | **232,69 (1,898×)** | **`guided`** |
| `dense_urban_4_16` | 441,55 | 4 | 188,40 (2,344×) | 187,39 (2,356×) | **183,58 (2,405×)** | **`guided`** |
| `dense_urban_4_16` | 441,55 | 6 | **180,52 (2,446×)** | 211,83 (2,084×) | 213,35 (2,070×) | **`static`** |
| `high_density_24` (24 ROI/frame, 240 ROI / 10 frame) | 797,24 | 2 | 423,15 (1,884×) | 430,20 (1,853×) | **370,47 (2,152×)** | **`guided`** |
| `high_density_24` | 797,24 | 4 | 331,40 (2,406×) | **251,06 (3,175×)** | 260,27 (3,063×) | **`dynamic`** |
| `high_density_24` | 797,24 | 6 | **230,09 (3,465×)** | 235,51 (3,385×) | 267,25 (2,983×) | **`static`** |

**Nhận xét chính cho Q3:**
1. Với video mật độ thấp (`traffic_03_like`, đa số frame có 0–1 ROI), **cả 3 lịch đều chỉ xoay quanh `0,67×–1,03×`** do chi phí đồng bộ luồng lấn át lợi ích song song.
2. Khi số ROI/frame tăng và không đều (`dense_urban_4_16`), **`guided` cân bằng tải và chi phí tốt nhất ở $p=2$ (`1,898×`) và $p=4$ (`2,405×`)**, còn khi $p=6$ (gần bằng số ROI trung bình/frame) **`static` ít overhead nhất (`2,446×`)**.
3. Khi số ROI chia đều cho số luồng (`high_density_24`, $p=6 \Rightarrow 4$ ROI/luồng), **`static` đạt đỉnh `3,465×`**.

> **Lưu ý phát hiện bug khi nạp cấu hình `tsc_classes_vntsdb46.yaml`:** Trong 46 lớp thật của VNTSDB46 (trích xuất từ notebook), phân bố nhóm là `1xx`: 25, `2xx`: 12, `3xx`: 3, `4xx`: 6 và **`other`: 0 lớp**. Trong khi đó, `validate_groups()` tại `src/tsc_labels.cpp` (dòng 18) đang bắt buộc cả 5 nhóm YOLO đều phải có ít nhất 1 lớp — cần sửa điều kiện này trước khi chạy `--tsc-config tsc_classes_vntsdb46.yaml` trên `traffic_sign.exe`.
>
> **Chạy E4 trên C++/OpenMP (khi có máy build):** dùng script [run_e4.ps1](run_e4.ps1) để đối chứng thêm bản OpenMP `traffic_sign.exe` trên máy Ryzen 7 7445HS.
> ```powershell
> powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\tv3_deliverables\run_e4.ps1
> ```

