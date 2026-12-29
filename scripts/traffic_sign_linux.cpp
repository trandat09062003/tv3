#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <omp.h>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static double get_peak_ram_mib() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            iss >> kb;
            return kb / 1024.0;
        }
    }
    return 0.0;
}

struct Detection {
    cv::Rect box;
    float conf = 0.0f;
    int det_cls = -1;
    int tsc_cls = -1;
};

struct FrameResult {
    int frame_id = -1;
    cv::Mat frame;
    std::vector<Detection> dets;
    double pre_ms = 0.0;
    double inf_ms = 0.0;
    double nms_ms = 0.0;
    double tsc_ms = 0.0;
    double draw_ms = 0.0;
    Clock::time_point t_read_start;
    double latency_ms = 0.0;
};

struct LetterboxInfo {
    float scale = 1.0f;
    int pad_x = 0;
    int pad_y = 0;
};

static cv::Mat letterbox(const cv::Mat& img, int dst_size, LetterboxInfo& info) {
    int h = img.rows, w = img.cols;
    float r = std::min(static_cast<float>(dst_size) / h, static_cast<float>(dst_size) / w);
    int nw = static_cast<int>(std::round(w * r));
    int nh = static_cast<int>(std::round(h * r));
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
    int dw = (dst_size - nw) / 2;
    int dh = (dst_size - nh) / 2;
    int top = dh, bottom = dst_size - nh - top;
    int left = dw, right = dst_size - nw - left;
    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    info = {r, left, top};
    return padded;
}

struct WorkerSessions {
    std::unique_ptr<Ort::Session> yolo;
    std::unique_ptr<Ort::Session> tsc;
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<float> yolo_buf;
    std::vector<float> tsc_buf;

    WorkerSessions(Ort::Env& env, const std::string& yolo_path, const std::string& tsc_path, bool load_yolo = true) {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (load_yolo) {
            yolo = std::make_unique<Ort::Session>(env, yolo_path.c_str(), opts);
            yolo_buf.resize(3 * 640 * 640);
        }
        tsc = std::make_unique<Ort::Session>(env, tsc_path.c_str(), opts);
        tsc_buf.resize(3 * 112 * 112);
    }

    int classify_roi(const cv::Mat& frame, const cv::Rect& box) {
        cv::Rect valid = box & cv::Rect(0, 0, frame.cols, frame.rows);
        if (valid.width <= 1 || valid.height <= 1) return -1;
        cv::Mat crop = frame(valid);
        cv::Mat resized;
        cv::resize(crop, resized, cv::Size(112, 112), 0, 0, cv::INTER_LINEAR);

        // RGB + ImageNet normalization (matching training-classify-mobilenetv3-small.ipynb)
        const float mean[3] = {0.485f, 0.456f, 0.406f};
        const float stdv[3] = {0.229f, 0.224f, 0.225f};
        const int area = 112 * 112;
        for (int y = 0; y < 112; ++y) {
            const cv::Vec3b* row = resized.ptr<cv::Vec3b>(y);
            for (int x = 0; x < 112; ++x) {
                int idx = y * 112 + x;
                float r = (row[x][2] / 255.0f - mean[0]) / stdv[0];
                float g = (row[x][1] / 255.0f - mean[1]) / stdv[1];
                float b = (row[x][0] / 255.0f - mean[2]) / stdv[2];
                tsc_buf[idx] = r;
                tsc_buf[area + idx] = g;
                tsc_buf[2 * area + idx] = b;
            }
        }
        std::array<int64_t, 4> shape = {1, 3, 112, 112};
        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
            mem_info, tsc_buf.data(), tsc_buf.size(), shape.data(), shape.size());
        const char* in_names[] = {"input"};
        const char* out_names[] = {"output"};
        auto outs = tsc->Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);
        const float* logits = outs[0].GetTensorData<float>();
        int best = 0;
        for (int c = 1; c < 46; ++c) {
            if (logits[c] > logits[best]) best = c;
        }
        return best;
    }

    void detect_yolo(const cv::Mat& frame, std::vector<Detection>& dets,
                     double& pre_ms, double& inf_ms, double& nms_ms,
                     float conf_thres = 0.35f, float nms_thres = 0.45f) {
        auto t0 = Clock::now();
        LetterboxInfo lb;
        cv::Mat img_lb = letterbox(frame, 640, lb);
        const int area = 640 * 640;
        for (int y = 0; y < 640; ++y) {
            const cv::Vec3b* row = img_lb.ptr<cv::Vec3b>(y);
            for (int x = 0; x < 640; ++x) {
                int idx = y * 640 + x;
                yolo_buf[idx] = row[x][2] / 255.0f;
                yolo_buf[area + idx] = row[x][1] / 255.0f;
                yolo_buf[2 * area + idx] = row[x][0] / 255.0f;
            }
        }
        pre_ms = ms_since(t0);

        auto t1 = Clock::now();
        std::array<int64_t, 4> shape = {1, 3, 640, 640};
        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
            mem_info, yolo_buf.data(), yolo_buf.size(), shape.data(), shape.size());
        const char* in_names[] = {"images"};
        const char* out_names[] = {"output0"};
        auto outs = yolo->Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);
        inf_ms = ms_since(t1);

        auto t2 = Clock::now();
        const float* data = outs[0].GetTensorData<float>(); // [1, 9, 8400]
        constexpr int N = 8400;
        constexpr int NC = 5;
        std::vector<cv::Rect> raw_boxes;
        std::vector<float> raw_confs;
        std::vector<int> raw_clss;

        for (int i = 0; i < N; ++i) {
            float best_score = 0.0f;
            int best_cls = -1;
            for (int c = 0; c < NC; ++c) {
                float s = data[(4 + c) * N + i];
                if (s > best_score) {
                    best_score = s;
                    best_cls = c;
                }
            }
            if (best_score < conf_thres) continue;
            float cx = data[0 * N + i];
            float cy = data[1 * N + i];
            float bw = data[2 * N + i];
            float bh = data[3 * N + i];
            int x1 = std::max(0, static_cast<int>(std::round((cx - bw * 0.5f - lb.pad_x) / lb.scale)));
            int y1 = std::max(0, static_cast<int>(std::round((cy - bh * 0.5f - lb.pad_y) / lb.scale)));
            int x2 = std::min(frame.cols, static_cast<int>(std::round((cx + bw * 0.5f - lb.pad_x) / lb.scale)));
            int y2 = std::min(frame.rows, static_cast<int>(std::round((cy + bh * 0.5f - lb.pad_y) / lb.scale)));
            if (x2 > x1 && y2 > y1) {
                raw_boxes.emplace_back(x1, y1, x2 - x1, y2 - y1);
                raw_confs.push_back(best_score);
                raw_clss.push_back(best_cls);
            }
        }
        std::vector<int> keep;
        cv::dnn::NMSBoxes(raw_boxes, raw_confs, conf_thres, nms_thres, keep);
        dets.clear();
        for (int idx : keep) {
            dets.push_back({raw_boxes[idx], raw_confs[idx], raw_clss[idx], -1});
        }
        nms_ms = ms_since(t2);
    }
};

static double draw_detections(cv::Mat& frame, const std::vector<Detection>& dets) {
    auto t0 = Clock::now();
    for (const auto& d : dets) {
        cv::rectangle(frame, d.box, cv::Scalar(0, 255, 0), 2);
        std::ostringstream oss;
        oss << "CLS:" << d.tsc_cls << " (" << std::fixed << std::setprecision(2) << d.conf << ")";
        cv::putText(frame, oss.str(), cv::Point(d.box.x, std::max(18, d.box.y - 5)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 0), 2);
    }
    return ms_since(t0);
}

template <typename T>
class BoundedQueue {
    std::queue<T> q_;
    size_t cap_;
    bool closed_ = false;
    std::mutex mtx_;
    std::condition_variable not_full_;
    std::condition_variable not_empty_;

public:
    explicit BoundedQueue(size_t cap) : cap_(cap) {}

    bool push(T item) {
        std::unique_lock<std::mutex> lk(mtx_);
        not_full_.wait(lk, [&] { return q_.size() < cap_ || closed_; });
        if (closed_) return false;
        q_.push(std::move(item));
        not_empty_.notify_one();
        return true;
    }

    bool pop(T& out) {
        std::unique_lock<std::mutex> lk(mtx_);
        not_empty_.wait(lk, [&] { return !q_.empty() || closed_; });
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop();
        not_full_.notify_one();
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lk(mtx_);
        closed_ = true;
        not_full_.notify_all();
        not_empty_.notify_all();
    }
};

struct RunStats {
    int frames = 0;
    int total_dets = 0;
    double total_s = 0.0;
    double read_ms = 0.0, pre_ms = 0.0, inf_ms = 0.0, nms_ms = 0.0, tsc_ms = 0.0, draw_ms = 0.0, write_ms = 0.0;
    std::vector<double> latencies;
};

static void print_stats(const std::string& mode, int threads, const RunStats& st, const std::string& csv_out) {
    std::vector<double> lat = st.latencies;
    std::sort(lat.begin(), lat.end());
    double med = lat.empty() ? 0.0 : lat[lat.size() / 2];
    double p95 = lat.empty() ? 0.0 : lat[static_cast<size_t>(lat.size() * 0.95)];
    double fps = st.total_s > 0 ? st.frames / st.total_s : 0.0;
    double ram = get_peak_ram_mib();

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Mode: " << mode << " | Threads: " << threads
              << " | Frames: " << st.frames << " | Dets: " << st.total_dets << "\n";
    std::cout << "Total: " << st.total_s << " s | Throughput: " << fps << " FPS\n";
    std::cout << "Latency median: " << med << " ms | p95: " << p95 << " ms | Peak RAM: " << ram << " MiB\n";
    std::cout << "Stages (ms): read=" << st.read_ms << ", pre=" << st.pre_ms
              << ", inf=" << st.inf_ms << ", nms=" << st.nms_ms
              << ", tsc=" << st.tsc_ms << ", draw=" << st.draw_ms << ", write=" << st.write_ms << "\n";

    if (!csv_out.empty()) {
        bool exists = std::ifstream(csv_out).good();
        std::ofstream f(csv_out, std::ios::app);
        if (!exists) {
            f << "mode,threads,frames,dets,total_s,fps,med_ms,p95_ms,read_ms,pre_ms,inf_ms,nms_ms,tsc_ms,draw_ms,write_ms,ram_mib\n";
        }
        f << std::fixed << std::setprecision(4)
          << mode << "," << threads << "," << st.frames << "," << st.total_dets << ","
          << st.total_s << "," << fps << "," << med << "," << p95 << ","
          << st.read_ms << "," << st.pre_ms << "," << st.inf_ms << "," << st.nms_ms << ","
          << st.tsc_ms << "," << st.draw_ms << "," << st.write_ms << "," << ram << "\n";
    }
}

int main(int argc, char** argv) {
    cv::setNumThreads(1);

    std::string mode = "serial";
    std::string input_path = "19548-303403937.mp4";
    std::string output_path = "";
    std::string yolo_path = "ylv8n_best.onnx";
    std::string tsc_path = "mbv3s.onnx";
    std::string schedule = "guided";
    std::string csv_out = "";
    int threads = 1;
    int chunk_size = 4;
    int queue_size = 4;
    int max_frames = -1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--mode") mode = next();
        else if (a == "--input") input_path = next();
        else if (a == "--output") output_path = next();
        else if (a == "--yolo-model") yolo_path = next();
        else if (a == "--tsc-model") tsc_path = next();
        else if (a == "--schedule") schedule = next();
        else if (a == "--csv") csv_out = next();
        else if (a == "--threads") threads = std::max(1, std::stoi(next()));
        else if (a == "--chunk-size") chunk_size = std::max(1, std::stoi(next()));
        else if (a == "--queue-size") queue_size = std::max(1, std::stoi(next()));
        else if (a == "--max-frames") max_frames = std::stoi(next());
    }

    cv::VideoCapture cap(input_path);
    if (!cap.isOpened()) {
        std::cerr << "Khong mo duoc video: " << input_path << "\n";
        return 1;
    }
    double vfps = cap.get(cv::CAP_PROP_FPS);
    if (vfps <= 0) vfps = 30.0;
    int vw = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int vh = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

    cv::VideoWriter writer;
    bool write_vid = !output_path.empty();
    if (write_vid) {
        writer.open(output_path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), vfps, cv::Size(vw, vh));
    }

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "tsd_tsc_linux");
    RunStats st;
    auto t_global = Clock::now();

    if (mode == "serial") {
        WorkerSessions sess(env, yolo_path, tsc_path, true);
        while (max_frames < 0 || st.frames < max_frames) {
            auto t_frame0 = Clock::now();
            cv::Mat frame;
            if (!cap.read(frame) || frame.empty()) break;
            st.read_ms += ms_since(t_frame0);

            std::vector<Detection> dets;
            double pre_ms = 0, inf_ms = 0, nms_ms = 0;
            sess.detect_yolo(frame, dets, pre_ms, inf_ms, nms_ms);
            st.pre_ms += pre_ms; st.inf_ms += inf_ms; st.nms_ms += nms_ms;

            auto t_tsc = Clock::now();
            for (auto& d : dets) d.tsc_cls = sess.classify_roi(frame, d.box);
            st.tsc_ms += ms_since(t_tsc);

            st.draw_ms += draw_detections(frame, dets);
            if (write_vid) {
                auto tw = Clock::now();
                writer.write(frame);
                st.write_ms += ms_since(tw);
            }
            st.latencies.push_back(ms_since(t_frame0));
            st.total_dets += static_cast<int>(dets.size());
            st.frames++;
        }
    } else if (mode == "intra-frame") {
        omp_set_num_threads(threads);
        WorkerSessions main_yolo(env, yolo_path, tsc_path, true);
        std::vector<std::unique_ptr<WorkerSessions>> tsc_workers;
        for (int w = 0; w < threads; ++w)
            tsc_workers.push_back(std::make_unique<WorkerSessions>(env, yolo_path, tsc_path, false));

        while (max_frames < 0 || st.frames < max_frames) {
            auto t_frame0 = Clock::now();
            cv::Mat frame;
            if (!cap.read(frame) || frame.empty()) break;
            st.read_ms += ms_since(t_frame0);

            std::vector<Detection> dets;
            double pre_ms = 0, inf_ms = 0, nms_ms = 0;
            main_yolo.detect_yolo(frame, dets, pre_ms, inf_ms, nms_ms);
            st.pre_ms += pre_ms; st.inf_ms += inf_ms; st.nms_ms += nms_ms;

            int M = static_cast<int>(dets.size());
            if (M > 0) {
                auto t_tsc = Clock::now();
                if (schedule == "static") {
                    #pragma omp parallel for schedule(static, 1)
                    for (int i = 0; i < M; ++i)
                        dets[i].tsc_cls = tsc_workers[omp_get_thread_num()]->classify_roi(frame, dets[i].box);
                } else if (schedule == "dynamic") {
                    #pragma omp parallel for schedule(dynamic, 1)
                    for (int i = 0; i < M; ++i)
                        dets[i].tsc_cls = tsc_workers[omp_get_thread_num()]->classify_roi(frame, dets[i].box);
                } else {
                    #pragma omp parallel for schedule(guided, 1)
                    for (int i = 0; i < M; ++i)
                        dets[i].tsc_cls = tsc_workers[omp_get_thread_num()]->classify_roi(frame, dets[i].box);
                }
                st.tsc_ms += ms_since(t_tsc);
            }

            st.draw_ms += draw_detections(frame, dets);
            if (write_vid) {
                auto tw = Clock::now();
                writer.write(frame);
                st.write_ms += ms_since(tw);
            }
            st.latencies.push_back(ms_since(t_frame0));
            st.total_dets += M;
            st.frames++;
        }
    } else if (mode == "frame" || mode == "frame-chunk") {
        omp_set_num_threads(threads);
        int batch_cap = (mode == "frame") ? threads : (threads * chunk_size);
        std::vector<std::unique_ptr<WorkerSessions>> workers;
        for (int w = 0; w < threads; ++w)
            workers.push_back(std::make_unique<WorkerSessions>(env, yolo_path, tsc_path, true));

        bool eof = false;
        while (!eof && (max_frames < 0 || st.frames < max_frames)) {
            std::vector<FrameResult> batch;
            batch.reserve(batch_cap);
            for (int b = 0; b < batch_cap; ++b) {
                if (max_frames >= 0 && st.frames + static_cast<int>(batch.size()) >= max_frames) { eof = true; break; }
                FrameResult fr;
                fr.t_read_start = Clock::now();
                if (!cap.read(fr.frame) || fr.frame.empty()) { eof = true; break; }
                st.read_ms += ms_since(fr.t_read_start);
                fr.frame_id = st.frames + static_cast<int>(batch.size());
                batch.push_back(std::move(fr));
            }
            if (batch.empty()) break;

            int B = static_cast<int>(batch.size());
            if (mode == "frame") {
                #pragma omp parallel for schedule(dynamic, 1)
                for (int i = 0; i < B; ++i) {
                    auto& w = *workers[omp_get_thread_num()];
                    w.detect_yolo(batch[i].frame, batch[i].dets, batch[i].pre_ms, batch[i].inf_ms, batch[i].nms_ms);
                    auto tt = Clock::now();
                    for (auto& d : batch[i].dets) d.tsc_cls = w.classify_roi(batch[i].frame, d.box);
                    batch[i].tsc_ms = ms_since(tt);
                }
            } else {
                int num_chunks = (B + chunk_size - 1) / chunk_size;
                #pragma omp parallel for schedule(dynamic, 1)
                for (int c = 0; c < num_chunks; ++c) {
                    auto& w = *workers[omp_get_thread_num()];
                    int start = c * chunk_size;
                    int end = std::min(B, start + chunk_size);
                    for (int i = start; i < end; ++i) {
                        w.detect_yolo(batch[i].frame, batch[i].dets, batch[i].pre_ms, batch[i].inf_ms, batch[i].nms_ms);
                        auto tt = Clock::now();
                        for (auto& d : batch[i].dets) d.tsc_cls = w.classify_roi(batch[i].frame, d.box);
                        batch[i].tsc_ms = ms_since(tt);
                    }
                }
            }

            for (int i = 0; i < B; ++i) {
                st.pre_ms += batch[i].pre_ms;
                st.inf_ms += batch[i].inf_ms;
                st.nms_ms += batch[i].nms_ms;
                st.tsc_ms += batch[i].tsc_ms;
                st.draw_ms += draw_detections(batch[i].frame, batch[i].dets);
                if (write_vid) {
                    auto tw = Clock::now();
                    writer.write(batch[i].frame);
                    st.write_ms += ms_since(tw);
                }
                st.latencies.push_back(ms_since(batch[i].t_read_start));
                st.total_dets += static_cast<int>(batch[i].dets.size());
                st.frames++;
            }
        }
    } else if (mode == "pipeline") {
        // Kien truc C: 1 Reader -> Q1 -> N YOLO workers -> Q2 -> 1 TSC worker -> Q3 -> 1 Writer (Reorder Buffer)
        int num_yolo = std::max(1, threads - 3);
        BoundedQueue<FrameResult> q1(queue_size), q2(queue_size), q3(queue_size);
        std::atomic<int> yolo_done{0};
        std::mutex stats_mtx;

        // Stage 1: Reader
        std::thread t_reader([&] {
            int id = 0;
            while (max_frames < 0 || id < max_frames) {
                FrameResult fr;
                fr.t_read_start = Clock::now();
                if (!cap.read(fr.frame) || fr.frame.empty()) break;
                double rms = ms_since(fr.t_read_start);
                { std::lock_guard<std::mutex> lk(stats_mtx); st.read_ms += rms; }
                fr.frame_id = id++;
                q1.push(std::move(fr));
            }
            q1.close();
        });

        // Stage 2: YOLO workers
        std::vector<std::thread> t_yolos;
        for (int w = 0; w < num_yolo; ++w) {
            t_yolos.emplace_back([&] {
                WorkerSessions sess(env, yolo_path, tsc_path, true);
                FrameResult fr;
                while (q1.pop(fr)) {
                    sess.detect_yolo(fr.frame, fr.dets, fr.pre_ms, fr.inf_ms, fr.nms_ms);
                    q2.push(std::move(fr));
                }
                if (++yolo_done == num_yolo) q2.close();
            });
        }

        // Stage 3: TSC worker
        std::thread t_tsc([&] {
            WorkerSessions sess(env, yolo_path, tsc_path, false);
            FrameResult fr;
            while (q2.pop(fr)) {
                auto tt = Clock::now();
                for (auto& d : fr.dets) d.tsc_cls = sess.classify_roi(fr.frame, d.box);
                fr.tsc_ms = ms_since(tt);
                q3.push(std::move(fr));
            }
            q3.close();
        });

        // Stage 4: Writer + Reorder buffer
        std::thread t_writer([&] {
            std::map<int, FrameResult> reorder;
            int next_id = 0;
            FrameResult fr;
            while (q3.pop(fr)) {
                reorder[fr.frame_id] = std::move(fr);
                while (reorder.count(next_id)) {
                    auto it = reorder.find(next_id);
                    auto& cur = it->second;
                    double dms = draw_detections(cur.frame, cur.dets);
                    double wms = 0.0;
                    if (write_vid) {
                        auto tw = Clock::now();
                        writer.write(cur.frame);
                        wms = ms_since(tw);
                    }
                    double lat = ms_since(cur.t_read_start);
                    {
                        std::lock_guard<std::mutex> lk(stats_mtx);
                        st.pre_ms += cur.pre_ms;
                        st.inf_ms += cur.inf_ms;
                        st.nms_ms += cur.nms_ms;
                        st.tsc_ms += cur.tsc_ms;
                        st.draw_ms += dms;
                        st.write_ms += wms;
                        st.latencies.push_back(lat);
                        st.total_dets += static_cast<int>(cur.dets.size());
                        st.frames++;
                    }
                    reorder.erase(it);
                    next_id++;
                }
            }
        });

        t_reader.join();
        for (auto& t : t_yolos) t.join();
        t_tsc.join();
        t_writer.join();
    } else {
        std::cerr << "Che do khong hop le: " << mode << "\n";
        return 1;
    }

    st.total_s = ms_since(t_global) / 1000.0;
    cap.release();
    if (write_vid) writer.release();
    print_stats(mode + (mode == "intra-frame" ? "_" + schedule : ""), threads, st, csv_out);
    return 0;
}
