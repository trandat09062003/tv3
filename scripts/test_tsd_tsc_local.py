import os
import time
import cv2
import numpy as np
import onnxruntime as ort

BASE_DIR = r"C:\Users\DELL\OneDrive - Hanoi University of Science and Technology\Desktop\2026.1\Lap Trinh Song Song\Cuối Kì"
TSD_MODEL = os.path.join(BASE_DIR, "ylv8n_best.onnx")
TSC_MODEL = os.path.join(BASE_DIR, "mbv3s.onnx")
VIDEO_IN = r"C:\Users\DELL\Downloads\19548-303403937.mp4"
VIDEO_OUT = os.path.join(BASE_DIR, "output_19548_tsd_tsc.mp4")

def letterbox(img, new_shape=(640, 640)):
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (new_shape[1] - nw) / 2, (new_shape[0] - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, r, left, top

def run_pipeline():
    if not os.path.exists(VIDEO_IN):
        print(f"Khong tim thay video: {VIDEO_IN}")
        return

    tsd_sess = ort.InferenceSession(TSD_MODEL, providers=["CPUExecutionProvider"])
    tsc_sess = ort.InferenceSession(TSC_MODEL, providers=["CPUExecutionProvider"])
    tsd_in_name = tsd_sess.get_inputs()[0].name
    tsc_in_name = tsc_sess.get_inputs()[0].name
    tsc_shape = tsc_sess.get_inputs()[0].shape  # e.g. [1, 3, 64, 64] or [1, 3, 224, 224]
    tsc_h = tsc_shape[2] if isinstance(tsc_shape[2], int) else 64
    tsc_w = tsc_shape[3] if isinstance(tsc_shape[3], int) else 64

    cap = cv2.VideoCapture(VIDEO_IN)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (w, h))

    print(f"Video: {w}x{h} | FPS: {fps:.1f} | Total frames: {total_frames}")
    print(f"TSC input size: {tsc_w}x{tsc_h}")

    t0 = time.perf_counter()
    frame_idx = 0
    total_detections = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. TSD Preprocess
        img_lb, r, pad_x, pad_y = letterbox(frame, (640, 640))
        blob = img_lb[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        # 2. TSD Inference (YOLOv8n output: [1, 4+nc, 8400])
        preds = tsd_sess.run(None, {tsd_in_name: blob})[0][0].T  # [8400, 4+nc]
        boxes_xywh = preds[:, :4]
        scores_all = preds[:, 4:]
        class_ids = np.argmax(scores_all, axis=1)
        confs = scores_all[np.arange(len(scores_all)), class_ids]

        mask = confs > 0.35
        boxes_xywh = boxes_xywh[mask]
        confs = confs[mask]

        if len(boxes_xywh) > 0:
            # Convert xywh -> xyxy in original image coords
            x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2 - pad_x) / r
            y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2 - pad_y) / r
            x2 = (boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2 - pad_x) / r
            y2 = (boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2 - pad_y) / r

            boxes_xyxy = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
            indices = cv2.dnn.NMSBoxes(boxes_xyxy, confs.tolist(), 0.35, 0.45)

            if len(indices) > 0:
                for idx in indices.flatten():
                    bx1 = max(0, int(x1[idx]))
                    by1 = max(0, int(y1[idx]))
                    bx2 = min(w, int(x2[idx]))
                    by2 = min(h, int(y2[idx]))
                    if bx2 <= bx1 or by2 <= by1:
                        continue

                    # 3. TSC Inference on cropped ROI
                    crop = frame[by1:by2, bx1:bx2]
                    crop_resized = cv2.resize(crop, (tsc_w, tsc_h))
                    crop_blob = crop_resized[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
                    crop_blob = np.expand_dims(crop_blob, axis=0)
                    tsc_logits = tsc_sess.run(None, {tsc_in_name: crop_blob})[0][0]
                    tsc_cls = int(np.argmax(tsc_logits))

                    total_detections += 1
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                    cv2.putText(frame, f"CLS:{tsc_cls} ({confs[idx]:.2f})", (bx1, max(15, by1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        writer.write(frame)
        frame_idx += 1

    elapsed = time.perf_counter() - t0
    cap.release()
    writer.release()

    print(f"Done! Processed {frame_idx} frames in {elapsed:.2f}s ({frame_idx / elapsed:.2f} FPS)")
    print(f"Total traffic sign detections: {total_detections}")
    print(f"Saved output video: {VIDEO_OUT}")

if __name__ == "__main__":
    run_pipeline()

