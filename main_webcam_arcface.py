"""Webcam Face Matching: MTCNN + ArcFace + Optical Flow nhiều khuôn mặt.

Chạy từ thư mục gốc: python main_webcam_arcface.py --reference data/reference/my_face.jpg
Lưu ý: ngưỡng 0.2584 là tham khảo từ LFW, KHÔNG phải ngưỡng xác thực bảo mật.
"""
from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2

from src.camera import Camera
from src.config import CAMERA_ID, REFERENCE_PATH
from src.face_tracker import OpticalFlowTracker
from src.frame_sync import calculate_iou


# Đây là số tham khảo từ thực nghiệm LFW của người dùng; cần hiệu chỉnh lại
# với camera, điều kiện sáng và mức chấp nhận false positive của ứng dụng.
EXPERIMENTAL_LFW_THRESHOLD = 0.2584


@dataclass
class LiveFace:
    track_id: int
    tracker: OpticalFlowTracker
    label: str
    similarity: float
    updated_at: float


def propagate_to_current(history, source_id, source_box):
    """Đưa box từ snapshot chạy MTCNN về frame MỚI NHẤT bằng optical flow.

    Nếu theo dõi không đáng tin cậy, bỏ kết quả thay vì vẽ box cũ đứng yên.
    """
    sequence = [(i, f) for i, f in history if i >= source_id]
    if not sequence or sequence[0][0] != source_id:
        return None
    tracker = OpticalFlowTracker()
    try:
        if not tracker.initialize(sequence[0][1], source_box):
            return None
        for _, frame in sequence[1:]:
            if tracker.update(frame) is None:
                return None
    except (ValueError, cv2.error):
        return None
    return tracker.box


def associate_tracks(old_tracks, boxes, min_iou=0.25):
    """Greedy one-to-one IoU: không cho hai detection nhận cùng một Track ID."""
    candidates = []
    for idx, box in enumerate(boxes):
        for tid, tracked in old_tracks.items():
            if tracked.tracker.box is None:
                continue
            score = calculate_iou(box, tracked.tracker.box)
            if score >= min_iou:
                candidates.append((score, idx, tid))
    matched = {}
    occupied_ids = set()
    for _, idx, tid in sorted(candidates, reverse=True):
        if idx not in matched and tid not in occupied_ids:
            matched[idx] = tid
            occupied_ids.add(tid)
    return matched


def recognize_snapshot(recognizer, snapshot):
    """Chỉ chạy một job nặng trong background; không truy cập webcam từ thread."""
    start = time.perf_counter()
    predictions = recognizer.recognize(snapshot)
    return predictions, time.perf_counter() - start


def draw_overlay(frame, tracks, fps, threshold, waiting):
    cv2.putText(frame, f"ArcFace | FPS {fps:.1f} | threshold {threshold:.3f}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
    cv2.putText(frame, "Q: Quit | R: Re-detect" + (" | Detecting..." if waiting else ""),
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1)
    for face in tracks.values():
        if not face.tracker.is_tracking or face.tracker.box is None:
            continue
        x, y, w, h = face.tracker.box
        color = (0, 220, 0) if face.label == "Matched" else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"ID {face.track_id} {face.label} {face.similarity:.3f}"
        cv2.putText(frame, label, (x, max(72, y - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def run(args):
    # Import nặng đặt ở đây để module có thể chạy unit tests mà không cần load weights.
    from src.face_recognizer import FaceRecognizer

    reference = cv2.imread(str(args.reference))
    if reference is None:
        raise FileNotFoundError(f"Không đọc được ảnh reference: {args.reference}")

    recognizer = FaceRecognizer(model_name="ArcFace", threshold=args.threshold)
    recognizer.register(reference)
    if recognizer.reference_embedding is None or len(recognizer.reference_embedding) != 512:
        raise RuntimeError("ArcFace reference embedding không phải 512D")
    print(f"Registered ArcFace reference. threshold={args.threshold:.4f}")
    print("Lưu ý: threshold thử nghiệm LFW không được coi là ngưỡng bảo mật.")

    camera = Camera(camera_id=args.camera)
    if not camera.open():
        raise RuntimeError(f"Không mở được webcam camera_id={args.camera}")
    if camera.cap is not None:
        camera.cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    history = deque(maxlen=args.history_frames)
    tracks: dict[int, LiveFace] = {}
    next_id = 1
    future = None
    pending = None
    frame_id = 0
    last_submit = 0.0
    prev_frame_time = time.perf_counter()
    fps = 0.0
    successes = 0
    rejected = 0
    failed_jobs = 0
    last_latency = float('nan')
    records = []
    no_faces = 0

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            while True:
                ret, original = camera.read_frame()
                if not ret:
                    print("Không đọc được frame webcam")
                    break
                # Giữ cùng kích thước frame giữa nhận diện và optical flow.
                h, w = original.shape[:2]
                factor = min(1.0, args.width / w) if w else 1.0
                frame = cv2.resize(original, (int(w * factor), int(h * factor))) if factor < 1 else original
                now = time.perf_counter()
                frame_id += 1
                history.append((frame_id, frame.copy()))
                delta = max(1e-6, now - prev_frame_time)
                fps = (0.9 * fps + 0.1 / delta) if fps else 1.0 / delta
                prev_frame_time = now

                # Box di chuyển theo từng frame; không dùng tọa độ cũ của snapshot.
                for tid, tracked in list(tracks.items()):
                    if now - tracked.updated_at > args.track_ttl:
                        del tracks[tid]
                    elif tracked.tracker.update(frame) is None:
                        del tracks[tid]

                if future is not None and future.done():
                    source = pending
                    try:
                        results, last_latency = future.result()
                    except Exception as exc:
                        failed_jobs += 1
                        print(f"[Recognition error {failed_jobs}] {type(exc).__name__}: {exc}")
                        results = None
                    future = None
                    pending = None

                    if results is not None and now - source["submitted_at"] <= args.max_result_age:
                        if not results:
                            no_faces += 1
                            if no_faces >= 2:
                                tracks.clear()
                        else:
                            no_faces = 0
                            propagated = []
                            for result in results:
                                box = propagate_to_current(history, source["frame_id"], result["box"])
                                if box is not None:
                                    propagated.append((box, result))
                                else:
                                    rejected += 1
                            matches = associate_tracks(tracks, [box for box, _ in propagated])
                            for idx, (box, result) in enumerate(propagated):
                                new_tracker = OpticalFlowTracker()
                                if not new_tracker.initialize(frame, box):
                                    rejected += 1
                                    continue
                                tid = matches.get(idx)
                                if tid is None:
                                    tid, next_id = next_id, next_id + 1
                                tracks[tid] = LiveFace(
                                    track_id=tid, tracker=new_tracker,
                                    label=result["label"], similarity=float(result["similarity"]),
                                    updated_at=now,
                                )
                                successes += 1
                    elif results is not None:
                        rejected += len(results)

                # Chỉ gửi một ảnh khi worker trống; không tạo hàng đợi làm trễ hình.
                if future is None and now - last_submit >= args.recognition_interval:
                    pending = {"frame_id": frame_id, "submitted_at": now}
                    future = pool.submit(recognize_snapshot, recognizer, frame.copy())
                    last_submit = now

                canvas = frame.copy()
                draw_overlay(canvas, tracks, fps, args.threshold, future is not None)
                cv2.imshow("Lab 5 | MTCNN + ArcFace | Q to quit", canvas)
                key = cv2.waitKey(1) & 0xff
                if key == ord('q'):
                    break
                if key == ord('r'):
                    tracks.clear()
                    history.clear()
                    history.append((frame_id, frame.copy()))

                if args.metrics:
                    records.append({
                        "frame_id": frame_id,
                        "seconds": round(now, 4),
                        "display_fps": round(fps, 2),
                        "visible_tracks": len(tracks),
                        "recognition_latency_ms": round(last_latency * 1000, 2)
                        if last_latency == last_latency else "",
                    })
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if args.metrics:
            path = Path(args.metrics)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=[
                    "frame_id", "seconds", "display_fps", "visible_tracks",
                    "recognition_latency_ms"
                ])
                writer.writeheader()
                writer.writerows(records)
            print(f"Webcam log: {path}")
        print(f"Summary: frames={frame_id}, accepted_faces={successes}, "
              f"rejected_boxes={rejected}, recognition_errors={failed_jobs}")



def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Lab 5 ArcFace webcam")

    # Cấu hình đầu vào và camera
    parser.add_argument("--reference", type=Path, default=Path(REFERENCE_PATH))
    parser.add_argument("--camera", type=int, default=CAMERA_ID)
    parser.add_argument("--threshold", type=float, default=EXPERIMENTAL_LFW_THRESHOLD)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)

    # Cấu hình recognition và tracking
    parser.add_argument("--recognition-interval", type=float, default=0.75)
    parser.add_argument("--max-result-age", type=float, default=2.5)
    parser.add_argument("--track-ttl", type=float, default=2.5)
    parser.add_argument("--history-frames", type=int, default=90)

    # Đường dẫn lưu kết quả benchmark
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("outputs/benchmark/arcface_webcam_frames.csv"),
    )

    args = parser.parse_args(argv)

    # Kiểm tra giá trị cấu hình trước khi khởi động webcam
    if not (-1 <= args.threshold <= 1):
        parser.error("--threshold phải trong [-1, 1]")

    if args.width <= 0 or args.height <= 0:
        parser.error("--width và --height phải > 0")

    if (
        args.recognition_interval <= 0
        or args.max_result_age <= 0
        or args.track_ttl <= 0
    ):
        parser.error(
            "--recognition-interval, --max-result-age, --track-ttl phải > 0"
        )

    if args.history_frames < 2:
        parser.error("--history-frames phải >= 2")

    return args


if __name__ == "__main__":
    run(parse_args())
