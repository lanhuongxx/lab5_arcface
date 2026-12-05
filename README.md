# Lab 5 — Face Matching bằng ArcFace (Computer Vision)

**Bài toán:** Face Verification (xác định hai ảnh có cùng danh tính không). **Mô hình chính:** ArcFace pretrained qua DeepFace; MTCNN phát hiện mặt, custom alignment, cosine similarity và threshold. FaceNet được giữ như tuỳ chọn cũ (`FaceEmbedder('Facenet')`) để kiểm tra tương thích, **không phải trọng tâm bài nộp**.

## Quy trình của giảng viên

1. **Load pretrained ArcFace** — `src/face_embedder.py`.
2. **Preprocessing** — `src/face_detector.py` (MTCNN) → `src/face_alignment.py` (crop 160×160) → DeepFace resize và normalization theo `ArcFace`.
3. **Embedding** — ArcFace trả 512D.
4. **Training nếu cần** — không thực hiện; weights pretrained.
5. **Matching** — cosine similarity giữa embedding tham chiếu và embedding mới.
6. **Threshold** — quyết định `Matched`/`Unknown`, mặc định **0.70 chỉ là ngưỡng demo**, chưa được hiệu chỉnh cho ArcFace.

**Ba giai đoạn notebook:** `DATA → MODEL → EVALUATION`, file duy nhất `notebooks/Lab05_ArcFace_Face_Matching.ipynb`. Chứa lý thuyết, code minh họa, checkpoint, biểu đồ và phân tích lỗi. Các notebook Georgia Tech/FaceNet được đưa vào `archive/legacy_notebooks/` để bảo tồn lịch sử.

## Dữ liệu

Dùng LFW Kaggle: https://www.kaggle.com/datasets/jessicali9530/lfw-dataset

Lưu dữ liệu trên máy (KHÔNG đưa vào ZIP phát hành):

```text
data/lfw/
  lfw-deepfunneled/
    Aaron_Eckhart/
      Aaron_Eckhart_0001.jpg
    ...
  pairs.csv
  other_original_csv_files...
data/reference/my_face.jpg     # Ảnh riêng để chạy webcam
```

Bộ này là **deepfunneled (đã pre-aligned một phần)**; đánh giá không chứng minh toàn bộ pipeline hoạt động tốt trên ảnh gốc chưa chỉnh. `pairs.csv` phải có schema kiểu LFW (cặp cùng người: tên, ảnh 1, ảnh 2; cặp khác người: tên1, ảnh1, tên2, ảnh2); bộ đọc báo lỗi rõ nếu định dạng không khớp. Cặp lỗi phát hiện/embedding được lưu trong kết quả, không bỏ qua âm thầm.

## Cài đặt và chạy Windows (PowerShell)

```powershell
cd C:\Users\NAO\Downloads\lab5_face_ID
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest tests\ -v
python -m scripts.evaluate_lfw --limit 20
python -m scripts.evaluate_lfw
jupyter notebook notebooks\Lab05_ArcFace_Face_Matching.ipynb
```

Nếu đã có `.venv` đang chạy tốt, chỉ dùng `pip install -r requirements.txt` khi thực sự cần; vì file này là snapshot nhiều gói với các phụ thuộc nặng, có thể tạo xung đột môi trường. Lần đầu ArcFace chạy có thể tải weights. Notebook cần `notebook`, `pandas`, `matplotlib`, `scikit-learn` ngoài các gói suy luận.

**Kết quả script:**

```text
outputs/evaluation/lfw_arcface_pairs.csv
outputs/evaluation/lfw_arcface_summary.json
```

Chỉ số `accuracy_scored` tính trên cặp chạy thành công, còn `end_to_end_success_rate` tính cặp lỗi preprocessing là thất bại. Không gọi kết quả `--limit 20` là đánh giá toàn bộ LFW. Ngưỡng mặc định 0.70 được chốt trước thử nghiệm; muốn tune ngưỡng phải có validation/cross-validation riêng và không làm rò rỉ test.

## Webcam

`python main.py` dùng **ArcFace mặc định** qua `src/config.py`. Trước khi chạy webcam, cần có `data/reference/my_face.jpg`. File `main.py` **chỉ theo dõi một khuôn mặt tại một thời điểm** (chủ động từ chối khi phát hiện ≥2 mặt); không được giới thiệu là multi-person identification. `benchmark_webcam.py` dùng tracking khác và có thể khác hành vi ứng dụng thực. Phải **đo lại benchmark với ArcFace**; các số đo FaceNet cũ không còn áp dụng.

## Giới hạn và tính tái lập

- Chưa chạy model ArcFace thực tế trong môi trường tạo bản phát hành (không có DeepFace pretrained weights/LFW/webcam tại đây): không có kết quả Accuracy/FPS được xác nhận.
- `src/face_alignment.py` giữ nguyên phép crop 160×160; DeepFace resize theo model 112×112 trong bước embedding. Không đổi thủ công để tránh phá các unit tests và pipeline cũ, nhưng đây là bước cần kiểm chứng bằng thử nghiệm thực tế.
- Không có giả định về danh tính chưa từng xuất hiện trong dữ liệu pretrained của bên thứ ba; không dùng hệ thống cho xác thực bảo mật/liveness.
- Không đưa ảnh cá nhân, model weights hoặc dữ liệu LFW vào ZIP, tuân thủ điều kiện dữ liệu và quyền riêng tư.

## Kiểm tra thay đổi

Xem `CHANGES.md` và `review_diffs/` (kèm bản ZIP review). Từng file được liệt kê với lý do thay đổi và cách xác minh.
