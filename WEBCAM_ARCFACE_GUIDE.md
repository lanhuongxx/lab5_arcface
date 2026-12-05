# Lab 5 — Webcam MTCNN + ArcFace

## Mục tiêu

Demo yêu cầu trang thực hành của chương: OpenCV lấy frame, MTCNN phát hiện mặt, ArcFace tạo embedding, cosine similarity so sánh với ảnh đăng ký và hiển thị `Matched`/`Unknown`.

Đây là chương trình webcam **riêng** (`main_webcam_arcface.py`), không ghi đè `main.py` một-khuôn-mặt trước đây.

## Chạy trên Windows PowerShell

Mở Terminal tại `C:\Users\NAO\Downloads\lab5_arcface` và dùng đúng `.venv` của Lab 5:

```powershell
.\.venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable)"
python -m pytest tests/test_webcam_arcface.py -v
python main_webcam_arcface.py --reference data/reference/my_face.jpg
```

Ảnh `my_face.jpg` cần là ảnh rõ, có **chính xác 1 khuôn mặt** của người được đăng ký. Ảnh cá nhân không được đính kèm trong ZIP.

- **Q**: Thoát camera và ghi log CSV.
- **R**: Xóa track hiện tại và yêu cầu nhận diện mới.
- `--camera 1`: Dùng webcam thứ hai nếu cần.
- `--threshold 0.35`: Đổi ngưỡng theo điều kiện thử nghiệm (không tự coi là ngưỡng an toàn).
- `--width 640`: Độ rộng hiển thị/xử lý nhằm giảm chi phí CPU.
- `--recognition-interval 1.2`: Giãn nhịp chạy ArcFace để tăng độ mượt khi CPU yếu.

Ví dụ:

```powershell
python main_webcam_arcface.py --reference data/reference/my_face.jpg --camera 0 --threshold 0.2584 --width 640
```

## Quy trình hoạt động

1. **Đăng ký:** Đọc ảnh tham chiếu → MTCNN → alignment → ArcFace → embedding 512D (lưu trong RAM).
2. **Suy luận nền:** Chụp snapshot frame mới → background worker xử lý MTCNN + ArcFace + cosine.
3. **Tracking:** OpticalFlowTracker cập nhật mỗi box theo camera frame; khi kết quả snapshot cũ trở về, chương trình replay box qua các frame trong history đến frame mới nhất. Nếu không đủ điểm ảnh/không theo kịp thì **bỏ box**, không vẽ box cũ như thể nó đang theo dõi.
4. **Kết quả:** Mỗi face detection hợp lệ được hiển thị `Matched/Unknown` cùng cosine score; một ảnh reference đồng nghĩa tất cả khuôn mặt đều được đối chiếu với **cùng một danh tính** (không phải nhận biết tên của người lạ).
5. **Log:** `outputs/benchmark/arcface_webcam_frames.csv` lưu FPS hiển thị, số mặt đang theo dõi và giá trị latency gần nhất (latency xuất hiện lặp trên nhiều dòng); Notebook mục 3.6 đọc và vẽ từ CSV này.

## Giới hạn chưa kiểm chứng

- Chưa được kiểm thử với webcam/ArcFace weights thật trong môi trường tạo bản sửa; cần chạy trực tiếp trên Windows của bạn.
- `0.2584` là ngưỡng **trung bình từ LFW**, chỉ dùng cho demo học thuật, không được xem là tối ưu cho camera hay định danh bảo mật. Thử nhiều người và hiệu chỉnh bằng bộ validation webcam riêng; đặc biệt đo **False Positive**.
- Webcam có nhiều người di chuyển nhanh/giao nhau có thể đổi Track ID hoặc mất box. Tracker chỉ giúp theo dõi box; không đảm bảo danh tính qua che khuất.
- Không được coi log FPS hiển thị là throughput của ArcFace; không có video ground truth thì không thể tính detection recall hay ID-switch chính xác.
- Giữ nguyên source cũ; việc chuyển `main_webcam_arcface.py` thành `main.py` chỉ thực hiện sau khi kiểm thử và xác nhận tính năng phù hợp.
