# Các thay đổi trong bản bổ sung webcam

| Đường dẫn | Trạng thái | Nội dung |
|---|---|---|
| `main_webcam_arcface.py` | MỚI | Demo webcam OpenCV + MTCNN + ArcFace, worker bất đồng bộ, nhiều khuôn mặt, Optical Flow, lưu CSV |
| `tests/test_webcam_arcface.py` | MỚI | 6 tests thuần logic: cấu hình ngưỡng, IoU association, xử lý box không tracking được |
| `notebooks/Lab05_ArcFace_Face_Matching.ipynb` | SỬA | Mục 3.6 dùng log webcam ArcFace để hiển thị FPS/số tracks. Các output DATA/MODEL/LFW có sẵn trong notebook gần nhất của người dùng được giữ lại |
| `WEBCAM_ARCFACE_GUIDE.md` | MỚI | Hướng dẫn chạy, test và giới hạn |
| `README.md` | SỬA | Bổ sung lệnh chạy webcam mới |

**Không sửa:** `src/*`, `main.py`, `scripts/evaluate_lfw.py`, các test cũ, thresholds của notebook LFW. Webcam dùng tham số threshold riêng với default thử nghiệm 0.2584; không sử dụng ngưỡng 0.70 từ file config.

**Đã kiểm tra:** 6/6 unit tests mới PASS; biên dịch cú pháp file mới và notebook JSON/code cells PASS. **Chưa kiểm thử với webcam thật/DeepFace weights** trong môi trường này. Đánh giá webcam và FPS chỉ xuất hiện sau khi người dùng chạy trên Windows.
