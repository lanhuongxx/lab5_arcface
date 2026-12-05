"""Cấu hình chung cho Face Matching Lab 5."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_PATH = str(PROJECT_ROOT / "data" / "reference" / "my_face.jpg")

# ArcFace là mô hình chính theo yêu cầu giảng viên; Facenet giữ lại để đối chiếu.
FACE_MODEL = "ArcFace"
# Ngưỡng demo ban đầu, CHƯA được hiệu chỉnh trên LFW cho ArcFace.
SIMILARITY_THRESHOLD = 0.70
CAMERA_ID = 0
MIN_FACE_SIZE = 50
MIN_CONFIDENCE = 0.90
