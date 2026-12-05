"""Embedding khuôn mặt dùng DeepFace; đầu vào là ảnh BGR đã crop/alignment."""
import numpy as np
from deepface import DeepFace

MODEL_SPECS = {
    "Facenet": {"dimensions": 128, "normalization": "Facenet"},
    "ArcFace": {"dimensions": 512, "normalization": "ArcFace"},
}

class FaceEmbedder:
    """Đóng gói pretrained model; KHÔNG train/fine-tune trong Lab 5."""
    def __init__(self, model_name: str = "ArcFace"):
        if model_name not in MODEL_SPECS:
            raise ValueError(f"Unsupported face model: {model_name}. Choose {list(MODEL_SPECS)}")
        self.model_name = model_name
        self.spec = MODEL_SPECS[model_name]

    def extract(self, face_image: np.ndarray) -> np.ndarray:
        if not isinstance(face_image, np.ndarray) or face_image.size == 0:
            raise ValueError("Face image is empty")
        if face_image.ndim != 3 or face_image.shape[2] != 3:
            raise ValueError("Face image must have 3 color channels")
        # Input BGR từ cv2, được MTCNN/alignment xử lý trước; DeepFace tự resize
        # về kích thước model yêu cầu (ví dụ ArcFace 112x112).
        # Không thực hiện alignment hai lần.
        results = DeepFace.represent(
            img_path=face_image,
            model_name=self.model_name,
            detector_backend="skip",
            enforce_detection=False,
            align=False,
            normalization=self.spec["normalization"],
        )
        if not results or "embedding" not in results[0]:
            raise ValueError("DeepFace did not return a valid embedding")
        emb = np.asarray(results[0]["embedding"], dtype=np.float32)
        if emb.shape != (self.spec["dimensions"],):
            raise ValueError(f"Expected {self.model_name} embedding shape "
                             f"({self.spec['dimensions']},), got {emb.shape}")
        if not np.isfinite(emb).all():
            raise ValueError("Embedding contains NaN or infinity")
        return emb
