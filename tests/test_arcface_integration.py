"""Unit tests không tải weights pretrained; kiểm tra routing/model specs."""
from unittest.mock import patch
import numpy as np
import pytest
from src.face_embedder import FaceEmbedder
from src.config import FACE_MODEL
from src.face_recognizer import FaceRecognizer

@pytest.mark.parametrize("model,dim,norm", [
    ("Facenet", 128, "Facenet"), ("ArcFace", 512, "ArcFace"),
])
@patch("src.face_embedder.DeepFace")
def test_embedding_spec(mock_deepface, model, dim, norm):
    mock_deepface.represent.return_value = [{"embedding": [0.125] * dim}]
    vec = FaceEmbedder(model).extract(np.zeros((160, 160, 3), dtype=np.uint8))
    assert vec.shape == (dim,)
    assert mock_deepface.represent.call_args.kwargs["model_name"] == model
    assert mock_deepface.represent.call_args.kwargs["normalization"] == norm
    assert mock_deepface.represent.call_args.kwargs["detector_backend"] == "skip"

@patch("src.face_embedder.DeepFace")
def test_invalid_arcface_shape(mock_deepface):
    mock_deepface.represent.return_value = [{"embedding": [0.1] * 128}]
    with pytest.raises(ValueError, match="Expected ArcFace"):
        FaceEmbedder("ArcFace").extract(np.zeros((80, 80, 3), dtype=np.uint8))

@patch("src.face_recognizer.FaceDetector")
def test_default_model_arcface(_):
    assert FACE_MODEL == "ArcFace"
    assert FaceRecognizer().model_name == "ArcFace"

@pytest.mark.parametrize("name", ["arcface", "FaceNet", "invalid"])
def test_reject_unknown_model(name):
    with pytest.raises(ValueError, match="Unsupported"):
        FaceEmbedder(name)
