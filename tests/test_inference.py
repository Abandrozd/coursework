import os
import numpy as np
import pytest

from src.inference import BookRAGRetriever, chunk_text


def _get_model_path():
    for p in [
        os.environ.get("MODEL_PATH", ""),
        "models/exp3_biencoder_listwise.onnx",
        "models/exp3_biencoder_listwise_int8.onnx",
    ]:
        if p and os.path.exists(p):
            return p
    pytest.skip("ONNX-модель не найдена локально")


def test_chunk_text_splits_long_text():
    text = "\n\n".join([" ".join([f"слово{i}" for i in range(60)]) for _ in range(6)])
    chunks = chunk_text(text, target_words=150)
    assert len(chunks) >= 2
    assert all(len(c.split()) >= 20 for c in chunks)


def test_onnx_encode_dynamic_batch_and_norm():
    retriever = BookRAGRetriever(model_path=_get_model_path())
    for batch in [["Привет, Атлантида"], ["текст один", "текст два", "текст три", "текст четыре"]]:
        embs = retriever.encode(batch)
        assert embs.shape == (len(batch), 312)
        norms = np.linalg.norm(embs, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4)
