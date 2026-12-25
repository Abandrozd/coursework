from fastapi.testclient import TestClient

from src.api import app


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["runtime"] == "onnxruntime"
        assert "exp3_biencoder_listwise" in data["model_version"]
        assert data["chunks_indexed"] > 0


def test_predict_valid_query():
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            json={"query": "Зачем мистер Солли решил искать Атлантиду?", "top_k": 3},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["results"]) == 3
        assert data["inference_ms"] > 0
        assert "onnxruntime" in data["runtime"]
        assert "roleplay_prompt" in data
        assert data["results"][0]["cosine_sim"] >= data["results"][1]["cosine_sim"]


def test_predict_validation_empty_and_invalid_topk():
    with TestClient(app) as client:
        r_empty = client.post("/predict", json={"query": "   ", "top_k": 3})
        assert r_empty.status_code == 422

        r_bad_k = client.post("/predict", json={"query": "Кто такой Солли?", "top_k": 0})
        assert r_bad_k.status_code == 422


def test_upload_book_and_error_handling():
    with TestClient(app) as client:
        # Ошибка на неверное расширение
        r_bad_ext = client.post(
            "/upload_book",
            files={"file": ("image.png", b"not a text", "image/png")},
        )
        assert r_bad_ext.status_code == 400

        # Ошибка на пустой файл
        r_empty = client.post(
            "/upload_book",
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        assert r_empty.status_code == 400

        # Корректная загрузка мини-книги
        sample_book = (
            "В древнем городе на вершине горы жил кузнец по имени Торн, который ковал мечи из звёздного железа и хранил тайну огня.\n\n"
            "В долине у реки стояла башня мага Элиана, где хранились свитки о драконах и забытых заклинаниях севера."
        ).encode("utf-8")
        r_ok = client.post(
            "/upload_book",
            files={"file": ("fantasy_lore.txt", sample_book, "text/plain")},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["chunks_indexed"] >= 1
