import logging
import os
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from src.inference import BookRAGRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("rag_service")


def _resolve_model_path() -> str:
    env_path = os.environ.get("MODEL_PATH")
    if env_path and os.path.exists(env_path):
        return env_path
    for candidate in [
        "models/exp3_biencoder_listwise.onnx",
        "models/exp3_biencoder_listwise_int8.onnx",
    ]:
        if os.path.exists(candidate):
            return candidate
    return env_path or "models/exp3_biencoder_listwise.onnx"


def _resolve_tokenizer() -> str:
    tok_dir = os.environ.get("TOKENIZER_DIR", "tokenizer_cache")
    if os.path.isdir(tok_dir) and os.listdir(tok_dir):
        return tok_dir
    return "cointegrated/rubert-tiny2"


retriever: Optional[BookRAGRetriever] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever
    model_path = _resolve_model_path()
    tokenizer_src = _resolve_tokenizer()
    logger.info("Loading ONNX model: %s | tokenizer: %s", model_path, tokenizer_src)
    retriever = BookRAGRetriever(model_path=model_path, tokenizer_name_or_path=tokenizer_src)

    book_path = os.environ.get("BOOK_PATH", "data/book.txt")
    if os.path.exists(book_path):
        with open(book_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        info = retriever.index_book("Последний человек из Атлантиды (А. Беляев)", text)
        logger.info(
            "Default book indexed: chunks=%d, time=%.2fms",
            info["chunks_indexed"],
            info["indexing_ms"],
        )
    else:
        logger.warning("Default book not found at %s; waiting for upload.", book_path)
    yield


app = FastAPI(
    title="RAG-ассистент ролевого чата по книгам (ONNX Runtime)",
    version="1.0.0",
    lifespan=lifespan,
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, description="Реплика или вопрос игрока")
    top_k: int = Field(default=3, ge=1, le=10, description="Количество возвращаемых фрагментов лора")

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Запрос не должен быть пустым или состоять только из пробелов.")
        return v.strip()


class ChunkResult(BaseModel):
    rank: int
    chunk_id: int
    cosine_sim: float
    confidence: float
    text: str


class SearchResponse(BaseModel):
    query: str
    book_name: str
    total_chunks: int
    model_version: str
    model_file: str
    runtime: str
    inference_ms: float
    results: List[ChunkResult]
    roleplay_prompt: str


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = os.path.join("web", "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>RAG Roleplay Assistant API</h1><p>Swagger UI: <a href='/docs'>/docs</a></p>"


@app.get("/health")
def health():
    if retriever is None:
        raise HTTPException(status_code=503, detail="Модель ещё не инициализирована")
    return {
        "status": "ok",
        "runtime": "onnxruntime",
        "model_version": retriever.model_version,
        "model_file": retriever.model_file,
        "book_name": retriever.book_name,
        "chunks_indexed": len(retriever.chunks),
    }


@app.post("/predict", response_model=SearchResponse)
def predict(req: SearchRequest):
    if retriever is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    if not retriever.chunks:
        raise HTTPException(status_code=400, detail="Сначала загрузите текст книги через /upload_book")

    try:
        res = retriever.search(req.query, top_k=req.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail="Внутренняя ошибка инференса") from exc

    # Логирование без персональных данных и сырого текста запроса
    logger.info(
        "POST /predict | query_len=%d | top_k=%d | inference_ms=%.2f | top1_sim=%.4f",
        len(req.query),
        req.top_k,
        res["inference_ms"],
        res["results"][0]["cosine_sim"] if res["results"] else 0.0,
    )
    return res


@app.post("/upload_book")
async def upload_book(file: UploadFile = File(...)):
    if retriever is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    filename = file.filename or "uploaded_book.txt"
    if not filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="Поддерживаются только текстовые файлы (.txt)")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Файл пустой")
    if len(raw) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Файл слишком большой (лимит 5 МБ)")

    text = None
    for enc in ("utf-8", "cp1251"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise HTTPException(status_code=422, detail="Не удалось декодировать файл (ожидается UTF-8 или Windows-1251)")

    try:
        info = retriever.index_book(filename, text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    logger.info(
        "POST /upload_book | chunks=%d | indexing_ms=%.2f",
        info["chunks_indexed"],
        info["indexing_ms"],
    )
    return {"status": "indexed", **info}
