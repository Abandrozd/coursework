import os
import re
import time
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer


def chunk_text(text: str, target_words: int = 150, max_chunks: int = 300) -> List[str]:
    """Разбивает текст книги на смысловые чанки по абзацам."""
    paragraphs = [
        re.sub(r"\s+", " ", p).strip()
        for p in re.split(r"\n\s*\n", text)
        if len(p.strip().split()) >= 15
    ]
    if not paragraphs:
        # Фоллбэк для текстов без пустых строк между абзацами
        words = text.split()
        return [
            " ".join(words[i : i + target_words])
            for i in range(0, len(words), target_words)
            if len(words[i : i + target_words]) >= 10
        ][:max_chunks]

    chunks: List[str] = []
    buf: List[str] = []
    buf_words = 0

    for p in paragraphs:
        w = len(p.split())
        if buf_words + w > target_words and buf_words >= 80:
            chunks.append(" ".join(buf))
            buf, buf_words = [p], w
        else:
            buf.append(p)
            buf_words += w
        if len(chunks) >= max_chunks:
            break

    if buf and len(chunks) < max_chunks and buf_words >= 20:
        chunks.append(" ".join(buf))

    return chunks


class BookRAGRetriever:
    """Поисковик по лору книги на базе ONNX Runtime (без PyTorch)."""

    def __init__(
        self,
        model_path: str,
        tokenizer_name_or_path: str = "cointegrated/rubert-tiny2",
        max_len: int = 256,
        max_q_len: int = 64,
        scale: float = 20.0,
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ONNX-модель не найдена: {model_path}")

        self.model_path = model_path
        self.model_file = os.path.basename(model_path)
        self.model_version = "exp3_biencoder_listwise-v1.0"
        self.max_len = max_len
        self.max_q_len = max_q_len
        self.scale = scale

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path)
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )

        self.book_name: str = "Не загружена"
        self.chunks: List[str] = []
        self.embeddings: Optional[np.ndarray] = None

    def encode(self, texts: List[str], max_length: Optional[int] = None) -> np.ndarray:
        """Кодирует список текстов в L2-нормированные эмбеддинги [N, 312] через ONNX Runtime."""
        if not texts:
            return np.empty((0, 312), dtype=np.float32)

        ml = max_length or self.max_len
        enc = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=ml,
            return_tensors="np",
        )
        outputs = self.session.run(
            ["embedding"],
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )
        return outputs[0].astype(np.float32)

    def index_book(self, book_name: str, text: str, batch_size: int = 32) -> Dict:
        """Нарезает книгу на чанки и индексирует их через ONNX-энкодер."""
        t0 = time.perf_counter()
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError("Текст слишком короткий: не удалось выделить ни одного чанка (нужно минимум 10–15 слов).")

        emb_list = []
        for i in range(0, len(chunks), batch_size):
            batch_emb = self.encode(chunks[i : i + batch_size], max_length=self.max_len)
            emb_list.append(batch_emb)

        self.book_name = book_name
        self.chunks = chunks
        self.embeddings = np.vstack(emb_list)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "book_name": self.book_name,
            "chunks_indexed": len(self.chunks),
            "indexing_ms": elapsed_ms,
        }

    def search(self, query: str, top_k: int = 3) -> Dict:
        """Ищет top_k наиболее релевантных фрагментов книги для реплики/вопроса игрока."""
        clean_q = query.strip()
        if not clean_q:
            raise ValueError("Запрос не может быть пустым.")
        if self.embeddings is None or not self.chunks:
            raise RuntimeError("Книга не загружена в индекс.")

        t0 = time.perf_counter()
        q_emb = self.encode([clean_q], max_length=self.max_q_len)[0]
        sims = self.embeddings @ q_emb  # косинусное сходство (векторы L2-нормированы)
        k = min(top_k, len(self.chunks))
        top_idx = np.argsort(-sims)[:k]

        # Softmax по топ-K для наглядного распределения уверенности
        top_logits = sims[top_idx] * self.scale
        exp_l = np.exp(top_logits - np.max(top_logits))
        probs = exp_l / exp_l.sum()

        inference_ms = round((time.perf_counter() - t0) * 1000, 2)

        results = []
        for rank, (idx, prob) in enumerate(zip(top_idx, probs), start=1):
            results.append(
                {
                    "rank": rank,
                    "chunk_id": int(idx),
                    "cosine_sim": round(float(sims[idx]), 4),
                    "confidence": round(float(prob), 4),
                    "text": self.chunks[int(idx)],
                }
            )

        context_block = "\n\n".join(
            f"[Фрагмент #{r['chunk_id']}, сходство {r['cosine_sim']:.2f}]:\n{r['text']}"
            for r in results
        )
        roleplay_prompt = (
            f"Ты — мастер ролевой игры по книге «{self.book_name}». "
            "Отвечай в образе персонажа/рассказчика, строго опираясь на канон из фрагментов ниже. "
            "Если ответа в фрагментах нет — честно скажи, что персонажу это неизвестно.\n\n"
            f"=== КОНТЕКСТ ИЗ КНИГИ ===\n{context_block}\n\n"
            f"=== РЕПЛИКА / ВОПРОС ИГРОКА ===\n{clean_q}"
        )

        return {
            "query": clean_q,
            "book_name": self.book_name,
            "total_chunks": len(self.chunks),
            "model_version": self.model_version,
            "model_file": self.model_file,
            "runtime": "onnxruntime (CPUExecutionProvider)",
            "inference_ms": inference_ms,
            "results": results,
            "roleplay_prompt": roleplay_prompt,
        }
