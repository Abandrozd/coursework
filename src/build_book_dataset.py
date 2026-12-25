import re
import random
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModelForCausalLM

SEED = 42
BOOK_PATH = "data/book.txt"
GEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
MAX_CHUNKS = 200
TARGET_WORDS = 150

def load_and_chunk(path, target_words=150, max_chunks=200):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if len(p.strip().split()) >= 15]
    chunks, buf, buf_words = [], [], 0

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

    if buf and len(chunks) < max_chunks and buf_words >= 60:
        chunks.append(" ".join(buf))

    return pd.DataFrame({"chunk_id": range(len(chunks)), "text": chunks})

def generate_questions(chunks_df):
    tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        GEN_MODEL, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()

    results = {}
    for _, row in tqdm(chunks_df.iterrows(), total=len(chunks_df), desc="Генерация вопросов"):
        messages = [
            {
                "role": "system",
                "content": "Ты составляешь вопросы от лица игрока для ролевой игры по книге."
            },
            {
                "role": "user",
                "content": (
                    "Прочитай отрывок и придумай ровно 2 конкретных вопроса, ответ на которые есть в тексте. "
                    "Перефразируй смысл своими словами, не копируй фразы из отрывка дословно. "
                    "Выведи только 2 вопроса, каждый с новой строки, без нумерации.\n\n"
                    f"Отрывок:\n{row['text']}"
                )
            }
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )

        gen_text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        qs = []
        for line in gen_text.splitlines():
            clean = re.sub(r"^[\d\-\.\)\*\•\s]+", "", line).strip()
            if len(clean) >= 15 and "?" in clean:
                qs.append(clean)
        results[row["chunk_id"]] = qs[:2]

    return results

def tokenize(text):
    clean = re.sub(r"[^\w\s]", " ", str(text).lower())
    return clean.split()

def build_pairs_for_split(split_chunks, q_map, start_qid, rng):
    corpus = [tokenize(t) for t in split_chunks["text"]]
    bm25 = BM25Okapi(corpus)
    chunk_ids = split_chunks["chunk_id"].tolist()
    chunk_texts = split_chunks["text"].tolist()
    id_to_text = dict(zip(chunk_ids, chunk_texts))

    rows = []
    qid = start_qid

    for cid in chunk_ids:
        for q in q_map.get(cid, []):
            scores = bm25.get_scores(tokenize(q))
            ranked_ids = [chunk_ids[i] for i in np.argsort(-scores) if chunk_ids[i] != cid]

            hard_negs = ranked_ids[:3]
            rest = ranked_ids[3:]
            rand_neg = [rng.choice(rest)] if rest else ranked_ids[3:4]
            negs = hard_negs + rand_neg
            if len(negs) < 4:
                continue

            group = [{
                "query_id": qid, "query": q, "chunk_id": cid,
                "chunk": id_to_text[cid], "label": 1, "neg_type": "positive"
            }]
            for i, nid in enumerate(negs):
                group.append({
                    "query_id": qid, "query": q, "chunk_id": nid,
                    "chunk": id_to_text[nid], "label": 0,
                    "neg_type": "hard_bm25" if i < 3 else "random"
                })

            rng.shuffle(group)
            rows.extend(group)
            qid += 1

    return pd.DataFrame(rows), qid

def main():
    rng = random.Random(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    chunks_df = load_and_chunk(BOOK_PATH, TARGET_WORDS, MAX_CHUNKS)
    n = len(chunks_df)
    assert n >= 40, f"Слишком мало чанков ({n}), возьми текст побольше."

    n_train = int(n * 0.70)
    n_val = int(n * 0.85)
    splits = {
        "train": chunks_df.iloc[:n_train].reset_index(drop=True),
        "val":   chunks_df.iloc[n_train:n_val].reset_index(drop=True),
        "test":  chunks_df.iloc[n_val:].reset_index(drop=True),
    }

    q_map = generate_questions(chunks_df)

    qid = 0
    out_dfs = {}
    for name, sdf in splits.items():
        pdf, qid = build_pairs_for_split(sdf, q_map, qid, rng)
        out_dfs[name] = pdf

    train_df, val_df, test_df = out_dfs["train"], out_dfs["val"], out_dfs["test"]

    for col in ("query_id", "chunk_id"):
        assert set(train_df[col]).isdisjoint(set(val_df[col]))
        assert set(train_df[col]).isdisjoint(set(test_df[col]))
        assert set(val_df[col]).isdisjoint(set(test_df[col]))

    chunks_df.to_csv("data/chunks.csv", index=False)
    train_df.to_csv("data/train.csv", index=False)
    val_df.to_csv("data/val.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)

    print(f"Чанков: {n} | Запросов: train={train_df['query_id'].nunique()}, "
          f"val={val_df['query_id'].nunique()}, test={test_df['query_id'].nunique()}")
    print("Проверка утечек по query_id и chunk_id: PASSED")

if __name__ == "__main__":
    main()
