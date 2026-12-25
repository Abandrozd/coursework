import os, json, time, yaml
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import AutoTokenizer, AutoModel
from train import BiEncoder

BEST = "exp3_biencoder_listwise"
CFG = "configs/exp3_biencoder_listwise.yaml"
ONNX = f"models/{BEST}.onnx"
QINT8 = f"models/{BEST}_int8.onnx"

cfg = yaml.safe_load(open(CFG))
tok = AutoTokenizer.from_pretrained(cfg["model_name"])

bi = BiEncoder(cfg["model_name"], use_proj=cfg.get("use_proj", False))
bi.encoder = AutoModel.from_pretrained(cfg["model_name"], attn_implementation="eager")
bi.load_state_dict(torch.load(f"models/{BEST}_best.pt", map_location="cpu", weights_only=True))
bi.eval()
scale = float(cfg.get("scale", 20.0))


class EncWrap(nn.Module):
    def __init__(self, b):
        super().__init__()
        self.enc = b.encoder
        self.proj = b.proj

    def forward(self, input_ids, attention_mask):
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask)
        emb = out.last_hidden_state[:, 0]
        if self.proj is not None:
            emb = self.proj(emb)
        return F.normalize(emb, p=2, dim=-1)


wrap = EncWrap(bi).eval()

# --- 1. Экспорт: opset 18, динамические batch и seq ---
d = tok(["тестовый текст"], return_tensors="pt", truncation=True,
        max_length=cfg["max_len"], padding=True)
torch.onnx.export(
    wrap,
    (d["input_ids"], d["attention_mask"]),
    ONNX,
    opset_version=18,
    input_names=["input_ids", "attention_mask"],
    output_names=["embedding"],
    dynamic_axes={
        "input_ids":      {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "embedding":      {0: "batch"},
    },
    do_constant_folding=True,
    dynamo=False,
)
print(f"Экспортировано: {ONNX}  ({os.path.getsize(ONNX)/1e6:.1f} MB)")

# --- 2. Эквивалентность на bs ∈ {1, 4, 16, 32} ---
sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
test = pd.read_csv("data/test.csv").head(64)


def torch_enc(ids, mask):
    with torch.no_grad():
        return wrap(ids, mask).numpy()


max_emb_diff, max_score_diff, max_prob_diff = 0.0, 0.0, 0.0

for bs in [1, 4, 16, 32]:
    for s in range(0, len(test), bs):
        sub = test.iloc[s:s+bs]
        enc = tok(sub["chunk"].tolist(), return_tensors="pt", truncation=True,
                  max_length=cfg["max_len"], padding=True)
        t = torch_enc(enc["input_ids"], enc["attention_mask"])
        o = sess.run(["embedding"], {
            "input_ids": enc["input_ids"].numpy(),
            "attention_mask": enc["attention_mask"].numpy()
        })[0]
        max_emb_diff = max(max_emb_diff, float(np.max(np.abs(t - o))))

for qid, g in test.groupby("query_id", sort=False):
    q = g["query"].iloc[0]
    chunks = g["chunk"].tolist()
    q_enc = tok(q, return_tensors="pt", truncation=True, max_length=64, padding="max_length")
    c_enc = tok(chunks, return_tensors="pt", truncation=True,
                max_length=cfg["max_len"], padding="max_length")

    with torch.no_grad():
        qe_t = wrap(q_enc["input_ids"], q_enc["attention_mask"])
        ce_t = wrap(c_enc["input_ids"], c_enc["attention_mask"])
        log_t = (qe_t * ce_t).sum(-1) * scale
        prob_t = torch.softmax(log_t, 0).numpy()

    qe_o = sess.run(["embedding"], {
        "input_ids": q_enc["input_ids"].numpy(),
        "attention_mask": q_enc["attention_mask"].numpy()
    })[0]
    ce_o = sess.run(["embedding"], {
        "input_ids": c_enc["input_ids"].numpy(),
        "attention_mask": c_enc["attention_mask"].numpy()
    })[0]
    log_o = (qe_o * ce_o).sum(-1) * scale
    e = np.exp(log_o - log_o.max()); prob_o = e / e.sum()

    max_score_diff = max(max_score_diff, float(np.max(np.abs(log_t.numpy() - log_o))))
    max_prob_diff = max(max_prob_diff, float(np.max(np.abs(prob_t - prob_o))))

print(f"max|Δemb|   = {max_emb_diff:.2e}  (<=1e-3)")
print(f"max|Δlogit| = {max_score_diff:.2e}  (<=1e-3)")
print(f"max|Δprob|  = {max_prob_diff:.2e}  (<=1e-4)")
assert max_emb_diff < 1e-3, "Эмбеддинги не эквивалентны"
assert max_score_diff < 1e-3, "Логиты не эквивалентны"
assert max_prob_diff < 1e-4, "Вероятности не эквивалентны"

# --- 3. Latency: warmup + N прогонов ---
def bench(fn, warmup=20, runs=100):
    for _ in range(warmup): fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter()-t0)*1000)
    ts = np.array(ts)
    return {"p50_ms": round(float(np.percentile(ts, 50)), 2),
            "p95_ms": round(float(np.percentile(ts, 95)), 2),
            "p99_ms": round(float(np.percentile(ts, 99)), 2),
            "warmup": warmup, "runs": runs}


one = test.iloc[0:1]
enc = tok(one["chunk"].tolist(), return_tensors="pt", truncation=True,
          max_length=cfg["max_len"], padding=True)
np_in = (enc["input_ids"].numpy(), enc["attention_mask"].numpy())

latency = {
    "onnx_cpu":  bench(lambda: sess.run(["embedding"],
                      {"input_ids": np_in[0], "attention_mask": np_in[1]})),
    "torch_cpu": bench(lambda: torch_enc(enc["input_ids"], enc["attention_mask"])),
}

if "CUDAExecutionProvider" in ort.get_available_providers():
    sess_gpu = ort.InferenceSession(ONNX, providers=["CUDAExecutionProvider"])
    latency["onnx_gpu"] = bench(
        lambda: sess_gpu.run(["embedding"],
            {"input_ids": np_in[0], "attention_mask": np_in[1]}),
        warmup=50, runs=200)

# --- 4. Квантование int8 dynamic ---
quantize_dynamic(ONNX, QINT8, weight_type=QuantType.QInt8)
s_before = os.path.getsize(ONNX) / 1e6
s_after = os.path.getsize(QINT8) / 1e6

# --- 5. Метаданные ---
meta = {
    "model": cfg["model_name"],
    "exp_name": BEST,
    "arch": "bi_encoder (inbatch loss)",
    "task": "symmetric bi-encoder для reranking: encode(text) -> L2-normalized embedding",
    "opset": 18,
    "dynamic_axes": {
        "input_ids":      {"0": "batch", "1": "seq"},
        "attention_mask": {"0": "batch", "1": "seq"},
        "embedding":      {"0": "batch"},
    },
    "inputs": {
        "input_ids":      "int64 [batch, seq]",
        "attention_mask": "int64 [batch, seq]",
    },
    "outputs": {"embedding": "float32 [batch, 312], L2-normalized"},
    "preprocessing": (f"AutoTokenizer(text, truncation=True, max_length={cfg['max_len']}, "
                      "padding=True); для пары (query, chunk) — два независимых вызова энкодера"),
    "postprocessing": (
        f"score(query, chunk) = dot(emb(q), emb(c)) * {scale}; "
        "softmax over 5 candidates; ranking = argsort by softmax probability"
    ),
    "equivalence": {
        "max_abs_diff_embedding": max_emb_diff,
        "max_abs_diff_logit":     max_score_diff,
        "max_abs_diff_prob":      max_prob_diff,
        "batch_sizes_tested":     [1, 4, 16, 32],
    },
    "latency_ms": latency,
    "size_mb": {
        "fp32": round(s_before, 2),
        "int8_dynamic": round(s_after, 2),
        "compression_ratio": round(s_before / s_after, 2),
    },
    "notes": (
        "Bi-encoder экспортируется как отдельный энкодер текста; "
        "скоринг (dot product + scale + softmax) выполняется на стороне потребителя. "
        "Квантование dynamic int8 не требует калибровочного датасета."
    ),
}
with open(f"models/{BEST}_onnx_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("\n=== Метаданные ===")
print(json.dumps(meta, ensure_ascii=False, indent=2))
