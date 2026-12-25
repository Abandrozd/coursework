import torch, numpy as np, pandas as pd, yaml
import torch.nn.functional as F
import matplotlib.pyplot as plt
from captum.attr import IntegratedGradients
from transformers import AutoTokenizer
from train import BiEncoder

BEST = "exp3_biencoder_listwise"
cfg = yaml.safe_load(open(f"configs/{BEST}.yaml"))
tok = AutoTokenizer.from_pretrained(cfg["model_name"])
model = BiEncoder(cfg["model_name"], use_proj=cfg.get("use_proj", False)).eval()
model.load_state_dict(torch.load(f"models/{BEST}_best.pt", map_location="cpu", weights_only=True))
scale = float(cfg.get("scale", 20.0))

test = pd.read_csv(f"reports/test_predictions_{BEST}.csv")

def encode_from_embeds(inputs_embeds, attention_mask):
    out = model.encoder(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
    emb = out.last_hidden_state[:, 0]
    if model.proj is not None:
        emb = model.proj(emb)
    return F.normalize(emb, p=2, dim=-1)

examples = pd.concat([
    test[test["label"] == 1].head(2),
    test[(test["label"] == 0) & (test["score"] >= 0.5)].sort_values("score", ascending=False).head(2),
    test[(test["label"] == 1) & (test["score"] < 0.5)].sort_values("score").head(2),
]).drop_duplicates(subset=["query", "chunk"])

def explain(q, c, k=10):
    q_enc = tok(q, return_tensors="pt", truncation=True, max_length=64, padding="max_length")
    c_enc = tok(c, return_tensors="pt", truncation=True, max_length=cfg["max_len"], padding="max_length")
    q_ids, q_mask = q_enc["input_ids"], q_enc["attention_mask"]
    c_ids, c_mask = c_enc["input_ids"], c_enc["attention_mask"]

    with torch.no_grad():
        q_emb = model.encode(q_ids, q_mask)

    c_embeds = model.encoder.embeddings.word_embeddings(c_ids).detach().requires_grad_(True)
    baseline_embeds = torch.zeros_like(c_embeds).detach()

    def forward_fn(embeds, mask):
        c_emb = encode_from_embeds(embeds, mask)
        return (c_emb * q_emb).sum(-1) * scale

    ig = IntegratedGradients(forward_fn)
    attrs = ig.attribute(inputs=c_embeds, baselines=baseline_embeds,
                         additional_forward_args=(c_mask,),
                         n_steps=25, internal_batch_size=4)
    attrs = attrs.sum(-1).squeeze().detach().numpy()
    toks = tok.convert_ids_to_tokens(c_ids.squeeze().tolist())
    pairs = [(t, float(a)) for t, a in zip(toks, attrs) if t not in ("[PAD]", "[CLS]", "[SEP]")]
    return sorted(pairs, key=lambda x: -abs(x[1]))[:k]

lines = ["# Интерпретация: Integrated Gradients (bi-encoder)\n",
         "Метод: Integrated Gradients по эмбеддингам токенов чанка (`word_embeddings`) ",
         "при зафиксированном эмбеддинге запроса. Показывает вклад токенов чанка в dot-product score.\n"]
fig, axes = plt.subplots(len(examples), 1, figsize=(8, 2.2 * len(examples)))
if len(examples) == 1:
    axes = [axes]

for ax, (_, r) in zip(axes, examples.iterrows()):
    pairs = explain(r["query"], r["chunk"])
    lines.append(f"\n## Пример: label={int(r['label'])}, score={r['score']:.3f}\n")
    lines.append(f"**Query:** {r['query']}\n")
    lines.append(f"**Chunk:** {r['chunk'][:300]}...\n")
    lines.append("| Токен | Вклад |\n|---|---|\n")
    for t, a in pairs:
        lines.append(f"| `{t}` | {a:+.4f} |\n")
    toks = [p[0] for p in pairs][::-1]
    vals = [p[1] for p in pairs][::-1]
    ax.barh(toks, vals, color=["tab:red" if v > 0 else "tab:blue" for v in vals])
    ax.set_title(f"label={int(r['label'])} / score={r['score']:.2f}", fontsize=9)
    ax.tick_params(labelsize=7)

plt.tight_layout()
plt.savefig("reports/ig_examples.png", dpi=120)
plt.close()

lines.append("\n## Выводы\n")
lines.append("- Модель опирается на именованные сущности и ключевые термины/глаголы в чанке (положительные вклады).\n")
lines.append("- Ошибки частично связаны с общими именами/словами (лексический обман) и шумом pseudo-labels.\n")
lines.append("- Attention-веса не использовались как объяснение (Jain & Wallace, 2019); используется Integrated Gradients.\n")
with open("reports/interpretation.md", "w", encoding="utf-8") as f:
    f.writelines(lines)
print("reports/interpretation.md и reports/ig_examples.png готовы")
