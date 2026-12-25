import json, numpy as np, pandas as pd, torch, yaml
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import (roc_auc_score, average_precision_score,
    brier_score_loss, confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.calibration import calibration_curve
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from train import BiEncoder, GroupPairDataset, forward_batch

BEST = "exp3_biencoder_listwise"
CFG = "configs/exp3_biencoder_listwise.yaml"
cfg = yaml.safe_load(open(CFG))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tok = AutoTokenizer.from_pretrained(cfg["model_name"])
model = BiEncoder(cfg["model_name"], use_proj=cfg.get("use_proj", False)).to(device)
model.load_state_dict(torch.load(f"models/{BEST}_best.pt", map_location=device, weights_only=True))
model.eval()
scale = float(cfg.get("scale", 20.0))

test_df = pd.read_csv("data/test.csv")

def predict_scores(df, bs=16):
    loader = DataLoader(GroupPairDataset(df, tok, "bi_encoder", cfg["max_len"]),
                        batch_size=bs, shuffle=False)
    rows = []
    with torch.no_grad():
        for batch in loader:
            logits_5, _ = forward_batch(model, batch, "bi_encoder", scale, device, "listwise")
            probs_5 = torch.softmax(logits_5, dim=-1).cpu().numpy()
            for i in range(probs_5.shape[0]):
                for j in range(5):
                    rows.append(float(probs_5[i, j]))
    out = df.reset_index(drop=True).copy()
    out["score"] = rows
    return out

test = predict_scores(test_df)
test.to_csv(f"reports/test_predictions_{BEST}.csv", index=False)

# --- Bootstrap 95% CI по query_id (с сохранением кратностей при сэмплировании) ---
rng = np.random.default_rng(42)
qids = test["query_id"].unique()
groups = {qid: g.reset_index(drop=True) for qid, g in test.groupby("query_id")}

per_q = {}
for qid, g in groups.items():
    gs = g.sort_values("score", ascending=False, kind="mergesort").reset_index(drop=True)
    r = int(gs.index[gs["label"] == 1][0]) + 1
    per_q[qid] = {
        "mrr": 1.0 / r,
        "r1": 1.0 if r <= 1 else 0.0,
        "ndcg5": (1.0 / np.log2(r + 1)) if r <= 5 else 0.0,
        "labels": g["label"].to_numpy(),
        "scores": g["score"].to_numpy(),
    }

def boot_mean(key, n=2000):
    arr = np.array([per_q[q][key] for q in qids])
    vals = [float(rng.choice(arr, size=len(arr), replace=True).mean()) for _ in range(n)]
    return float(arr.mean()), [float(x) for x in np.percentile(vals, [2.5, 97.5])]

def boot_pair(fn, n=1000):
    y_all = np.concatenate([per_q[q]["labels"] for q in qids])
    s_all = np.concatenate([per_q[q]["scores"] for q in qids])
    v = float(fn(y_all, s_all))
    vals = []
    for _ in range(n):
        pick = rng.choice(qids, size=len(qids), replace=True)
        y = np.concatenate([per_q[q]["labels"] for q in pick])
        s = np.concatenate([per_q[q]["scores"] for q in pick])
        if len(np.unique(y)) < 2:
            continue
        vals.append(float(fn(y, s)))
    return v, [float(x) for x in np.percentile(vals, [2.5, 97.5])]

results = {}
for name, key in [("MRR", "mrr"), ("Recall@1", "r1"), ("nDCG@5", "ndcg5")]:
    v, ci = boot_mean(key)
    results[name] = {"value": round(v, 4), "ci95": [round(ci[0], 4), round(ci[1], 4)]}

for name, fn in [
    ("ROC-AUC", roc_auc_score),
    ("PR-AUC", average_precision_score),
    ("Brier", brier_score_loss),
]:
    v, ci = boot_pair(fn)
    results[name] = {"value": round(v, 4), "ci95": [round(ci[0], 4), round(ci[1], 4)]}

try:
    base = json.load(open("reports/baseline_bm25.json"))
    results["_baseline_bm25"] = base
except FileNotFoundError:
    pass

json.dump(results, open("reports/metrics_with_ci.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print(json.dumps(results, ensure_ascii=False, indent=2))

# --- ROC + PR + calibration ---
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
RocCurveDisplay.from_predictions(test["label"], test["score"], ax=ax[0])
ax[0].set_title(f"ROC — {BEST}")
PrecisionRecallDisplay.from_predictions(test["label"], test["score"], ax=ax[1])
ax[1].set_title("PR")
pt, pp = calibration_curve(test["label"], test["score"], n_bins=10, strategy="quantile")
ax[2].plot([0, 1], [0, 1], "--", label="perfect")
ax[2].plot(pp, pt, "o-", label="model")
ax[2].set_xlabel("mean predicted"); ax[2].set_ylabel("fraction positive")
ax[2].set_title("Calibration"); ax[2].legend()
plt.tight_layout()
plt.savefig("reports/roc_pr_calibration.png", dpi=150); plt.close()

# --- Confusion matrix (top-1 @0.5) ---
top1 = test.sort_values("score", ascending=False).groupby("query_id").head(1)
cm = confusion_matrix(top1["label"], (top1["score"] >= 0.5).astype(int), labels=[0, 1])
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["neg", "pos"], yticklabels=["neg", "pos"])
plt.xlabel("predicted"); plt.ylabel("true (top-1 per query)")
plt.title("Confusion matrix (top-1 @0.5)")
plt.tight_layout(); plt.savefig("reports/confusion_matrix.png", dpi=150); plt.close()

# --- Топ-ошибки для ручного разбора ---
test["pred_label"] = (test["score"] >= 0.5).astype(int)
fp = test[(test["label"] == 0) & (test["pred_label"] == 1)].sort_values("score", ascending=False).head(8)
fn = test[(test["label"] == 1) & (test["pred_label"] == 0)].sort_values("score", ascending=True).head(8)
top = pd.concat([fp.assign(err="FP"), fn.assign(err="FN")]).drop_duplicates(subset=["query", "chunk"]).head(15)

with open("reports/error_analysis.md", "w", encoding="utf-8") as f:
    f.write(f"# Анализ ошибок: {BEST}\n\n")
    n_pos = (test["label"] == 1).sum(); n_neg = (test["label"] == 0).sum()
    tp = ((test["label"] == 1) & (test["pred_label"] == 1)).sum()
    tn = ((test["label"] == 0) & (test["pred_label"] == 0)).sum()
    f.write(f"Всего пар: {len(test)} (pos={n_pos}, neg={n_neg}). "
            f"TP={tp}, TN={tn}, FP={n_neg - tn}, FN={n_pos - tp}.\n\n")
    f.write("## Топ ошибок (дополнить «Причина» вручную)\n\n")
    for i, (_, r) in enumerate(top.iterrows(), 1):
        f.write(f"### {i}. {r['err']} | score={r['score']:.3f} | qid={int(r['query_id'])}\n\n")
        f.write(f"**Query:** {r['query']}\n\n")
        f.write(f"**Chunk:** {r['chunk'][:400]}...\n\n")
        f.write("**Причина:** _(дополнить вручную)_\n\n")

print("\nГотово: reports/metrics_with_ci.json, roc_pr_calibration.png, confusion_matrix.png, error_analysis.md")
