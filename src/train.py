import os
import csv
import random
import argparse
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import roc_auc_score


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


class BiEncoder(nn.Module):
    def __init__(self, model_name: str, use_proj: bool = False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.proj = nn.Linear(hidden, hidden, bias=False) if use_proj else None
        if self.proj is not None:
            nn.init.eye_(self.proj.weight)

    def encode(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        emb = out.last_hidden_state[:, 0]
        if self.proj is not None:
            emb = self.proj(emb)
        return F.normalize(emb, p=2, dim=-1)


class GroupPairDataset(Dataset):
    def __init__(self, df, tokenizer, arch="bi_encoder", max_len=256, max_q_len=64):
        self.groups = []
        for _, g in df.groupby("query_id", sort=False):
            labels = g["label"].astype(np.float32).tolist()
            assert len(labels) == 5 and sum(labels) == 1.0
            self.groups.append({
                "queries": g["query"].tolist(),
                "chunks": g["chunk"].tolist(),
                "chunk_ids": g["chunk_id"].astype(np.int64).tolist(),
                "labels": labels,
                "pos_idx": int(np.argmax(labels)),
            })
        self.tokenizer = tokenizer
        self.arch = arch
        self.max_len = max_len
        self.max_q_len = max_q_len

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, idx):
        g = self.groups[idx]
        item = {
            "labels": torch.tensor(g["labels"], dtype=torch.float32),
            "pos_idx": torch.tensor(g["pos_idx"], dtype=torch.long),
            "chunk_ids": torch.tensor(g["chunk_ids"], dtype=torch.long),
        }
        if self.arch == "cross_encoder":
            enc = self.tokenizer(
                g["queries"],
                g["chunks"],
                truncation=True,
                padding="max_length",
                max_length=self.max_len,
                return_tensors="pt",
            )
            item["input_ids"] = enc["input_ids"]
            item["attention_mask"] = enc["attention_mask"]
        else:
            q_enc = self.tokenizer(
                g["queries"][0],
                truncation=True,
                padding="max_length",
                max_length=self.max_q_len,
                return_tensors="pt",
            )
            c_enc = self.tokenizer(
                g["chunks"],
                truncation=True,
                padding="max_length",
                max_length=self.max_len,
                return_tensors="pt",
            )
            item["q_input_ids"] = q_enc["input_ids"].squeeze(0)
            item["q_attention_mask"] = q_enc["attention_mask"].squeeze(0)
            item["c_input_ids"] = c_enc["input_ids"]
            item["c_attention_mask"] = c_enc["attention_mask"]
        return item


def forward_batch(model, batch, arch, scale, device, loss_type):
    pos_idx = batch["pos_idx"].to(device)
    if arch == "cross_encoder":
        bsz, n_cand, seq_len = batch["input_ids"].shape
        input_ids = batch["input_ids"].view(bsz * n_cand, seq_len).to(device)
        attention_mask = batch["attention_mask"].view(bsz * n_cand, seq_len).to(device)
        logits_5 = model(input_ids=input_ids, attention_mask=attention_mask).logits.view(bsz, n_cand)
        loss = F.cross_entropy(logits_5, pos_idx)
        return logits_5, loss

    q_ids = batch["q_input_ids"].to(device)
    q_mask = batch["q_attention_mask"].to(device)
    bsz, n_cand, seq_len = batch["c_input_ids"].shape
    c_ids = batch["c_input_ids"].view(bsz * n_cand, seq_len).to(device)
    c_mask = batch["c_attention_mask"].view(bsz * n_cand, seq_len).to(device)

    q_emb = model.encode(q_ids, q_mask)
    c_emb = model.encode(c_ids, c_mask)
    logits_5 = (q_emb.unsqueeze(1) * c_emb.view(bsz, n_cand, -1)).sum(dim=-1) * scale

    if loss_type == "inbatch":
        chunk_ids = batch["chunk_ids"].to(device)
        flat_cids = chunk_ids.view(-1)
        row_idx = torch.arange(bsz, device=device)
        target_idx = row_idx * n_cand + pos_idx
        pos_cids = chunk_ids[row_idx, pos_idx]

        sim_matrix = torch.matmul(q_emb, c_emb.T) * scale
        same_chunk = pos_cids.unsqueeze(1) == flat_cids.unsqueeze(0)
        same_chunk[row_idx, target_idx] = False
        sim_matrix = sim_matrix.masked_fill(same_chunk, -1e4)
        loss = F.cross_entropy(sim_matrix, target_idx)
    else:
        loss = F.cross_entropy(logits_5, pos_idx)

    return logits_5, loss


@torch.no_grad()
def evaluate(model, loader, arch, scale, device):
    model.eval()
    total_loss = 0.0
    total_groups = 0
    all_probs, all_labels = [], []

    for batch in loader:
        bsz = batch["pos_idx"].shape[0]
        logits_5, loss = forward_batch(model, batch, arch, scale, device, loss_type="listwise")
        total_loss += loss.item() * bsz
        total_groups += bsz

        probs_5 = torch.softmax(logits_5, dim=-1)
        all_probs.append(probs_5.cpu().numpy())
        all_labels.append(batch["labels"].numpy())

    probs = np.vstack(all_probs)
    labels = np.vstack(all_labels)

    mrr_list, r1_list, r3_list, ndcg_list = [], [], [], []
    for p_row, l_row in zip(probs, labels):
        order = np.argsort(-p_row, kind="mergesort")
        rank = int(np.where(l_row[order] == 1.0)[0][0]) + 1
        mrr_list.append(1.0 / rank)
        r1_list.append(1.0 if rank <= 1 else 0.0)
        r3_list.append(1.0 if rank <= 3 else 0.0)
        ndcg_list.append(1.0 / np.log2(rank + 1))

    return {
        "MRR": round(float(np.mean(mrr_list)), 4),
        "Recall@1": round(float(np.mean(r1_list)), 4),
        "Recall@3": round(float(np.mean(r3_list)), 4),
        "nDCG@5": round(float(np.mean(ndcg_list)), 4),
        "ROC-AUC": round(float(roc_auc_score(labels.reshape(-1), probs.reshape(-1))), 4),
        "loss": round(total_loss / total_groups, 4),
    }


def main(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arch = cfg.get("arch", "bi_encoder")
    loss_type = cfg.get("loss_type", "listwise")
    scale = float(cfg.get("scale", 20.0))
    print(f"=== Запуск {cfg['exp_name']} | arch={arch} | loss={loss_type} | device={device} ===")

    train_df = pd.read_csv("data/train.csv")
    val_df = pd.read_csv("data/val.csv")
    test_df = pd.read_csv("data/test.csv")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    train_loader = DataLoader(GroupPairDataset(train_df, tokenizer, arch, cfg["max_len"]), batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(GroupPairDataset(val_df, tokenizer, arch, cfg["max_len"]), batch_size=cfg["batch_size"], shuffle=False)
    test_loader = DataLoader(GroupPairDataset(test_df, tokenizer, arch, cfg["max_len"]), batch_size=cfg["batch_size"], shuffle=False)

    if arch == "cross_encoder":
        model = AutoModelForSequenceClassification.from_pretrained(cfg["model_name"], num_labels=1)
        if cfg.get("freeze_base", False):
            for p in model.base_model.parameters():
                p.requires_grad = False
    else:
        model = BiEncoder(cfg["model_name"], use_proj=cfg.get("use_proj", False))
        if cfg.get("freeze_base", False):
            for p in model.encoder.parameters():
                p.requires_grad = False
    model.to(device)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
    )
    total_steps = len(train_loader) * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    log_path = f"reports/log_{cfg['exp_name']}.csv"
    best_model_path = f"models/{cfg['exp_name']}_best.pt"
    best_val_mrr = -1.0
    best_val_loss = float("inf")
    patience_counter = 0

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_MRR", "val_Recall@1", "val_AUC"])
        writer.writeheader()

        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            train_loss = 0.0
            n_groups = 0

            for batch in train_loader:
                optimizer.zero_grad()
                bsz = batch["pos_idx"].shape[0]
                _, loss = forward_batch(model, batch, arch, scale, device, loss_type)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                train_loss += loss.item() * bsz
                n_groups += bsz

            train_loss /= n_groups
            val_metrics = evaluate(model, val_loader, arch, scale, device)

            writer.writerow({
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": val_metrics["loss"],
                "val_MRR": val_metrics["MRR"],
                "val_Recall@1": val_metrics["Recall@1"],
                "val_AUC": val_metrics["ROC-AUC"],
            })
            print(
                f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} "
                f"| val_MRR={val_metrics['MRR']:.4f} | val_R@1={val_metrics['Recall@1']:.4f}"
            )

            improved = (
                val_metrics["MRR"] > best_val_mrr + 1e-4
                or (abs(val_metrics["MRR"] - best_val_mrr) <= 1e-4 and val_metrics["loss"] < best_val_loss)
            )
            if improved:
                best_val_mrr = val_metrics["MRR"]
                best_val_loss = val_metrics["loss"]
                patience_counter = 0
                torch.save(model.state_dict(), best_model_path)
            else:
                patience_counter += 1
                if patience_counter >= cfg.get("patience", 3):
                    print(f"Early stopping на эпохе {epoch}")
                    break

    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    test_metrics = evaluate(model, test_loader, arch, scale, device)
    print(f">>> TEST ({cfg['exp_name']}): {test_metrics}\n")

    summary_path = "reports/experiments_summary.csv"
    file_exists = os.path.exists(summary_path)
    with open(summary_path, "a", newline="", encoding="utf-8") as f:
        fieldnames = ["exp_name", "arch", "loss_type", "lr", "freeze_base", "MRR", "Recall@1", "Recall@3", "nDCG@5", "ROC-AUC"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "exp_name": cfg["exp_name"],
            "arch": arch,
            "loss_type": loss_type,
            "lr": cfg["lr"],
            "freeze_base": cfg.get("freeze_base", False),
            "MRR": test_metrics["MRR"],
            "Recall@1": test_metrics["Recall@1"],
            "Recall@3": test_metrics["Recall@3"],
            "nDCG@5": test_metrics["nDCG@5"],
            "ROC-AUC": test_metrics["ROC-AUC"],
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)
