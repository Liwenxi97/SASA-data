#!/usr/bin/env python3
"""Reproduce zero-leakage BERT + baseline predictive validation and 924-script out-of-fold incremental OLS."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer


def extract_bert_embeddings(texts: list[str], model_name: str = "bert-base-uncased") -> np.ndarray:
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    vecs = []
    with torch.no_grad():
        for text in texts:
            ids = tokenizer(text, add_special_tokens=False)["input_ids"] or [tokenizer.unk_token_id]
            chunks = [ids[i:i + 510] for i in range(0, len(ids), 510)]
            seg = []
            for ch in chunks:
                inp = torch.tensor([[tokenizer.cls_token_id] + ch + [tokenizer.sep_token_id]], dtype=torch.long, device=device)
                seg.append(model(input_ids=inp).last_hidden_state[0].mean(dim=0).cpu().numpy())
            vecs.append(np.mean(seg, axis=0))
    return np.vstack(vecs).astype(np.float32)


def build_dist_features(sent_df: pd.DataFrame, lids: list[str], col: str, lo: float, hi: float) -> np.ndarray:
    grouped = {lid: g for lid, g in sent_df.groupby("learner_id")}
    out = []
    for lid in lids:
        g = grouped[lid]
        v = g[col].to_numpy(dtype=float)
        lens = g["sent_len"].to_numpy(dtype=float)
        m, sd = float(np.mean(v)), float(np.std(v, ddof=0))
        q10, q25, q50, q75, q90 = [float(x) for x in np.quantile(v, [0.10, 0.25, 0.50, 0.75, 0.90])]
        skew = float(np.mean(((v - m) / sd) ** 3)) if sd > 1e-12 else 0.0
        out.append([
            m, sd, float(np.min(v)), float(np.max(v)), float(np.max(v) - np.min(v)),
            q75 - q25, float(np.sum(v * lens) / max(np.sum(lens), 1.0)), skew,
            q10, q25, q50, q75, q90, float(np.mean(v < lo)), float(np.mean(v > hi)), float(len(v)),
        ])
    return np.asarray(out, dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sent_df = pd.read_csv(args.in_dir / "ud23_sentence_metrics_LOCAL.csv")
    learners = pd.read_csv(args.in_dir / "learner_scripts_LOCAL.csv").sort_values("learner_id").reset_index(drop=True)
    lids = learners["learner_id"].tolist()
    y = learners["CLC"].to_numpy(dtype=float)

    train_mask = (learners["year"] == 2000).to_numpy()
    sent_train = sent_df[sent_df["learner_id"].isin(set(learners.loc[train_mask, "learner_id"]))]

    X_bert = extract_bert_embeddings(learners["learner_text"].fillna("").tolist())
    lo_s, hi_s = np.quantile(sent_train["SASA"], [0.25, 0.75])
    lo_e, hi_e = np.quantile(sent_train["edit_sim"], [0.25, 0.75])
    X_sasa = build_dist_features(sent_df, lids, "SASA", float(lo_s), float(hi_s))
    X_edit = build_dist_features(sent_df, lids, "edit_sim", float(lo_e), float(hi_e))

    alphas = np.logspace(-2, 5, 71)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_b, oof_s, oof_e = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for tr, va in kf.split(X_bert):
        for X, arr in [(X_bert, oof_b), (X_sasa, oof_s), (X_edit, oof_e)]:
            pipe = Pipeline([("sc", StandardScaler()), ("r", RidgeCV(alphas=alphas, cv=5))])
            pipe.fit(X[tr], y[tr])
            arr[va] = pipe.predict(X[va])

    print(f"5-Fold CV SASA-only r = {pearsonr(oof_s, y).statistic:.4f}")
    m1 = sm.OLS(y, sm.add_constant(oof_b)).fit()
    m3 = sm.OLS(y, sm.add_constant(np.column_stack([oof_b, oof_s]))).fit()
    print(f"Incremental OLS (N=924): delta_R2={m3.rsquared - m1.rsquared:.4f}, t={m3.tvalues[2]:.3f}, p={m3.pvalues[2]:.3e}")


if __name__ == "__main__":
    main()
