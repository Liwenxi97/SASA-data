#!/usr/bin/env python3
"""Reproduce all UD 2.3 SASA descriptives, sensitivity analyses, and cross-L1 models.

Requires authorised local copies of:
  --tle-zip : Official lexicalized UD_English-ESL v2.3 archive (tle_2_3_data.zip)
  --fce-zip : Official CLC FCE dataset archive (fce-released-dataset.zip)
"""
from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import chi2, pearsonr, spearmanr
import statsmodels.formula.api as smf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from sasa_tool.core import (
    SASAConfig,
    Token,
    compute_sasa,
    flat_dependency_f1,
    syntactic_complexity_features,
    token_levenshtein_similarity,
)


def read_conllu(text: str) -> dict[str, tuple[dict[str, str], list[Token]]]:
    out: dict[str, tuple[dict[str, str], list[Token]]] = {}
    for block in re.split(r"\n\s*\n", text.strip()):
        meta: dict[str, str] = {}
        toks: list[Token] = []
        for line in block.splitlines():
            if line.startswith("# ") and " = " in line:
                k, v = line[2:].split(" = ", 1)
                meta[k] = v
            elif line and not line.startswith("#"):
                f = line.split("\t")
                if len(f) >= 8 and f[0].isdigit():
                    toks.append(Token(int(f[0]), f[1], f[3], int(f[6]), f[7]))
        if toks:
            out[meta["sent_id"]] = (meta, toks)
    return out


def extract_xml_text(node: ET.Element, keep_branch: str) -> str:
    skip = "c" if keep_branch == "i" else "i"
    parts = [node.text or ""]
    for child in node:
        if child.tag.lower() != skip:
            parts.append(extract_xml_text(child, keep_branch))
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)


def load_upstream(tle_zip: Path, fce_zip: Path):
    original, corrected = {}, {}
    with ZipFile(tle_zip) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".conllu"):
                continue
            dest = corrected if "/corrected/" in name else original
            dest.update(read_conllu(z.read(name).decode("utf-8-sig")))
    assert len(original) == len(corrected) == 5124

    wanted_docs = {"/" + k.split("-", 2)[0] + "/" + k.split("-", 2)[1] for k in original}
    metadata, spellmaps, learner_texts, examiner_scores = {}, {}, {}, {}

    with ZipFile(fce_zip) as z:
        exam_txt = z.read("fce-released-dataset/FCE_examiners_scores.txt").decode("utf-8")
        for line in exam_txt.strip().splitlines():
            parts = line.split()
            if len(parts) >= 6:
                examiner_scores[parts[0]] = {
                    "E1": float(parts[2]), "E2": float(parts[3]),
                    "E3": float(parts[4]), "E4": float(parts[5]),
                }
        for name in z.namelist():
            if not name.endswith(".xml") or "/dataset/" not in name:
                continue
            doc = "/" + name.split("/dataset/", 1)[1]
            if doc not in wanted_docs:
                continue
            tree = ET.fromstring(z.read(name))
            fname = doc.rsplit("/", 1)[1]
            ex = examiner_scores.get(fname, {})
            metadata[doc] = {
                "learner_id": doc,
                "L1": tree.findtext(".//candidate/personnel/language"),
                "CLC": float(tree.findtext(".//candidate/score")),
                "year": int(doc.split("_")[1]),
                "E1": ex.get("E1", np.nan), "E2": ex.get("E2", np.nan),
                "E3": ex.get("E3", np.nan), "E4": ex.get("E4", np.nan),
            }
            paragraphs = [
                re.sub(r"\s+", " ", extract_xml_text(p_el, "i")).strip()
                for p_el in tree.findall(".//coded_answer/p")
            ]
            learner_texts[doc] = "\n".join(p for p in paragraphs if p)

            pairs = defaultdict(set)
            for err in tree.iter("NS"):
                if err.attrib.get("type") != "S":
                    continue
                l_el, r_el = err.find("i"), err.find("c")
                if l_el is not None and r_el is not None:
                    left = extract_xml_text(l_el, "i").strip()
                    right = extract_xml_text(r_el, "c").strip()
                    if left and right and len(left.split()) == 1 and len(right.split()) == 1:
                        pairs[left.casefold()].add(right)
            spellmaps[doc] = {k: next(iter(v)) for k, v in pairs.items() if len(v) == 1}

    assert len(metadata) == 924
    return original, corrected, metadata, spellmaps, learner_texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tle-zip", type=Path, required=True)
    ap.add_argument("--fce-zip", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    original, corrected, metadata, spellmaps, learner_texts = load_upstream(args.tle_zip, args.fce_zip)
    configs = {
        "SASA": SASAConfig(theta=2.5, delta=1.5, beta=0.2, window=3, alignment="window", exclude_punct=True),
        "SASA_beta0": SASAConfig(theta=2.5, delta=1.5, beta=0.0, window=3, alignment="window", exclude_punct=True),
        "SASA_beta05": SASAConfig(theta=2.5, delta=1.5, beta=0.5, window=3, alignment="window", exclude_punct=True),
        "SASA_beta10": SASAConfig(theta=2.5, delta=1.5, beta=1.0, window=3, alignment="window", exclude_punct=True),
        "SASA_theta15": SASAConfig(theta=1.5, delta=1.5, beta=0.2, window=3, alignment="window", exclude_punct=True),
        "SASA_theta40": SASAConfig(theta=4.0, delta=1.5, beta=0.2, window=3, alignment="window", exclude_punct=True),
        "SASA_delta10": SASAConfig(theta=2.5, delta=1.0, beta=0.2, window=3, alignment="window", exclude_punct=True),
        "SASA_delta20": SASAConfig(theta=2.5, delta=2.0, beta=0.2, window=3, alignment="window", exclude_punct=True),
        "SASA_global": SASAConfig(theta=2.5, delta=1.5, beta=0.2, window=3, alignment="global", exclude_punct=True),
        "SASA_withpunct": SASAConfig(theta=2.5, delta=1.5, beta=0.2, window=3, alignment="window", exclude_punct=False),
    }

    rows = []
    for sid in sorted(original):
        folder, fname, _ = sid.split("-", 2)
        doc = f"/{folder}/{fname}"
        orig_toks = original[sid][1]
        corr_toks = corrected[sid][1]
        sp = spellmaps[doc]
        row = {**metadata[doc], "sent_id": sid}
        for cname, cfg in configs.items():
            row[cname] = compute_sasa(orig_toks, corr_toks, spelling_map=sp, config=cfg)
        row["SASA_nospell"] = compute_sasa(orig_toks, corr_toks, spelling_map=None, config=configs["SASA"])
        row["edit_sim"] = token_levenshtein_similarity(orig_toks, corr_toks, spelling_map=sp, exclude_punct=True)
        row["flat_dep_f1"] = flat_dependency_f1(orig_toks, corr_toks, spelling_map=sp, config=configs["SASA"])
        row.update(syntactic_complexity_features(orig_toks, exclude_punct=True))
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "ud23_sentence_metrics_LOCAL.csv", index=False)

    # Export L1 descriptive summary matching results/ud23_sasa_descriptives.csv and results/sample_by_l1.csv
    desc_rows = []
    sample_rows = []
    for l1, g in df.groupby("L1", sort=True):
        l_clc = g.groupby("learner_id")["CLC"].first()
        sample_rows.append({"L1": l1, "learners": int(len(l_clc)), "sentences": int(len(g))})
        desc_rows.append({
            "L1": l1,
            "learners": int(len(l_clc)),
            "sentences": int(len(g)),
            "mean_CLC": float(l_clc.mean()),
            "sd_CLC": float(l_clc.std(ddof=1)),
            "mean_SASA": float(g["SASA"].mean()),
            "median_SASA": float(g["SASA"].median()),
            "sd_SASA": float(g["SASA"].std(ddof=1)),
            "min_SASA": float(g["SASA"].min()),
            "max_SASA": float(g["SASA"].max()),
            "mean_edit_sim": float(g["edit_sim"].mean()),
            "mean_flat_dep_f1": float(g["flat_dep_f1"].mean()),
        })
    all_clc = df.groupby("learner_id")["CLC"].first()
    desc_rows.append({
        "L1": "Total",
        "learners": int(len(all_clc)),
        "sentences": int(len(df)),
        "mean_CLC": float(all_clc.mean()),
        "sd_CLC": float(all_clc.std(ddof=1)),
        "mean_SASA": float(df["SASA"].mean()),
        "median_SASA": float(df["SASA"].median()),
        "sd_SASA": float(df["SASA"].std(ddof=1)),
        "min_SASA": float(df["SASA"].min()),
        "max_SASA": float(df["SASA"].max()),
        "mean_edit_sim": float(df["edit_sim"].mean()),
        "mean_flat_dep_f1": float(df["flat_dep_f1"].mean()),
    })
    pd.DataFrame(sample_rows).to_csv(args.out_dir / "sample_by_l1.csv", index=False)
    pd.DataFrame(desc_rows).to_csv(args.out_dir / "ud23_sasa_descriptives.csv", index=False)

    clc_mean = float(all_clc.mean())
    df["clc"] = df["CLC"] - clc_mean
    f0 = smf.mixedlm("SASA ~ clc", df, groups=df.learner_id).fit(reml=False, method="powell")
    f1 = smf.mixedlm("SASA ~ clc + C(L1)", df, groups=df.learner_id).fit(reml=False, method="powell")
    lrt = 2.0 * (f1.llf - f0.llf)
    print(f"UD 2.3 SASA Mean={df.SASA.mean():.4f}, SD={df.SASA.std():.4f}")
    print(f"CLC-adjusted Cross-L1 LMM: chi2(9)={lrt:.4f}, p={chi2.sf(lrt, 9):.3e}")


if __name__ == "__main__":
    main()
