# SASA: Structure-Aware Syntactic Accuracy

Open-source **automated scoring tool**, **interactive web interface**, **replication scripts**, and **derived datasets** accompanying the study:

> **Measuring Structure-Aware Syntactic Accuracy in Learner Language**  
> Wenxi Li, Zhitao Jiang, and Yuezhang Zhu

**Structure-Aware Syntactic Accuracy (SASA)** quantifies sentence-level syntactic correspondence between a learner sentence and its corrected target counterpart within the [Universal Dependencies (UD)](https://universaldependencies.org/) framework. By transforming parallel dependency trees into head-centered hypergraphs, applying bottom-up hierarchical weighting, and normalizing similarity onto $[0, 1]$ via exact cosine self-similarity, SASA distinguishes localized peripheral edits from clause-level structural reorganization while remaining fully transparent and inspectable.

---

## 1. Quick Start — Automated SASA Tool & Interactive Web Interface

`sasa_tool` runs **out of the box on Python 3.9+ with zero mandatory third-party dependencies**. Given any raw learner sentence and its target counterpart, it automatically obtains Universal Dependencies parses (using local `stanza` if installed, or the official Charles University LINDAT UDPipe 2 UD service with zero setup) and returns the SASA score alongside structural alignment diagnostics.

### Install (Editable or Direct Execution)

```bash
git clone https://github.com/MandarinMeaningBank/SASA-data.git
cd SASA-data
pip install -e .          # optional: adds the `sasa` CLI command
# Optional offline neural UD parser:
# pip install -e ".[stanza]"
```

*(You can also run `python3 -m sasa_tool ...` directly from the repository root without `pip install`.)*

---

### A. Launch the Interactive Web Interface

Run a single command to launch the local visual web interface in your browser (`http://127.0.0.1:8765`):

```bash
python3 -m sasa_tool --web
```

The web interface supports three workflows:
1. **Raw Sentence Pair**: Enter any learner sentence and target counterpart ( across 11 UD languages), inspect the **SASA score $\in [0, 1]$**, **alignment rate**, **label match rate**, **dependency match rate**, **surface edit similarity**, **target dependency alignment status**, and **head-centered hyperedge weights $w(h)$**, and export JSON.
2. **Pre-annotated CoNLL-U**: Paste parallel CoNLL-U dependency blocks directly (100% offline).
3. **Batch CSV Scoring**: Upload or paste a CSV file containing `learner,target` columns and download a scored CSV table.

*(A standalone browser version is also available in [`docs/index.html`](docs/index.html).)*

---

### B. Command-Line Interface (CLI)

**1. Score a raw learner–target sentence pair directly:**

```bash
python3 -m sasa_tool \
  --learner "She askes to him a question." \
  --target  "She asks him a question." \
  --summary-only
```

Example output:
```json
{
  "learner_sentence": "She askes to him a question.",
  "target_sentence": "She asks him a question.",
  "parser_backend": "udpipe-2 (english-ewt-ud-2.12-230717)",
  "sasa": 0.779247,
  "alignment_rate": 1.0,
  "label_match_rate": 0.75,
  "dependency_match_rate": 0.75,
  "edit_similarity": 0.833333,
  "flat_dependency_f1": 0.727273,
  "counts": {
    "learner_tokens": 6,
    "target_tokens": 5,
    "aligned_tokens": 5,
    "target_dependencies": 4,
    "aligned_dependencies": 4,
    "label_matches": 3,
    "dependency_matches": 3
  }
}
```
*(Omit `--summary-only` to also output full UD parses, token alignments, arc-by-arc status, and head-centered hyperedge decompositions.)*

**2. Score pre-annotated CoNLL-U files (100% offline):**

```bash
python3 -m sasa_tool \
  --conllu-learner learner.conllu \
  --conllu-target  target.conllu
```

**3. Batch-score a CSV file of sentence pairs:**

```bash
python3 -m sasa_tool \
  --input-csv  my_pairs.csv \
  --output-csv my_pairs_scored.csv
```

---

### C. Python API

```python
from sasa_tool import score_sentence_pair, SASAConfig

result = score_sentence_pair(
    learner_sentence="Sometimes there advantages but there some disadvantages too.",
    target_sentence="Sometimes there are advantages but there are some disadvantages too.",
    lang="en",
    config=SASAConfig(theta=2.5, delta=1.5, beta=0.2, window=3),
)

print("SASA:", result["sasa"])
print("Alignment rate:", result["alignment_rate"])
print("Label match rate:", result["label_match_rate"])
```

---

## 2. Method Summary

Given a learner sentence $S$ and its corrected target hypothesis $T$ annotated in Universal Dependencies:

1. **Hypergraph Construction**: Non-punctuation tokens are organized into head-centered hyperedges $e_h = \langle \langle d_1, \dots, d_k \rangle, h \rangle$ grouping every syntactic head with all of its immediate dependents (retaining leaf nodes as terminal hyperedges $\langle\langle\texttt{NULL}\rangle, h\rangle$).
2. **Alignment & Hyperedge Kernel**: After single-word orthographic normalization and one-to-one alignment within a $\pm W$ token window ($W=3$), aligned hyperedges are compared via head-label reward $\theta = 2.5$, dependent-label reward $\theta = 2.5$, and same-side linear-order reward $\delta = 1.5$.
3. **Bottom-Up Hierarchical Weighting & Normalization**: Each hyperedge is weighted by subtree height ($w(v)=1$ at leaves, $w(v)=\max_{u\in\mathrm{children}(v)} w(u) + \beta$ with $\beta = 0.2$), and normalized via exact cosine self-similarity:
   $$\mathrm{SASA}(G_S, G_T) = \frac{K(G_S, G_T)}{\sqrt{K(G_S, G_S)\, K(G_T, G_T)}} \in [0, 1].$$

---

## 3. Repository Structure

| Path | Description |
| :--- | :--- |
| [`sasa_tool/`](sasa_tool/) | Open-source Python package: core hypergraph algorithm (`core.py`), automatic UD parser backends (`parser.py`), CLI (`cli.py`), and local web server (`web.py`). |
| [`docs/index.html`](docs/index.html) | Standalone interactive browser UI for single-pair, CoNLL-U, and batch CSV SASA evaluation. |
| [`replication/`](replication/) | End-to-end scripts reproducing all UD 2.3 SASA descriptives, sensitivity analyses, predictive validation models, and cross-L1 mixed-effects / UD-label models from authorised upstream archives. |
| [`results_v2/`](results_v2/) | Aggregate statistical tables for the unified UD 2.3 $[0, 1]$ SASA experiments (descriptives, 11-variant sensitivity, BERT + baseline validation, 924-script out-of-fold incremental OLS, cross-L1 LMMs, and 19-label omnibus score tests). |
| [`data/`](data/) & [`results/`](results/) | Pseudonymous dependency-arc diagnostics (`84,010` target opportunities across `5,124` TLE UD 2.3 sentence pairs and `924` learners) and CLC-adjusted relation profile tables; see [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md). |
| [`DATA_SOURCES_AND_TERMS.md`](DATA_SOURCES_AND_TERMS.md) | Upstream corpus citations and licensing conditions. |
| [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md) | Methodological scope, privacy safeguards, and boundary conditions. |

---

## 4. Reproducing the Paper's Empirical Analyses

In compliance with Cambridge Learner Corpus licensing terms, original FCE learner essays and individual human examination marks (`CLC`, `E1`–`E4`) are not redistributed here. After obtaining the official lexicalized **TLE UD 2.3** archive ([`UD_English-ESL`](https://github.com/UniversalDependencies/UD_English-ESL)) and **`fce-released-dataset.zip`** ([CLC FCE Dataset](https://ilexir.co.uk/datasets/index.html)), install the scientific Python dependencies (`pip install -e ".[replication]"`) and run:

```bash
# 1. Compute UD 2.3 SASA, 11 sensitivity variants, and cross-L1 mixed-effects & HC3 models
python3 replication/reproduce_sasa_and_l1.py \
  --tle-zip /path/to/tle_2_3_data.zip \
  --fce-zip /path/to/fce-released-dataset.zip \
  --out-dir replication_outputs

# 2. Run zero-leakage BERT + baseline predictive validation and 924-script out-of-fold incremental OLS
python3 replication/reproduce_predictive_validation.py \
  --in-dir  replication_outputs \
  --out-dir replication_outputs
```

---

## 5. Upstream Data Citations & Licence

- **Software & scripts** (`sasa_tool/`, `docs/`, `replication/`): Released under the [MIT License](LICENSE).
- **Upstream corpora** (obtain from authorised providers under their respective licences):
  - Berzak, Y., Kenney, J., Spadine, C., Wang, J. X., Lam, L., Mori, K. S., Garza, S., & Katz, B. (2016). [Universal Dependencies for Learner English](https://aclanthology.org/P16-1070/). *Proceedings of ACL 2016*, 737–746.
  - Yannakoudakis, H., Briscoe, T., & Medlock, B. (2011). [A New Dataset and Method for Automatically Grading ESOL Texts](https://aclanthology.org/P11-1019/). *Proceedings of ACL-HLT 2011*, 180–189.
