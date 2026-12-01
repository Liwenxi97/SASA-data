# SASA: Structure-Aware Syntactic Accuracy

Open-source **automated scoring tool**, **interactive web interface**, **replication script**, and **derived datasets** accompanying the study:

> **Measuring Structure-Aware Syntactic Accuracy in Learner Language**

**Structure-Aware Syntactic Accuracy (SASA)** quantifies sentence-level syntactic correspondence between a learner sentence and its corrected target counterpart within the [Universal Dependencies (UD)](https://universaldependencies.org/) framework. By transforming parallel dependency trees into head-centered hypergraphs, applying bottom-up hierarchical weighting, and normalizing similarity onto $[0, 1]$, SASA distinguishes localized peripheral edits from clause-level structural reorganization while remaining transparent and inspectable.

---

## 1. Quick Start — Automated SASA Tool & Interactive Web Interface

`sasa_tool` runs **out of the box on Python 3.9+ with zero mandatory third-party dependencies**. Given a raw **learner English** sentence and its target counterpart, it automatically obtains English Universal Dependencies parses (using local `stanza` English if installed, or the official UDPipe 2 English UD service `english-ewt-ud-2.12-230717` with zero setup) and returns the SASA score together with Universal Dependencies visualizations and head-centered hypergraph representations. Pre-annotated CoNLL-U dependency trees are also supported directly offline.

### Install (Editable or Direct Execution)

```bash
git clone https://github.com/MandarinMeaningBank/SASA-data.git
cd SASA-data
pip install -e .          # optional: adds the `sasa` CLI command
# Optional offline neural English UD parser:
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
1. **English Sentence Pair**: Enter a learner English sentence and its target counterpart to obtain the **SASA score $\in [0, 1]$**, visualize the **parallel Universal Dependencies (UD) parse diagrams** (directed dependency arcs, relation labels, and UPOS tags), and inspect the **head-centered hyperedges $\langle\langle d_1, \dots, d_k \rangle, h \rangle$** alongside illustrative tree-height weights $w(h)$ (shown with $\beta = 1$ as an illustrative example, following Figure 4 in the paper).
2. **Pre-annotated CoNLL-U**: Paste parallel CoNLL-U dependency blocks directly (100% offline).
3. **Batch CSV Scoring**: Upload or paste a CSV file containing `learner,target` columns and download a scored `learner,target,sasa` CSV table.

*(A standalone browser version is also available in [`docs/index.html`](docs/index.html).)*

---

### B. Command-Line Interface (CLI)

**1. Score a raw English learner–target sentence pair:**

```bash
python3 -m sasa_tool \
  --learner "She askes to him a question." \
  --target  "She asks him a question."
```

Example output:
```json
{
  "sasa": 0.779247,
  "hyperedges": [
    {
      "target_head": "She_nsubj",
      "target_dependents": ["NULL"],
      "target_example_weight": 1,
      "learner_head": "She_nsubj",
      "learner_dependents": ["NULL"],
      "learner_example_weight": 1
    },
    {
      "target_head": "asks_root",
      "target_dependents": ["She_nsubj", "him_iobj", "question_obj"],
      "target_example_weight": 3,
      "learner_head": "askes_root",
      "learner_dependents": ["She_nsubj", "him_obl", "question_obj"],
      "learner_example_weight": 3
    },
    {
      "target_head": "him_iobj",
      "target_dependents": ["NULL"],
      "target_example_weight": 1,
      "learner_head": "him_obl",
      "learner_dependents": ["to_case"],
      "learner_example_weight": 2
    },
    {
      "target_head": "a_det",
      "target_dependents": ["NULL"],
      "target_example_weight": 1,
      "learner_head": "a_det",
      "learner_dependents": ["NULL"],
      "learner_example_weight": 1
    },
    {
      "target_head": "question_obj",
      "target_dependents": ["a_det"],
      "target_example_weight": 2,
      "learner_head": "question_obj",
      "learner_dependents": ["a_det"],
      "learner_example_weight": 2
    }
  ],
  "unaligned_learner_hyperedges": [
    {
      "learner_head": "to_case",
      "learner_dependents": ["NULL"],
      "learner_example_weight": 1
    }
  ],
  "learner_sentence": "She askes to him a question.",
  "target_sentence": "She asks him a question.",
  "parser_backend": "udpipe-2 (english-ewt-ud-2.12-230717)"
}
```
*(Full CLI JSON output also includes `learner_ud` and `target_ud` token-level UD parses; pass `--score-only` to output only `learner_sentence`, `target_sentence`, and `sasa`. Note that `target_example_weight` and `learner_example_weight` display integer tree-height weights under $\beta = 1$ as an illustrative example.)*

**2. Score pre-annotated CoNLL-U files (100% offline):**

```bash
python3 -m sasa_tool \
  --conllu-learner learner.conllu \
  --conllu-target  target.conllu
```

**3. Batch-score a CSV file of English sentence pairs:**

```bash
python3 -m sasa_tool \
  --input-csv  my_pairs.csv \
  --output-csv my_pairs_scored.csv
```

---

### C. Python API

```python
from sasa_tool import score_sentence_pair

result = score_sentence_pair(
    learner_sentence="She askes to him a question.",
    target_sentence="She asks him a question.",
)

print("SASA:", result["sasa"])
```

---

## 2. Method Summary

Given a learner sentence $S$ and its corrected target hypothesis $T$ annotated in Universal Dependencies:

1. **Hypergraph Construction**: Non-punctuation tokens are organized into head-centered hyperedges $e_h = \langle \langle d_1, \dots, d_k \rangle, h \rangle$ grouping every syntactic head with all of its immediate dependents (retaining leaf nodes as terminal hyperedges $\langle\langle\texttt{NULL}\rangle, h\rangle$).
2. **Alignment & Hyperedge Comparison**: After single-word orthographic normalization and one-to-one token alignment within a local window, aligned hyperedges are compared jointly across head labels, dependent labels, and relative linear ordering.
3. **Bottom-Up Hierarchical Weighting & Normalization**: Each hyperedge is weighted from the leaves upward according to subtree height and normalized via cosine self-similarity onto $[0, 1]$:
   $$\mathrm{SASA}(G_S, G_T) = \frac{K(G_S, G_T)}{\sqrt{K(G_S, G_S)\, K(G_T, G_T)}} \in [0, 1].$$

---

## 3. Repository Structure & Derived Datasets

| Path | Description |
| :--- | :--- |
| [`sasa_tool/`](sasa_tool/) | Open-source Python package: core hypergraph algorithm (`core.py`), automatic English UD parser backends (`parser.py`), CLI (`cli.py`), and local web server (`web.py`). |
| [`docs/index.html`](docs/index.html) | Standalone interactive browser UI for English sentence-pair UD visualization, hypergraph inspection, CoNLL-U evaluation, and batch CSV scoring. |
| [`data/learners.csv`](data/learners.csv) | Pseudonymous learner metadata (`learner_id` `L0001`–`L0924`, `L1`, examination `year`, and `n_sentence_pairs`). |
| [`data/sentence_coverage.csv`](data/sentence_coverage.csv) | Pseudonymous sentence-pair coverage and UD 2.3 SASA table (`pair_id` `P0001`–`P5124`, `learner_id`, non-punctuation token/alignment counts, `target_dependencies`, `aligned_dependencies`, and `sasa`). |
| [`results/sample_by_l1.csv`](results/sample_by_l1.csv) | Learner and paired-sentence sample counts across the ten L1 groups (`924` learners; `5,124` sentence pairs). |
| [`results/ud23_sasa_descriptives.csv`](results/ud23_sasa_descriptives.csv) | Summary descriptive statistics of UD 2.3 SASA, CLC proficiency, and baseline metrics by L1 group and overall. |
| [`results/relation_summary.csv`](results/relation_summary.csv) | Target UD 2.3 dependency relation summary (`84,010` target dependencies, `63,497` aligned dependencies, alignment rate, label match rate, dependency match rate, and conditional mismatch breakdown with 95% bootstrap CIs). |
| [`replication/reproduce_sasa_and_l1.py`](replication/reproduce_sasa_and_l1.py) | Replication script computing UD 2.3 SASA, parameter sensitivity variants, descriptive summaries, and cross-L1 mixed-effects models from authorised upstream archives. |

---

## 4. Reproducing SASA & Cross-L1 Analyses from Upstream Corpora

In compliance with Cambridge Learner Corpus licensing terms, original FCE learner essays, lexical forms, original document identifiers, and individual human examination marks (`CLC`, `E1`–`E4`) are not redistributed here. After obtaining the official lexicalized **TLE UD 2.3** archive ([`UD_English-ESL`](https://github.com/UniversalDependencies/UD_English-ESL)) and **`fce-released-dataset.zip`** ([CLC FCE Dataset](https://ilexir.co.uk/datasets/index.html)), install the scientific Python dependencies (`pip install -e ".[replication]"`) and run:

```bash
python3 replication/reproduce_sasa_and_l1.py \
  --tle-zip /path/to/tle_2_3_data.zip \
  --fce-zip /path/to/fce-released-dataset.zip \
  --out-dir replication_outputs
```

---

## 5. Upstream Data Citations & Licence

- **Software & scripts** (`sasa_tool/`, `docs/`, `replication/`): Released under the [MIT License](LICENSE).
- **Upstream corpora** (obtain from authorised providers under their respective licences):
  - Berzak, Y., Kenney, J., Spadine, C., Wang, J. X., Lam, L., Mori, K. S., Garza, S., & Katz, B. (2016). [Universal Dependencies for Learner English](https://aclanthology.org/P16-1070/). *Proceedings of ACL 2016*, 737–746.
  - Yannakoudakis, H., Briscoe, T., & Medlock, B. (2011). [A New Dataset and Method for Automatically Grading ESOL Texts](https://aclanthology.org/P11-1019/). *Proceedings of ACL-HLT 2011*, 180–189.
