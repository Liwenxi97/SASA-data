"""Core hypergraph construction, alignment, weighting, and SASA scoring."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class Token:
    """Universal Dependencies token."""

    id: int
    form: str
    upos: str
    head: int
    deprel: str
    lemma: str = ""


@dataclass(frozen=True)
class SASAConfig:
    """Configuration for Structure-Aware Syntactic Accuracy (SASA)."""

    theta: float = 2.5                 # label-agreement reward (> 1)
    delta: float = 1.5                 # same-side dependent-position reward (> 1)
    beta: float = 0.2                  # bottom-up hierarchical height step (>= 0)
    window: int = 3                    # +/- token alignment window
    alignment: str = "window"          # "window" or "global"
    exclude_punct: bool = True         # exclude UPOS=PUNCT and deprel=punct
    auto_orthographic: bool = False    # heuristic typo normalization when no spelling_map is given
    ortho_threshold: float = 0.80      # min character similarity for heuristic typo normalization


def greedy_window_align(
    source_forms: Sequence[str],
    target_forms: Sequence[str],
    window: int = 3,
) -> list[tuple[int, int]]:
    """One-to-one greedy alignment within +/- window (exact first, then case-folded)."""
    pairs: list[tuple[int, int]] = []
    used_src: set[int] = set()
    used_tgt: set[int] = set()
    for case_sensitive in (True, False):
        for i, s_word in enumerate(source_forms):
            if i in used_src:
                continue
            lo = max(0, i - window)
            hi = min(len(target_forms), i + window + 1)
            left = s_word if case_sensitive else s_word.casefold()
            for j in range(lo, hi):
                if j in used_tgt:
                    continue
                right = target_forms[j] if case_sensitive else target_forms[j].casefold()
                if left == right:
                    pairs.append((i, j))
                    used_src.add(i)
                    used_tgt.add(j)
                    break
    return pairs


def align_tokens(
    learner_tokens: Sequence[Token],
    target_tokens: Sequence[Token],
    spelling_map: Mapping[str, str] | None = None,
    config: SASAConfig = SASAConfig(),
) -> dict[int, int]:
    """Align learner token IDs -> target token IDs (strictly 1-to-1)."""
    src_forms = [t.form for t in learner_tokens]
    tgt_forms = [t.form for t in target_tokens]
    normalized_src = list(src_forms)

    if spelling_map:
        for i, word in enumerate(src_forms):
            correction = spelling_map.get(word.casefold())
            if correction:
                lo = max(0, i - config.window)
                hi = min(len(tgt_forms), i + config.window + 1)
                candidates = [
                    j for j in range(lo, hi)
                    if tgt_forms[j].casefold() == correction.casefold()
                ]
                if candidates:
                    best_j = min(candidates, key=lambda j: (abs(j - i), j))
                    normalized_src[i] = tgt_forms[best_j]
    elif config.auto_orthographic:
        # For raw unannotated text pairs without an external spelling dictionary,
        # normalize clear single-word misspellings (e.g., "askes" -> "asks") only
        # when no exact match exists in the window and character similarity >= threshold.
        tgt_lower_set = {w.casefold() for w in tgt_forms}
        used_ortho_tgt: set[int] = set()
        for i, tok_s in enumerate(learner_tokens):
            w_low = tok_s.form.casefold()
            if len(w_low) < 4 or not w_low.isalpha() or w_low in tgt_lower_set:
                continue
            lo = max(0, i - config.window)
            hi = min(len(target_tokens), i + config.window + 1)
            best_j, best_ratio = None, 0.0
            for j in range(lo, hi):
                if j in used_ortho_tgt:
                    continue
                tok_t = target_tokens[j]
                t_low = tok_t.form.casefold()
                if not t_low.isalpha() or t_low in {w.casefold() for w in src_forms}:
                    continue
                # Require high orthographic similarity and compatible coarse POS (or open-class typo)
                ratio = SequenceMatcher(None, w_low, t_low).ratio()
                pos_ok = (tok_s.upos == tok_t.upos) or ({tok_s.upos, tok_t.upos} <= {"VERB", "NOUN", "ADJ", "ADV", "AUX"})
                if pos_ok and ratio >= config.ortho_threshold and ratio > best_ratio:
                    best_j, best_ratio = j, ratio
            if best_j is not None:
                normalized_src[i] = tgt_forms[best_j]
                used_ortho_tgt.add(best_j)

    if config.alignment == "global":
        matcher = SequenceMatcher(
            None,
            [w.casefold() for w in normalized_src],
            [w.casefold() for w in tgt_forms],
            autojunk=False,
        )
        pairs = [
            (a + k, b + k)
            for a, b, n in matcher.get_matching_blocks()
            for k in range(n)
        ]
    elif config.alignment == "window":
        pairs = greedy_window_align(normalized_src, tgt_forms, window=config.window)
    else:
        raise ValueError(f"Unknown alignment mode: {config.alignment}")

    return {learner_tokens[i].id: target_tokens[j].id for i, j in pairs}


def _filter_tokens(tokens: Sequence[Token], exclude_punct: bool) -> list[Token]:
    if not exclude_punct:
        return list(tokens)
    return [t for t in tokens if t.upos != "PUNCT" and t.deprel != "punct"]


def build_hypergraph(
    tokens: Sequence[Token],
    exclude_punct: bool = True,
) -> tuple[dict[int, Token], dict[int, list[Token]]]:
    """Build head-centered hyperedges: head_id -> list of immediate dependent Tokens."""
    kept = _filter_tokens(tokens, exclude_punct=exclude_punct)
    node_map = {t.id: t for t in kept}
    hyperedges: dict[int, list[Token]] = {t.id: [] for t in kept}
    for tok in kept:
        if tok.head in hyperedges:
            hyperedges[tok.head].append(tok)
    return node_map, hyperedges


def compute_hierarchical_weights(
    node_map: Mapping[int, Token],
    hyperedges: Mapping[int, Sequence[Token]],
    beta: float = 0.2,
) -> dict[int, float]:
    """Bottom-up subtree-height weighting: w(v) = 1 if leaf else max_{u in children(v)} w(u) + beta."""
    memo: dict[int, float] = {}
    visiting: set[int] = set()

    def height(nid: int) -> float:
        if nid in memo:
            return memo[nid]
        if nid in visiting:
            return 1.0
        visiting.add(nid)
        children = hyperedges.get(nid, ())
        val = 1.0 if not children else max(height(c.id) for c in children) + beta
        visiting.remove(nid)
        memo[nid] = val
        return val

    for nid in node_map:
        height(nid)
    return memo


def hypergraph_kernel(
    nodes_s: Mapping[int, Token],
    edges_s: Mapping[int, Sequence[Token]],
    weights_s: Mapping[int, float],
    nodes_t: Mapping[int, Token],
    edges_t: Mapping[int, Sequence[Token]],
    weights_t: Mapping[int, float],
    alignment_s_to_t: Mapping[int, int],
    config: SASAConfig,
) -> float:
    """Compute weighted hypergraph similarity kernel K(G_S, G_T)."""
    total = 0.0
    theta = config.theta
    delta = config.delta

    for hid_s, h_s in nodes_s.items():
        hid_t = alignment_s_to_t.get(hid_s)
        if hid_t is None or hid_t not in nodes_t:
            continue
        h_t = nodes_t[hid_t]
        sim_head = theta if h_s.deprel == h_t.deprel else 1.0

        deps_t_by_id = {d.id: d for d in edges_t[hid_t]}
        dep_sum = 0.0
        for d_s in edges_s[hid_s]:
            mapped_dt_id = alignment_s_to_t.get(d_s.id)
            if mapped_dt_id is None:
                continue
            d_t = deps_t_by_id.get(mapped_dt_id)
            if d_t is None:
                continue
            q_dep = theta if d_s.deprel == d_t.deprel else 1.0
            same_side = (d_s.id < hid_s and d_t.id < hid_t) or (d_s.id > hid_s and d_t.id > hid_t)
            p_dep = delta if same_side else 1.0
            dep_sum += q_dep * p_dep

        sim_e = sim_head * (1.0 + dep_sum)
        total += sim_e * weights_s[hid_s] * weights_t[hid_t]
    return total


def compute_sasa(
    learner_tokens: Sequence[Token],
    target_tokens: Sequence[Token],
    spelling_map: Mapping[str, str] | None = None,
    config: SASAConfig = SASAConfig(),
) -> float:
    """Compute normalized SASA in [0, 1] for a learner-target sentence pair."""
    nodes_s, edges_s = build_hypergraph(learner_tokens, exclude_punct=config.exclude_punct)
    nodes_t, edges_t = build_hypergraph(target_tokens, exclude_punct=config.exclude_punct)
    if not nodes_s or not nodes_t:
        return 0.0

    weights_s = compute_hierarchical_weights(nodes_s, edges_s, beta=config.beta)
    weights_t = compute_hierarchical_weights(nodes_t, edges_t, beta=config.beta)
    align_map = align_tokens(learner_tokens, target_tokens, spelling_map=spelling_map, config=config)

    k_st = hypergraph_kernel(nodes_s, edges_s, weights_s, nodes_t, edges_t, weights_t, align_map, config)
    k_ss = hypergraph_kernel(nodes_s, edges_s, weights_s, nodes_s, edges_s, weights_s, {i: i for i in nodes_s}, config)
    k_tt = hypergraph_kernel(nodes_t, edges_t, weights_t, nodes_t, edges_t, weights_t, {i: i for i in nodes_t}, config)
    denom = (k_ss * k_tt) ** 0.5
    if denom <= 0.0:
        return 0.0
    return min(1.0, max(0.0, k_st / denom))


def token_levenshtein_similarity(
    learner_tokens: Sequence[Token],
    target_tokens: Sequence[Token],
    spelling_map: Mapping[str, str] | None = None,
    exclude_punct: bool = True,
    window: int = 3,
) -> float:
    """Normalized token-level Levenshtein similarity in [0, 1]."""
    s_toks = _filter_tokens(learner_tokens, exclude_punct=exclude_punct)
    t_toks = _filter_tokens(target_tokens, exclude_punct=exclude_punct)
    s = [t.form.casefold() for t in s_toks]
    t = [x.form.casefold() for x in t_toks]

    if spelling_map:
        for i, word in enumerate(s):
            corr = spelling_map.get(word)
            if corr:
                lo, hi = max(0, i - window), min(len(t), i + window + 1)
                if corr.casefold() in t[lo:hi]:
                    s[i] = corr.casefold()

    m, n = len(s), len(t)
    if max(m, n) == 0:
        return 1.0
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        si = s[i - 1]
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if si == t[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return 1.0 - dp[n] / max(m, n)


def flat_dependency_f1(
    learner_tokens: Sequence[Token],
    target_tokens: Sequence[Token],
    spelling_map: Mapping[str, str] | None = None,
    config: SASAConfig = SASAConfig(),
) -> float:
    """Pairwise labelled dependency-arc F1 without hyperedges or hierarchical weights."""
    nodes_s, _ = build_hypergraph(learner_tokens, exclude_punct=config.exclude_punct)
    nodes_t, _ = build_hypergraph(target_tokens, exclude_punct=config.exclude_punct)
    if not nodes_s or not nodes_t:
        return 0.0
    align_map = align_tokens(learner_tokens, target_tokens, spelling_map=spelling_map, config=config)

    matched = 0
    for sid, tok_s in nodes_s.items():
        tid = align_map.get(sid)
        if tid is None or tid not in nodes_t:
            continue
        tok_t = nodes_t[tid]
        if tok_s.deprel != tok_t.deprel:
            continue
        head_match = (tok_s.head == 0 and tok_t.head == 0) or (
            tok_s.head in align_map and align_map[tok_s.head] == tok_t.head
        )
        if head_match:
            matched += 1
    return (2.0 * matched) / (len(nodes_s) + len(nodes_t))


def syntactic_complexity_features(
    learner_tokens: Sequence[Token],
    exclude_punct: bool = True,
) -> dict[str, float]:
    """Learner-side dependency complexity metrics (MDD, tree depth, sentence length)."""
    nodes, edges = build_hypergraph(learner_tokens, exclude_punct=exclude_punct)
    if not nodes:
        return {"mdd": 0.0, "tree_depth": 0.0, "sent_len": 0.0}
    dists = [abs(t.id - t.head) for t in nodes.values() if t.head != 0]
    mdd = sum(dists) / len(dists) if dists else 0.0
    weights = compute_hierarchical_weights(nodes, edges, beta=1.0)
    depth = max(weights.values()) if weights else 0.0
    return {"mdd": mdd, "tree_depth": depth, "sent_len": float(len(nodes))}


def detailed_sasa_analysis(
    learner_tokens: Sequence[Token],
    target_tokens: Sequence[Token],
    spelling_map: Mapping[str, str] | None = None,
    config: SASAConfig = SASAConfig(),
) -> dict:
    """Compute SASA plus full hyperedge, alignment, and label-level diagnostics for UI/CLI inspection."""
    nodes_s, edges_s = build_hypergraph(learner_tokens, exclude_punct=config.exclude_punct)
    nodes_t, edges_t = build_hypergraph(target_tokens, exclude_punct=config.exclude_punct)
    weights_s = compute_hierarchical_weights(nodes_s, edges_s, beta=config.beta)
    weights_t = compute_hierarchical_weights(nodes_t, edges_t, beta=config.beta)
    align_map = align_tokens(learner_tokens, target_tokens, spelling_map=spelling_map, config=config)
    inv_map = {tid: sid for sid, tid in align_map.items()}

    sasa_val = compute_sasa(learner_tokens, target_tokens, spelling_map=spelling_map, config=config)
    edit_sim = token_levenshtein_similarity(
        learner_tokens, target_tokens, spelling_map=spelling_map,
        exclude_punct=config.exclude_punct, window=config.window,
    )
    flat_f1 = flat_dependency_f1(learner_tokens, target_tokens, spelling_map=spelling_map, config=config)
    comp = syntactic_complexity_features(learner_tokens, exclude_punct=config.exclude_punct)

    # Dependency-level alignment & label/head match rates
    target_deps, aligned_deps, label_matches, dep_matches = 0, 0, 0, 0
    dep_rows = []
    for tid, tok_t in nodes_t.items():
        if tok_t.deprel == "root":
            continue
        target_deps += 1
        sid = inv_map.get(tid)
        tok_s = nodes_s.get(sid) if sid is not None else None
        s_head_ok = tok_s is not None and (tok_s.head == 0 or tok_s.head in align_map)
        t_head_ok = tok_t.head == 0 or tok_t.head in inv_map
        is_aligned = bool(tok_s is not None and s_head_ok and t_head_ok)
        lbl_ok = bool(is_aligned and tok_s.deprel == tok_t.deprel)
        head_ok = bool(
            is_aligned and (
                (tok_s.head == 0 and tok_t.head == 0)
                or align_map.get(tok_s.head, -1) == tok_t.head
            )
        )
        if is_aligned:
            aligned_deps += 1
            if lbl_ok:
                label_matches += 1
            if lbl_ok and head_ok:
                dep_matches += 1
        dep_rows.append({
            "target_id": tid,
            "target_form": tok_t.form,
            "target_deprel": tok_t.deprel,
            "target_head": tok_t.head,
            "learner_id": sid,
            "learner_form": tok_s.form if tok_s else None,
            "learner_deprel": tok_s.deprel if tok_s else None,
            "learner_head": tok_s.head if tok_s else None,
            "aligned": is_aligned,
            "label_match": lbl_ok,
            "head_match": head_ok,
        })

    # Hyperedge-by-hyperedge breakdown
    hyperedge_rows = []
    for hid_t, h_t in nodes_t.items():
        sid = inv_map.get(hid_t)
        h_s = nodes_s.get(sid) if sid is not None else None
        t_deps = [f"{d.form}_{d.deprel}" for d in edges_t[hid_t]] or ["NULL"]
        s_deps = ([f"{d.form}_{d.deprel}" for d in edges_s[sid]] or ["NULL"]) if sid in edges_s else None
        hyperedge_rows.append({
            "target_head": f"{h_t.form}_{h_t.deprel}",
            "target_weight": round(weights_t[hid_t], 4),
            "target_dependents": t_deps,
            "learner_head": f"{h_s.form}_{h_s.deprel}" if h_s else None,
            "learner_weight": round(weights_s[sid], 4) if sid in weights_s else None,
            "learner_dependents": s_deps,
            "head_aligned": h_s is not None,
            "head_label_match": bool(h_s is not None and h_s.deprel == h_t.deprel),
        })

    return {
        "sasa": round(sasa_val, 6),
        "alignment_rate": round(aligned_deps / target_deps, 6) if target_deps else None,
        "label_match_rate": round(label_matches / aligned_deps, 6) if aligned_deps else None,
        "dependency_match_rate": round(dep_matches / aligned_deps, 6) if aligned_deps else None,
        "edit_similarity": round(edit_sim, 6),
        "flat_dependency_f1": round(flat_f1, 6),
        "learner_mdd": round(comp["mdd"], 4),
        "learner_tree_depth": round(comp["tree_depth"], 4),
        "counts": {
            "learner_tokens": len(nodes_s),
            "target_tokens": len(nodes_t),
            "aligned_tokens": len(set(align_map.keys()) & set(nodes_s.keys())),
            "target_dependencies": target_deps,
            "aligned_dependencies": aligned_deps,
            "label_matches": label_matches,
            "dependency_matches": dep_matches,
        },
        "config": asdict(config),
        "learner_parse": [asdict(t) for t in learner_tokens],
        "target_parse": [asdict(t) for t in target_tokens],
        "token_alignments": [{"learner_id": k, "target_id": v} for k, v in sorted(align_map.items())],
        "dependencies": dep_rows,
        "hyperedges": hyperedge_rows,
    }


def parse_conllu_tokens(lines: Iterable[str]) -> list[Token]:
    """Parse a single CoNLL-U sentence block into Token objects."""
    tokens: list[Token] = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) >= 8 and fields[0].isdigit():
            tokens.append(
                Token(
                    id=int(fields[0]),
                    form=fields[1],
                    lemma=fields[2] if len(fields) > 2 else "",
                    upos=fields[3],
                    head=int(fields[6]),
                    deprel=fields[7],
                )
            )
    return tokens


def tokens_to_conllu(tokens: Sequence[Token]) -> str:
    """Serialize Token objects to standard 10-column CoNLL-U lines."""
    lines = []
    for t in tokens:
        lemma = t.lemma or "_"
        lines.append(f"{t.id}\t{t.form}\t{lemma}\t{t.upos}\t_\t_\t{t.head}\t{t.deprel}\t_\t_")
    return "\n".join(lines)
