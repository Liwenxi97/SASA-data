"""SASA: Structure-Aware Syntactic Accuracy toolkit."""
from .core import (
    SASAConfig,
    Token,
    align_tokens,
    build_hypergraph,
    compute_hierarchical_weights,
    compute_sasa,
    detailed_sasa_analysis,
    flat_dependency_f1,
    parse_conllu_tokens,
    syntactic_complexity_features,
    token_levenshtein_similarity,
)
from .parser import UDParser, score_conllu_pair, score_sentence_pair

__version__ = "1.0.0"
__all__ = [
    "SASAConfig",
    "Token",
    "UDParser",
    "align_tokens",
    "build_hypergraph",
    "compute_hierarchical_weights",
    "compute_sasa",
    "detailed_sasa_analysis",
    "flat_dependency_f1",
    "parse_conllu_tokens",
    "score_conllu_pair",
    "score_sentence_pair",
    "syntactic_complexity_features",
    "token_levenshtein_similarity",
]
