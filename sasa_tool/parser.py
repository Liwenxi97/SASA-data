"""Automatic Universal Dependencies parsing backends (Stanza + official UDPipe 2 API + CoNLL-U)."""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Mapping

from .core import SASAConfig, Token, detailed_sasa_analysis, parse_conllu_tokens

UDPIPE_ENDPOINT = "https://lindat.mff.cuni.cz/services/udpipe/api/process"

UDPIPE_DEFAULT_MODELS: dict[str, str] = {
    "en": "english-ewt-ud-2.12-230717",
    "de": "german-gsd-ud-2.12-230717",
    "fr": "french-gsd-ud-2.12-230717",
    "es": "spanish-gsd-ud-2.12-230717",
    "it": "italian-isdt-ud-2.12-230717",
    "pt": "portuguese-bosque-ud-2.12-230717",
    "ru": "russian-syntagrus-ud-2.12-230717",
    "zh": "chinese-gsdsimp-ud-2.12-230717",
    "ja": "japanese-gsd-ud-2.12-230717",
    "ko": "korean-kaist-ud-2.12-230717",
    "tr": "turkish-imst-ud-2.12-230717",
}


class UDParser:
    """Automatic Universal Dependencies parser supporting local Stanza and official UDPipe 2 API."""

    def __init__(self, lang: str = "en", backend: str = "auto", timeout: float = 20.0) -> None:
        self.lang = lang
        self.backend = backend  # "auto", "stanza", or "udpipe"
        self.timeout = timeout
        self._stanza_nlp = None
        self.active_backend: str | None = None

    def _try_load_stanza(self) -> bool:
        if self._stanza_nlp is not None:
            return True
        try:
            import stanza
        except ImportError:
            return False
        self._stanza_nlp = stanza.Pipeline(
            lang=self.lang,
            processors="tokenize,pos,lemma,depparse",
            tokenize_no_ssplit=True,
            verbose=False,
        )
        return True

    def _parse_stanza(self, text: str) -> list[Token]:
        if not self._try_load_stanza():
            raise RuntimeError("`stanza` is not installed (`pip install stanza`).")
        doc = self._stanza_nlp(text.strip())
        tokens: list[Token] = []
        idx = 0
        for sent in doc.sentences:
            offset = idx
            for word in sent.words:
                idx += 1
                head = 0 if int(word.head) == 0 else int(word.head) + offset
                tokens.append(
                    Token(
                        id=idx,
                        form=word.text,
                        lemma=word.lemma or "",
                        upos=word.upos or "X",
                        head=head,
                        deprel=word.deprel or "dep",
                    )
                )
        self.active_backend = f"stanza ({self.lang})"
        return tokens

    def _parse_udpipe_api(self, text: str) -> list[Token]:
        model = UDPIPE_DEFAULT_MODELS.get(self.lang, self.lang)
        payload = urllib.parse.urlencode({
            "data": text.strip(),
            "model": model,
            "tokenizer": "",
            "tagger": "",
            "parser": "",
        }).encode("utf-8")
        req = urllib.request.Request(
            UDPIPE_ENDPOINT,
            data=payload,
            headers={"User-Agent": "SASA-Tool/1.0 (Digital Scholarship in the Humanities)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach official UDPipe 2 API ({exc}). "
                "Install `stanza` (`pip install stanza`) for offline parsing or pass CoNLL-U inputs."
            ) from exc

        conllu_text = body.get("result", "")
        # Renumber continuously if UDPipe splits into multiple sentences
        tokens: list[Token] = []
        offset = 0
        current_block: list[str] = []
        for line in conllu_text.splitlines() + [""]:
            line = line.strip()
            if not line:
                if current_block:
                    parsed = parse_conllu_tokens(current_block)
                    for t in parsed:
                        tokens.append(
                            Token(
                                id=t.id + offset,
                                form=t.form,
                                lemma=t.lemma,
                                upos=t.upos,
                                head=0 if t.head == 0 else t.head + offset,
                                deprel=t.deprel,
                            )
                        )
                    offset += len(parsed)
                    current_block = []
            elif not line.startswith("#"):
                current_block.append(line)
        self.active_backend = f"udpipe-2 ({model})"
        return tokens

    def parse(self, text: str) -> list[Token]:
        if not text or not text.strip():
            return []
        if self.backend == "stanza":
            return self._parse_stanza(text)
        if self.backend == "udpipe":
            return self._parse_udpipe_api(text)
        if self.backend == "auto":
            if self._try_load_stanza():
                return self._parse_stanza(text)
            return self._parse_udpipe_api(text)
        raise ValueError(f"Unknown parser backend: {self.backend}")


def score_sentence_pair(
    learner_sentence: str,
    target_sentence: str,
    *,
    lang: str = "en",
    backend: str = "auto",
    parser: UDParser | None = None,
    spelling_map: Mapping[str, str] | None = None,
    config: SASAConfig | None = None,
) -> dict:
    """Automatically parse a raw learner sentence and target counterpart into UD and compute SASA."""
    if config is None:
        # Enable heuristic single-word typo normalization by default when no external dictionary is passed
        config = SASAConfig(auto_orthographic=(spelling_map is None))
    ud_parser = parser or UDParser(lang=lang, backend=backend)
    l_toks = ud_parser.parse(learner_sentence)
    t_toks = ud_parser.parse(target_sentence)
    result = detailed_sasa_analysis(l_toks, t_toks, spelling_map=spelling_map, config=config)
    result["learner_sentence"] = learner_sentence.strip()
    result["target_sentence"] = target_sentence.strip()
    result["parser_backend"] = ud_parser.active_backend
    return result


def score_conllu_pair(
    learner_conllu: str,
    target_conllu: str,
    *,
    spelling_map: Mapping[str, str] | None = None,
    config: SASAConfig = SASAConfig(),
) -> dict:
    """Compute SASA and full structural diagnostics from pre-annotated CoNLL-U blocks."""
    l_toks = parse_conllu_tokens(learner_conllu.splitlines())
    t_toks = parse_conllu_tokens(target_conllu.splitlines())
    result = detailed_sasa_analysis(l_toks, t_toks, spelling_map=spelling_map, config=config)
    result["learner_sentence"] = " ".join(t.form for t in l_toks)
    result["target_sentence"] = " ".join(t.form for t in t_toks)
    result["parser_backend"] = "pre-annotated CoNLL-U"
    return result
