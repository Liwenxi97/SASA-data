"""Command-line interface for SASA (English sentence pairs, CoNLL-U, batch CSV, or Web UI)."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from .parser import UDParser, score_conllu_pair, score_sentence_pair


def _split_conllu_blocks(text: str) -> list[str]:
    return [b for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sasa",
        description="Compute Structure-Aware Syntactic Accuracy (SASA) for learner English sentence pairs.",
    )
    p.add_argument("--learner", "-l", type=str, help="Raw English learner sentence.")
    p.add_argument("--target", "-t", type=str, help="Raw English target/corrected sentence.")
    p.add_argument("--conllu-learner", type=Path, help="Path to CoNLL-U file of learner sentence(s).")
    p.add_argument("--conllu-target", type=Path, help="Path to CoNLL-U file of target sentence(s).")
    p.add_argument("--input-csv", type=Path, help="Batch CSV file containing 'learner' and 'target' columns.")
    p.add_argument("--output-csv", type=Path, help="Output CSV path for --input-csv batch mode.")
    p.add_argument("--learner-col", type=str, default="learner", help="Learner text column name in --input-csv.")
    p.add_argument("--target-col", type=str, default="target", help="Target text column name in --input-csv.")
    p.add_argument("--backend", choices=["auto", "stanza", "udpipe"], default="auto", help="English UD parser backend.")
    p.add_argument("--score-only", action="store_true", help="Print only the SASA score without hyperedge details.")
    p.add_argument("--web", action="store_true", help="Launch the interactive local SASA Web Interface.")
    p.add_argument("--host", type=str, default="127.0.0.1", help="Host for --web (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=8765, help="Port for --web (default: 8765).")
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab when launching --web.")
    return p


def _format_output(res: dict, score_only: bool) -> dict:
    if score_only:
        return {
            "learner_sentence": res["learner_sentence"],
            "target_sentence": res["target_sentence"],
            "sasa": res["sasa"],
        }
    return res


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.web:
        from .web import serve_web
        serve_web(host=args.host, port=args.port, open_browser=not args.no_browser)
        return

    raw_mode = args.learner is not None and args.target is not None
    conllu_mode = args.conllu_learner is not None and args.conllu_target is not None
    csv_mode = args.input_csv is not None

    if not (raw_mode or conllu_mode or csv_mode):
        parser.print_help()
        sys.exit(1)

    if raw_mode:
        res = score_sentence_pair(args.learner, args.target, backend=args.backend)
        print(json.dumps(_format_output(res, args.score_only), indent=2, ensure_ascii=False))
        return

    if conllu_mode:
        l_blocks = _split_conllu_blocks(args.conllu_learner.read_text(encoding="utf-8-sig"))
        t_blocks = _split_conllu_blocks(args.conllu_target.read_text(encoding="utf-8-sig"))
        if len(l_blocks) != len(t_blocks):
            raise SystemExit(f"Sentence count mismatch: {len(l_blocks)} vs {len(t_blocks)}")
        outputs = [
            _format_output(score_conllu_pair(lb, tb), args.score_only)
            for lb, tb in zip(l_blocks, t_blocks)
        ]
        print(json.dumps(outputs[0] if len(outputs) == 1 else outputs, indent=2, ensure_ascii=False))
        return

    if csv_mode:
        ud = UDParser(backend=args.backend)
        with args.input_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or args.learner_col not in reader.fieldnames or args.target_col not in reader.fieldnames:
                raise SystemExit(
                    f"CSV must contain '{args.learner_col}' and '{args.target_col}' columns; got {reader.fieldnames}"
                )
            rows_out = []
            for row in reader:
                res = score_sentence_pair(row[args.learner_col], row[args.target_col], parser=ud)
                rows_out.append({**row, "sasa": res["sasa"]})
        out_fields = list(rows_out[0].keys()) if rows_out else [args.learner_col, args.target_col, "sasa"]
        if args.output_csv:
            with args.output_csv.open("w", encoding="utf-8", newline="") as out_fh:
                writer = csv.DictWriter(out_fh, fieldnames=out_fields)
                writer.writeheader()
                writer.writerows(rows_out)
            print(f"Wrote {len(rows_out)} scored sentence pairs to {args.output_csv}")
        else:
            writer = csv.DictWriter(sys.stdout, fieldnames=out_fields)
            writer.writeheader()
            writer.writerows(rows_out)
