#!/usr/bin/env python3
import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

from convert_predictions_to_gold_like import convert_prediction_rows
from evaluate import FIELD_CONFIG, get_mode_parts, load_gold_csv, load_prediction_csv, match_mentions, parse_gold_mentions


def join_parts(values: Iterable[str]) -> str:
    return "; ".join(value for value in values if value)


def format_texts(mentions: Iterable) -> str:
    return join_parts((mention.raw_text or "" for mention in mentions))


def format_values(mentions: Iterable) -> str:
    return join_parts((mention.compare_value or "" for mention in mentions))


def has_mismatch_by_match_count(gold_mentions: List, pred_mentions: List, matches: List) -> bool:
    return len(matches) != len(gold_mentions) or len(matches) != len(pred_mentions)


def make_row(
    doc_id: str,
    attribute: str,
    source_text: str,
    gold_mentions: List,
    pred_mentions: List,
    value_mismatch: bool,
    span_mismatch: bool,
) -> Dict[str, str]:
    mismatch_types = []
    if value_mismatch:
        mismatch_types.append("value")
    if span_mismatch:
        mismatch_types.append("span")
    return {
        "id": doc_id,
        "attribute": attribute,
        "mismatch_types": ",".join(mismatch_types),
        "gold_text": format_texts(gold_mentions),
        "pred_text": format_texts(pred_mentions),
        "gold_value": format_values(gold_mentions),
        "pred_value": format_values(pred_mentions),
        "full_text": source_text or "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print a CSV of per-document attribute mismatches between gold and prediction files."
    )
    parser.add_argument("--gold", default="data/curated_golden_set.csv", help="Path to the gold CSV.")
    parser.add_argument("--pred", required=True, help="Path to the prediction CSV.")
    parser.add_argument("--out", help="Optional path for the mismatch CSV output. Defaults to stdout.")
    parser.add_argument(
        "--attributes",
        help="Comma-separated attribute list. Defaults to all supported attributes present in the prediction file.",
    )
    parser.add_argument(
        "--only",
        choices=["all", "per-attribute", "exact-span", "overlap-span", "value"],
        default="per-attribute",
        help="Keep all mismatches, or only mismatches under one comparison regime.",
    )
    parser.add_argument(
        "--result",
        choices=["mismatch", "match"],
        default="mismatch",
        help="Show mismatching rows or matching rows for the selected comparison regime.",
    )
    args = parser.parse_args()

    gold_rows = load_gold_csv(Path(args.gold))
    pred_rows = convert_prediction_rows(load_prediction_csv(Path(args.pred)))
    gold_by_id = {row["id"]: row for row in gold_rows}
    pred_by_id = {row["id"]: row for row in pred_rows}
    shared_ids = sorted(set(gold_by_id) & set(pred_by_id))

    if args.attributes:
        attributes = [item.strip() for item in args.attributes.split(",") if item.strip()]
    else:
        attributes = list(FIELD_CONFIG.keys())

    rows = []
    for doc_id in shared_ids:
        gold_row = gold_by_id[doc_id]
        pred_row = pred_by_id[doc_id]
        for attribute in attributes:
            config = FIELD_CONFIG[attribute]
            span_mode, require_value_for_attribute = get_mode_parts(config["attribute_mode"])
            gold_mentions = parse_gold_mentions(gold_row, attribute)
            pred_mentions = parse_gold_mentions(pred_row, attribute)
            gold_values = Counter(m.compare_value for m in gold_mentions if m.compare_value is not None)
            pred_values = Counter(m.compare_value for m in pred_mentions if m.compare_value is not None)
            value_mismatch = gold_values != pred_values
            exact_span_matches = match_mentions(gold_mentions, pred_mentions, "exact", require_value=False)
            exact_span_mismatch = has_mismatch_by_match_count(gold_mentions, pred_mentions, exact_span_matches)
            fuzzy_span_matches = match_mentions(gold_mentions, pred_mentions, "fuzzy", require_value=False)
            fuzzy_span_mismatch = has_mismatch_by_match_count(gold_mentions, pred_mentions, fuzzy_span_matches)

            if span_mode == "none":
                per_attribute_mismatch = value_mismatch
            else:
                attribute_matches = match_mentions(
                    gold_mentions,
                    pred_mentions,
                    span_mode,
                    require_value=require_value_for_attribute,
                )
                per_attribute_mismatch = has_mismatch_by_match_count(gold_mentions, pred_mentions, attribute_matches)

            mismatch_flags = {
                "per-attribute": per_attribute_mismatch,
                "exact-span": exact_span_mismatch,
                "overlap-span": fuzzy_span_mismatch,
                "value": value_mismatch,
            }
            span_mismatch = exact_span_mismatch or fuzzy_span_mismatch

            if args.only == "all":
                regime_result = per_attribute_mismatch or value_mismatch or span_mismatch
            else:
                regime_result = mismatch_flags[args.only]
            keep = regime_result if args.result == "mismatch" else not regime_result
            if not keep:
                continue

            rows.append(
                make_row(
                    doc_id,
                    attribute,
                    gold_row.get("text", ""),
                    gold_mentions,
                    pred_mentions,
                    value_mismatch,
                    span_mismatch,
                )
            )

    fieldnames = [
        "id",
        "attribute",
        "mismatch_types",
        "gold_text",
        "pred_text",
        "gold_value",
        "pred_value",
        "full_text",
    ]
    try:
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="|")
                writer.writeheader()
                writer.writerows(rows)
        else:
            writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames, delimiter="|")
            writer.writeheader()
            writer.writerows(rows)
    except BrokenPipeError:
        # Allow downstream tools like head/sed to close the pipe early.
        sys.stdout = open(os.devnull, "w")
        raise SystemExit(0)


if __name__ == "__main__":
    main()
