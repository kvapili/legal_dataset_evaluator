#!/usr/bin/env python3
import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


MISSING_VALUES = {"", "n/a", "N/A", "None", "none", None}
WHITESPACE_RE = re.compile(r"\s+")

FIELD_CONFIG = {
    "amountUsed": {"pred_compare_key": "value", "attribute_mode": "exact_span_only"},
    "substanceUsed": {"pred_compare_key": "class", "attribute_mode": "value_only"},
    "checkedBy": {"pred_compare_key": "value", "attribute_mode": "overlap_span_only"},
    "placeOfOffense": {"pred_compare_key": "value", "attribute_mode": "overlap_span_only"},
    "measuringDevice": {"pred_compare_key": "value", "attribute_mode": "overlap_span_only"},
    "measuringMethod": {"pred_compare_key": "class", "attribute_mode": "overlap_span_and_value"},
    "vehicleModel": {"pred_compare_key": "value", "attribute_mode": "overlap_span_only"},
    "dateOfOffense": {"pred_compare_key": "value", "attribute_mode": "exact_span_only"},
    "measuringTime": {"pred_compare_key": "value", "attribute_mode": "exact_span_only"},
    "timeOfOffense": {"pred_compare_key": "value", "attribute_mode": "exact_span_only"},
    "vehicleType": {"pred_compare_key": "class", "attribute_mode": "overlap_span_and_value"},
    "refusedTesting": {"pred_compare_key": "class", "attribute_mode": "value_only"},
    "placeDetails": {"pred_compare_key": "value", "attribute_mode": "overlap_span_only"},
    "geographicalDetails": {"pred_compare_key": "value", "attribute_mode": "overlap_span_only"},
    "reasonForCheck": {"pred_compare_key": "class", "attribute_mode": "value_only"},
    "licenseStatus": {"pred_compare_key": "class", "attribute_mode": "value_only"},
    "typeOfRoad": {"pred_compare_key": "class", "attribute_mode": "overlap_span_and_value"},
}

POSITION_RE = re.compile(r"\((\d+)\s*,\s*(\d+)\)")
PRED_COL_RE = re.compile(r"^(?P<field>.+?)(?:_(?P<slot>\d+))?_(?P<kind>span|value|class)$")

LANGEXTRACT_FIELD_MAP = {
    "AmountUsed": "amountUsed",
    "SubstanceUsed": "substanceUsed",
    "CheckedBy": "checkedBy",
    "PlaceOfOffense": "placeOfOffense",
    "MeasuringDevice": "measuringDevice",
    "Measuringmethod": "measuringMethod",
    "VehicleModel": "vehicleModel",
    "DateOfOffense": "dateOfOffense",
    "MeasuringTime": "measuringTime",
    "TimeOfOffense": "timeOfOffense",
    "VehicleType": "vehicleType",
    "RefusedTesting": "refusedTesting",
    "PlaceDetails": "placeDetails",
    "GeographicalDetails": "geographicalDetails",
    "ReasonForCheck": "reasonForCheck",
    "LicenseStatus": "licenseStatus",
    "LawBroken": "lawBroken",
    "TypeOfRoad": "typeOfRoad",
}

GOLD_FIELD_ALIASES = {
    "amountused.text.curated": "amountUsed.text.curated",
    "amountused.value.curated": "amountUsed.value.curated",
    "amountused.position.curated": "amountUsed.position.curated",
    "substanceused.text.curated": "substanceUsed.text.curated",
    "substanceused.value.curated": "substanceUsed.value.curated",
    "substanceused.position.curated": "substanceUsed.position.curated",
    "checkedby.text.curated": "checkedBy.text.curated",
    "checkedby.value.curated": "checkedBy.value.curated",
    "checkedby.position.curated": "checkedBy.position.curated",
    "placeofoffense.text.curated": "placeOfOffense.text.curated",
    "placeofoffense.value.curated": "placeOfOffense.value.curated",
    "placeofoffense.position.curated": "placeOfOffense.position.curated",
    "measuringdevice.text.curated": "measuringDevice.text.curated",
    "measuringdevice.value.curated": "measuringDevice.value.curated",
    "measuringdevice.position.curated": "measuringDevice.position.curated",
    "measuringmethod.text.curated": "measuringMethod.text.curated",
    "measuringmethod.value.curated": "measuringMethod.value.curated",
    "measuringmethod.position.curated": "measuringMethod.position.curated",
    "measuringmethods.text.curated": "measuringMethod.text.curated",
    "measuringmethods.value.curated": "measuringMethod.value.curated",
    "measuringmethods.position.curated": "measuringMethod.position.curated",
    "vehiclemodel.text.curated": "vehicleModel.text.curated",
    "vehiclemodel.value.curated": "vehicleModel.value.curated",
    "vehiclemodel.position.curated": "vehicleModel.position.curated",
    "dateofoffense.text.curated": "dateOfOffense.text.curated",
    "dateofoffense.value.curated": "dateOfOffense.value.curated",
    "dateofoffense.position.curated": "dateOfOffense.position.curated",
    "measuringtime.text.curated": "measuringTime.text.curated",
    "measuringtime.value.curated": "measuringTime.value.curated",
    "measuringtime.position.curated": "measuringTime.position.curated",
    "timeofoffense.text.curated": "timeOfOffense.text.curated",
    "timeofoffense.value.curated": "timeOfOffense.value.curated",
    "timeofoffense.position.curated": "timeOfOffense.position.curated",
    "vehicletype.text.curated": "vehicleType.text.curated",
    "vehicletype.value.curated": "vehicleType.value.curated",
    "vehicletype.position.curated": "vehicleType.position.curated",
    "refusedtesting.text.curated": "refusedTesting.text.curated",
    "refusedtesting.value.curated": "refusedTesting.value.curated",
    "refusedtesting.position.curated": "refusedTesting.position.curated",
    "placedetails.text.curated": "placeDetails.text.curated",
    "placedetails.value.curated": "placeDetails.value.curated",
    "placedetails.position.curated": "placeDetails.position.curated",
    "geographicaldetails.text.curated": "geographicalDetails.text.curated",
    "geographicaldetails.value.curated": "geographicalDetails.value.curated",
    "geographicaldetails.position.curated": "geographicalDetails.position.curated",
    "reasonforcheck.text.curated": "reasonForCheck.text.curated",
    "reasonforcheck.value.curated": "reasonForCheck.value.curated",
    "reasonforcheck.position.curated": "reasonForCheck.position.curated",
    "licensestatus.text.curated": "licenseStatus.text.curated",
    "licensestatus.value.curated": "licenseStatus.value.curated",
    "licensestatus.position.curated": "licenseStatus.position.curated",
    "typeofroad.text.curated": "typeOfRoad.text.curated",
    "typeofroad.value.curated": "typeOfRoad.value.curated",
    "typeofroad.position.curated": "typeOfRoad.position.curated",
    "id": "id",
    "text": "text",
}


@dataclass
class Mention:
    raw_text: Optional[str]
    compare_value: Optional[str]
    span: Optional[Tuple[int, int]]
    candidate_spans: Optional[List[Tuple[int, int]]] = None


def normalize_refused_testing_gold(value: Optional[str]) -> Optional[str]:
    cleaned = clean_cell(value)
    if cleaned is None:
        return "FALSE"
    lowered = cleaned.lower()
    if lowered == "yes":
        return "TRUE"
    if lowered == "no":
        return "FALSE"
    return cleaned


def clean_cell(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    value = WHITESPACE_RE.sub(" ", value).strip()
    if value in MISSING_VALUES:
        return None
    return value


def normalize_compare_value(value: Optional[str]) -> Optional[str]:
    cleaned = clean_cell(value)
    if cleaned is None:
        return None
    return cleaned.lower()


def split_semicolon_list(value: Optional[str]) -> List[str]:
    cleaned = clean_cell(value)
    if cleaned is None:
        return []
    return [part.strip() for part in cleaned.split(";") if part.strip()]


def parse_positions(value: Optional[str]) -> List[Tuple[int, int]]:
    cleaned = clean_cell(value)
    if cleaned is None:
        return []
    return [(int(start), int(end)) for start, end in POSITION_RE.findall(cleaned)]


def pad_items(items: Sequence[Optional[str]], length: int) -> List[Optional[str]]:
    padded = list(items)
    if len(padded) < length:
        padded.extend([None] * (length - len(padded)))
    return padded


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def f1_score(precision: float, recall: float) -> float:
    return safe_div(2 * precision * recall, precision + recall)


def span_iou(left: Optional[Tuple[int, int]], right: Optional[Tuple[int, int]]) -> float:
    if left is None or right is None:
        return 0.0
    left_start, left_end = left
    right_start, right_end = right
    intersection = max(0, min(left_end, right_end) - max(left_start, right_start))
    if intersection == 0:
        return 0.0
    left_len = max(0, left_end - left_start)
    right_len = max(0, right_end - right_start)
    union = left_len + right_len - intersection
    return safe_div(intersection, union)


def text_char_iou(left: Optional[str], right: Optional[str]) -> float:
    if not left or not right:
        return 0.0
    left_counter = Counter(left)
    right_counter = Counter(right)
    keys = set(left_counter) | set(right_counter)
    intersection = sum(min(left_counter[key], right_counter[key]) for key in keys)
    union = sum(max(left_counter[key], right_counter[key]) for key in keys)
    return safe_div(intersection, union)


def exact_span_match(gold: Mention, pred: Mention) -> bool:
    pred_spans = pred.candidate_spans if pred.candidate_spans else ([pred.span] if pred.span else [])
    if gold.span is not None and any(pred_span == gold.span for pred_span in pred_spans):
        return True
    return gold.raw_text is not None and pred.raw_text is not None and gold.raw_text == pred.raw_text


def fuzzy_span_score(gold: Mention, pred: Mention) -> float:
    pred_spans = pred.candidate_spans if pred.candidate_spans else ([pred.span] if pred.span else [])
    if gold.span is not None and pred_spans:
        return max((span_iou(gold.span, pred_span) for pred_span in pred_spans), default=0.0)
    score = text_char_iou(gold.raw_text, pred.raw_text)
    return score if score >= 0.5 else 0.0


def get_mode_parts(attribute_mode: str) -> Tuple[str, bool]:
    if attribute_mode == "value_only":
        return "none", True
    if attribute_mode == "exact_span_only":
        return "exact", False
    if attribute_mode == "overlap_span_only":
        return "fuzzy", False
    if attribute_mode == "exact_span_and_value":
        return "exact", True
    if attribute_mode == "overlap_span_and_value":
        return "fuzzy", True
    raise ValueError(f"Unsupported attribute_mode: {attribute_mode}")


def find_all_exact_spans(document_text: Optional[str], needle: Optional[str]) -> List[Tuple[int, int]]:
    if not document_text or not needle:
        return []
    spans = []
    start = 0
    while True:
        idx = document_text.find(needle, start)
        if idx == -1:
            break
        spans.append((idx, idx + len(needle)))
        start = idx + 1
    if spans:
        return spans

    # Fall back to whitespace-insensitive matching so line breaks and repeated
    # spaces do not count as span mismatches.
    pattern = re.escape(needle).replace(r"\ ", r"\s+")
    for match in re.finditer(pattern, document_text):
        spans.append((match.start(), match.end()))
    return spans


def build_pred_field_map(columns: Iterable[str]) -> Dict[str, List[Tuple[int, str]]]:
    field_map: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for column in columns:
        match = PRED_COL_RE.match(column)
        if not match:
            continue
        field = match.group("field")
        slot = int(match.group("slot") or 1)
        field_map[field].append((slot, match.group("kind")))
    return field_map


def detect_csv_dialect(path: Path) -> str:
    with path.open(encoding="utf-8") as handle:
        first_line = handle.readline()
    return ";" if first_line.count(";") > first_line.count(",") else ","


def normalize_langextract_rows(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    normalized_rows: List[Dict[str, str]] = []
    for row in rows:
        normalized: Dict[str, str] = {
            "index": row.get("id", ""),
            "text": row.get("text", ""),
        }
        for source_field, canonical_field in LANGEXTRACT_FIELD_MAP.items():
            text_value = row.get(f"{source_field}.text", "")
            normalized_value = row.get(f"{source_field}.value", "")
            normalized[f"{canonical_field}_span"] = text_value
            normalized[f"{canonical_field}_value"] = normalized_value
            normalized[f"{canonical_field}_class"] = normalized_value
        normalized_rows.append(normalized)
    return normalized_rows


def normalize_gold_rows(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    normalized_rows: List[Dict[str, str]] = []
    for row in rows:
        normalized: Dict[str, str] = {}
        for key, value in row.items():
            canonical = GOLD_FIELD_ALIASES.get(key.lstrip("\ufeff").lower())
            if canonical is not None:
                normalized[canonical] = value
        normalized_rows.append(normalized)
    return normalized_rows


def parse_gold_mentions(row: Dict[str, str], field: str) -> List[Mention]:
    texts = split_semicolon_list(row.get(f"{field}.text.curated"))
    values = split_semicolon_list(row.get(f"{field}.value.curated"))
    if field == "refusedTesting":
        values = [normalize_refused_testing_gold(value) for value in values] or values
    positions = parse_positions(row.get(f"{field}.position.curated"))
    count = max(len(texts), len(values), len(positions))
    if count == 0:
        return []

    texts = pad_items(texts, count)
    values = pad_items(values, count)
    positions = pad_items(positions, count)

    mentions = []
    for text, value, position in zip(texts, values, positions):
        compare_value = normalize_compare_value(value) or normalize_compare_value(text)
        if field == "refusedTesting":
            compare_value = normalize_refused_testing_gold(compare_value)
        mentions.append(Mention(raw_text=clean_cell(text), compare_value=compare_value, span=position, candidate_spans=None))
    return mentions


def parse_pred_mentions(
    row: Dict[str, str],
    document_text: Optional[str],
    field: str,
    field_columns: List[Tuple[int, str]],
    pred_compare_key: str,
) -> List[Mention]:
    slots = sorted({slot for slot, _ in field_columns})
    mentions: List[Mention] = []
    for slot in slots:
        prefix = f"{field}_{slot}" if any(s != 1 for s in slots) or f"{field}_span" not in row else field
        span_text = clean_cell(row.get(f"{prefix}_span"))
        pred_value = clean_cell(row.get(f"{prefix}_value"))
        pred_class = clean_cell(row.get(f"{prefix}_class"))
        compare_value = {
            "value": normalize_compare_value(pred_value),
            "class": normalize_compare_value(pred_class),
            "span": span_text,
        }.get(pred_compare_key)
        if span_text is None and pred_value is None and pred_class is None:
            continue
        candidate_spans = find_all_exact_spans(document_text, span_text)
        resolved_span = candidate_spans[0] if len(candidate_spans) == 1 else None
        mentions.append(
            Mention(
                raw_text=span_text,
                compare_value=compare_value,
                span=resolved_span,
                candidate_spans=candidate_spans,
            )
        )
    return mentions


def match_mentions_by_value(gold_mentions: Sequence[Mention], pred_mentions: Sequence[Mention]) -> Tuple[int, int, int]:
    gold_counter = Counter(m.compare_value for m in gold_mentions if m.compare_value is not None)
    pred_counter = Counter(m.compare_value for m in pred_mentions if m.compare_value is not None)
    true_positive = sum(min(gold_counter[value], pred_counter[value]) for value in gold_counter)
    false_positive = sum(pred_counter.values()) - true_positive
    false_negative = sum(gold_counter.values()) - true_positive
    return true_positive, false_positive, false_negative


def match_mentions(
    gold_mentions: Sequence[Mention],
    pred_mentions: Sequence[Mention],
    span_mode: str,
    require_value: bool,
) -> List[Tuple[int, int, float]]:
    if span_mode == "none":
        return []
    candidates: List[Tuple[float, int, int]] = []
    for gold_idx, gold in enumerate(gold_mentions):
        for pred_idx, pred in enumerate(pred_mentions):
            if require_value and pred.compare_value != gold.compare_value:
                continue
            if span_mode == "exact":
                score = 1.0 if exact_span_match(gold, pred) else 0.0
            elif span_mode == "fuzzy":
                score = fuzzy_span_score(gold, pred)
            else:
                raise ValueError(f"Unsupported span mode: {span_mode}")
            if score > 0:
                candidates.append((score, gold_idx, pred_idx))
    matches: List[Tuple[int, int, float]] = []
    used_gold = set()
    used_pred = set()
    for score, gold_idx, pred_idx in sorted(candidates, reverse=True):
        if gold_idx in used_gold or pred_idx in used_pred:
            continue
        used_gold.add(gold_idx)
        used_pred.add(pred_idx)
        matches.append((gold_idx, pred_idx, score))
    return matches


def aggregate_prf(true_positive: int, false_positive: int, false_negative: int) -> Dict[str, float]:
    precision = safe_div(true_positive, true_positive + false_positive)
    recall = safe_div(true_positive, true_positive + false_negative)
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "accuracy": safe_div(true_positive, true_positive + false_positive + false_negative),
        "f1": f1_score(precision, recall),
    }


def evaluate(gold_rows: List[Dict[str, str]], pred_rows: List[Dict[str, str]]) -> Dict[str, object]:
    gold_by_id = {row["id"]: row for row in gold_rows}
    pred_by_id = {row["index"]: row for row in pred_rows}
    shared_ids = sorted(set(gold_by_id) & set(pred_by_id))
    missing_pred = sorted(set(gold_by_id) - set(pred_by_id))
    missing_gold = sorted(set(pred_by_id) - set(gold_by_id))

    pred_field_map = build_pred_field_map(pred_rows[0].keys())
    field_names = [field for field in FIELD_CONFIG if field in pred_field_map]

    per_field = {}
    document_exact_matches = 0
    document_field_scores: List[float] = []
    field_doc_match_counts = Counter()
    field_doc_dedup_match_counts = Counter()
    total_doc_field_pairs = 0

    for field in field_names:
        config = FIELD_CONFIG[field]
        span_mode, require_value_for_attribute = get_mode_parts(config["attribute_mode"])
        value_tp = value_fp = value_fn = 0
        exact_span_tp = exact_span_fp = exact_span_fn = 0
        overlap_span_tp = overlap_span_fp = overlap_span_fn = 0
        attribute_tp = attribute_fp = attribute_fn = 0
        exact_attribute_span_matches = 0
        exact_value_matches_on_exact_span_pairs = 0
        exact_value_matches_on_overlap_span_pairs = 0
        exact_value_matches_on_attribute_pairs = 0
        exact_span_matches_within_overlap_pairs = 0
        matched_exact_span_pairs = 0
        matched_overlap_span_pairs = 0
        matched_attribute_pairs = 0
        exact_span_scores: List[float] = []
        overlap_span_scores: List[float] = []
        attribute_ious: List[float] = []
        field_document_matches = 0
        field_document_dedup_matches = 0
        per_label_gold = Counter()
        per_label_pred = Counter()

        for doc_id in shared_ids:
            gold_mentions = parse_gold_mentions(gold_by_id[doc_id], field)
            pred_mentions = parse_pred_mentions(
                pred_by_id[doc_id],
                gold_by_id[doc_id].get("text"),
                field,
                pred_field_map[field],
                config["pred_compare_key"],
            )

            tp, fp, fn = match_mentions_by_value(gold_mentions, pred_mentions)
            value_tp += tp
            value_fp += fp
            value_fn += fn
            per_label_gold.update(m.compare_value for m in gold_mentions if m.compare_value is not None)
            per_label_pred.update(m.compare_value for m in pred_mentions if m.compare_value is not None)

            gold_counter = Counter(m.compare_value for m in gold_mentions if m.compare_value is not None)
            pred_counter = Counter(m.compare_value for m in pred_mentions if m.compare_value is not None)
            value_doc_match = gold_counter == pred_counter
            gold_value_set = {m.compare_value for m in gold_mentions if m.compare_value is not None}
            pred_value_set = {m.compare_value for m in pred_mentions if m.compare_value is not None}
            value_doc_dedup_match = gold_value_set == pred_value_set

            exact_span_matches = match_mentions(gold_mentions, pred_mentions, "exact", require_value=False)
            exact_span_tp += len(exact_span_matches)
            exact_span_fp += max(0, len(pred_mentions) - len(exact_span_matches))
            exact_span_fn += max(0, len(gold_mentions) - len(exact_span_matches))
            for gold_idx, pred_idx, score in exact_span_matches:
                matched_exact_span_pairs += 1
                exact_span_scores.append(score)
                if gold_mentions[gold_idx].compare_value == pred_mentions[pred_idx].compare_value:
                    exact_value_matches_on_exact_span_pairs += 1

            overlap_span_matches = match_mentions(gold_mentions, pred_mentions, "fuzzy", require_value=False)
            overlap_span_tp += len(overlap_span_matches)
            overlap_span_fp += max(0, len(pred_mentions) - len(overlap_span_matches))
            overlap_span_fn += max(0, len(gold_mentions) - len(overlap_span_matches))
            for gold_idx, pred_idx, score in overlap_span_matches:
                matched_overlap_span_pairs += 1
                overlap_span_scores.append(score)
                if exact_span_match(gold_mentions[gold_idx], pred_mentions[pred_idx]):
                    exact_span_matches_within_overlap_pairs += 1
                if gold_mentions[gold_idx].compare_value == pred_mentions[pred_idx].compare_value:
                    exact_value_matches_on_overlap_span_pairs += 1

            if config["attribute_mode"] == "value_only":
                attribute_matches = []
            else:
                attribute_matches = match_mentions(
                    gold_mentions,
                    pred_mentions,
                    span_mode,
                    require_value=require_value_for_attribute,
                )
            attribute_tp += len(attribute_matches)
            if config["attribute_mode"] == "value_only":
                attribute_tp += tp
                attribute_fp += fp
                attribute_fn += fn
            else:
                attribute_fp += max(0, len(pred_mentions) - len(attribute_matches))
                attribute_fn += max(0, len(gold_mentions) - len(attribute_matches))
            for gold_idx, pred_idx, score in attribute_matches:
                matched_attribute_pairs += 1
                attribute_ious.append(score)
                if exact_span_match(gold_mentions[gold_idx], pred_mentions[pred_idx]):
                    exact_attribute_span_matches += 1
                if gold_mentions[gold_idx].compare_value == pred_mentions[pred_idx].compare_value:
                    exact_value_matches_on_attribute_pairs += 1

            if config["attribute_mode"] == "value_only":
                attribute_doc_match = value_doc_match
            else:
                attribute_doc_match = (
                    len(attribute_matches) == len(gold_mentions) == len(pred_mentions)
                )
            if attribute_doc_match:
                field_document_matches += 1
            if value_doc_dedup_match:
                field_document_dedup_matches += 1

        field_report = {
            "attribute_mode": config["attribute_mode"],
            "attribute_metrics": {
                **aggregate_prf(attribute_tp, attribute_fp, attribute_fn),
                "exact_span_accuracy": safe_div(exact_attribute_span_matches, matched_attribute_pairs),
                "value_accuracy": (
                    safe_div(exact_value_matches_on_attribute_pairs, matched_attribute_pairs)
                    if config["attribute_mode"] != "value_only"
                    else per_field.get(field, {}).get("attribute_metrics", {}).get("value_accuracy", 0.0)
                ),
                "mean_iou": safe_div(sum(attribute_ious), len(attribute_ious)),
                "matched_pairs": matched_attribute_pairs,
            },
            "value_metrics": aggregate_prf(value_tp, value_fp, value_fn),
            "exact_span_metrics": {
                **aggregate_prf(exact_span_tp, exact_span_fp, exact_span_fn),
                "exact_span_accuracy": 1.0 if matched_exact_span_pairs else 0.0,
                "value_accuracy": safe_div(exact_value_matches_on_exact_span_pairs, matched_exact_span_pairs),
                "mean_iou": safe_div(sum(exact_span_scores), len(exact_span_scores)),
                "matched_pairs": matched_exact_span_pairs,
            },
            "overlap_span_metrics": {
                **aggregate_prf(overlap_span_tp, overlap_span_fp, overlap_span_fn),
                "exact_span_accuracy": safe_div(exact_span_matches_within_overlap_pairs, matched_overlap_span_pairs),
                "value_accuracy": safe_div(exact_value_matches_on_overlap_span_pairs, matched_overlap_span_pairs),
                "mean_iou": safe_div(sum(overlap_span_scores), len(overlap_span_scores)),
                "matched_pairs": matched_overlap_span_pairs,
            },
            "document_value_match_accuracy": safe_div(field_document_matches, len(shared_ids)),
            "document_deduplicated_value_match_accuracy": safe_div(field_document_dedup_matches, len(shared_ids)),
            "support_documents": len(shared_ids),
        }
        if config["attribute_mode"] == "value_only":
            field_report["attribute_metrics"]["value_accuracy"] = field_report["value_metrics"]["precision"]
        if config["pred_compare_key"] == "class":
            label_metrics = {}
            macro_scores = []
            for label in sorted(set(per_label_gold) | set(per_label_pred)):
                label_tp = min(per_label_gold[label], per_label_pred[label])
                label_fp = per_label_pred[label] - label_tp
                label_fn = per_label_gold[label] - label_tp
                metrics = aggregate_prf(label_tp, label_fp, label_fn)
                label_metrics[label] = metrics
                macro_scores.append(metrics["f1"])
            field_report["classification_metrics"] = {
                "macro_f1": safe_div(sum(macro_scores), len(macro_scores)),
                "labels": label_metrics,
            }
        per_field[field] = field_report
        field_doc_match_counts[field] = field_document_matches
        field_doc_dedup_match_counts[field] = field_document_dedup_matches

    for doc_id in shared_ids:
        field_matches = 0
        for field in field_names:
            config = FIELD_CONFIG[field]
            span_mode, require_value_for_attribute = get_mode_parts(config["attribute_mode"])
            gold_mentions = parse_gold_mentions(gold_by_id[doc_id], field)
            pred_mentions = parse_pred_mentions(
                pred_by_id[doc_id],
                gold_by_id[doc_id].get("text"),
                field,
                pred_field_map[field],
                config["pred_compare_key"],
            )
            total_doc_field_pairs += 1
            if config["attribute_mode"] == "value_only":
                gold_counter = Counter(m.compare_value for m in gold_mentions if m.compare_value is not None)
                pred_counter = Counter(m.compare_value for m in pred_mentions if m.compare_value is not None)
                attribute_doc_match = gold_counter == pred_counter
            else:
                attribute_matches = match_mentions(
                    gold_mentions,
                    pred_mentions,
                    span_mode,
                    require_value=require_value_for_attribute,
                )
                attribute_doc_match = len(attribute_matches) == len(gold_mentions) == len(pred_mentions)
            if attribute_doc_match:
                field_matches += 1
        if field_matches == len(field_names):
            document_exact_matches += 1
        document_field_scores.append(safe_div(field_matches, len(field_names)))

    overall_value = aggregate_prf(
        sum(per_field[field]["value_metrics"]["true_positive"] for field in field_names),
        sum(per_field[field]["value_metrics"]["false_positive"] for field in field_names),
        sum(per_field[field]["value_metrics"]["false_negative"] for field in field_names),
    )
    overall_exact_span = aggregate_prf(
        sum(per_field[field]["exact_span_metrics"]["true_positive"] for field in field_names),
        sum(per_field[field]["exact_span_metrics"]["false_positive"] for field in field_names),
        sum(per_field[field]["exact_span_metrics"]["false_negative"] for field in field_names),
    )
    overall_overlap_span = aggregate_prf(
        sum(per_field[field]["overlap_span_metrics"]["true_positive"] for field in field_names),
        sum(per_field[field]["overlap_span_metrics"]["false_positive"] for field in field_names),
        sum(per_field[field]["overlap_span_metrics"]["false_negative"] for field in field_names),
    )
    overall_attribute = aggregate_prf(
        sum(per_field[field]["attribute_metrics"]["true_positive"] for field in field_names),
        sum(per_field[field]["attribute_metrics"]["false_positive"] for field in field_names),
        sum(per_field[field]["attribute_metrics"]["false_negative"] for field in field_names),
    )

    return {
        "inputs": {
            "gold_documents": len(gold_rows),
            "pred_documents": len(pred_rows),
            "shared_documents": len(shared_ids),
            "missing_predictions_for_gold_ids": missing_pred,
            "missing_gold_for_prediction_ids": missing_gold,
        },
        "overall": {
            "attribute_metrics_micro": overall_attribute,
            "value_metrics_micro": overall_value,
            "exact_span_metrics_micro": overall_exact_span,
            "overlap_span_metrics_micro": overall_overlap_span,
            "document_exact_match_accuracy": safe_div(document_exact_matches, len(shared_ids)),
            "document_average_field_match_accuracy": safe_div(sum(document_field_scores), len(document_field_scores)),
            "field_level_document_match_accuracy": safe_div(sum(field_doc_match_counts.values()), total_doc_field_pairs),
            "field_level_document_deduplicated_value_match_accuracy": safe_div(
                sum(field_doc_dedup_match_counts.values()), total_doc_field_pairs
            ),
        },
        "per_field": per_field,
    }


def load_gold_csv(path: Path) -> List[Dict[str, str]]:
    delimiter = detect_csv_dialect(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle, delimiter=delimiter))
    return normalize_gold_rows(rows)


def load_prediction_csv(path: Path) -> List[Dict[str, str]]:
    delimiter = detect_csv_dialect(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter=delimiter))
    if not rows:
        return rows
    if "index" in rows[0]:
        return rows
    if "id" in rows[0] and "AmountUsed.text" in rows[0]:
        return normalize_langextract_rows(rows)
    raise ValueError(f"Unsupported prediction format in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate extracted values against the golden dataset.")
    parser.add_argument("--gold", default="data/curated_golden_set.csv", help="Path to the gold CSV.")
    parser.add_argument(
        "--pred",
        default="data/eval_flat_results_extract_complex_gpt-5-mini.csv",
        help="Path to the prediction CSV.",
    )
    parser.add_argument("--json-out", help="Optional path for the full JSON report.")
    parser.add_argument(
        "--attr-only",
        action="store_true",
        help="Only print the per-attribute summary columns: attribute, mode, attr_p, attr_r, attr_f1.",
    )
    args = parser.parse_args()

    gold_rows = load_gold_csv(Path(args.gold))
    pred_rows = load_prediction_csv(Path(args.pred))
    report = evaluate(gold_rows, pred_rows)

    overall = report["overall"]
    if args.attr_only:
        print("Per-attribute metrics:")
        print(f"{'attribute':<18} {'mode':<22} {'attr_p':>8} {'attr_r':>8} {'attr_f1':>8} {'doc_acc':>8} {'dedup_doc':>10}")
        for field, field_report in report["per_field"].items():
            print(
                f"{field:<18} "
                f"{field_report['attribute_mode']:<22} "
                f"{field_report['attribute_metrics']['precision']:>8.4f} "
                f"{field_report['attribute_metrics']['recall']:>8.4f} "
                f"{field_report['attribute_metrics']['f1']:>8.4f} "
                f"{field_report['document_value_match_accuracy']:>8.4f} "
                f"{field_report['document_deduplicated_value_match_accuracy']:>10.4f}"
            )
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return

    print("Overall attribute metrics (micro):")
    print(json.dumps(overall["attribute_metrics_micro"], indent=2, ensure_ascii=False))
    print()
    print("Overall value metrics (micro):")
    print(json.dumps(overall["value_metrics_micro"], indent=2, ensure_ascii=False))
    print()
    print("Overall exact-span metrics (micro):")
    print(json.dumps(overall["exact_span_metrics_micro"], indent=2, ensure_ascii=False))
    print()
    print("Overall overlap-span metrics (micro):")
    print(json.dumps(overall["overlap_span_metrics_micro"], indent=2, ensure_ascii=False))
    print()
    print("Document-level metrics:")
    print(json.dumps(
        {
            "document_exact_match_accuracy": overall["document_exact_match_accuracy"],
            "document_average_field_match_accuracy": overall["document_average_field_match_accuracy"],
            "field_level_document_match_accuracy": overall["field_level_document_match_accuracy"],
            "field_level_document_deduplicated_value_match_accuracy": overall["field_level_document_deduplicated_value_match_accuracy"],
        },
        indent=2,
        ensure_ascii=False,
    ))
    print()
    print("Per-attribute metrics:")
    print(
        f"{'attribute':<18} {'mode':<22} {'attr_p':>8} {'attr_r':>8} {'attr_f1':>8} {'exact_p':>8} {'exact_r':>8} {'exact_f1':>8} {'overlap_p':>9} {'overlap_r':>9} {'overlap_f1':>10} {'value_p':>8} {'value_r':>8} {'value_f1':>8} {'doc_acc':>8} {'dedup_doc':>10}"
    )
    for field, field_report in report["per_field"].items():
        print(
            f"{field:<18} "
            f"{field_report['attribute_mode']:<22} "
            f"{field_report['attribute_metrics']['precision']:>8.4f} "
            f"{field_report['attribute_metrics']['recall']:>8.4f} "
            f"{field_report['attribute_metrics']['f1']:>8.4f} "
            f"{field_report['exact_span_metrics']['precision']:>8.4f} "
            f"{field_report['exact_span_metrics']['recall']:>8.4f} "
            f"{field_report['exact_span_metrics']['f1']:>8.4f} "
            f"{field_report['overlap_span_metrics']['precision']:>9.4f} "
            f"{field_report['overlap_span_metrics']['recall']:>9.4f} "
            f"{field_report['overlap_span_metrics']['f1']:>10.4f} "
            f"{field_report['value_metrics']['precision']:>8.4f} "
            f"{field_report['value_metrics']['recall']:>8.4f} "
            f"{field_report['value_metrics']['f1']:>8.4f} "
            f"{field_report['document_value_match_accuracy']:>8.4f} "
            f"{field_report['document_deduplicated_value_match_accuracy']:>10.4f}"
        )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
