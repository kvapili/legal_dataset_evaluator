# Evaluator Scripts

This directory contains two main scripts:

- `evaluate.py`: computes per-attribute evaluation metrics against a curated gold dataset
- `filter_mismatches.py`: prints document-level matches or mismatches for inspection

## Input files

Both scripts expect two CSV inputs:

- a gold dataset
- a prediction dataset

### Gold dataset

The gold CSV is expected to use the curated schema already present in `data/`, for example:

- `data/curated_golden_set.csv`
- `data/curated_golden_set_v1.csv`
- `data/curated_annotation_v3.csv`

Expected columns:

- `id`
- `text`
- `<attribute>.text.curated`
- `<attribute>.value.curated`

Example:

```text
id,text,amountUsed.text.curated,amountUsed.value.curated,...
115122469,...,"1,01 mg/l alkoholu v dychu","1.01 mg/l",...
```

Notes:

- Multiple mentions in one cell are separated by `;`.
- Gold `*.position.curated` columns are ignored by the current evaluator.
- The evaluator compares values in lowercase.
- Whitespace differences in span text are ignored.

### Prediction dataset

The prediction CSV is expected to use the flat prediction schema:

- `index`
- `text`
- `<attribute>_span`
- `<attribute>_value`
- `<attribute>_class`

or repeated slots:

- `<attribute>_1_span`
- `<attribute>_1_value`
- `<attribute>_1_class`
- `<attribute>_2_span`
- ...

Examples:

- `data/eval_flat_results_extract_complex_gpt-5-mini.csv`
- `data/eval_flat_results_extract_complex_gpt-5-mini_v2.csv`
- `data/langextract_csv_gemini.csv`

Example header fragment:

```text
index,text,amountUsed_span,amountUsed_value,amountUsed_class,substanceUsed_span,...
```

Notes:

- `langextract*.csv` files in `data/` were already rewritten to this same flat schema.
- The evaluator decides per attribute whether to compare prediction `value` or prediction `class`.

## `evaluate.py`

`evaluate.py` evaluates the prediction file against the gold file and prints one final per-attribute table.

### Usage

```bash
python evaluate.py --gold data/curated_golden_set.csv --pred data/eval_flat_results_extract_complex_gpt-5-mini.csv
```

Optional JSON output:

```bash
python evaluate.py \
  --gold data/curated_golden_set.csv \
  --pred data/eval_flat_results_extract_complex_gpt-5-mini.csv \
  --json-out /tmp/eval_report.json
```

### Output

The script prints one row per attribute with these columns:

- `attribute`
- `mode`
- `attr_p`, `attr_r`, `attr_f1`
- `exact_p`, `exact_r`, `exact_f1`
- `overlap_p`, `overlap_r`, `overlap_f1`
- `value_p`, `value_r`, `value_f1`
- `doc_acc`
- `dedup_doc`

### Meaning of the modes

- `value_only`: compare only the normalized value
- `exact_span_only`: compare only the extracted span text with exact match
- `overlap_span_only`: compare only the extracted span text with overlap matching
- `exact_span_and_value`: require both exact span match and value match
- `overlap_span_and_value`: require both overlap span match and value match

### Document metrics

- `doc_acc`: fraction of documents where the attribute matches according to its configured mode
- `dedup_doc`: same as `doc_acc`, but duplicate mentions inside one document are removed first

For `value_only`, duplicates are repeated equal values in the same document.

For span-based modes, duplicates are repeated equal span texts in the same document.

## `filter_mismatches.py`

`filter_mismatches.py` is an inspection tool. It converts the prediction file to a gold-like representation and then prints per-document rows for matches or mismatches.

### Usage

Basic mismatch listing:

```bash
python filter_mismatches.py \
  --gold data/curated_golden_set.csv \
  --pred data/eval_flat_results_extract_complex_gpt-5-mini.csv
```

Only one attribute:

```bash
python filter_mismatches.py \
  --gold data/curated_golden_set.csv \
  --pred data/eval_flat_results_extract_complex_gpt-5-mini.csv \
  --attributes substanceUsed
```

Only matching rows:

```bash
python filter_mismatches.py \
  --gold data/curated_golden_set.csv \
  --pred data/eval_flat_results_extract_complex_gpt-5-mini.csv \
  --result match
```

Only value mismatches:

```bash
python filter_mismatches.py \
  --gold data/curated_golden_set.csv \
  --pred data/eval_flat_results_extract_complex_gpt-5-mini.csv \
  --only value
```

Write to file instead of stdout:

```bash
python filter_mismatches.py \
  --gold data/curated_golden_set.csv \
  --pred data/eval_flat_results_extract_complex_gpt-5-mini.csv \
  --out data/mismatches.csv
```

### Output format

The output is `|`-delimited and contains:

- `id`
- `attribute`
- `mismatch_types`
- `gold_text`
- `pred_text`
- `gold_value`
- `pred_value`
- `full_text`

### Important options

- `--attributes`: comma-separated list such as `amountUsed,substanceUsed`
- `--only all`: keep rows with any mismatch
- `--only per-attribute`: keep rows based on the configured evaluation rule for that attribute
- `--only exact-span`: keep rows failing exact span comparison
- `--only overlap-span`: keep rows failing overlap span comparison
- `--only value`: keep rows failing value comparison
- `--result mismatch`: show mismatches
- `--result match`: show matches

## Current attribute configuration

The current attribute behavior is defined in `FIELD_CONFIG` in `evaluate.py`.

At the moment:

- `amountUsed`: `exact_span_only`
- `substanceUsed`: `value_only`
- `checkedBy`: `overlap_span_only`
- `placeOfOffense`: `overlap_span_only`
- `measuringDevice`: `overlap_span_only`
- `measuringMethod`: `overlap_span_and_value`
- `vehicleModel`: `overlap_span_only`
- `dateOfOffense`: `exact_span_only`
- `measuringTime`: `exact_span_only`
- `timeOfOffense`: `exact_span_only`
- `vehicleType`: `overlap_span_and_value`
- `refusedTesting`: `value_only`
- `placeDetails`: `overlap_span_only`
- `geographicalDetails`: `overlap_span_only`
- `reasonForCheck`: `value_only`
- `licenseStatus`: `value_only`
- `typeOfRoad`: `overlap_span_and_value`
