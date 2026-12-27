"""Schema, dataset fingerprint and frozen split membership for EasyVisa."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA = ROOT / "config" / "schema.yaml"
DEFAULT_MANIFEST = ROOT / "config" / "split_manifest.json"
SPLITS = ("train", "validation", "test")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_schema(path=DEFAULT_SCHEMA):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def expected_columns(schema):
    return [next(iter(column)) for column in schema["columns"]]


def check_frame(frame, schema):
    """Validate the raw records; known invalid employee counts are warnings."""
    errors, warnings = [], []
    columns = expected_columns(schema)
    if frame.columns.has_duplicates:
        errors.append("Duplicate column names.")
    missing = sorted(set(columns) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(columns))
    if missing or extra:
        errors.append(f"Column mismatch: missing={missing}, extra={extra}.")
    if frame.empty:
        errors.append("Dataset is empty.")
    if errors:
        return errors, warnings

    for col in columns:
        null_count = int(frame[col].isna().sum())
        if null_count:
            errors.append(f"{col}: {null_count} missing values.")

    for col in schema["categorical_columns"]:
        if not frame[col].dropna().map(lambda value: isinstance(value, str)).all():
            errors.append(f"{col}: expected strings.")

    for col, allowed in schema["allowed_categories"].items():
        unexpected_count = int((~frame[col].isin(allowed) & frame[col].notna()).sum())
        if unexpected_count:
            errors.append(f"{col}: {unexpected_count} values outside the allowed categories.")

    ids = frame["case_id"]
    if ids.duplicated().any():
        errors.append("Case IDs are not unique.")
    if ids.dropna().map(lambda value: isinstance(value, str) and not value.strip()).any():
        errors.append("Blank case IDs found.")
    if frame.drop(columns="case_id").duplicated().any():
        errors.append("Duplicate feature/target records found.")

    for col in schema["numerical_columns"]:
        series = frame[col]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            errors.append(f"{col}: expected a numeric column.")
            continue
        values = series.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            errors.append(f"{col}: non-finite values found.")
            continue
        if col in ("no_of_employees", "yr_of_estab") and not np.equal(values, np.floor(values)).all():
            errors.append(f"{col}: expected whole numbers.")
        if col == "prevailing_wage":
            if (values <= 0).any():
                errors.append("prevailing_wage: non-positive values found.")
            # The supplied CSV represents wages to at most four decimal places.
            if not np.allclose(values, np.round(values, 4), rtol=0, atol=1e-8):
                errors.append("prevailing_wage: values exceed the benchmark's four-decimal precision.")
        if col == "yr_of_estab":
            lo, hi = schema["benchmark_establishment_year_range"]
            if ((values < lo) | (values > hi)).any():
                errors.append("yr_of_estab: outside the historical benchmark range.")
        if col == "no_of_employees":
            invalid = int((values <= 0).sum())
            if invalid:
                warnings.append(
                    f"no_of_employees: {invalid} non-positive values retained; "
                    "mark as missing and impute using training data during transformation."
                )
    return errors, warnings


def canonical_fingerprint(frame, schema):
    """Order-independent hash of IDs and all raw feature/target values.

    Numeric wages are normalised to the documented four decimal places to
    avoid float representation differences between CSV and MongoDB.
    """
    errors, _ = check_frame(frame, schema)
    if errors:
        raise ValueError("Invalid dataset: " + " ".join(errors))
    columns = expected_columns(schema)
    hasher = hashlib.sha256()
    hasher.update((json.dumps(columns, separators=(",", ":")) + "\n").encode("utf-8"))
    ordered = frame[columns].sort_values("case_id", kind="stable")
    for row in ordered.itertuples(index=False, name=None):
        values = []
        for col, value in zip(columns, row):
            if col in ("no_of_employees", "yr_of_estab"):
                values.append(int(value))
            elif col == "prevailing_wage":
                values.append(format(float(value), ".4f"))
            else:
                values.append(str(value))
        hasher.update((json.dumps(values, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    return hasher.hexdigest()


def make_manifest(frame, schema, source_csv_sha256, seed=42):
    """Reproduce the notebook's split using the original CSV row order."""
    fingerprint = canonical_fingerprint(frame, schema)
    labels = frame["case_status"].map({"Certified": 0, "Denied": 1})
    indices = np.arange(len(frame))
    dev, test = train_test_split(indices, test_size=0.20, stratify=labels, random_state=seed)
    train, validation = train_test_split(
        dev, test_size=0.25, stratify=labels.iloc[dev], random_state=seed
    )
    groups = {
        name: frame.iloc[idx]["case_id"].tolist()
        for name, idx in zip(SPLITS, (train, validation, test))
    }
    return {
        "manifest_version": 1,
        "dataset": "EasyVisa",
        "dataset_source": "https://www.kaggle.com/datasets/moro23/easyvisa-dataset",
        "source_csv_sha256": source_csv_sha256,
        "canonical_sha256": fingerprint,
        "row_count": len(frame),
        "seed": seed,
        "ratios": {"train": 0.60, "validation": 0.20, "test": 0.20},
        "counts": {name: len(ids) for name, ids in groups.items()},
        "splits": groups,
    }


def verify_manifest(frame, schema, manifest):
    if manifest.get("manifest_version") != 1:
        raise ValueError("Unsupported split manifest version.")
    groups = manifest.get("splits", {})
    if set(groups) != set(SPLITS):
        raise ValueError("Split manifest must contain train, validation and test.")
    all_ids = [identifier for name in SPLITS for identifier in groups[name]]
    if any(not groups[name] for name in SPLITS):
        raise ValueError("All three benchmark splits must contain records.")
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Duplicate or overlapping split IDs.")
    if len(all_ids) != manifest.get("row_count") or len(all_ids) != len(frame):
        raise ValueError("Dataset row count differs from the frozen manifest.")
    if {name: len(groups[name]) for name in SPLITS} != manifest.get("counts"):
        raise ValueError("Manifest counts do not match its case IDs.")
    fingerprint = canonical_fingerprint(frame, schema)
    if set(all_ids) != set(frame["case_id"]):
        raise ValueError("Dataset case IDs differ from the frozen manifest.")
    if fingerprint != manifest.get("canonical_sha256"):
        raise ValueError(
            "Dataset contents differ from the frozen EasyVisa snapshot. "
            "Check the data source; do not silently regenerate the benchmark manifest."
        )
    return fingerprint


def split_from_manifest(frame, schema, manifest):
    """Restore exact membership and ordering even if MongoDB returns shuffled rows."""
    fingerprint = verify_manifest(frame, schema, manifest)
    indexed = frame[expected_columns(schema)].set_index("case_id", drop=False)
    splits = {
        name: indexed.loc[manifest["splits"][name]].reset_index(drop=True)
        for name in SPLITS
    }
    return splits, fingerprint
