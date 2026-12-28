"""Read the checked-in aggregate research snapshot for the pinned benchmark."""
import hashlib
import json
import math
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parents[2] / "reports" / "research"
REPORT_IDS = {
    "comparison": "easyvisa-repeated-cv-v1",
    "nested": "easyvisa-nested-calibration-v1",
    "diagnostics": "easyvisa-frozen-diagnostics-v1",
}


class ResearchUnavailable(ValueError):
    pass


def _read(path):
    if path.stat().st_size > 2_000_000:
        raise ValueError("Research report exceeds size limit")
    return path.read_bytes().replace(b"\r\n", b"\n")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _reject_constant(value):
    raise ValueError("Non-finite research value")


def _json(data):
    return json.loads(data, parse_constant=_reject_constant)


def _same(actual, expected):
    return isinstance(actual, (float, int)) and math.isfinite(actual) and math.isclose(
        actual, expected, rel_tol=0, abs_tol=1e-8)


def load_research(service, directory=REPORT_DIR):
    """Read once at startup; no estimator calls, remote reads or model mutations."""
    try:
        manifest = _json(_read(directory / "manifest.json"))
        if manifest["format_version"] != 1 or set(manifest["reports"]) != set(REPORT_IDS):
            raise ValueError("Invalid research manifest")
        reports = {}
        for name, experiment_id in REPORT_IDS.items():
            entry = manifest["reports"][name]
            filename = name + "_report.json"
            if entry["filename"] != filename:
                raise ValueError("Unexpected research filename")
            raw = _read(directory / filename)
            if (_digest(raw) != entry["sha256"]
                    or entry["submitted_sha256"] not in (_digest(raw), _digest(raw.replace(b"\n", b"\r\n")))):
                raise ValueError("Research checksum mismatch")
            report = _json(raw)
            if report["report_version"] != 1 or report["experiment_id"] != experiment_id:
                raise ValueError("Unexpected research report")
            if report["dataset_sha256"] != service.metadata["dataset_sha256"]:
                raise ValueError("Research dataset mismatch")
            reports[name] = report

        comparison, nested, diagnostics = (reports[k] for k in REPORT_IDS)
        if (nested["comparison_report_sha256"] != manifest["reports"]["comparison"]["submitted_sha256"]
                or nested["partition"] != "train" or comparison["partition"] != "train"
                or nested["profile"] != "full" or comparison["profile"] != "full"
                or nested["quick"] or comparison["quick"]
                or nested["training_rows"] != service.metadata["trained_rows"]
                or comparison["training_rows"] != service.metadata["trained_rows"]):
            raise ValueError("Research protocol mismatch")
        if (diagnostics["model_version"] != service.version
                or diagnostics["model_sha256"] != service.metadata["model_sha256"]
                or diagnostics["threshold"] != service.threshold):
            raise ValueError("Research model mismatch")
        for partition in ("validation", "holdout"):
            published, stored = diagnostics[partition], service.evaluation[partition]
            if published["n"] != stored["n"]:
                raise ValueError("Research partition size mismatch")
            for metric, value in stored["metrics"].items():
                key = "average_precision" if metric == "pr_auc" else metric
                if not _same(published["metrics"][key], value):
                    raise ValueError("Research metric mismatch")
                ci = published["confidence_intervals"]["metrics"][key]
                if not _same(ci["estimate"], value) or not 0 <= ci["lower"] <= ci["upper"] <= 1:
                    raise ValueError("Research interval mismatch")
            stored_groups = {r["continent"]: r for r in stored["subgroup_audit"]}
            current_groups = {r["continent"]: r for r in published["subgroup_uncertainty"]}
            if stored_groups.keys() != current_groups.keys():
                raise ValueError("Research subgroup mismatch")
            for group, row in stored_groups.items():
                record = current_groups[group]
                for field in ("n", "certified_n", "denied_n"):
                    if row[field] != record[field]:
                        raise ValueError("Research subgroup support mismatch")
                for field in ("denied_recall", "false_denied_rate"):
                    interval = record[field]
                    if row[field] is None:
                        if interval is not None:
                            raise ValueError("Research subgroup suppression mismatch")
                    elif (interval is None or not _same(interval["estimate"], row[field])
                          or not 0 <= interval["lower"] <= interval["estimate"] <= interval["upper"] <= 1):
                        raise ValueError("Research subgroup interval mismatch")
        # Only aggregate display fields; no per-fold index hashes or row-level inputs.
        return {
            "model_version": service.version,
            "model_sha256": diagnostics["model_sha256"],
            "dataset_sha256": diagnostics["dataset_sha256"],
            "comparison": {
                "experiment_id": comparison["experiment_id"],
                "training_rows": comparison["training_rows"], "seeds": comparison["seeds"],
                "folds": comparison["folds"], "denied_prevalence": comparison["denied_prevalence"],
                "models": [{"recipe": m["recipe"], "summary": m["summary"],
                            "mean_fit_seconds": m["mean_fit_seconds"]} for m in comparison["models"]],
                "ablation_contrasts": comparison["ablation_contrasts"],
            },
            "nested": {
                "experiment_id": nested["experiment_id"],
                "outer_folds": nested["outer_folds"], "inner_folds": nested["inner_folds"],
                "summary": nested["summary"], "paired_deltas_vs_reference": nested["paired_deltas_vs_reference"],
                "selection_protocol": nested["selection_protocol"],
                "families": {family: [{k: row[k] for k in (
                    "selected_candidate", "selected_params", "selected_calibration", "selected_threshold", "outer_metrics"
                )} for row in rows] for family, rows in nested["families"].items()},
                "limitations": nested["limitations"],
            },
            "diagnostics": diagnostics,
            "sources": manifest["reports"],
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ResearchUnavailable("No verified research snapshot for this model version.") from exc
