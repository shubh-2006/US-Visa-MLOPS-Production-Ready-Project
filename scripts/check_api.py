"""Smoke-test the running benchmark API using only the Python standard library."""

import argparse
import json
from statistics import median
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

SCENARIO = {
    "education_of_employee": "Bachelor's", "has_job_experience": "Y",
    "requires_job_training": "N", "no_of_employees": 2000, "yr_of_estab": 2000,
    "region_of_employment": "South", "prevailing_wage": 65000,
    "unit_of_wage": "Year", "full_time_position": "Y",
}


def call(base, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(base.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=15) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.load(exc)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8081")
    args = parser.parse_args()
    status, health = call(args.base_url, "/health")
    require(status == 200 and health["status"] == "ok", "Health check failed.")
    print("Health:", health)
    status, ready = call(args.base_url, "/ready")
    print("Readiness:", ready)
    require(status == 200 and ready["status"] == "ready", "Model not ready.")
    status, model = call(args.base_url, "/api/model")
    require(status == 200 and model["version"] == ready["model_version"], "Model information mismatch.")
    print("Version:", model["version"])
    print("Holdout macro F1:", model["holdout"]["metrics"]["macro_f1"])
    timings, wall = [], []
    for _ in range(5):
        start = perf_counter()
        status, result = call(args.base_url, "/api/predict", SCENARIO)
        wall.append((perf_counter() - start) * 1000)
        require(status == 200 and result["model_version"] == model["version"], "Prediction failed.")
        scores = result["probabilities"]
        require(abs(scores["denied"] + scores["certified"] - 1.0) < 1e-8, "Invalid probabilities.")
        require(result["predicted_historical_label"] == (
            "Denied" if scores["denied"] >= result["classification_threshold"] else "Certified"),
            "Prediction threshold mismatch.")
        timings.append(result["inference_ms"])
    print("Hypothetical scenario:", json.dumps(result, indent=2))
    print(f"Median model inference (5 warm requests): {median(timings):.2f} ms")
    print(f"Median HTTP round trip: {median(wall):.2f} ms")
    status, _ = call(args.base_url, "/api/predict", {**SCENARIO, "no_of_employees": -1})
    require(status == 422, "Invalid employee count was not rejected.")
    status, _ = call(args.base_url, "/api/predict", {**SCENARIO, "continent": "Asia"})
    require(status == 422, "Excluded continent input was not rejected.")
    status, _ = call(args.base_url, "/train")
    require(status == 404, "Web training endpoint should not exist.")
    print("Input validation: PASSED")
    print("Web-triggered training: absent")
    print("API smoke test: PASSED")


if __name__ == "__main__":
    main()
