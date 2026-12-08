"""Smoke test a running churn API with its real model.

Checks /health, a real /predict call (which loads the model artifact) and
that /metrics counted it. Exits non-zero on any failure so CI can gate on it.
Standard library only, so it runs on a bare CI runner.

    python scripts/smoke_test.py --url http://localhost:8000
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

SAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 64.5,
    "TotalCharges": 774.0,
}


def fail(message: str) -> None:
    print(f"SMOKE TEST FAILED: {message}", file=sys.stderr)
    sys.exit(1)


def wait_for_health(base_url: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5) as r:
                if r.status == 200:
                    print("ok  /health")
                    return
        except (urllib.error.URLError, ConnectionError):
            pass
        if time.monotonic() > deadline:
            fail(f"{base_url}/health not healthy after {timeout:.0f}s")
        time.sleep(1)


def check_prediction(base_url: str) -> None:
    request = urllib.request.Request(
        f"{base_url}/predict",
        data=json.dumps(SAMPLE_CUSTOMER).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as r:
            body = json.load(r)
    except urllib.error.HTTPError as error:
        fail(f"/predict returned HTTP {error.code}: {error.read().decode()}")

    probability = body.get("churn_probability")
    prediction = body.get("churn_prediction")
    if not isinstance(probability, float) or not 0 <= probability <= 1:
        fail(f"/predict returned an invalid probability: {body}")
    if prediction not in (0, 1):
        fail(f"/predict returned an invalid class: {body}")
    print(f"ok  /predict -> {body}")


def check_metrics(base_url: str) -> None:
    with urllib.request.urlopen(f"{base_url}/metrics", timeout=5) as r:
        text = r.read().decode()
    for line in text.splitlines():
        if line.startswith("churn_prediction_requests_total "):
            if float(line.split()[1]) >= 1:
                print(f"ok  /metrics -> {line}")
                return
    fail("/metrics did not count the prediction request")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    base_url = args.url.rstrip("/")

    wait_for_health(base_url, args.timeout)
    check_prediction(base_url)
    check_metrics(base_url)
    print("Smoke test passed.")


if __name__ == "__main__":
    main()
