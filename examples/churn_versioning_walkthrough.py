"""End-to-end walkthrough of mlflow-triton packaging and repository versioning.

Trains three customer-churn pipelines with scikit-learn, logs and registers them
through mlflow_triton.sklearn.log_model, and exports a verification summary:
  1. baseline-logreg       -> Registry v1, Triton directory 1/
  2. tuned-regularization  -> Compatible config.pbtxt -> Registry v2, shared 1/ + 2/
  3. expanded-features-v3  -> Changed config.pbtxt    -> Registry v3, fresh 1/

Run against an MLflow 3 tracking server:
  python examples/churn_versioning_walkthrough.py \
    --tracking-uri http://127.0.0.1:5055 \
    --export-dir ./export

Verify a running Triton endpoint against the unrounded Run 2 reference output:
  python examples/churn_versioning_walkthrough.py \
    --export-dir ./export \
    --verify-triton-url http://127.0.0.1:18000
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import skops
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mlflow_triton import sklearn as triton_sklearn


def build_synthetic_churn_dataset(seed: int = 42, n_rows: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure_months = rng.integers(1, 72, size=n_rows).astype(np.int64)
    monthly_charges = np.round(rng.uniform(24.0, 118.0, size=n_rows), 2).astype(
        np.float32
    )
    support_tickets = rng.poisson(1.6, size=n_rows).astype(np.int64)
    monthly_gb_used = np.round(rng.gamma(shape=3.0, scale=45.0, size=n_rows), 1).astype(
        np.float32
    )
    contract_type = rng.choice(
        ["month-to-month", "one-year", "two-year"],
        size=n_rows,
        p=[0.52, 0.28, 0.20],
    )
    payment_method = rng.choice(
        ["card", "bank-transfer", "invoice"],
        size=n_rows,
        p=[0.45, 0.35, 0.20],
    )

    logit = (
        -1.15
        - 0.038 * tenure_months
        + 0.019 * monthly_charges
        + 0.42 * support_tickets
        - 0.004 * monthly_gb_used
        + np.where(contract_type == "month-to-month", 1.15, 0.0)
        + np.where(contract_type == "two-year", -0.75, 0.0)
        + np.where(payment_method == "invoice", 0.45, 0.0)
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    churned = (rng.uniform(0.0, 1.0, size=n_rows) < probs).astype(np.int64)

    return pd.DataFrame(
        {
            "tenure months": tenure_months,
            "monthly charges": monthly_charges,
            "support_tickets": support_tickets,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "monthly_gb_used": monthly_gb_used,
            "churned": churned,
        }
    )


def make_churn_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    regularization_c: float,
    max_iter: int = 300,
) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ]
    )
    classifier = LogisticRegression(
        C=regularization_c,
        max_iter=max_iter,
        random_state=42,
    )
    return Pipeline([("preprocess", preprocessor), ("classifier", classifier)])


def verify_triton_endpoint(export_dir: Path, triton_url: str) -> None:
    summary = json.loads((export_dir / "summary.json").read_text(encoding="utf-8"))
    shared_dir = Path(summary["shared_download"])
    request_path = shared_dir / "model_repository" / "churn_classifier" / "request.json"
    endpoint = triton_url.rstrip("/") + "/v2/models/churn_classifier/infer"
    req = urllib.request.Request(
        endpoint,
        data=request_path.read_bytes(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    output = payload["outputs"][0]
    triton_probs = np.asarray(output["data"], dtype=np.float64).reshape(output["shape"])
    expected_probs = np.asarray(
        summary["runs"][1]["sample_probabilities"], dtype=np.float64
    )
    np.testing.assert_allclose(triton_probs, expected_probs, rtol=1e-12, atol=1e-12)
    max_abs_diff = float(np.max(np.abs(triton_probs - expected_probs)))
    print(
        f"Verified Triton model={payload['model_name']} "
        f"version={payload['model_version']} "
        f"max_abs_diff={max_abs_diff:.3e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracking-uri",
        default="http://127.0.0.1:5055",
        help="MLflow tracking URI",
    )
    parser.add_argument(
        "--experiment-name",
        default="customer-churn-triton",
        help="MLflow experiment name",
    )
    parser.add_argument(
        "--registered-model-name",
        default="churn-classifier",
        help="MLflow Registered Model name",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Directory to download the shared repository and write summary.json",
    )
    parser.add_argument(
        "--verify-triton-url",
        default=None,
        help="If set, verify a live Triton endpoint against --export-dir/summary.json",
    )
    args = parser.parse_args()

    if args.verify_triton_url is not None:
        if args.export_dir is None:
            parser.error("--verify-triton-url requires --export-dir")
        verify_triton_endpoint(args.export_dir.resolve(), args.verify_triton_url)
        return

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    df = build_synthetic_churn_dataset()
    train_df, test_df = train_test_split(
        df, test_size=0.25, random_state=42, stratify=df["churned"]
    )

    base_num = ["tenure months", "monthly charges", "support_tickets"]
    expanded_num = [*base_num, "monthly_gb_used"]
    cat_cols = ["contract_type", "payment_method"]

    runs_spec = [
        ("baseline-logreg", base_num, 0.15),
        ("tuned-regularization", base_num, 1.25),
        ("expanded-features-v3", expanded_num, 1.25),
    ]

    summary: list[dict[str, object]] = []

    for run_name, num_cols, reg_c in runs_spec:
        feature_cols = [*num_cols, *cat_cols]
        x_train, y_train = train_df[feature_cols], train_df["churned"]
        x_test, y_test = test_df[feature_cols], test_df["churned"]

        pipeline = make_churn_pipeline(
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            regularization_c=reg_c,
        )
        pipeline.fit(x_train, y_train)

        proba = pipeline.predict_proba(x_test)[:, 1]
        preds = (proba >= 0.5).astype(np.int64)
        acc = float(accuracy_score(y_test, preds))
        auc = float(roc_auc_score(y_test, proba))

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {
                    "regularization_c": reg_c,
                    "n_features": len(feature_cols),
                }
            )
            mlflow.log_metrics({"accuracy": round(acc, 4), "roc_auc": round(auc, 4)})

            example = x_test.iloc[:2].reset_index(drop=True)
            # Include skops explicitly because MLflow 3 saves sklearn models in
            # skops format by default, which is imported at load time rather than
            # during the in-memory prediction trace.
            info = triton_sklearn.log_model(
                pipeline,
                name="churn_classifier",
                input_example=example,
                pyfunc_predict_fn="predict_proba",
                registered_model_name=args.registered_model_name,
                extra_pip_requirements=[f"skops=={skops.__version__}"],
            )

        loaded_info = mlflow.models.get_model_info(info.model_uri)
        triton_flavor = loaded_info.flavors["triton"]
        record = {
            "run_name": run_name,
            "run_id": run.info.run_id,
            "model_id": info.model_id,
            "model_uri": info.model_uri,
            "registry_version": str(info.registered_model_version),
            "accuracy": round(acc, 4),
            "roc_auc": round(auc, 4),
            "triton_flavor": triton_flavor,
            "sample_probabilities": pipeline.predict_proba(example).tolist(),
        }
        summary.append(record)
        print(
            f"[{run_name}] registry=v{info.registered_model_version} "
            f"triton_dir={triton_flavor['model_version']}/ "
            f"uri={info.model_uri} roc_auc={auc:.4f}"
        )

    if args.export_dir is not None:
        export_root = args.export_dir.resolve()
        if export_root.exists():
            shutil.rmtree(export_root)
        shared_dst = export_root / "shared_repository"
        v3_dst = export_root / "v3_repository"
        shared_dst.mkdir(parents=True)
        v3_dst.mkdir(parents=True)

        v1_model_id = summary[0]["model_id"]
        v3_model_id = summary[2]["model_id"]
        shared_download = Path(
            mlflow.artifacts.download_artifacts(
                artifact_uri=f"models:/{v1_model_id}",
                dst_path=str(shared_dst),
            )
        )
        v3_download = Path(
            mlflow.artifacts.download_artifacts(
                artifact_uri=f"models:/{v3_model_id}",
                dst_path=str(v3_dst),
            )
        )
        (export_root / "summary.json").write_text(
            json.dumps(
                {
                    "runs": summary,
                    "shared_download": str(shared_download),
                    "v3_download": str(v3_download),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Downloaded shared repository snapshot to: {shared_download}")


if __name__ == "__main__":
    main()
