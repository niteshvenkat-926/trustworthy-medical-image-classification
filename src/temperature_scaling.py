import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from pathlib import Path

from config import MODEL_DIR, REPORT_DIR


MODELS = {
    "baseline_cnn": MODEL_DIR / "baseline_cnn_val_logits.npz",
    "resnet18_ft": MODEL_DIR / "resnet18_ft_val_logits.npz",
}

# ECE configuration
ECE_BINS = 15

# Search positive temperatures in log space.
MIN_TEMPERATURE = 0.05
MAX_TEMPERATURE = 20.0


def calculate_nll(logits, labels):
    """Calculate multiclass negative log-likelihood."""
    log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
    selected = log_probs[np.arange(len(labels)), labels]
    return float(-np.mean(selected))


def calculate_brier_score(probs, labels, num_classes):
    """Calculate multiclass Brier score."""
    one_hot = np.eye(num_classes)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def calculate_ece(probs, labels, num_bins=ECE_BINS):
    """Calculate top-label Expected Calibration Error."""
    confidence = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correctness = (predictions == labels).astype(float)

    ece = 0.0
    bin_results = []

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)

    for i in range(num_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == num_bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)

        count = int(mask.sum())

        if count == 0:
            continue

        bin_confidence = float(confidence[mask].mean())
        bin_accuracy = float(correctness[mask].mean())

        contribution = (
            count / len(labels)
        ) * abs(bin_accuracy - bin_confidence)

        ece += contribution

        bin_results.append({
            "bin": i + 1,
            "count": count,
            "mean_confidence": bin_confidence,
            "accuracy": bin_accuracy,
            "ece_contribution": float(contribution),
        })

    return float(ece), bin_results


def calculate_metrics(logits, labels):
    """Calculate classification and calibration metrics."""
    probs = softmax(logits, axis=1)
    predictions = np.argmax(probs, axis=1)

    ece, bins = calculate_ece(probs, labels)

    return {
        "accuracy": float(np.mean(predictions == labels)),
        "nll": calculate_nll(logits, labels),
        "brier_score": calculate_brier_score(
            probs, labels, logits.shape[1]
        ),
        "ece": ece,
        "mean_confidence": float(np.mean(np.max(probs, axis=1))),
        "reliability_bins": bins,
    }, probs


def fit_temperature(logits, labels):
    """Find the positive temperature minimizing validation NLL."""

    def objective(log_temperature):
        temperature = np.exp(log_temperature)
        return calculate_nll(logits / temperature, labels)

    result = minimize_scalar(
        objective,
        method="bounded",
        bounds=(
            np.log(MIN_TEMPERATURE),
            np.log(MAX_TEMPERATURE),
        ),
        options={"xatol": 1e-8, "maxiter": 1000},
    )

    if not result.success:
        raise RuntimeError(
            f"Temperature optimization failed: {result.message}"
        )

    temperature = float(np.exp(result.x))

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"Invalid temperature: {temperature}")

    return temperature, float(result.fun)


def process_model(model_name, path):
    """Fit and evaluate temperature scaling for one model."""

    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    data = np.load(path)

    if "logits" not in data.files or "labels" not in data.files:
        raise KeyError(f"{path} must contain logits and labels.")

    logits = data["logits"].astype(np.float64)
    labels = data["labels"].astype(np.int64)

    if logits.ndim != 2:
        raise ValueError(f"{model_name}: logits must be a 2D array.")

    if labels.ndim != 1 or len(labels) != len(logits):
        raise ValueError(f"{model_name}: invalid label shape.")

    if not np.all(np.isfinite(logits)):
        raise ValueError(f"{model_name}: logits contain non-finite values.")

    if np.any(labels < 0) or np.any(labels >= logits.shape[1]):
        raise ValueError(f"{model_name}: invalid class labels.")

    print(f"\n{'=' * 65}")
    print(model_name)
    print("=" * 65)

    # Original, uncalibrated model.
    original_metrics, original_probs = calculate_metrics(
        logits, labels
    )

    # Fit temperature using validation NLL.
    temperature, optimized_nll = fit_temperature(
        logits, labels
    )

    # Apply temperature scaling.
    calibrated_logits = logits / temperature

    calibrated_metrics, calibrated_probs = calculate_metrics(
        calibrated_logits, labels
    )

    # Positive temperature scaling must preserve argmax predictions.
    original_predictions = np.argmax(logits, axis=1)
    calibrated_predictions = np.argmax(
        calibrated_logits, axis=1
    )

    predictions_unchanged = np.array_equal(
        original_predictions, calibrated_predictions
    )

    if not predictions_unchanged:
        raise AssertionError(
            "Temperature scaling unexpectedly changed predictions."
        )

    if not np.isclose(
        optimized_nll, calibrated_metrics["nll"], atol=1e-7
    ):
        raise AssertionError("Optimized NLL does not match evaluated NLL.")

    # Save calibrated probabilities and associated labels.
    output_path = MODEL_DIR / f"{model_name}_val_calibrated.npz"

    np.savez_compressed(
        output_path,
        labels=labels,
        original_probs=original_probs.astype(np.float32),
        calibrated_probs=calibrated_probs.astype(np.float32),
        temperature=np.array(temperature),
    )

    print(f"Images: {len(labels)}")
    print(f"Classes: {logits.shape[1]}")
    print(f"Learned temperature: {temperature:.8f}")
    print(f"Original NLL: {original_metrics['nll']:.6f}")
    print(f"Calibrated NLL: {calibrated_metrics['nll']:.6f}")
    print(f"Predictions unchanged: {predictions_unchanged}")
    print(f"Saved: {output_path}")

    return {
        "model": model_name,
        "num_images": int(len(labels)),
        "num_classes": int(logits.shape[1]),
        "temperature": temperature,
        "optimization_nll": optimized_nll,
        "predictions_unchanged": predictions_unchanged,
        "original": original_metrics,
        "calibrated": calibrated_metrics,
        "output_file": str(output_path),
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("STAGE 8 — TEMPERATURE SCALING")
    print("=" * 65)
    print("Calibration fitting uses validation data only.")
    print(f"ECE bins: {ECE_BINS}")

    results = {}

    for model_name, path in MODELS.items():
        results[model_name] = process_model(
            model_name, path
        )

    report_path = REPORT_DIR / "temperature_scaling_results.json"

    report_path.write_text(
        json.dumps(results, indent=2)
    )

    print("\n\nFINAL COMPARISON")
    print("=" * 90)

    print(
        f"{'Model':<18}"
        f"{'Temperature':>13}"
        f"{'NLL Before':>13}"
        f"{'NLL After':>13}"
        f"{'ECE Before':>13}"
        f"{'ECE After':>13}"
    )

    for model_name, result in results.items():
        before = result["original"]
        after = result["calibrated"]

        print(
            f"{model_name:<18}"
            f"{result['temperature']:>13.5f}"
            f"{before['nll']:>13.5f}"
            f"{after['nll']:>13.5f}"
            f"{before['ece']:>13.5f}"
            f"{after['ece']:>13.5f}"
        )

    print(f"\nSaved report: {report_path}")
    print("\nTemperature scaling completed successfully.")


if __name__ == "__main__":
    main()