import json

import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from config import MODEL_DIR, REPORT_DIR


MODELS = {
    "baseline_cnn": MODEL_DIR / "baseline_cnn_val_calibrated.npz",
    "resnet18_ft": MODEL_DIR / "resnet18_ft_val_calibrated.npz",
}

NUM_BINS = 15


def calculate_brier_score(probs, labels):
    """Multiclass Brier score."""
    num_classes = probs.shape[1]
    one_hot = np.eye(num_classes)[labels]

    return float(
        np.mean(np.sum((probs - one_hot) ** 2, axis=1))
    )


def reliability_statistics(probs, labels):
    """Calculate confidence, accuracy and ECE for each bin."""
    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correctness = (predictions == labels).astype(float)

    bin_edges = np.linspace(0, 1, NUM_BINS + 1)

    results = []
    ece = 0.0

    for i in range(NUM_BINS):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == NUM_BINS - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)

        count = int(mask.sum())

        if count == 0:
            continue

        avg_confidence = float(confidence[mask].mean())
        avg_accuracy = float(correctness[mask].mean())

        contribution = (
            count / len(labels)
        ) * abs(avg_accuracy - avg_confidence)

        ece += contribution

        results.append({
            "bin": i + 1,
            "lower_bound": float(lower),
            "upper_bound": float(upper),
            "count": count,
            "mean_confidence": avg_confidence,
            "accuracy": avg_accuracy,
            "ece_contribution": float(contribution),
        })

    return float(ece), results


def load_model(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    data = np.load(path)

    required = [
        "labels",
        "original_probs",
        "calibrated_probs",
    ]

    for key in required:
        if key not in data.files:
            raise KeyError(f"Missing array: {key}")

    labels = data["labels"]
    original = data["original_probs"]
    calibrated = data["calibrated_probs"]

    if original.shape != calibrated.shape:
        raise ValueError("Original and calibrated shapes differ.")

    if original.shape != (len(labels), 8):
        raise ValueError("Unexpected probability or label shape.")

    for name, probs in [
        ("original", original),
        ("calibrated", calibrated),
    ]:
        if not np.all(np.isfinite(probs)):
            raise ValueError(f"{name} probabilities contain invalid values.")

        if np.any(probs < 0) or np.any(probs > 1):
            raise ValueError(f"{name} probabilities outside [0, 1].")

        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError(f"{name} probabilities do not sum to 1.")

    return labels, original, calibrated


def plot_reliability(model_name, original_bins, calibrated_bins):
    """Create before-and-after reliability diagram."""
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    for bins, label in [
        (original_bins, "Before calibration"),
        (calibrated_bins, "After calibration"),
    ]:
        confidence = [b["mean_confidence"] for b in bins]
        accuracy = [b["accuracy"] for b in bins]
        counts = [b["count"] for b in bins]

        ax.plot(
            confidence,
            accuracy,
            marker="o",
            linewidth=2,
            label=label,
        )

        for x, y, count in zip(confidence, accuracy, counts):
            ax.annotate(
                str(count),
                (x, y),
                fontsize=7,
                xytext=(3, 3),
                textcoords="offset points",
            )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(f"{model_name}: Reliability Diagram")
    ax.grid(alpha=0.3)
    ax.legend()

    output = REPORT_DIR / f"{model_name}_reliability_diagram.png"

    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot: {output}")


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = {}

    print("STAGE 8 — RELIABILITY AND BRIER SCORE ANALYSIS")
    print("=" * 70)

    for model_name, path in MODELS.items():
        labels, original, calibrated = load_model(path)

        original_brier = calculate_brier_score(
            original, labels
        )

        calibrated_brier = calculate_brier_score(
            calibrated, labels
        )

        original_ece, original_bins = reliability_statistics(
            original, labels
        )

        calibrated_ece, calibrated_bins = reliability_statistics(
            calibrated, labels
        )

        plot_reliability(
            model_name,
            original_bins,
            calibrated_bins,
        )

        all_results[model_name] = {
            "num_images": int(len(labels)),
            "num_classes": int(original.shape[1]),
            "original": {
                "ece": original_ece,
                "brier_score": original_brier,
                "reliability_bins": original_bins,
            },
            "calibrated": {
                "ece": calibrated_ece,
                "brier_score": calibrated_brier,
                "reliability_bins": calibrated_bins,
            },
        }

        print(f"\n{model_name}")
        print(f"Original ECE: {original_ece:.6f}")
        print(f"Calibrated ECE: {calibrated_ece:.6f}")
        print(f"Original Brier: {original_brier:.6f}")
        print(f"Calibrated Brier: {calibrated_brier:.6f}")

    report_path = REPORT_DIR / "calibration_analysis.json"

    report_path.write_text(
        json.dumps(all_results, indent=2)
    )

    print("\nSaved report:", report_path)
    print("\nCalibration analysis completed successfully.")


if __name__ == "__main__":
    main()