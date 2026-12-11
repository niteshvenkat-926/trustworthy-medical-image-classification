import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import REPORT_DIR, MODEL_DIR


MODELS = {
    "baseline_cnn": MODEL_DIR / "baseline_cnn_val_mcd.npz",
    "resnet18_ft": MODEL_DIR / "resnet18_ft_val_mcd.npz",
}

UNCERTAINTY_METRICS = [
    "predictive_entropy",
    "mutual_information",
]

REVIEW_PERCENTAGES = [5, 10, 15, 20]


def load_model_data(model_name, path):
    """Load and validate one model's saved MC Dropout results."""
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    data = np.load(path)

    required = [
        "labels",
        "predictions",
        "predictive_entropy",
        "expected_entropy",
        "mutual_information",
        "prediction_flips",
    ]

    for key in required:
        if key not in data.files:
            raise KeyError(f"{model_name}: missing array '{key}'")

    labels = data["labels"]
    predictions = data["predictions"]

    if labels.shape != (1712,) or predictions.shape != labels.shape:
        raise ValueError(f"{model_name}: unexpected label/prediction shapes")

    result = {
        "labels": labels,
        "predictions": predictions,
        "correct": predictions == labels,
        "predictive_entropy": data["predictive_entropy"],
        "mutual_information": data["mutual_information"],
        "expected_entropy": data["expected_entropy"],
        "prediction_flips": data["prediction_flips"],
    }

    for key in [
        "predictive_entropy",
        "mutual_information",
        "expected_entropy",
        "prediction_flips",
    ]:
        if result[key].shape != labels.shape:
            raise ValueError(f"{model_name}: invalid shape for {key}")

    for key in UNCERTAINTY_METRICS:
        if not np.all(np.isfinite(result[key])):
            raise ValueError(f"{model_name}: non-finite values in {key}")

        if np.any(result[key] < -1e-7):
            raise ValueError(f"{model_name}: negative values in {key}")

    print(
        f"{model_name}: loaded {len(labels)} images | "
        f"accuracy = {result['correct'].mean():.4%} | "
        f"errors = {(~result['correct']).sum()}"
    )

    return result


def distribution_statistics(values):
    """Calculate descriptive statistics for an uncertainty distribution."""
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }


def compare_correct_incorrect(model_name, data):
    """Compare uncertainty distributions for correct and incorrect predictions."""
    results = {}

    correct = data["correct"]

    for metric in UNCERTAINTY_METRICS:
        values = data[metric]

        correct_values = values[correct]
        incorrect_values = values[~correct]

        results[metric] = {
            "correct_predictions": distribution_statistics(correct_values),
            "incorrect_predictions": distribution_statistics(incorrect_values),
            "mean_difference_incorrect_minus_correct": float(
                np.mean(incorrect_values) - np.mean(correct_values)
            ),
            "median_difference_incorrect_minus_correct": float(
                np.median(incorrect_values) - np.median(correct_values)
            ),
        }

    return results


def evaluate_review_thresholds(model_name, data):
    """
    Flag the highest-uncertainty images for hypothetical human review.

    The top k images are selected using their uncertainty ranking.
    This guarantees the requested review percentage even when values tie.
    """
    correct = data["correct"]
    n = len(correct)
    total_errors = int((~correct).sum())

    rows = []

    for metric in UNCERTAINTY_METRICS:
        values = data[metric]

        # Highest uncertainty first.
        ranking = np.argsort(-values, kind="stable")

        for percentage in REVIEW_PERCENTAGES:
            k = max(1, int(np.ceil(n * percentage / 100)))
            flagged_indices = ranking[:k]

            flagged = np.zeros(n, dtype=bool)
            flagged[flagged_indices] = True

            flagged_count = int(flagged.sum())
            errors_flagged = int((flagged & ~correct).sum())
            correct_flagged = int((flagged & correct).sum())
            errors_remaining = total_errors - errors_flagged

            rows.append({
                "model": model_name,
                "uncertainty_metric": metric,
                "review_percentage_target": percentage,
                "reviewed_images": flagged_count,
                "actual_review_coverage_pct": flagged_count / n * 100,
                "uncertainty_cutoff": float(values[flagged_indices[-1]]),
                "errors_in_review": errors_flagged,
                "correct_in_review": correct_flagged,
                "error_detection_recall_pct": (
                    errors_flagged / total_errors * 100
                    if total_errors else 0.0
                ),
                "review_precision_pct": (
                    errors_flagged / flagged_count * 100
                    if flagged_count else 0.0
                ),
                "errors_remaining": errors_remaining,
                "remaining_error_rate_pct": (
                    errors_remaining / (n - flagged_count) * 100
                    if n > flagged_count else 0.0
                ),
            })

    return rows


def save_distribution_plot(all_data):
    """Plot uncertainty distributions for correct and incorrect predictions."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    model_names = list(all_data.keys())

    for row, metric in enumerate(UNCERTAINTY_METRICS):
        for col, model_name in enumerate(model_names):
            ax = axes[row, col]
            data = all_data[model_name]

            correct_values = data[metric][data["correct"]]
            incorrect_values = data[metric][~data["correct"]]

            ax.hist(
                correct_values,
                bins=40,
                alpha=0.65,
                density=True,
                label="Correct predictions",
            )
            ax.hist(
                incorrect_values,
                bins=40,
                alpha=0.65,
                density=True,
                label="Incorrect predictions",
            )

            ax.set_title(f"{model_name} — {metric}")
            ax.set_xlabel(metric.replace("_", " ").title())
            ax.set_ylabel("Density")
            ax.legend()
            ax.grid(alpha=0.2)

    fig.suptitle(
        "MC Dropout Uncertainty: Correct vs Incorrect Predictions",
        fontsize=14,
    )
    fig.tight_layout()

    output_path = REPORT_DIR / "mcd_uncertainty_distributions.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot: {output_path}")


def save_review_plot(review_df):
    """Plot error detection recall at different review budgets."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metric in zip(axes, UNCERTAINTY_METRICS):
        subset = review_df[review_df["uncertainty_metric"] == metric]

        for model_name in MODELS:
            model_subset = subset[subset["model"] == model_name]

            ax.plot(
                model_subset["review_percentage_target"],
                model_subset["error_detection_recall_pct"],
                marker="o",
                label=model_name,
            )

        ax.set_title(metric.replace("_", " ").title())
        ax.set_xlabel("Images selected for review (%)")
        ax.set_ylabel("Errors captured (%)")
        ax.set_xticks(REVIEW_PERCENTAGES)
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle("Human-Review Simulation: Error Detection")
    fig.tight_layout()

    output_path = REPORT_DIR / "mcd_human_review_analysis.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot: {output_path}")


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    all_data = {}
    summary = {}
    review_rows = []

    print("\nSTAGE 7 — STEP 2: UNCERTAINTY ANALYSIS")
    print("=" * 65)

    for model_name, path in MODELS.items():
        data = load_model_data(model_name, path)
        all_data[model_name] = data

        summary[model_name] = {
            "accuracy": float(data["correct"].mean()),
            "total_images": int(len(data["labels"])),
            "correct_predictions": int(data["correct"].sum()),
            "incorrect_predictions": int((~data["correct"]).sum()),
            "prediction_flip_fraction": float(
                data["prediction_flips"].mean()
            ),
            "uncertainty_comparison": compare_correct_incorrect(
                model_name, data
            ),
        }

        review_rows.extend(
            evaluate_review_thresholds(model_name, data)
        )

    review_df = pd.DataFrame(review_rows)

    review_csv = REPORT_DIR / "mcd_human_review_metrics.csv"
    review_df.to_csv(review_csv, index=False)

    summary_path = REPORT_DIR / "mcd_uncertainty_analysis.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    save_distribution_plot(all_data)
    save_review_plot(review_df)

    print("\nUNCERTAINTY: CORRECT VS INCORRECT")
    print("=" * 65)

    for model_name, model_summary in summary.items():
        print(f"\n{model_name}")
        print(f"Accuracy: {model_summary['accuracy']:.4%}")
        print(
            f"Correct: {model_summary['correct_predictions']} | "
            f"Incorrect: {model_summary['incorrect_predictions']}"
        )

        for metric, comparison in model_summary[
            "uncertainty_comparison"
        ].items():
            c = comparison["correct_predictions"]
            i = comparison["incorrect_predictions"]

            print(f"\n  {metric}")
            print(
                f"    Correct:   mean={c['mean']:.6f}, "
                f"median={c['median']:.6f}, "
                f"P90={c['p90']:.6f}, P95={c['p95']:.6f}"
            )
            print(
                f"    Incorrect: mean={i['mean']:.6f}, "
                f"median={i['median']:.6f}, "
                f"P90={i['p90']:.6f}, P95={i['p95']:.6f}"
            )
            print(
                "    Mean difference (incorrect - correct): "
                f"{comparison['mean_difference_incorrect_minus_correct']:.6f}"
            )

    print("\nHUMAN-REVIEW SIMULATION")
    print("=" * 65)

    display_columns = [
        "model",
        "uncertainty_metric",
        "review_percentage_target",
        "error_detection_recall_pct",
        "review_precision_pct",
        "errors_remaining",
    ]

    print(
        review_df[display_columns].to_string(
            index=False,
            formatters={
                "error_detection_recall_pct": lambda x: f"{x:.2f}%",
                "review_precision_pct": lambda x: f"{x:.2f}%",
            },
        )
    )

    print("\nSaved reports:")
    print(summary_path)
    print(review_csv)

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
