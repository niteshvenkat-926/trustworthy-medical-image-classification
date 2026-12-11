
import json

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Subset
from scipy.special import softmax

from config import MODEL_DIR, REPORT_DIR, NUM_CLASSES
from src.evaluation import load_model, short_names
from src.data_loader import get_datasets, get_loaders
from src.train_cnn import get_device


MODELS = {
    "baseline_cnn": MODEL_DIR / "baseline_cnn.pt",
    "resnet18_ft": MODEL_DIR / "resnet18_ft.pt",
}

CALIBRATION_FILES = {
    name: MODEL_DIR / f"{name}_val_calibrated.npz"
    for name in MODELS
}

EXCLUSION_FILE = REPORT_DIR / "test_exclusion_indices.json"


def load_exclusion_indices():
    """Load the five audited train-test overlap indices."""
    if not EXCLUSION_FILE.exists():
        raise FileNotFoundError(EXCLUSION_FILE)

    report = json.loads(EXCLUSION_FILE.read_text())
    indices = report["test_indices"]

    if len(indices) != 5 or len(set(indices)) != 5:
        raise ValueError("Expected exactly five unique exclusion indices.")

    return sorted(int(i) for i in indices)


def load_temperature(path):
    """Load the temperature learned on validation data."""
    if not path.exists():
        raise FileNotFoundError(path)

    data = np.load(path)

    temperature = float(data["temperature"])

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"Invalid temperature: {temperature}")

    return temperature


@torch.no_grad()
def predict_logits(model, loader, device):
    """Generate logits and labels without modifying the model."""
    all_logits = []
    all_labels = []

    model.eval()

    for images, labels in loader:
        outputs = model(images.to(device))

        all_logits.append(outputs.cpu().numpy())
        all_labels.append(labels.numpy())

    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_labels, axis=0),
    )


def calculate_nll(probs, labels):
    """Multiclass negative log-likelihood."""
    selected = probs[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.clip(selected, 1e-12, 1.0))))


def calculate_ece(probs, labels, num_bins=15):
    """Top-label Expected Calibration Error."""
    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correctness = (predictions == labels).astype(float)

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    bins = []

    for i in range(num_bins):
        if i == num_bins - 1:
            mask = (
                (confidence >= edges[i])
                & (confidence <= edges[i + 1])
            )
        else:
            mask = (
                (confidence >= edges[i])
                & (confidence < edges[i + 1])
            )

        count = int(mask.sum())

        if count == 0:
            continue

        avg_confidence = float(confidence[mask].mean())
        avg_accuracy = float(correctness[mask].mean())

        contribution = (
            count / len(labels)
        ) * abs(avg_accuracy - avg_confidence)

        ece += contribution

        bins.append({
            "bin": i + 1,
            "count": count,
            "mean_confidence": avg_confidence,
            "accuracy": avg_accuracy,
            "ece_contribution": float(contribution),
        })

    return float(ece), bins


def calculate_brier(probs, labels):
    """Multiclass Brier score."""
    one_hot = np.eye(NUM_CLASSES)[labels]

    return float(
        np.mean(np.sum((probs - one_hot) ** 2, axis=1))
    )


def calculate_metrics(logits, labels):
    """Calculate classification and calibration metrics."""
    probs = softmax(logits, axis=1)
    predictions = probs.argmax(axis=1)

    macro_p, macro_r, macro_f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=range(NUM_CLASSES),
            average="macro",
            zero_division=0,
        )
    )

    per_class_p, per_class_r, per_class_f1, support = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=range(NUM_CLASSES),
            zero_division=0,
        )
    )

    auc = roc_auc_score(
        labels,
        probs,
        labels=range(NUM_CLASSES),
        multi_class="ovr",
        average="macro",
    )

    ece, bins = calculate_ece(probs, labels)

    per_class = {}

    for c in range(NUM_CLASSES):
        per_class[str(c)] = {
            "precision": float(per_class_p[c]),
            "recall": float(per_class_r[c]),
            "f1": float(per_class_f1[c]),
            "support": int(support[c]),
        }

    metrics = {
        "num_images": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "macro_roc_auc_ovr": float(auc),
        "nll": calculate_nll(probs, labels),
        "ece": ece,
        "brier_score": calculate_brier(probs, labels),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=range(NUM_CLASSES),
        ).tolist(),
        "reliability_bins": bins,
    }

    return metrics, probs


def save_confusion_matrix(matrix, model_name, evaluation_name, names):
    """Save confusion matrix."""
    display = ConfusionMatrixDisplay(
        confusion_matrix=np.array(matrix),
        display_labels=[names[str(i)].split("(")[0].strip()
                        for i in range(NUM_CLASSES)],
    )

    fig, ax = plt.subplots(figsize=(9, 8))

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False,
    )

    ax.set_title(f"{model_name} — {evaluation_name}")

    plt.tight_layout()

    path = REPORT_DIR / (
        f"{model_name}_{evaluation_name}_confusion.png"
    )

    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("Saved confusion matrix:", path)


def evaluate_subset(model_name, logits, labels, indices, names):
    """Evaluate full or sensitivity subset."""
    subset_logits = logits[indices]
    subset_labels = labels[indices]

    temperature = load_temperature(
        CALIBRATION_FILES[model_name]
    )

    original_metrics, original_probs = calculate_metrics(
        subset_logits,
        subset_labels,
    )

    calibrated_metrics, calibrated_probs = calculate_metrics(
        subset_logits / temperature,
        subset_labels,
    )

    return {
        "num_images": int(len(subset_labels)),
        "temperature_from_validation": temperature,
        "original": original_metrics,
        "calibrated": calibrated_metrics,
    }, original_probs, calibrated_probs


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("STAGE 9 — FINAL TEST EVALUATION")
    print("=" * 75)

    device = get_device()
    print("Device:", device)

    excluded = load_exclusion_indices()
    print("Test indices excluded only in sensitivity analysis:", excluded)

    datasets = get_datasets()
    loaders = get_loaders(datasets)

    test_loader = loaders["test"]

    total_images = len(datasets["test"])

    if total_images != 3421:
        raise ValueError(
            f"Expected 3421 test images, found {total_images}"
        )

    keep_indices = [
        i for i in range(total_images)
        if i not in excluded
    ]

    if len(keep_indices) != 3416:
        raise ValueError("Sensitivity subset must contain 3416 images.")

    names = json.loads(
        (REPORT_DIR / "dataset_report.json").read_text()
    )["class_names"]

    results = {}

    summary_rows = []

    for model_name, checkpoint in MODELS.items():

        print("\n" + "=" * 75)
        print("MODEL:", model_name)
        print("=" * 75)

        model, ckpt = load_model(device, checkpoint)

        print("Checkpoint epoch:", ckpt["epoch"])

        logits, labels = predict_logits(
            model,
            test_loader,
            device,
        )

        if len(labels) != total_images:
            raise ValueError("Unexpected number of test predictions.")

        # Verify test label order against the original dataset.
        dataset_labels = datasets["test"].labels.flatten().astype(np.int64)

        if not np.array_equal(labels, dataset_labels):
            raise AssertionError(
                "Test loader label order does not match dataset order."
            )

        # Official test set: all 3421 images.
        official_indices = np.arange(total_images)

        official, original_probs, calibrated_probs = evaluate_subset(
            model_name,
            logits,
            labels,
            official_indices,
            names,
        )

        # Sensitivity set: exclude all five overlap indices.
        sensitivity, _, _ = evaluate_subset(
            model_name,
            logits,
            labels,
            np.array(keep_indices),
            names,
        )

        results[model_name] = {
            "checkpoint_epoch": int(ckpt["epoch"]),
            "official_test": official,
            "sensitivity_excluding_five_overlaps": sensitivity,
        }

        # Save official test predictions and probabilities.
        output_path = MODEL_DIR / f"{model_name}_test_predictions.npz"

        np.savez_compressed(
            output_path,
            labels=labels,
            logits=logits,
            original_probs=original_probs,
            calibrated_probs=calibrated_probs,
            excluded_test_indices=np.array(excluded),
        )

        print("Saved predictions:", output_path)

        for evaluation_name, evaluation in [
            ("official_test", official),
            ("sensitivity", sensitivity),
        ]:
            print(f"\n{evaluation_name}")
            print("Images:", evaluation["num_images"])
            print(
                "Temperature:",
                f"{evaluation['temperature_from_validation']:.6f}",
            )

            for version in ["original", "calibrated"]:
                m = evaluation[version]

                print(f"\n  {version}")
                print(f"  Accuracy: {m['accuracy']:.6f}")
                print(f"  Macro F1: {m['macro_f1']:.6f}")
                print(f"  Macro ROC-AUC: {m['macro_roc_auc_ovr']:.6f}")
                print(f"  NLL: {m['nll']:.6f}")
                print(f"  ECE: {m['ece']:.6f}")
                print(f"  Brier: {m['brier_score']:.6f}")

                summary_rows.append({
                    "model": model_name,
                    "evaluation": evaluation_name,
                    "probabilities": version,
                    "num_images": evaluation["num_images"],
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "macro_roc_auc_ovr": m["macro_roc_auc_ovr"],
                    "nll": m["nll"],
                    "ece": m["ece"],
                    "brier_score": m["brier_score"],
                })

            save_confusion_matrix(
                evaluation["original"]["confusion_matrix"],
                model_name,
                evaluation_name,
                names,
            )

        del model

    report_path = REPORT_DIR / "final_test_evaluation.json"

    report_path.write_text(
        json.dumps(results, indent=2)
    )

    csv_path = REPORT_DIR / "final_test_comparison.csv"

    pd.DataFrame(summary_rows).to_csv(
        csv_path,
        index=False,
    )

    print("\n" + "=" * 75)
    print("FINAL EVALUATION COMPLETED")
    print("=" * 75)
    print("Official test images:", total_images)
    print("Sensitivity images:", len(keep_indices))
    print("Excluded only in sensitivity analysis:", len(excluded))
    print("Saved report:", report_path)
    print("Saved comparison:", csv_path)


if __name__ == "__main__":
    main()
