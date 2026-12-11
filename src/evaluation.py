
import json
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
    roc_auc_score,
)

from config import MODEL_DIR, REPORT_DIR, NUM_CLASSES
from src.cnn_model import CustomCNN
from src.transfer_learning import build_resnet18
from src.data_loader import get_datasets, get_loaders
from src.train_cnn import get_device, CKPT_PATH, DROPOUT_P


# Test evaluation remains blocked until Stage 9.
ALLOWED_SPLITS = {"val"}

REPORT_JSON = REPORT_DIR / "dataset_report.json"

MODELS = {
    "baseline_cnn": CKPT_PATH,
    "resnet18_ft": MODEL_DIR / "resnet18_ft.pt",
}


def load_model(device, ckpt_path):
    """Load the correct architecture using checkpoint metadata."""
    ckpt = torch.load(ckpt_path, map_location=device)

    if ckpt.get("architecture") == "resnet18":
        model = build_resnet18(
            num_classes=NUM_CLASSES,
            dropout_p=ckpt["dropout_p"],
            pretrained=False,
            freeze_backbone=False,
        )
    else:
        model = CustomCNN(
            num_classes=NUM_CLASSES,
            dropout_p=DROPOUT_P,
            img_size=64,
        )

    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    return model, ckpt


@torch.no_grad()
def predict_logits(model, loader, device):
    """Return raw logits and labels for later uncertainty analysis."""
    logits, labels = [], []

    for x, y in loader:
        outputs = model(x.to(device))
        logits.append(outputs.cpu().numpy())
        labels.append(y.numpy())

    return np.concatenate(logits), np.concatenate(labels)


def softmax(z):
    """Convert raw logits into class probabilities."""
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def short_names():
    """Load class names from the dataset report."""
    names = json.loads(REPORT_JSON.read_text())["class_names"]

    short = {
        int(k): v.split("(")[0].strip()
        for k, v in names.items()
    }

    return short, names


def compute_metrics(y, probs, names_full):
    """Calculate classification and per-class evaluation metrics."""
    pred = probs.argmax(axis=1)

    acc = accuracy_score(y, pred)

    p, r, f, support = precision_recall_fscore_support(
        y,
        pred,
        labels=range(NUM_CLASSES),
        zero_division=0,
    )

    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
        y,
        pred,
        average="macro",
        zero_division=0,
    )

    auc = roc_auc_score(
        y,
        probs,
        multi_class="ovr",
        average="macro",
    )

    per_class = {
        names_full[str(c)]: {
            "precision": float(p[c]),
            "recall": float(r[c]),
            "f1": float(f[c]),
            "support": int(support[c]),
        }
        for c in range(NUM_CLASSES)
    }

    return {
        "accuracy": float(acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f),
        "macro_roc_auc_ovr": float(auc),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            y,
            pred,
            labels=range(NUM_CLASSES),
        ).tolist(),
    }


def main(model_name: str = "baseline_cnn", split: str = "val"):

    if split not in ALLOWED_SPLITS:
        raise ValueError(
            f"split '{split}' is blocked in this step. "
            f"Allowed: {ALLOWED_SPLITS}"
        )

    if model_name not in MODELS:
        raise ValueError(
            f"unknown model '{model_name}'. "
            f"Choose from {list(MODELS)}"
        )

    ckpt_path = MODELS[model_name]

    metrics_path = (
        REPORT_DIR / f"{model_name}_{split}_metrics.json"
    )
    logits_path = (
        MODEL_DIR / f"{model_name}_{split}_logits.npz"
    )
    cm_path = (
        REPORT_DIR / f"{model_name}_{split}_confusion.png"
    )

    device = get_device()

    model, ckpt = load_model(device, ckpt_path)

    print(
        f"{model_name}: loaded epoch {ckpt['epoch']} "
        f"| stored val_acc {ckpt['val_acc']:.4f}"
    )

    datasets = get_datasets()
    loaders = get_loaders(datasets)

    logits, labels = predict_logits(
        model,
        loaders[split],
        device,
    )

    probs = softmax(logits)

    metrics = compute_metrics(
        labels,
        probs,
        short_names()[1],
    )

    print(f"{split} accuracy: {metrics['accuracy']:.4f}")
    print(f"{split} macro F1: {metrics['macro_f1']:.4f}")
    print(
        f"{split} macro ROC-AUC (one-vs-rest): "
        f"{metrics['macro_roc_auc_ovr']:.4f}"
    )

    # Verify reproducibility against the checkpoint's stored accuracy.
    assert abs(metrics["accuracy"] - ckpt["val_acc"]) < 0.002, (
        f"recomputed {metrics['accuracy']:.4f} "
        f"vs saved {ckpt['val_acc']:.4f}"
    )

    print("recomputed accuracy matches checkpoint: True")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    metrics_out = {
        "model": model_name,
        "split": split,
        "checkpoint_epoch": ckpt["epoch"],
        **metrics,
    }

    metrics_path.write_text(
        json.dumps(metrics_out, indent=2)
    )

    np.savez(
        logits_path,
        logits=logits,
        labels=labels,
    )

    short, _ = short_names()

    disp = ConfusionMatrixDisplay(
        confusion_matrix=np.array(metrics["confusion_matrix"]),
        display_labels=[
            short[c] for c in range(NUM_CLASSES)
        ],
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    disp.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False,
    )

    ax.set_title(f"{model_name}, {split} split")

    plt.tight_layout()
    plt.savefig(cm_path, dpi=120)
    plt.close(fig)

    print("wrote", metrics_path)
    print("wrote", logits_path)
    print("wrote", cm_path)
    print("checks passed")


if __name__ == "__main__":
    name = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "baseline_cnn"
    )

    main(model_name=name, split="val")
