
import json

import numpy as np
import matplotlib.pyplot as plt

from config import MODEL_DIR, REPORT_DIR, NUM_CLASSES
from src.data_audit import load_split          # raw validation images, no transforms
from src.evaluation import softmax

LOGITS_PATH = MODEL_DIR / "baseline_cnn_val_logits.npz"
REPORT_JSON = REPORT_DIR / "dataset_report.json"
OUT_JSON = REPORT_DIR / "baseline_cnn_val_error_analysis.json"
OUT_FIG = REPORT_DIR / "baseline_cnn_val_confident_errors.png"

CONFIDENT_THRESHOLD = 0.90   # "confident" means max softmax probability >= this
TOP_CONFUSIONS = 5
N_EXAMPLES = 12


def main():
    data = np.load(LOGITS_PATH)
    logits, labels = data["logits"], data["labels"]
    probs = softmax(logits)
    preds = probs.argmax(axis=1)
    conf = probs.max(axis=1)            # confidence of the predicted class

    names_full = json.loads(REPORT_JSON.read_text())["class_names"]
    short = {int(k): v.split("(")[0].strip() for k, v in names_full.items()}

    # Confusion matrix: rows = true class, columns = predicted class
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1

    total = len(labels)
    wrong = preds != labels
    n_errors = int(wrong.sum())
    confident_errors = int((wrong & (conf >= CONFIDENT_THRESHOLD)).sum())

    # Checks: the matrix must account for every image, and errors must match accuracy
    assert cm.sum() == total, "confusion matrix does not cover all images"
    assert int(np.trace(cm)) + n_errors == total, "correct + errors must equal total"

    print(f"validation images: {total}")
    print(f"errors: {n_errors} ({n_errors / total:.2%})")
    print(f"confident errors (p >= {CONFIDENT_THRESHOLD}): {confident_errors} "
          f"({confident_errors / max(n_errors, 1):.1%} of errors)")

    # Per-class recall (diagonal over row totals)
    recall = np.diag(cm) / cm.sum(axis=1)
    weakest = np.argsort(recall)[:3]
    print("\nLowest per-class recall:")
    for c in weakest:
        print(f"  {short[c]:<28s} recall {recall[c]:.4f}  (n={cm[c].sum()})")

    # Most frequent off-diagonal confusions
    off = [(int(cm[i, j]), i, j) for i in range(NUM_CLASSES)
           for j in range(NUM_CLASSES) if i != j and cm[i, j] > 0]
    off.sort(reverse=True)
    top = off[:TOP_CONFUSIONS]
    print(f"\nTop {len(top)} confusions (true -> predicted):")
    for count, i, j in top:
        print(f"  {short[i]:<28s} -> {short[j]:<28s} {count}")

    # The most confident mistakes, for visual inspection
    err_idx = np.where(wrong)[0]
    err_sorted = err_idx[np.argsort(-conf[err_idx])]
    examples = err_sorted[:N_EXAMPLES]

    val_raw = load_split("val")
    assert len(val_raw) == total, "raw val split and saved logits disagree in length"

    fig_cols = 4
    fig_rows = int(np.ceil(len(examples) / fig_cols))
    fig, axes = plt.subplots(fig_rows, fig_cols, figsize=(2.6 * fig_cols, 2.8 * fig_rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, i in zip(axes, examples):
        ax.imshow(val_raw.imgs[i])
        ax.set_title(f"true: {short[labels[i]]}\npred: {short[preds[i]]} ({conf[i]:.2f})",
                     fontsize=7)
        ax.axis("off")
    for ax in axes[len(examples):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=120)
    plt.close(fig)

    summary = {
        "split": "val",
        "total": total,
        "errors": n_errors,
        "error_rate": n_errors / total,
        "confident_threshold": CONFIDENT_THRESHOLD,
        "confident_errors": confident_errors,
        "per_class_recall": {short[c]: float(recall[c]) for c in range(NUM_CLASSES)},
        "top_confusions": [
            {"true": short[i], "predicted": short[j], "count": count} for count, i, j in top
        ],
        "most_confident_errors": [
            {"val_index": int(i), "true": short[labels[i]], "predicted": short[preds[i]],
             "confidence": float(conf[i])}
            for i in examples
        ],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_FIG)
    print("checks passed")


if __name__ == "__main__":
    main()