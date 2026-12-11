
import json

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binomtest

from config import MODEL_DIR, REPORT_DIR, NUM_CLASSES, SEED

BASE = "baseline_cnn"
RES = "resnet18_ft"
SPLIT = "val"
F1_THRESHOLD = 0.01        # design choice: changes smaller than 1 F1 point are "similar"
N_BOOT = 2000
ALPHA = 0.05

OUT_JSON = REPORT_DIR / "comparison_val.json"
OUT_MD = REPORT_DIR / "comparison_val.md"
OUT_FIG = REPORT_DIR / "comparison_val_f1_change.png"


def load_run(name):
    metrics = json.loads((REPORT_DIR / f"{name}_{SPLIT}_metrics.json").read_text())
    data = np.load(MODEL_DIR / f"{name}_{SPLIT}_logits.npz")
    return metrics, data["logits"], data["labels"]


def per_class_from_cm(cm):
    """Precision, recall and F1 from a confusion matrix (rows = true, columns = predicted)."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return precision, recall, f1


def check_run(name, metrics, logits, labels, names_full):
    """Confirm the saved metrics agree with the saved logits before comparing."""
    preds = logits.argmax(axis=1)
    acc = (preds == labels).mean()
    assert abs(acc - metrics["accuracy"]) < 1e-6, (name, acc, metrics["accuracy"])

    cm = np.array(metrics["confusion_matrix"])
    assert cm.sum() == len(labels), f"{name}: confusion matrix does not cover all images"
    assert np.array_equal(cm.sum(axis=1), np.bincount(labels, minlength=NUM_CLASSES))

    p, r, f = per_class_from_cm(cm)
    for c in range(NUM_CLASSES):
        saved = metrics["per_class"][names_full[str(c)]]
        assert abs(p[c] - saved["precision"]) < 1e-6, (name, c, "precision")
        assert abs(r[c] - saved["recall"]) < 1e-6, (name, c, "recall")
        assert abs(f[c] - saved["f1"]) < 1e-6, (name, c, "f1")
    return preds, cm, (p, r, f)


def main():
    names_full = json.loads((REPORT_DIR / "dataset_report.json").read_text())["class_names"]
    short = {int(k): v.split("(")[0].strip() for k, v in names_full.items()}

    base_m, base_logits, base_labels = load_run(BASE)
    res_m, res_logits, res_labels = load_run(RES)
    assert np.array_equal(base_labels, res_labels), "runs used different label orders"
    labels = base_labels
    n = len(labels)

    base_pred, base_cm, (bp, br, bf) = check_run(BASE, base_m, base_logits, labels, names_full)
    res_pred, res_cm, (rp, rr, rf) = check_run(RES, res_m, res_logits, labels, names_full)
    print(f"validation images: {n}")
    print(f"baseline accuracy: {base_m['accuracy']:.4f}   resnet18 accuracy: {res_m['accuracy']:.4f}")

    # Paired correctness
    base_ok = base_pred == labels
    res_ok = res_pred == labels
    both_wrong = ~base_ok & ~res_ok
    fixed = ~base_ok & res_ok         # baseline wrong, ResNet18 right
    regressed = base_ok & ~res_ok     # baseline right, ResNet18 wrong
    both_right = base_ok & res_ok
    assert both_wrong.sum() + fixed.sum() + regressed.sum() + both_right.sum() == n

    b, c = int(regressed.sum()), int(fixed.sum())
    mcnemar_p = float(binomtest(c, b + c, 0.5).pvalue) if b + c > 0 else 1.0

    # Paired bootstrap on the accuracy difference (same resamples for both models)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    diffs = res_ok[idx].mean(axis=1) - base_ok[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    acc_diff = float(res_ok.mean() - base_ok.mean())

    # Per-class changes
    per_class = []
    for k in range(NUM_CLASSES):
        d_f1 = float(rf[k] - bf[k])
        if d_f1 > F1_THRESHOLD:
            status = "improved"
        elif d_f1 < -F1_THRESHOLD:
            status = "worsened"
        else:
            status = "similar"
        per_class.append({
            "class": short[k],
            "support": int(np.bincount(labels, minlength=NUM_CLASSES)[k]),
            "baseline": {"precision": float(bp[k]), "recall": float(br[k]), "f1": float(bf[k])},
            "resnet18": {"precision": float(rp[k]), "recall": float(rr[k]), "f1": float(rf[k])},
            "delta_f1": d_f1,
            "delta_recall": float(rr[k] - br[k]),
            "delta_precision": float(rp[k] - bp[k]),
            "status": status,
            "fixed_images": int(np.sum(fixed & (labels == k))),
            "regressed_images": int(np.sum(regressed & (labels == k))),
        })

    # Largest changes in confusion-matrix cells (off-diagonal only)
    cm_diff = res_cm - base_cm
    cells = [
        (int(cm_diff[i, j]), short[i], short[j])
        for i in range(NUM_CLASSES) for j in range(NUM_CLASSES) if i != j and cm_diff[i, j] != 0
    ]
    cells.sort(key=lambda t: abs(t[0]), reverse=True)

    summary = {
        "split": SPLIT,
        "n": n,
        "baseline_accuracy": base_m["accuracy"],
        "resnet18_accuracy": res_m["accuracy"],
        "accuracy_difference_resnet_minus_baseline": acc_diff,
        "bootstrap_95ci_accuracy_difference": [float(lo), float(hi)],
        "bootstrap_resamples": N_BOOT,
        "paired_counts": {
            "both_correct": int(both_right.sum()),
            "both_wrong": int(both_wrong.sum()),
            "fixed_by_resnet18": c,
            "regressed_by_resnet18": b,
        },
        "mcnemar_exact_p": mcnemar_p,
        "f1_threshold_for_status": F1_THRESHOLD,
        "per_class": per_class,
        "largest_confusion_changes": [
            {"change": ch, "true": t, "predicted": p} for ch, t, p in cells[:10]
        ],
        "caveat": (
            "Both checkpoints were selected on this validation split. These results are "
            "descriptive. Final claims require the test split in Stage 9."
        ),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))

    # Markdown report
    lines = [
        "# Validation comparison: Baseline CNN vs ResNet18 (fine-tuned)",
        "",
        f"Validation images: {n}. Baseline accuracy {base_m['accuracy']:.4f}, "
        f"ResNet18 accuracy {res_m['accuracy']:.4f}.",
        "",
        f"Accuracy difference (ResNet18 minus baseline): {acc_diff:+.4f}, "
        f"95% paired bootstrap CI [{lo:+.4f}, {hi:+.4f}].",
        f"Paired errors: {c} images fixed by ResNet18, {b} regressed, "
        f"{summary['paired_counts']['both_wrong']} wrong under both models. "
        f"Exact McNemar p = {mcnemar_p:.4f}.",
        "",
        "## Per-class results (F1 change threshold ±{:.2f})".format(F1_THRESHOLD),
        "",
        "| Class | Support | Baseline F1 | ResNet18 F1 | ΔF1 | ΔRecall | Status | Fixed | Regressed |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for row in per_class:
        lines.append(
            f"| {row['class']} | {row['support']} | {row['baseline']['f1']:.4f} | "
            f"{row['resnet18']['f1']:.4f} | {row['delta_f1']:+.4f} | "
            f"{row['delta_recall']:+.4f} | {row['status']} | "
            f"{row['fixed_images']} | {row['regressed_images']} |"
        )
    lines += ["", "## Largest confusion-matrix changes (ResNet18 minus baseline)", ""]
    for ch, t, p in cells[:10]:
        lines.append(f"- true {t} → predicted {p}: {ch:+d}")
    lines += ["", "## Caveat", "", summary["caveat"], ""]
    OUT_MD.write_text("\n".join(lines))

    # Figure: F1 change per class
    names = [row["class"] for row in per_class]
    deltas = [row["delta_f1"] for row in per_class]
    colors = ["tab:green" if d > F1_THRESHOLD else "tab:red" if d < -F1_THRESHOLD else "tab:gray"
              for d in deltas]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(names, deltas, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.axvline(F1_THRESHOLD, color="gray", linestyle="--", linewidth=0.6)
    ax.axvline(-F1_THRESHOLD, color="gray", linestyle="--", linewidth=0.6)
    ax.set_xlabel("F1 change, ResNet18 minus baseline (validation)")
    ax.set_title("Per-class F1 change")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=120)
    plt.close(fig)

    print(f"\nbootstrap 95% CI for accuracy difference: [{lo:+.4f}, {hi:+.4f}]")
    print(f"paired: {c} fixed, {b} regressed, McNemar exact p = {mcnemar_p:.4f}")
    for row in per_class:
        print(f"  {row['class']:<28s} ΔF1 {row['delta_f1']:+.4f}  {row['status']}")
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    print("wrote", OUT_FIG)
    print("checks passed")


if __name__ == "__main__":
    main()