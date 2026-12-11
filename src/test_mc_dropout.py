
import argparse
import json

import numpy as np
import torch
import torch.nn as nn

from config import MODEL_DIR, REPORT_DIR, SEED
from src.data_loader import get_datasets, get_loaders
from src.evaluation import load_model, MODELS
from src.train_cnn import get_device
from src.mc_dropout import (
    set_mc_mode,
    assert_mc_mode,
    snapshot_buffers,
    buffers_unchanged,
    mc_sample_probs,
    deterministic_probs,
    uncertainty,
)


T_SAMPLES = 30
EPS = 1e-12


def main(model_name, smoke=False):
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = get_device()

    model, ckpt = load_model(device, MODELS[model_name])

    print(
        f"{model_name}: epoch {ckpt['epoch']} | "
        f"dropout layers: "
        f"{sum(isinstance(m, nn.Dropout) for m in model.modules())}"
    )

    loader = get_loaders(get_datasets())["test"]

    T = 3 if smoke else T_SAMPLES
    max_batches = 2 if smoke else None

    # MC Dropout sampling and BatchNorm protection.
    before = snapshot_buffers(model)

    samples = mc_sample_probs(
        model, loader, device, T, SEED, max_batches
    )

    n_drop = assert_mc_mode(model)

    assert buffers_unchanged(model, before), (
        "BatchNorm buffers changed during test MC sampling"
    )

    print(
        f"check: only the {n_drop} dropout layer(s) were active; "
        "BatchNorm buffers unchanged: True"
    )

    # Check stochastic variation.
    spread = samples.std(axis=0).max()

    assert spread > 0, "Dropout passes were identical"

    print(
        f"check: passes differ "
        f"(max probability std = {spread:.4f}): True"
    )

    # Probability validity.
    assert np.allclose(
        samples.sum(axis=2), 1.0, atol=1e-5
    )

    print("check: softmax outputs sum to 1: True")

    # Reproducibility.
    again = mc_sample_probs(
        model, loader, device, T, SEED, max_batches
    )

    assert np.array_equal(samples, again)

    print("check: reproducible with the same seed: True")

    unc = uncertainty(samples)

    assert unc["mutual_information"].min() >= -1e-6

    print("check: mutual information >= 0: True")

    # Deterministic evaluation.
    det = deterministic_probs(
        model, loader, device, max_batches
    )

    labels = (
        np.concatenate([
            y.numpy()
            for _, y in loader
        ])
    )

    labels = labels[:samples.shape[1]]

    if not smoke:
        saved = np.load(
            MODEL_DIR / f"{model_name}_test_predictions.npz"
        )

        assert np.array_equal(
            det.argmax(axis=1),
            saved["logits"].argmax(axis=1),
        ), "Deterministic test predictions differ from Stage 9 results"

        assert np.array_equal(labels, saved["labels"])

        print(
            "check: deterministic predictions match saved "
            "test predictions: True"
        )

    correct = unc["predictions"] == labels

    summary = {
        "model": model_name,
        "split": "test",
        "T": T,
        "seed": SEED,
        "smoke": smoke,
        "n_images": int(len(labels)),
        "dropout_layers_active": n_drop,
        "bn_buffers_unchanged": True,
        "reproducible": True,
        "accuracy_deterministic": float(
            (det.argmax(axis=1) == labels).mean()
        ),
        "accuracy_mc_mean": float(correct.mean()),
        "fraction_images_with_prediction_flip": float(
            unc["prediction_flips"].mean()
        ),
        "mean_predictive_entropy_correct": float(
            unc["predictive_entropy"][correct].mean()
        ),
        "mean_predictive_entropy_incorrect": (
            float(unc["predictive_entropy"][~correct].mean())
            if (~correct).any() else None
        ),
        "median_mutual_information": float(
            np.median(unc["mutual_information"])
        ),
    }

    print(json.dumps(summary, indent=2))

    if smoke:
        print("smoke test finished; nothing written")
        print("checks passed")
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_npz = MODEL_DIR / f"{model_name}_test_mcd.npz"

    np.savez_compressed(
        output_npz,
        labels=labels,
        sample_probs=samples.astype(np.float32),
        deterministic_probs=det.astype(np.float32),
        mean_probs=unc["mean_probs"].astype(np.float32),
        predictions=unc["predictions"],
        predictive_entropy=unc["predictive_entropy"],
        expected_entropy=unc["expected_entropy"],
        mutual_information=unc["mutual_information"],
        predicted_class_variance=unc["predicted_class_variance"],
        prediction_flips=unc["prediction_flips"],
    )

    output_json = REPORT_DIR / f"{model_name}_test_mcd_summary.json"

    output_json.write_text(json.dumps(summary, indent=2))

    print("wrote", output_npz)
    print("wrote", output_json)
    print("checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "model",
        choices=list(MODELS),
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    main(args.model, smoke=args.smoke)
