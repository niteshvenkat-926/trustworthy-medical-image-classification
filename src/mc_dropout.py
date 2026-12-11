
import argparse
import json

import numpy as np
import torch
import torch.nn as nn

from config import MODEL_DIR, REPORT_DIR, SEED
from src.data_loader import get_datasets, get_loaders
from src.evaluation import load_model, MODELS
from src.train_cnn import get_device

ALLOWED_SPLITS = {"val"}   # test stays blocked until Stage 9
T_SAMPLES = 30
EPS = 1e-12


def set_mc_mode(model):
    """Everything in eval mode, then only Dropout modules back in train mode."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def assert_mc_mode(model):
    """Every module is in train mode if and only if it is a Dropout layer."""
    n_dropout = 0
    for name, m in model.named_modules():
        is_drop = isinstance(m, nn.Dropout)
        n_dropout += is_drop
        assert m.training == is_drop, f"{name or 'model'}: training={m.training}, dropout={is_drop}"
    assert n_dropout >= 1, "model has no dropout layer; MC Dropout is impossible"
    return n_dropout


def snapshot_buffers(model):
    """Copy of every BatchNorm running statistic (and any other buffer)."""
    return {k: v.detach().clone() for k, v in model.named_buffers()}


def buffers_unchanged(model, before):
    now = dict(model.named_buffers())
    return all(torch.equal(before[k], now[k].detach()) for k in before)


@torch.no_grad()
def mc_sample_probs(model, loader, device, T, seed, max_batches=None):
    """Return softmax probabilities of shape (T, N, C) from T stochastic passes."""
    set_mc_mode(model)
    assert_mc_mode(model)
    torch.manual_seed(seed)           # one seed controls every dropout mask in order
    passes = []
    for _ in range(T):
        batch_probs = []
        for b, (x, _) in enumerate(loader):
            if max_batches is not None and b >= max_batches:
                break
            batch_probs.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
        passes.append(np.concatenate(batch_probs))
    return np.stack(passes)


@torch.no_grad()
def deterministic_probs(model, loader, device, max_batches=None):
    """Standard eval-mode prediction for comparison. Dropout off, BatchNorm eval."""
    model.eval()
    out = []
    for b, (x, _) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        out.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
    return np.concatenate(out)


def uncertainty(sample_probs):
    """Summaries across the T passes. sample_probs has shape (T, N, C)."""
    T, N, _ = sample_probs.shape
    mean = sample_probs.mean(axis=0)                                  # (N, C)
    pred = mean.argmax(axis=1)                                        # (N,)

    h_mean = -(mean * np.log(mean + EPS)).sum(axis=1)                 # predictive entropy
    h_each = -(sample_probs * np.log(sample_probs + EPS)).sum(axis=2) # (T, N)
    expected_h = h_each.mean(axis=0)                                  # aleatoric part
    mutual_info = h_mean - expected_h                                 # epistemic part

    # Variance of the predicted class's probability across passes
    pred_var = sample_probs[:, np.arange(N), pred].var(axis=0)

    # Did the predicted label change between passes?
    per_pass_pred = sample_probs.argmax(axis=2)                       # (T, N)
    flips = (per_pass_pred != pred[None, :]).any(axis=0)              # (N,) bool

    return {
        "mean_probs": mean,
        "predictions": pred,
        "predictive_entropy": h_mean,
        "expected_entropy": expected_h,
        "mutual_information": mutual_info,
        "predicted_class_variance": pred_var,
        "prediction_flips": flips,
    }


def main(model_name: str, smoke: bool = False):
    if model_name not in MODELS:
        raise ValueError(f"unknown model '{model_name}'. Choose from {list(MODELS)}")
    split = "val"
    if split not in ALLOWED_SPLITS:
        raise ValueError("this step only evaluates the validation split")

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = get_device()

    model, ckpt = load_model(device, MODELS[model_name])
    print(f"{model_name}: epoch {ckpt['epoch']} | dropout layers: {assert_mc_mode(model) if False else sum(isinstance(m, nn.Dropout) for m in model.modules())}")

    loader = get_loaders(get_datasets())[split]
    T = 3 if smoke else T_SAMPLES
    max_batches = 2 if smoke else None

    # Check 1 and 2: modes, and BatchNorm buffers unchanged by sampling
    before = snapshot_buffers(model)
    samples = mc_sample_probs(model, loader, device, T, SEED, max_batches)
    n_drop = assert_mc_mode(model)
    assert buffers_unchanged(model, before), "BatchNorm buffers changed during MC sampling"
    print(f"check: only the {n_drop} dropout layer(s) were active; BatchNorm buffers unchanged: True")

    # Check 3: repeated passes produce different outputs
    spread = samples.std(axis=0).max()
    assert spread > 0, "all MC passes were identical; dropout did not activate"
    print(f"check: passes differ (max per-image std of probabilities = {spread:.4f}): True")

    # Check 4: probabilities are valid
    assert np.allclose(samples.sum(axis=2), 1.0, atol=1e-5)
    print("check: softmax outputs sum to 1: True")

    # Check 5: same seed gives identical samples
    again = mc_sample_probs(model, loader, device, T, SEED, max_batches)
    assert np.array_equal(samples, again), "same seed produced different samples"
    print("check: reproducible with the same seed: True")

    unc = uncertainty(samples)

    # Check 6: mutual information is non-negative (Jensen: H(mean) >= mean of H)
    assert unc["mutual_information"].min() >= -1e-6, "negative mutual information"
    print("check: mutual information >= 0: True")

    det = deterministic_probs(model, loader, device, max_batches)
    labels = np.load(MODEL_DIR / f"{model_name}_val_logits.npz")["labels"][: samples.shape[1]]
    mc_acc = (unc["predictions"] == labels).mean()
    det_acc = (det.argmax(axis=1) == labels).mean()

    if not smoke:
        # Check 7: deterministic predictions reproduce the saved Stage 5/6 logits
        saved = np.load(MODEL_DIR / f"{model_name}_val_logits.npz")["logits"]
        assert np.array_equal(det.argmax(axis=1), saved.argmax(axis=1)), \
            "deterministic predictions do not match the saved validation logits"
        print("check: deterministic predictions match saved logits: True")

    correct = unc["predictions"] == labels
    summary = {
        "model": model_name,
        "split": split,
        "T": T,
        "seed": SEED,
        "smoke": smoke,
        "dropout_layers_active": n_drop,
        "bn_buffers_unchanged": True,
        "reproducible": True,
        "n_images": int(samples.shape[1]),
        "accuracy_deterministic": float(det_acc),
        "accuracy_mc_mean": float(mc_acc),
        "fraction_images_with_prediction_flip": float(unc["prediction_flips"].mean()),
        "median_mutual_information": float(np.median(unc["mutual_information"])),
        "mean_predictive_entropy_correct": float(unc["predictive_entropy"][correct].mean()),
        "mean_predictive_entropy_incorrect": float(unc["predictive_entropy"][~correct].mean())
            if (~correct).any() else None,
    }
    print(json.dumps(summary, indent=2))

    if smoke:
        print("smoke test finished; nothing written")
        print("checks passed")
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = MODEL_DIR / f"{model_name}_val_mcd.npz"
    np.savez_compressed(
        out_npz,
        labels=labels,
        sample_probs=samples.astype(np.float32),        # (T, N, C)
        deterministic_probs=det.astype(np.float32),
        mean_probs=unc["mean_probs"].astype(np.float32),
        predictions=unc["predictions"],
        predictive_entropy=unc["predictive_entropy"],
        expected_entropy=unc["expected_entropy"],
        mutual_information=unc["mutual_information"],
        predicted_class_variance=unc["predicted_class_variance"],
        prediction_flips=unc["prediction_flips"],
    )
    out_json = REPORT_DIR / f"{model_name}_val_mcd_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print("wrote", out_npz)
    print("wrote", out_json)
    print("checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(MODELS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.model, smoke=args.smoke)