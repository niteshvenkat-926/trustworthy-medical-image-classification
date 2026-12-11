
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from config import MODEL_DIR, REPORT_DIR, SEED, NUM_CLASSES
from src.transfer_learning import build_resnet18, count_trainable
from src.data_loader import get_datasets, get_loaders, compute_class_weights
from src.train_cnn import (
    get_device, run_epoch,
    WEIGHT_DECAY, DROPOUT_P, MAX_EPOCHS, PATIENCE, MIN_DELTA,
)

BACKBONE_LR = 1e-4
HEAD_LR = 1e-3
CKPT_PATH = MODEL_DIR / "resnet18_ft.pt"
HISTORY_PATH = REPORT_DIR / "resnet18_ft_history.json"


def build_optimizer(model):
    head = list(model.fc.parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]

    # Two parameter groups: a small learning rate for pretrained features,
    # a larger one for the randomly initialised head.
    optimizer = torch.optim.Adam(
        [
            {"params": backbone, "lr": BACKBONE_LR},
            {"params": head, "lr": HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    # Check: every parameter is in exactly one group.
    grouped = sum(len(g["params"]) for g in optimizer.param_groups)
    assert grouped == len(list(model.parameters())), "parameter groups do not cover the model"
    return optimizer


def main(smoke: bool = False):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = get_device()
    print("device:", device)

    # Only train and val are iterated here. The test split is never used in training.
    datasets = get_datasets()
    loaders = get_loaders(datasets)
    class_weights = compute_class_weights(datasets["train"]).to(device)

    model = build_resnet18(num_classes=NUM_CLASSES, dropout_p=DROPOUT_P,
                           pretrained=True, freeze_backbone=False).to(device)
    print("trainable parameters:", f"{count_trainable(model):,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = build_optimizer(model)

    max_epochs = 1 if smoke else MAX_EPOCHS
    max_batches = 3 if smoke else None

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    history = []
    best_val_loss, best_epoch, epochs_without_gain = float("inf"), -1, 0

    for epoch in range(1, max_epochs + 1):
        start = time.time()
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device,
                                    optimizer, max_batches)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device,
                                    None, max_batches)
        elapsed = time.time() - start

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss": va_loss, "val_acc": va_acc,
            "seconds": round(elapsed, 1),
        })
        print(f"epoch {epoch:2d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | {elapsed:.1f}s")

        if va_loss < best_val_loss - MIN_DELTA:
            best_val_loss, best_epoch, epochs_without_gain = va_loss, epoch, 0
            if not smoke:
                torch.save({
                    "architecture": "resnet18",
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": va_loss,
                    "val_acc": va_acc,
                    "dropout_p": DROPOUT_P,
                    "seed": SEED,
                }, CKPT_PATH)
                print("  saved best checkpoint")
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= PATIENCE:
                print(f"early stopping: no val-loss gain for {PATIENCE} epochs")
                break

    if smoke:
        print("smoke test finished; no checkpoint or history written")
        print("checks passed")
        return

    summary = {
        "architecture": "resnet18 (ImageNet1K_V1 init, full fine-tuning)",
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_run": len(history),
        "backbone_lr": BACKBONE_LR,
        "head_lr": HEAD_LR,
        "weight_decay": WEIGHT_DECAY,
        "dropout_p": DROPOUT_P,
        "patience": PATIENCE,
        "seed": SEED,
        "loss": "cross-entropy with inverse-frequency class weights (train split)",
        "history": history,
    }
    HISTORY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"best epoch {best_epoch}, val loss {best_val_loss:.4f}")
    print("wrote", HISTORY_PATH)
    print("checkpoint:", CKPT_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="run one epoch on three batches and save nothing")
    args = parser.parse_args()
    main(smoke=args.smoke)