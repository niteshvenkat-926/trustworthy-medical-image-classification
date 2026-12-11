
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from config import MODEL_DIR, REPORT_DIR, SEED, NUM_CLASSES
from src.cnn_model import CustomCNN
from src.data_loader import get_datasets, get_loaders, compute_class_weights

LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT_P = 0.3
MAX_EPOCHS = 30
PATIENCE = 5
MIN_DELTA = 1e-4
CKPT_PATH = MODEL_DIR / "baseline_cnn.pt"
HISTORY_PATH = REPORT_DIR / "baseline_cnn_history.json"


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, device, optimizer=None, max_batches=None):
    """One pass over a loader. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for b, (x, y) in enumerate(loader):
            if max_batches is not None and b >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += y.size(0)

    return total_loss / n, correct / n


def main(smoke: bool = False):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = get_device()
    print("device:", device)

    # Only train and val are iterated here. The test split is never used in training.
    datasets = get_datasets()
    loaders = get_loaders(datasets)
    class_weights = compute_class_weights(datasets["train"]).to(device)

    model = CustomCNN(num_classes=NUM_CLASSES, dropout_p=DROPOUT_P, img_size=64).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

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
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": va_loss,
                    "val_acc": va_acc,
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
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_run": len(history),
        "lr": LR,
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