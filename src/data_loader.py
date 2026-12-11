import numpy as np
import torch
from torch.utils.data import DataLoader
from medmnist import BloodMNIST

from config import DATA_DIR, IMG_SIZE, BATCH_SIZE, NUM_WORKERS, SEED, NUM_CLASSES
from src.preprocessing import load_train_stats, build_transforms


def get_datasets():
    """Return official train, val and test splits with the right transforms."""
    mean, std = load_train_stats()

    train_tf = build_transforms(mean, std, train=True)
    eval_tf = build_transforms(mean, std, train=False)

    common = dict(root=str(DATA_DIR), size=IMG_SIZE, download=True)

    return {
        "train": BloodMNIST(split="train", transform=train_tf, **common),
        "val": BloodMNIST(split="val", transform=eval_tf, **common),
        "test": BloodMNIST(split="test", transform=eval_tf, **common),
    }


def collate(batch):
    """Stack images and convert labels to a flat LongTensor of shape (B,)."""
    images = torch.stack([item[0] for item in batch])
    labels = torch.tensor(
        [int(item[1][0]) for item in batch],
        dtype=torch.long
    )
    return images, labels


def get_loaders(datasets=None):
    datasets = datasets or get_datasets()
    generator = torch.Generator().manual_seed(SEED)

    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            collate_fn=collate,
            generator=generator,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            collate_fn=collate,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            collate_fn=collate,
        ),
    }


def compute_class_weights(dataset, num_classes=NUM_CLASSES):
    """Inverse-frequency weights computed using training labels only."""
    labels = dataset.labels.flatten()

    counts = np.bincount(
        labels,
        minlength=num_classes
    ).astype(np.float64)

    if np.any(counts == 0):
        raise ValueError(
            f"Missing classes in training dataset. Counts: {counts}"
        )

    weights = counts.sum() / (num_classes * counts)

    return torch.tensor(weights, dtype=torch.float32)


if __name__ == "__main__":
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    datasets = get_datasets()
    loaders = get_loaders(datasets)

    for name, loader in loaders.items():
        x, y = next(iter(loader))

        print(
            f"{name:5s} batch: images {tuple(x.shape)}, "
            f"labels {tuple(y.shape)}, dtype {y.dtype}"
        )

        assert x.shape[1:] == (3, IMG_SIZE, IMG_SIZE)
        assert y.dim() == 1

    x, _ = next(iter(loaders["train"]))

    print(
        f"train pixel range after normalization: "
        f"[{x.min():.2f}, {x.max():.2f}]"
    )

    weights = compute_class_weights(datasets["train"])

    print(
        "class weights:",
        [round(w, 3) for w in weights.tolist()]
    )

    img0 = datasets["val"][0][0]
    img1 = datasets["val"][0][0]

    assert torch.equal(img0, img1), (
        "validation transform should be deterministic"
    )

    print("checks passed")
