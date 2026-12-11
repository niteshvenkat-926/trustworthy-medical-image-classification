
import json

from torchvision import transforms

from config import REPORT_DIR


def load_train_stats(path=REPORT_DIR / "dataset_report.json"):
    """Read the per-channel mean and std computed from the training split in Stage 3."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run the Stage 3 notebook (Cell 7) first."
        )
    report = json.loads(path.read_text())
    return report["train_mean_rgb"], report["train_std_rgb"]


def build_transforms(mean, std, train: bool):
    """
    Build the transform pipeline.

    Training: light augmentation, then tensor conversion and normalization.
    Evaluation: tensor conversion and normalization only.
    """
    ops = []

    if train:
        ops += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]

    ops += [
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]

    return transforms.Compose(ops)
