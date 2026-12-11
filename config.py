
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

DATASET_NAME = "bloodmnist"
IMG_SIZE = 64
NUM_CLASSES = 8
BATCH_SIZE = 128
NUM_WORKERS = 0
SEED = 42
