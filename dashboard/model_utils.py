import sys
from pathlib import Path

# Add project root to Python path
ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# External libraries
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image

# Project imports
from config import NUM_CLASSES
from src.mc_dropout import (
    set_mc_mode,
    snapshot_buffers,
    buffers_unchanged,
    uncertainty,
)
from src.evaluation import load_model, MODELS
from src.preprocessing import load_train_stats, build_transforms
# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from config import NUM_CLASSES
from src.evaluation import load_model, MODELS
from src.preprocessing import load_train_stats, build_transforms


# --------------------------------------------------
# BLOODMNIST CLASS NAMES
# --------------------------------------------------

CLASS_NAMES = [
    "Basophil",
    "Eosinophil",
    "Erythroblast",
    "Immature Granulocytes",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
    "Platelet",
]

TEMPERATURES = {
    "ResNet18": 1.239441199535007,
    "Custom CNN": 0.9081997286380182,
}

# --------------------------------------------------
# DEVICE
# --------------------------------------------------

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------


def load_trained_model(model_name, device):
    if model_name == "ResNet18":
        checkpoint_path = MODELS["resnet18_ft"]

    elif model_name == "Custom CNN":
        checkpoint_path = MODELS["baseline_cnn"]

    else:
        raise ValueError(f"Unknown model: {model_name}")

    model, checkpoint = load_model(device, checkpoint_path)

    return model


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):
    mean, std = load_train_stats()

    transform = build_transforms(
        mean,
        std,
        train=False
    )

    image = image.convert("RGB")
    image = image.resize((64, 64), Image.Resampling.BILINEAR)

    tensor = transform(image)

    return tensor.unsqueeze(0)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_image(model, image, device):
    tensor = preprocess_image(image).to(device)

    model.eval()

    with torch.no_grad():
        logits = model(tensor)

        probabilities = F.softmax(
            logits,
            dim=1
        )[0]

    predicted_index = int(
        probabilities.argmax().item()
    )

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "predicted_index": predicted_index,
        "confidence": float(
            probabilities[predicted_index].item()
        ),
        "probabilities": probabilities.cpu().numpy(),
    }


# --------------------------------------------------
# CHECK MODEL OUTPUT
# --------------------------------------------------

def validate_model_output(model, device):
    dummy_input = torch.randn(
        1, 3, 64, 64,
        device=device
    )

    model.eval()

    with torch.no_grad():
        output = model(dummy_input)

    assert output.shape == (1, NUM_CLASSES), (
        f"Unexpected output shape: {output.shape}"
    )

    return True



def predict_with_uncertainty(model, image, device, model_name, T=30):
    tensor = preprocess_image(image).to(device)

    temperature = TEMPERATURES[model_name]

    model.eval()

    # Collect raw and temperature-scaled MC probabilities
    before = snapshot_buffers(model)
    set_mc_mode(model)

    raw_samples = []
    calibrated_samples = []

    try:
        with torch.no_grad():
            for _ in range(T):
                logits = model(tensor)

                raw_probs = torch.softmax(logits, dim=1)
                calibrated_probs = torch.softmax(
                    logits / temperature, dim=1
                )

                raw_samples.append(raw_probs.cpu().numpy())
                calibrated_samples.append(
                    calibrated_probs.cpu().numpy()
                )

    finally:
        model.eval()

    assert buffers_unchanged(model, before)

    raw_samples = np.stack(raw_samples, axis=0)
    calibrated_samples = np.stack(
        calibrated_samples, axis=0
    )

    # Calculate uncertainty from calibrated MC samples
    raw_result = uncertainty(raw_samples)
    calibrated_result = uncertainty(calibrated_samples)

    raw_mean = raw_result["mean_probs"][0]
    calibrated_mean = calibrated_result["mean_probs"][0]

    predicted_index = int(calibrated_mean.argmax())

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "predicted_index": predicted_index,

        "confidence": float(raw_mean[predicted_index]),
        "calibrated_confidence": float(
            calibrated_mean[predicted_index]
        ),

        "raw_probabilities": raw_mean,
        "probabilities": calibrated_mean,

        "predictive_entropy": float(
            calibrated_result["predictive_entropy"][0]
        ),

        "mutual_information": float(
            calibrated_result["mutual_information"][0]
        ),

        "expected_entropy": float(
            calibrated_result["expected_entropy"][0]
        ),

        "prediction_flips": bool(
            calibrated_result["prediction_flips"][0]
        ),

        "temperature": temperature,
        "mc_samples": T,
    }


    # Deterministic prediction
    with torch.no_grad():
        logits = model(tensor)
        deterministic_probs = torch.softmax(logits, dim=1)

    # Snapshot BatchNorm buffers
    before = snapshot_buffers(model)

    # Activate only dropout layers
    set_mc_mode(model)

    samples = []

    try:
        with torch.no_grad():
            for _ in range(T):
                logits = model(tensor)
                samples.append(torch.softmax(logits, dim=1).cpu().numpy())
    finally:
        model.eval()

    # Confirm BatchNorm buffers were not modified
    assert buffers_unchanged(model, before), (
        "BatchNorm buffers changed during MC Dropout."
    )

    # Shape: (T, 1, 8)
    samples = np.stack(samples, axis=0)

    result = uncertainty(samples)

    mean_probs = result["mean_probs"][0]
    predicted_index = int(result["predictions"][0])

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": float(mean_probs[predicted_index]),
        "probabilities": mean_probs,
        "predictive_entropy": float(result["predictive_entropy"][0]),
        "mutual_information": float(result["mutual_information"][0]),
        "expected_entropy": float(result["expected_entropy"][0]),
        "prediction_flips": bool(result["prediction_flips"][0]),
        "deterministic_confidence": float(
            deterministic_probs.max().item()
        ),
        "mc_samples": T,
    }
