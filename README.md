# Towards Trustworthy Medical Image Classification Through Deep Learning and Uncertainty Quantification

An academic research prototype for blood-cell image classification using the **BloodMNIST** dataset. The project compares a custom convolutional neural network (CNN) with a fine-tuned ResNet18 and explores uncertainty estimation and probability calibration.

## Live demo

**Streamlit app:** https://trustworthy-medical-image-classification-jcovfyofuapa8n4l7jnuy.streamlit.app/

The deployed app allows a user to upload a blood-cell image and view:
- Predicted blood-cell class across eight BloodMNIST classes
- Raw and temperature-scaled Monte Carlo (MC) prediction probabilities
- Predictive entropy and mutual information
- Prediction stability across MC Dropout passes
- Class-wise probability charts
- A downloadable CSV prediction report

The hosted application runs inference on CPU. Processing time may differ from local execution.

## Methods

- **Dataset:** BloodMNIST, 64 × 64 RGB images, eight classes.
- **Models:** Custom CNN and ImageNet-pretrained ResNet18 fine-tuned for the eight classes.
- **Uncertainty estimation:** MC Dropout with 30 stochastic forward passes.
- **Calibration:** Temperature Scaling. Temperatures were fitted on the validation split.
- **Evaluation:** Accuracy, macro-F1, ROC-AUC, negative log-likelihood (NLL), expected calibration error (ECE), and Brier score, with uncertainty and calibration analyses.

### Dataset splits

| Split | Images |
|---|---:|
| Training | 11,959 |
| Validation | 1,712 |
| Test | 3,421 |
| **Total** | **17,092** |

### Blood-cell classes

1. Basophil
2. Eosinophil
3. Erythroblast
4. Immature Granulocytes
5. Lymphocyte
6. Monocyte
7. Neutrophil
8. Platelet

## Repository structure

```text
.
├── config.py
├── dashboard/
│   ├── app.py
│   └── model_utils.py
├── models/
│   ├── baseline_cnn.pt
│   └── resnet18_ft.pt
├── notebooks/
├── reports/
├── src/
└── requirements.txt
```

The `.npz` intermediate experiment arrays, downloaded dataset files, and local virtual environment are excluded from Git. The trained `.pt` checkpoints and `reports/dataset_report.json` are included because the dashboard requires them for model loading and image preprocessing.

## Run locally

The project was developed with Python and Streamlit. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run dashboard/app.py
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Then open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Deployment

The public application is deployed with **Streamlit Community Cloud** from this GitHub repository.

| Setting | Value |
|---|---|
| Repository | `niteshvenkat-926/trustworthy-medical-image-classification` |
| Branch | `main` |
| Streamlit entrypoint | `dashboard/app.py` |
| Dependencies | `requirements.txt` |
| Live app | https://trustworthy-medical-image-classification-jcovfyofuapa8n4l7jnuy.streamlit.app/ |

To publish code changes, commit and push them to the `main` branch. Streamlit Community Cloud will detect the repository update and rebuild the app.

## Research scope and limitations

This repository is an academic research prototype, not a clinically validated medical device. High performance on BloodMNIST does not establish clinical reliability or generalization to other laboratories, microscopes, staining protocols, patient populations, or image distributions. MC Dropout uncertainty and temperature-scaled probabilities are research estimates; neither guarantees that an individual prediction is correct.

The dataset is used with its official train, validation, and test partitions. Model selection and temperature fitting use validation data; final reported test evaluation is kept separate from those steps.

## Acknowledgements

BloodMNIST is part of the MedMNIST collection. Please consult the original dataset publication and MedMNIST documentation for dataset details and citation guidance:
- https://medmnist.com/
- https://github.com/MedMNIST/MedMNIST

## Disclaimer

**For research and educational use only. Not intended for clinical diagnosis or treatment decisions.**
