
import streamlit as st
import pandas as pd
from PIL import Image

from model_utils import (
    get_device,
    load_trained_model,
    predict_with_uncertainty,
    CLASS_NAMES,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Medical Image Classification",
    page_icon="🧬",
    layout="wide",
)


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("🧬 Uncertainty-Aware Medical Image Classification")

st.markdown(
    """
    A deep learning research prototype for blood cell
    classification using BloodMNIST, with uncertainty
    estimation and probability calibration.
    """
)

st.divider()


# --------------------------------------------------
# DEVICE AND MODEL CONFIGURATION
# --------------------------------------------------

device = get_device()

st.sidebar.header("Model Configuration")

model_name = st.sidebar.selectbox(
    "Select Deep Learning Model",
    ["ResNet18", "Custom CNN"],
)

st.sidebar.info(f"Processing device: {device}")
st.sidebar.write("Monte Carlo Dropout: 30 passes")
st.sidebar.write("Calibration: Temperature Scaling")


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def get_model(name):
    return load_trained_model(name, device)


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.header("Upload Blood Cell Image")

uploaded_file = st.file_uploader(
    "Choose a blood cell image",
    type=["png", "jpg", "jpeg"],
)


# --------------------------------------------------
# IMAGE PREDICTION
# --------------------------------------------------

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Uploaded Image")
            st.image(image, width=300)

        # ------------------------------------------
        # LOAD MODEL AND PREDICT
        # ------------------------------------------

        with st.spinner(
            f"Running {model_name} with MC Dropout..."
        ):

            model = get_model(model_name)

            result = predict_with_uncertainty(
                model=model,
                image=image,
                device=device,
                model_name=model_name,
                T=30,
            )

        # ------------------------------------------
        # PREDICTION RESULT
        # ------------------------------------------

        with col2:

            st.subheader("Prediction Result")

            st.success(
                f"Predicted Class: {result['predicted_class']}"
            )

            st.metric(
                "Uncalibrated MC Confidence",
                f"{result['confidence'] * 100:.2f}%",
            )

            st.metric(
                "Temperature-Scaled Confidence",
                f"{result['calibrated_confidence'] * 100:.2f}%",
            )

            st.caption(
                f"Applied temperature: {result['temperature']:.6f}"
            )

        st.divider()

        # ------------------------------------------
        # UNCERTAINTY ANALYSIS
        # ------------------------------------------

        st.header("Uncertainty Analysis")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Predictive Entropy",
            f"{result['predictive_entropy']:.6f}",
        )

        c2.metric(
            "Mutual Information",
            f"{result['mutual_information']:.6f}",
        )

        c3.metric(
            "MC Passes",
            result["mc_samples"],
        )

        st.caption(
            "Entropy measures predictive uncertainty. "
            "Mutual information estimates epistemic uncertainty "
            "under the MC Dropout approximation."
        )

        # ------------------------------------------
        # PREDICTION STABILITY
        # ------------------------------------------

        st.subheader("Prediction Stability")

        if result["prediction_flips"]:
            st.warning(
                "The predicted class changed across MC passes."
            )
        else:
            st.success(
                "The predicted class remained stable across MC passes."
            )

        st.caption(
            "Stable predictions do not guarantee that the "
            "classification is correct."
        )

        st.divider()

        # ------------------------------------------
        # CLASS-WISE PROBABILITIES
        # ------------------------------------------

        st.header("Temperature-Scaled Class Probabilities")

        probability_df = pd.DataFrame(
            {
                "Blood Cell Class": CLASS_NAMES,
                "Calibrated Probability": result["probabilities"],
            }
        )

        probability_df["Probability (%)"] = (
            probability_df["Calibrated Probability"] * 100
        )

        st.bar_chart(
            probability_df.set_index("Blood Cell Class")[
                "Probability (%)"
            ]
        )

        with st.expander("View calibrated probability values"):

            st.dataframe(
                probability_df[
                    ["Blood Cell Class", "Probability (%)"]
                ],
                use_container_width=True,
                hide_index=True,
            )

        # ------------------------------------------
        # RAW VS CALIBRATED PROBABILITIES
        # ------------------------------------------

        st.subheader("Raw vs Calibrated Probabilities")

        comparison_df = pd.DataFrame(
            {
                "Blood Cell Class": CLASS_NAMES,
                "Uncalibrated (%)": (
                    result["raw_probabilities"] * 100
                ),
                "Calibrated (%)": (
                    result["probabilities"] * 100
                ),
            }
        )

        comparison_df = comparison_df.set_index(
            "Blood Cell Class"
        )

        st.bar_chart(comparison_df)

        # ------------------------------------------
        # EXPERIMENT INFORMATION
        # ------------------------------------------

        st.divider()

        st.subheader("Experiment Information")

        info1, info2, info3 = st.columns(3)

        info1.metric("Selected Model", model_name)
        info2.metric("Dataset", "BloodMNIST")
        info3.metric("Number of Classes", 8)

        st.write(
            "**Uncertainty method:** Monte Carlo Dropout"
        )

        st.write(
            "**Calibration method:** Temperature Scaling"
        )

        # ------------------------------------------
        # DOWNLOADABLE PREDICTION REPORT
        # ------------------------------------------

        st.divider()

        st.subheader("Download Prediction Report")

        report_df = pd.DataFrame([
            {
                "Model": model_name,
                "Predicted Class": result["predicted_class"],
                "Raw Confidence (%)": round(
                    result["confidence"] * 100, 4
                ),
                "Calibrated Confidence (%)": round(
                    result["calibrated_confidence"] * 100, 4
                ),
                "Predictive Entropy": result["predictive_entropy"],
                "Mutual Information": result["mutual_information"],
                "Temperature": result["temperature"],
                "MC Passes": result["mc_samples"],
            }
        ])

        csv_data = report_df.to_csv(index=False)

        st.download_button(
            label="Download Prediction Report (CSV)",
            data=csv_data,
            file_name="blood_cell_prediction_report.csv",
            mime="text/csv",
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")
        st.exception(e)


# --------------------------------------------------
# EMPTY STATE
# --------------------------------------------------

else:

    st.info(
        "Upload a blood cell image to begin classification "
        "and uncertainty estimation."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    """
    M.Tech CSE Research Prototype |
    Uncertainty-Aware Deep Learning for Reliable Medical
    Image Classification.

    Research use only. Not intended for clinical diagnosis.
    """
)
