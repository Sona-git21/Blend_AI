import streamlit as st
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_percentage_error

# --- Prediction Logic ---
def predict_with_ensemble(input_data_scaled, ensemble_bundle):
    """Generates predictions using the loaded weighted blending ensemble."""
    blending_weights = ensemble_bundle['blending_weights']
    models = ensemble_bundle['models']
    target_names = ensemble_bundle['target_names']

    blended_preds = pd.DataFrame(
        np.zeros((input_data_scaled.shape[0], len(target_names))),
        columns=target_names
    )

    for model_name, weight in blending_weights.items():
        model = models[model_name]
        preds = model.predict(input_data_scaled)
        blended_preds += weight * preds

    return blended_preds


def compute_ensemble_mape(bundle):
    """Compute final ensemble MAPE if not already saved."""
    try:
        train = pd.read_csv("data/train.csv")
        X_train = train[bundle["feature_names"]]
        y_train = train[bundle["target_names"]]

        X_train_scaled = bundle["scaler"].transform(X_train)

        preds = np.zeros_like(y_train.values, dtype=float)
        for model_name, weight in bundle["blending_weights"].items():
            model = bundle["models"][model_name]
            pred = model.predict(X_train_scaled)
            preds += weight * pred

        return mean_absolute_percentage_error(y_train, preds)
    except Exception as e:
        st.warning(f"Could not compute ensemble MAPE: {str(e)}")
        return None


# --- Load Model Bundle ---
@st.cache_resource
def load_model_bundle():
    try:
        with open("models/final_ensemble_bundle1.pkl", "rb") as f:
            ensemble_bundle = joblib.load(f)
        return ensemble_bundle
    except FileNotFoundError:
        st.error("Model file not found. Please ensure `models/final_ensemble_bundle1.pkl` exists.")
        st.stop()


ensemble_bundle = load_model_bundle()
feature_names = ensemble_bundle["feature_names"]
target_names = ensemble_bundle["target_names"]

# --- Page Config ---
st.set_page_config(
    page_title="Fuel Blend Predictor",
    layout="wide"
)

# --- Header ---
st.markdown(
    """
    <div style="text-align: center; padding: 15px 0;">
        <h1>Fuel Blend Property Predictor</h1>
        <p style="font-size:16px; color:gray;">
            Predict 10 blend properties from 5 components using the trained ensemble model
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# === Sidebar ===
st.sidebar.title("Options")
input_method = st.sidebar.radio("Choose Input Method:", ["Manual Input", "CSV Upload"])

# Show MAPE values
st.sidebar.markdown("---")
st.sidebar.subheader("Model Performance (MAPE)")

model_scores = ensemble_bundle.get("model_scores", {})

# Compute ensemble MAPE if not in bundle
if "ensemble" not in model_scores:
    ensemble_mape = compute_ensemble_mape(ensemble_bundle)
    if ensemble_mape is not None:
        model_scores["ensemble"] = ensemble_mape

if model_scores:
    # Highlight ensemble at top
    if "ensemble" in model_scores:
        st.sidebar.metric(label="Final Ensemble", value=f"{model_scores['ensemble']:.4f}")
        st.sidebar.markdown("---")

    for model_name, score in model_scores.items():
        if model_name == "ensemble":
            continue
        st.sidebar.metric(label=model_name.replace("_", " ").title(),
                          value=f"{score:.4f}")
else:
    st.sidebar.info("MAPE scores not available")

# === Main App ===
if input_method == "Manual Input":
    st.subheader("Enter Input Features")

    # --- Component Fractions ---
    with st.expander("Component Fractions (5 values)", expanded=True):
        cols = st.columns(5)
        fraction_inputs = [
            cols[i].number_input(
                f"Fraction {i+1}",
                min_value=0.0,
                max_value=1.0,
                value=0.2,
                step=0.01,
                key=f"fraction_{i}"
            )
            for i in range(5)
        ]

        # Reminder and live check
        total_fraction = sum(fraction_inputs)
        if abs(total_fraction - 1.0) < 0.001:
            st.success(f"Fractions sum to {total_fraction:.3f} ✅")
        else:
            st.warning(f"Fractions currently sum to {total_fraction:.3f}. (Expected ~1.0)")

    # --- Component Properties ---
    with st.expander("Component Properties (50 values)", expanded=False):
        st.markdown("Use the tabs below to enter properties for each component.")

        property_inputs = []
        tabs = st.tabs([f"Component {i}" for i in range(1, 6)])

        for comp_num, tab in enumerate(tabs, 1):
            with tab:
                cols = st.columns(5)
                for j in range(10):
                    col_idx = j % 5
                    with cols[col_idx]:
                        prop_val = st.number_input(
                            f"Property {j+1}",
                            value=float(100 + comp_num * 10 + j),  # placeholder
                            step=0.1,
                            key=f"prop_{comp_num}_{j}"
                        )
                        property_inputs.append(prop_val)

    # --- Prediction Button ---
    if st.button("Predict Properties", type="primary", use_container_width=True):
        all_inputs = fraction_inputs + property_inputs

        if len(all_inputs) != 55:
            st.error(f"Expected 55 inputs, but got {len(all_inputs)}.")
        else:
            with st.spinner("Running predictions..."):
                input_df = pd.DataFrame([all_inputs], columns=feature_names)
                scaler = ensemble_bundle["scaler"]
                input_scaled = scaler.transform(input_df)

                predictions = predict_with_ensemble(input_scaled, ensemble_bundle)

            st.success("Prediction Successful!")
            st.subheader("Predicted Blend Properties")
            st.dataframe(
                pd.DataFrame(predictions.iloc[0]).T.rename(index={0: "Predicted"}),
                use_container_width=True
            )

elif input_method == "CSV Upload":
    st.subheader("Upload CSV File for Batch Prediction")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            test_data = pd.read_csv(uploaded_file)
            st.write("Preview of uploaded data:")
            st.dataframe(test_data.head(), use_container_width=True)

            # Force numeric conversion
            test_data = test_data.apply(pd.to_numeric, errors="coerce")
            if test_data.isnull().any().any():
                st.warning("Some non-numeric values detected. Please check your CSV input.")

            # Align columns with expected features
            if list(test_data.columns) == feature_names:
                st.success("✅ Column names match expected features.")
            elif len(test_data.columns) == len(feature_names):
                st.warning("⚠️ Column names differ, using column order instead.")
                test_data.columns = feature_names
            else:
                st.error(f"❌ Expected {len(feature_names)} columns, got {len(test_data.columns)}.")
                st.stop()

            # Prediction button
            if st.button("Predict All Rows", type="primary", use_container_width=True):
                with st.spinner("Running batch predictions..."):
                    scaler = ensemble_bundle["scaler"]
                    test_scaled = scaler.transform(test_data)
                    predictions = predict_with_ensemble(test_scaled, ensemble_bundle)

                # Just set indices, keep predictions DataFrame as-is
                predictions.index = [f"Sample_{i+1}" for i in range(len(predictions))]

                st.success("✅ Batch Prediction Successful!")
                st.subheader("Predicted Blend Properties (10 outputs per row)")
                st.dataframe(predictions, use_container_width=True)

                # --- Optional summary stats ---
                st.markdown("### 📊 Summary of Predictions")
                st.dataframe(predictions.describe().T, use_container_width=True)

                # CSV download option
                csv = predictions.to_csv().encode("utf-8")
                st.download_button(
                    label="Download Predictions as CSV",
                    data=csv,
                    file_name="fuel_blend_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
