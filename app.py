# ...existing code...
import os
import sys
import io
import traceback

import numpy as np
import joblib
import streamlit as st

st.set_page_config(page_title="Predictive Maintenance - Deploy", layout="centered")
st.title("Predictive Maintenance App")

# Basic diagnostics
st.write(f"Python: {sys.version.split()[0]}")
try:
    st.write(f"Streamlit: {st.__version__}")
except Exception:
    st.write("Streamlit version: unknown")

cwd = os.getcwd()
st.write("Current working directory:", cwd)
st.write("Files in project folder:", sorted(os.listdir(cwd)))

MODEL_FILENAME = "model.joblib"
model = None
model_source = None

# Try load model from disk
if os.path.exists(MODEL_FILENAME):
    try:
        model = joblib.load(MODEL_FILENAME)
        model_source = f"disk: {MODEL_FILENAME}"
        st.success(f"Loaded model from {MODEL_FILENAME}")
    except Exception as e:
        st.error(f"Failed to load {MODEL_FILENAME}: {e}")
        traceback.print_exc()

# Allow user to upload model if not loaded
if model is None:
    uploaded = st.file_uploader("Upload a trained model (joblib .joblib or .pkl)", type=["joblib", "pkl"])
    if uploaded is not None:
        try:
            bytes_obj = uploaded.read()
            model = joblib.load(io.BytesIO(bytes_obj))
            model_source = f"uploaded: {uploaded.name}"
            st.success(f"Loaded uploaded model: {uploaded.name}")
            if st.button("Save uploaded model to disk as model.joblib"):
                try:
                    with open(MODEL_FILENAME, "wb") as f:
                        f.write(bytes_obj)
                    st.success(f"Saved uploaded model to {MODEL_FILENAME}")
                except Exception as e:
                    st.error(f"Failed to save uploaded model: {e}")
        except Exception as e:
            st.error(f"Failed to load uploaded model: {e}")
            traceback.print_exc()

if model is None:
    st.info("No model available. Train a model in the notebook and save with joblib.dump(..., 'model.joblib'), or upload one above.")
    st.stop()

st.write("Model source:", model_source)

# Determine expected feature order
feature_names = getattr(model, "feature_names_in_", None)
if feature_names is None:
    # fallback to the notebook's feature order
    feature_names = ["Type", "Air_temperature", "Process_temperature", "Rotational_speed", "Torque", "Tool_wear"]
# Removed display of expected features from UI per request

# Build input UI for each feature
type_map = {"L": 0, "M": 1, "H": 2}
inputs = {}
for fn in feature_names:
    key = f"inp_{fn}"
    name = fn.replace("_", " ")
    low = None
    val = None
    if "type" in fn.lower():
        val = st.selectbox(f"{name} (categorical)", ["L", "M", "H"], index=1, key=key)
    elif "air" in fn.lower():
        val = st.number_input(f"{name} (K)", value=300.0, format="%.2f", key=key)
    elif "process" in fn.lower():
        val = st.number_input(f"{name} (K)", value=310.0, format="%.2f", key=key)
    elif "rotat" in fn.lower() or "speed" in fn.lower():
        val = st.number_input(f"{name} (rpm)", value=1500.0, format="%.2f", key=key)
    elif "torque" in fn.lower():
        val = st.number_input(f"{name} (Nm)", value=40.0, format="%.2f", key=key)
    elif "wear" in fn.lower():
        val = st.number_input(f"{name} (min)", value=100.0, format="%.2f", key=key)
    else:
        val = st.number_input(f"{name}", value=0.0, format="%.4f", key=key)
    inputs[fn] = val

# Prepare numpy array
try:
    vec = []
    for fn in feature_names:
        v = inputs[fn]
        if isinstance(v, str) and v in type_map:
            vec.append(type_map[v])
        else:
            vec.append(float(v))
    x = np.array([vec])
    st.write("Prepared input:", x.tolist())
except Exception as e:
    st.error(f"Error preparing input: {e}")
    traceback.print_exc()
    st.stop()

# Categories used in the notebook
CATEGORIES = [
    "No Failure",
    "Heat Dissipation Failure",
    "Power Failure",
    "Overstrain Failure",
    "Tool Wear Failure",
    "Random Failures",
]

# Predict action
if st.button("Predict"):
    try:
        pred = model.predict(x)
        st.write("Raw prediction output:", pred)
        # convert to integer class if possible
        try:
            pred_val = int(np.asarray(pred).ravel()[0])
        except Exception:
            pred_val = np.asarray(pred).ravel()[0]
        if isinstance(pred_val, (int, np.integer)) and 0 <= pred_val < len(CATEGORIES):
            st.success(f"Predicted failure type: {CATEGORIES[pred_val]} (class {pred_val})")
        else:
            st.info(f"Prediction (raw): {pred_val}")
        # show probabilities if available
        if hasattr(model, "predict_proba"):
            try:
                probs = model.predict_proba(x)[0]
                st.subheader("Class probabilities")
                for i, p in enumerate(probs):
                    label = CATEGORIES[i] if i < len(CATEGORIES) else f"Class {i}"
                    st.write(f"{label}: {p*100:.2f}%")
                    st.progress(min(max(p, 0.0), 1.0))
            except Exception as e:
                st.error(f"predict_proba failed: {e}")
                traceback.print_exc()
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        traceback.print_exc()
