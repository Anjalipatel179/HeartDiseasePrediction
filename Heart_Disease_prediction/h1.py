
import os
import sys
import tkinter as tk
from tkinter import messagebox
from tkinter import ttk
import traceback

# ML imports
try:
    import pandas as pd
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    import joblib
except Exception as e:
    tk.Tk().withdraw()
    messagebox.showerror("Missing Dependency", f"A required package is missing.\nInstall packages: pandas, numpy, scikit-learn, joblib\n\n{e}")
    sys.exit(1)

# -----------------------------
# Config
# -----------------------------
DATA_PATH = "heart.csv"
MODEL_PATH = "rf_heart_model.joblib"
# This is the exact feature order used for training and GUI input.
FEATURE_ORDER = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]
# Human-friendly labels matched to FEATURE_ORDER
LABELS = [
    "Age (years)",
    "Sex",
    "Chest Pain Type (cp)",
    "Resting BP (trestbps)",
    "Cholesterol (chol)",
    "Fasting Blood Sugar (fbs)",
    "Rest ECG (restecg)",
    "Max Heart Rate (thalach)",
    "Exercise Induced Angina (exang)",
    "Oldpeak (ST depression)",
    "Slope of ST (slope)",
    "CA (number of major vessels colored by fluoroscopy)",
    "Thalassemia (thal)"
]

# Dropdown options for categorical features (strings -> numeric codes)
DROPDOWN_OPTIONS = {
    "sex": [("Male", 1), ("Female", 0)],
    # cp typically 0-3 in many heart datasets; use 0..3
    "cp": [("0", 0), ("1", 1), ("2", 2), ("3", 3)],
    "fbs": [("0 (<=120 mg/dl)", 0), ("1 (>120 mg/dl)", 1)],
    "restecg": [("0", 0), ("1", 1), ("2", 2)],
    "exang": [("No (0)", 0), ("Yes (1)", 1)],
    "slope": [("0", 0), ("1", 1), ("2", 2)],
    "ca": [("0", 0), ("1", 1), ("2", 2), ("3", 3), ("4", 4)],
    "thal": [("1 = Normal", 1), ("2 = Fixed defect", 2), ("3 = Reversible defect", 3)],
}

# Helper: which features use dropdowns
DROPDOWN_FEATURES = set(DROPDOWN_OPTIONS.keys())

# -----------------------------
# Utility functions: load dataset & model
# -----------------------------
def read_and_validate_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file '{path}' not found. Put it in the same folder as this script.")
    df = pd.read_csv(path)
    # Required columns check
    required = FEATURE_ORDER + ["target"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    # Keep only expected features (in fixed order)
    X = df[FEATURE_ORDER].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df["target"], errors="coerce")
    if X.isnull().any().any() or y.isnull().any():
        raise ValueError("Dataset contains non-numeric or missing values in required columns. Clean the CSV.")
    return X, y

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    # Save model + metadata
    try:
        joblib.dump({"model": model, "feature_order": FEATURE_ORDER}, MODEL_PATH)
    except Exception as e:
        print("Warning: could not save model:", e)
    return model, acc

def load_saved_model(path):
    if not os.path.exists(path):
        return None
    try:
        data = joblib.load(path)
        if isinstance(data, dict) and "model" in data and "feature_order" in data:
            # sanity: feature_order should match our expected one
            if data["feature_order"] != FEATURE_ORDER:
                print("Saved model feature order differs from current FEATURE_ORDER — ignoring saved model.")
                return None
            return data["model"]
        # fallback if raw model saved
        return data
    except Exception as e:
        print("Could not load saved model:", e)
        return None

# Try to load existing model; otherwise train
model = None
model_accuracy = None
try:
    model = load_saved_model(MODEL_PATH)
    if model:
        print(f"Loaded model from {MODEL_PATH}")
    else:
        # train from CSV
        X, y = read_and_validate_csv(DATA_PATH)
        model, model_accuracy = train_model(X, y)
        print(f"Trained new model; test accuracy: {model_accuracy:.4f}")
except Exception as e:
    # For GUI-friendly errors, pop up messagebox and exit
    tk.Tk().withdraw()
    tb = traceback.format_exc()
    messagebox.showerror("Initialization Error", f"Failed to prepare model or data:\n{e}\n\nTraceback:\n{tb}")
    sys.exit(1)

# If model loaded but we don't have accuracy measured (because we didn't retrain), set acc label to "N/A"
if model_accuracy is None:
    model_accuracy = "N/A"

# -----------------------------
# Build GUI
# -----------------------------
root = tk.Tk()
root.title("Heart Disease Predictor")
root.geometry("560x720")
root.configure(bg="#f7f7f7")
root.resizable(False, False)

title = tk.Label(root, text="Heart Disease Prediction (Random Forest)", font=("Segoe UI", 14, "bold"), bg="#f7f7f7")
title.pack(pady=(12, 6))

acc_label_var = tk.StringVar(value=f"Model Accuracy (test): {model_accuracy if model_accuracy == 'N/A' else f'{model_accuracy:.2%}'}")
acc_label = tk.Label(root, textvariable=acc_label_var, font=("Arial", 10), bg="#f7f7f7")
acc_label.pack()

frame = tk.Frame(root, bg="#f7f7f7", padx=12, pady=8)
frame.pack(fill="both", expand=True)

# We'll keep references to the input variables
input_vars = {}

# Helpful brief instructions
hint = tk.Label(frame, text="Use dropdowns for categorical fields. Enter numeric values for continuous fields.", bg="#f7f7f7", font=("Arial", 9))
hint.pack(anchor="w", pady=(0,8))

# Create inputs in the exact feature order
for feat, label_text in zip(FEATURE_ORDER, LABELS):
    row = tk.Frame(frame, bg="#f7f7f7")
    row.pack(fill="x", pady=4)
    lbl = tk.Label(row, text=label_text, width=36, anchor="w", bg="#f7f7f7", font=("Arial", 10))
    lbl.pack(side="left")
    if feat in DROPDOWN_FEATURES:
        var = tk.StringVar()
        opts = DROPDOWN_OPTIONS[feat]
        display_to_value = {str(display): val for display, val in opts}
        # Use first option as default
        default_display = str(opts[0][0])
        var.set(default_display)
        om = ttk.OptionMenu(row, var, default_display, *(str(d) for d, v in opts))
        om.pack(side="left", padx=6)
        # store mapping with var so we can convert to numeric later
        input_vars[feat] = (var, display_to_value)
    else:
        var = tk.StringVar()
        # Provide some reasonable default examples for continuous fields
        example = ""
        if feat == "age":
            example = "55"
        elif feat == "trestbps":
            example = "130"
        elif feat == "chol":
            example = "250"
        elif feat == "thalach":
            example = "150"
        elif feat == "oldpeak":
            example = "1.0"
        ent = ttk.Entry(row, textvariable=var, width=18)
        ent.pack(side="left", padx=6)
        var.set(example)
        input_vars[feat] = var

# Buttons frame
btn_frame = tk.Frame(root, bg="#f7f7f7")
btn_frame.pack(pady=12)

def clear_inputs():
    for feat, v in input_vars.items():
        if isinstance(v, tuple):
            # dropdown: set to first option
            var, mapping = v
            first_display = list(mapping.keys())[0]
            var.set(first_display)
        else:
            v.set("")

def collect_inputs():
    """
    Returns numpy array shape (1, n_features) with numeric types.
    Raises ValueError if any input invalid.
    """
    values = []
    for feat in FEATURE_ORDER:
        v = input_vars[feat]
        if isinstance(v, tuple):
            var, mapping = v
            display = var.get()
            if display not in mapping:
                raise ValueError(f"Invalid selection for {feat}: {display}")
            values.append(float(mapping[display]))
        else:
            s = v.get().strip()
            if s == "":
                raise ValueError(f"Feature '{feat}' is empty. Please provide a numeric value.")
            # allow floats
            try:
                val = float(s)
            except ValueError:
                raise ValueError(f"Feature '{feat}' must be numeric. Got '{s}'.")
            values.append(val)
    if len(values) != len(FEATURE_ORDER):
        raise ValueError("Wrong number of features collected.")
    arr = np.array(values, dtype=float).reshape(1, -1)
    return arr

def on_predict():
    try:
        X_input = collect_inputs()
        # Simple shape guard
        if X_input.shape[1] != len(FEATURE_ORDER):
            messagebox.showerror("Input Error", f"Model expects {len(FEATURE_ORDER)} features, got {X_input.shape[1]}.")
            return
        pred = model.predict(X_input)[0]
        msg = ""
        try:
            proba = model.predict_proba(X_input)[0]
            # find probability for predicted class
            class_index = list(model.classes_).index(pred)
            prob_for_class = proba[class_index]
            prob_msg = f"\nPredicted class probability: {prob_for_class:.2%}"
        except Exception:
            prob_msg = ""
        if pred == 1:
            messagebox.showwarning("Prediction: High Risk", "⚠️ High chance of Heart Disease." + prob_msg)
        else:
            messagebox.showinfo("Prediction: Low Risk", "✅ Low chance of Heart Disease." + prob_msg)
    except Exception as e:
        messagebox.showerror("Prediction Error", str(e))

predict_btn = ttk.Button(btn_frame, text="Predict", command=on_predict)
predict_btn.grid(row=0, column=0, padx=8)

clear_btn = ttk.Button(btn_frame, text="Clear", command=clear_inputs)
clear_btn.grid(row=0, column=1, padx=8)

def show_model_info():
    info = f"Model file: {MODEL_PATH}\nFeatures: {', '.join(FEATURE_ORDER)}\nAccuracy: {model_accuracy if model_accuracy=='N/A' else f'{model_accuracy:.2%}'}"
    messagebox.showinfo("Model Info", info)

info_btn = ttk.Button(btn_frame, text="Model Info", command=show_model_info)
info_btn.grid(row=0, column=2, padx=8)

# Footer notes
footer = tk.Label(root, text="Note: This app is a predictive aid — not a diagnosis. Consult a medical professional for medical advice.",
                  font=("Arial", 9), bg="#f7f7f7", wraplength=520, justify="center")
footer.pack(pady=(6,10))

# Start GUI
root.mainloop()
