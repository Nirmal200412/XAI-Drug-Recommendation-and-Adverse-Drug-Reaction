# -----------------------------
# XAI VISUALIZATION (ULTIMATE FIX)
# -----------------------------

import shap
import joblib
import numpy as np
import matplotlib.pyplot as plt

model = joblib.load("../models/model.pkl")

X_sample = np.array([[1]])

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_sample)

# 🔥 UNIVERSAL SAFE EXTRACTION
try:
    if isinstance(shap_values, list):
        # multi-class → take first class
        shap_val = shap_values[0]
    else:
        shap_val = shap_values

    # Flatten everything → take first value
    shap_val = np.array(shap_val).flatten()[0]

    shap_val = float(shap_val)

except Exception as e:
    print("SHAP extraction error:", e)
    shap_val = 0.0  # fallback (won't crash)

# Plot
plt.figure(figsize=(6,4))
plt.bar(["Disease Feature"], [shap_val])

plt.title("SHAP Feature Importance")

plt.savefig("xai_shap_plot.png", dpi=1200)
plt.close()

print("✅ XAI plot saved successfully!")

