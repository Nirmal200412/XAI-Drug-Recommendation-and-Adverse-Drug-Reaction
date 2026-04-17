import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load
data = pd.read_csv("../data/final_dataset.csv")
model = joblib.load("../models/model.pkl")
le_disease = joblib.load("../models/le_disease.pkl")
le_drug = joblib.load("../models/le_drug.pkl")

# Encode
data['Disease'] = data['Disease'].astype(str)
data['Disease_encoded'] = le_disease.transform(data['Disease'])
data['Drug_encoded'] = le_drug.transform(data['Drug'])

X = data[['Disease_encoded']]
y = data['Drug_encoded']

# Predict
y_pred = model.predict(X)

# Metrics
accuracy = accuracy_score(y, y_pred)
precision = precision_score(y, y_pred, average='weighted', zero_division=0)
recall = recall_score(y, y_pred, average='weighted')
f1 = f1_score(y, y_pred, average='weighted')

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)

# Graph (Combination figure)
metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
values = [accuracy, precision, recall, f1]

plt.figure()
plt.bar(metrics, values)
plt.title("Model Performance Metrics")

# SAVE 600 DPI
plt.savefig("metrics_graph.png", dpi=600)
plt.show()

# CONFUSION MATRIX (600 DPI)

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot()
plt.title("Confusion Matrix")

plt.savefig("confusion_matrix.png", dpi=600)
plt.show()

# ROC CURVE (COLOR IMAGE – 300 DPI)

from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
import numpy as np

y_bin = label_binarize(y, classes=np.unique(y))
y_prob = model.predict_proba(X)

plt.figure()

for i in range(y_bin.shape[1]):
    fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
    plt.plot(fpr, tpr, label=f"Class {i}")

plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()

# SAVE 300 DPI (COLOR IMAGE)
plt.savefig("roc_curve.png", dpi=300)
plt.show()

# XAI IMAGE (600 DPI)

import shap
import numpy as np

explainer = shap.TreeExplainer(model)
X_sample = np.array([[1]])

shap_values = explainer.shap_values(X_sample)

shap_val = np.array(shap_values).flatten()[0]

plt.figure()
plt.bar(["Disease Feature"], [shap_val])
plt.title("XAI Feature Importance")

plt.savefig("xai_plot.png", dpi=600)
plt.show()