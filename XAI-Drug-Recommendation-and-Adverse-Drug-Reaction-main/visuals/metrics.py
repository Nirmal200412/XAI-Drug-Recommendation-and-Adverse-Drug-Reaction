import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

from sklearn.preprocessing import label_binarize

# -----------------------------
# LOAD DATA
# -----------------------------
data = pd.read_csv("../data/final_dataset.csv")

# Use same encoding as training
le_disease = joblib.load("../models/le_disease.pkl")
le_drug = joblib.load("../models/le_drug.pkl")
model = joblib.load("../models/model.pkl")

# Encode
data['Disease'] = data['Disease'].astype(str)

data['Disease_encoded'] = le_disease.transform(data['Disease'])
data['Drug_encoded'] = le_drug.transform(data['Drug'])

X = data[['Disease_encoded']]
y = data['Drug_encoded']

# -----------------------------
# PREDICTIONS
# -----------------------------
y_pred = model.predict(X)

# -----------------------------
# METRICS
# -----------------------------
accuracy = accuracy_score(y, y_pred)
precision = precision_score(y, y_pred, average='weighted', zero_division=0)
recall = recall_score(y, y_pred, average='weighted')
f1 = f1_score(y, y_pred, average='weighted')

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# -----------------------------
# SAVE METRICS GRAPH
# -----------------------------
metrics_names = ["Accuracy", "Precision", "Recall", "F1 Score"]
metrics_values = [accuracy, precision, recall, f1]

plt.figure(figsize=(8,6))
plt.bar(metrics_names, metrics_values)

plt.title("Model Evaluation Metrics")

plt.savefig("metrics_graph.png", dpi=1200)
plt.close()

# -----------------------------
# CONFUSION MATRIX
# -----------------------------
cm = confusion_matrix(y, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()

plt.title("Confusion Matrix")

plt.savefig("confusion_matrix.png", dpi=1200)
plt.close()

# -----------------------------
# ROC CURVE (MULTI-CLASS)
# -----------------------------
# Convert labels to binary format
y_bin = label_binarize(y, classes=np.unique(y))
y_pred_prob = model.predict_proba(X)

n_classes = y_bin.shape[1]

plt.figure(figsize=(8,6))

for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_bin[:, i], y_pred_prob[:, i])
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"Class {i} (AUC = {roc_auc:.2f})")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Multi-class)")

plt.legend()

plt.savefig("roc_curve.png", dpi=1200)
plt.close()
plt.show()