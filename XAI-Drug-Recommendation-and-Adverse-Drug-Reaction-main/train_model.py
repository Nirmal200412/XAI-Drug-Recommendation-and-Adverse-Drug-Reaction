import pandas as pd
import joblib
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# LOAD DATA
# -----------------------------
data = pd.read_csv("data/final_dataset.csv")

print("Data loaded:", len(data))

# -----------------------------
# CLEAN
# -----------------------------
data = data.dropna()

# -----------------------------
# KEEP TOP DISEASES (FIXED)
# -----------------------------
top_diseases = data['Disease'].value_counts().head(10).index
data = data[data['Disease'].isin(top_diseases)]

print("Filtered data:", len(data))

# -----------------------------
# ENCODE
# -----------------------------
le_disease = LabelEncoder()
le_drug = LabelEncoder()

data['Disease'] = data['Disease'].astype(str)

data['Disease_encoded'] = le_disease.fit_transform(data['Disease'])
data['Drug_encoded'] = le_drug.fit_transform(data['Drug'])

# -----------------------------
# TRAIN
# -----------------------------
X = data[['Disease_encoded']]
y = data['Drug_encoded']

model = RandomForestClassifier()
model.fit(X, y)

# -----------------------------
# SAVE
# -----------------------------
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/model.pkl")
joblib.dump(le_disease, "models/le_disease.pkl")
joblib.dump(le_drug, "models/le_drug.pkl")

print("✅ Model trained successfully!")