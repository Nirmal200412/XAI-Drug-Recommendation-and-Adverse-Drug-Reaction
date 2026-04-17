# (Optional file — not used anymore, but keep for submission)

import pandas as pd
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

base_path = os.path.dirname(os.path.abspath(__file__))
models_path = os.path.join(base_path, "models")

os.makedirs(models_path, exist_ok=True)

symptom_map = {
    "fever": "99591",
    "cough": "99591",
    "chest pain": "41401",
    "heart pain": "41401",
    "high sugar": "25000",
    "diabetes": "25000",
    "headache": "4019",
    "bp high": "4019",
    "stomach pain": "5672",
    "abdominal pain": "5672"
}

df = pd.DataFrame(list(symptom_map.items()), columns=["Symptoms", "Disease"])

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["Symptoms"])
y = df["Disease"]

model_symptom = RandomForestClassifier()
model_symptom.fit(X, y)

joblib.dump(model_symptom, os.path.join(models_path, "symptom_model.pkl"))
joblib.dump(vectorizer, os.path.join(models_path, "vectorizer.pkl"))

print("✅ Symptom model saved (not used in final app)")