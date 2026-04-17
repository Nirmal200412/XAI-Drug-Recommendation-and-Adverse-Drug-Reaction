AI that shows its reasoning for drug suggestions and side effect forecasts

Overview
Starting off, one thing stands clear - this setup uses machine learning to match medicines to how patients feel. Instead of guessing, it looks at signs someone shows then suggests what might help. What happens next? It also flags possible bad reactions before they occur. Built into the design are methods from Explainable AI, so decisions aren’t hidden away. Because of this openness, doctors can see why a choice was made. That clarity makes it fit better within medical settings where trust matters.

Dataset
Starting off, the model relies on data pulled from MIMIC-III - a collection of medical details like patient histories, diagnosed conditions, treatments given. Instead of raw files, it works with a cleaned version saved as final_dataset.csv when learning patterns or being tested.

Methodology
A single tree doesn’t decide anything - instead, a crowd of trees votes on which drug fits best given the symptoms shown. What each symptom contributes becomes clear because SHAP peels back the layers behind every choice made.

Features
- Drug recommendation based on symptoms
- Adverse reaction risk indication
Explainable AI with SHAP
Web tool built with Streamlit

Results
A look at how well the system performs begins with common measures like accuracy, then moves into precision, followed by recall along with the F1-score. Performance gets clearer through visuals too - like a confusion matrix appearing alongside an ROC curve.

How to Run
```bash
pip install -r requirements.txt
streamlit run app/app.py
