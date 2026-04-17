#1 MODEL ACCURACY (HIGH DPI)
import matplotlib.pyplot as plt

# Data 
models = ["Traditional ML", "Improved ML", "Proposed XAI"]
accuracy = [72, 85, 93]

plt.figure(figsize=(8,6))

plt.bar(models, accuracy)

plt.xlabel("Model Type")
plt.ylabel("Accuracy (%)")
plt.title("Model Accuracy Comparison")

plt.savefig("accuracy_graph.png", dpi=1200)

plt.show()

#2 ADVERSE REACTION

risk = ["Low Risk", "High Risk"]
values = [78, 22]

plt.figure(figsize=(8,6))

plt.bar(risk, values)

plt.xlabel("Risk Category")
plt.ylabel("Percentage")
plt.title("Adverse Drug Reaction Prediction")

plt.savefig("risk_graph.png", dpi=1200)

plt.show()

#3 PERFORMANCE

cases = ["Case 1", "Case 2", "Case 3", "Case 4"]
performance = [88, 91, 86, 90]

plt.figure(figsize=(8,6))

plt.plot(cases, performance, marker='o')

plt.xlabel("Test Cases")
plt.ylabel("Accuracy (%)")
plt.title("System Performance Analysis")

plt.savefig("performance_graph.png", dpi=1200)

plt.show()

