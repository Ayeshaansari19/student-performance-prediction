import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn import tree

# Load dataset
data = pd.read_csv("dataset.csv")

print("Dataset Preview:")
print(data.head())

# Features and target
X = data[['StudyHours', 'Attendance', 'PreviousScore']]
y = data['Pass']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = DecisionTreeClassifier()

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

# Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Visualization
plt.figure(figsize=(12,8))
tree.plot_tree(
    model,
    feature_names=X.columns,
    class_names=['Fail', 'Pass'],
    filled=True
)

plt.title("Decision Tree for Student Performance Prediction")
plt.show()

# Example prediction
example = [[5, 80, 70]]

prediction = model.predict(example)

if prediction[0] == 1:
    print("\nPrediction: Student is likely to PASS")
else:
    print("\nPrediction: Student is likely to FAIL")