import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)
# Load dataset
data = pd.read_csv("diabetes.csv")
data = data.apply(pd.to_numeric, errors="coerce")
data = data.dropna(subset=["Outcome"])

# Display first five records
print(data.head())

# Dataset information
print(data.info())

# Check missing values
print(data.isnull().sum())
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

data[zero_columns] = data[zero_columns].replace(0, np.nan)
X = data.drop("Outcome", axis=1)

y = data["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)

X_test = imputer.transform(X_test)
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)
model = MLPClassifier(

    hidden_layer_sizes=(16, 8),

    activation='relu',

    solver='adam',

    learning_rate_init=0.001,

    max_iter=1000,

    early_stopping=True,

    random_state=42
)
model.fit(X_train, y_train)
# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# Classification report
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d')

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("Diabetes Prediction Confusion Matrix")

plt.show()

# ROC-AUC
y_probability = model.predict_proba(X_test)[:, 1]

print("ROC-AUC:", roc_auc_score(y_test, y_probability))
print("\nEnter Patient Details")

pregnancies = float(input("Pregnancies: "))
glucose = float(input("Glucose: "))
bp = float(input("Blood Pressure: "))
skin = float(input("Skin Thickness: "))
insulin = float(input("Insulin: "))
bmi = float(input("BMI: "))
pedigree = float(input("Diabetes Pedigree Function: "))
age = float(input("Age: "))

# Prepare input
new_data = pd.DataFrame(
    [[pregnancies, glucose, bp, skin, insulin, bmi, pedigree, age]],
    columns=X.columns
)

# Handle zero values as missing
new_data[zero_columns] = new_data[zero_columns].replace(0, np.nan)

# Preprocess
new_data = imputer.transform(new_data)

new_data = scaler.transform(new_data)

# Prediction
prediction = model.predict(new_data)

probability = model.predict_proba(new_data)[0][1]

print("\nPrediction Probability:", round(probability * 100, 2), "%")

if prediction[0] == 1:
    print("Model prediction: Diabetes-positive class")
else:
    print("Model prediction: Diabetes-negative class")