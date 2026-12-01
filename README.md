# diabetes-risk-prediction-neural-network
Repositories contain a project's files and version history. Have a project elsewhere? Import a repository. Required fields are marked with an asterisk (*).
# 🧠 Diabetes Risk Prediction Using Neural Networks

## 📌 Project Overview

This project focuses on building a basic Artificial Neural Network (ANN) to predict diabetes-positive or diabetes-negative classes using medical data.

While learning Neural Networks and Machine Learning, I wanted to apply my theoretical knowledge to a practical project.

I developed this project to understand how a Neural Network processes input data, learns patterns, adjusts weights and biases, and makes predictions.

The project uses the Pima Indians Diabetes Dataset (or a small illustrative dataset for initial practice) containing medical attributes such as glucose level, blood pressure, BMI, insulin, age, and other health-related measurements.

**Note:** This is an educational machine learning project, not a clinically validated diagnostic tool.

---

## 🎯 Project Objectives

- Understand the fundamentals of Artificial Neural Networks.
- Apply Neural Network concepts using Python.
- Learn how to clean and preprocess medical datasets.
- Train a Neural Network using real-world-style numerical data.
- Understand forward propagation and backpropagation.
- Evaluate model performance using machine learning metrics.
- Generate predictions using new patient inputs.

---

## 🧠 What I Learned About Neural Networks

Before implementing this project, I studied the following concepts:

### 1. Artificial Neural Network (ANN)

A Neural Network is a Machine Learning model inspired by the human brain.

It consists of interconnected artificial neurons that process information and learn patterns from data.

### 2. Neural Network Architecture

A basic Neural Network consists of three main layers:

- **Input Layer:** Receives input features.
- **Hidden Layer:** Learns patterns and relationships from input data.
- **Output Layer:** Produces the final prediction.

### 3. Neurons

A neuron is the basic computational unit of a Neural Network. It receives inputs, performs mathematical calculations, applies an activation function, and produces an output.

### 4. Weights and Biases

- **Weights:** Determine the influence of input features on a neuron's calculation.
- **Bias:** An additional learnable parameter that helps the network adjust its output.

The Neural Network learns suitable weights and biases during training.

### 5. Activation Functions

Activation functions introduce non-linearity into Neural Networks, allowing them to learn complex patterns.

This project uses the ReLU activation function.

Formula:

`ReLU(x) = max(0, x)`

### 6. Forward Propagation

Forward propagation is the process of passing input data through the network to generate predictions.

### 7. Backpropagation

Backpropagation calculates gradients based on prediction errors and helps update the network's weights and biases.

### 8. Gradient Descent and Optimization

Optimization algorithms use gradients to adjust model parameters and reduce prediction errors.

---

## 📊 Dataset Information

The project uses medical features to predict diabetes classification.

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Glucose concentration |
| BloodPressure | Diastolic blood pressure |
| SkinThickness | Skin fold thickness |
| Insulin | Insulin level |
| BMI | Body Mass Index |
| DiabetesPedigreeFunction | Family-history-related indicator |
| Age | Patient's age |
| Outcome | Target variable |

**Target Variable:**

- `0` – Diabetes-negative class
- `1` – Diabetes-positive class

---

## ⚙️ Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical calculations |
| Pandas | Dataset loading and manipulation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning and Neural Network implementation |

---

## 🔄 How the Project Works

The project follows these steps:

### Step 1: Dataset Loading

The dataset is loaded using Pandas.

```python
data = pd.read_csv("diabetes.csv")
```

### Step 2: Data Understanding

The dataset is explored using:

- `data.head()`
- `data.info()`
- `data.isnull().sum()`

### Step 3: Data Preprocessing

- Identify invalid zero values.
- Handle missing values using median imputation.
- Separate input features and target labels.
- Split the dataset into training and testing sets.
- Apply StandardScaler for feature scaling.

### Step 4: Neural Network Creation

A Multi-Layer Perceptron (MLP) is created using Scikit-learn.

```python
model = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    activation='relu',
    solver='adam',
    max_iter=1000,
    random_state=42
)
```

The network contains:
- 8 input features.
- First hidden layer with 16 neurons.
- Second hidden layer with 8 neurons.
- Output layer for binary classification.

### Step 5: Model Training

The Neural Network learns patterns from training data.

```python
model.fit(X_train, y_train)
```

During training, the model adjusts weights and biases to reduce prediction errors.

### Step 6: Model Evaluation

The trained model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC

### Step 7: Prediction

New patient information is provided to the trained model.

The model processes the input and predicts the diabetes classification.

---

## 📁 Project Structure

```text
Diabetes-Risk-Prediction/
│
├── diabetes.csv
│
├── main.py
│
├── library_practice.py
│
├── requirements.txt
│
├── README.md
│
└── screenshots/
```

---

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Diabetes-Risk-Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Program

```bash
python main.py
```

---

## 📚 Key Learnings

Through this project, I gained practical experience in:

- Understanding Artificial Neural Network architecture.
- Working with neurons, weights, and biases.
- Understanding activation functions.
- Learning forward propagation and backpropagation.
- Performing data cleaning and preprocessing.
- Training a basic Neural Network using Scikit-learn.
- Evaluating Machine Learning models.
- Making predictions using new input data.

---

## 🔮 Future Improvements

- Build an interactive dashboard using Streamlit.
- Improve model performance using hyperparameter tuning.
- Compare Neural Networks with Random Forest and Decision Tree models.
- Add more visualizations.
- Improve the dataset and validate the model on independent data.

---

## ⚠️ Disclaimer

This project is developed for educational purposes to understand Neural Networks and Machine Learning.

It is not intended for medical diagnosis, treatment decisions, or clinical use. Model predictions are not a substitute for professional medical evaluation.

---

## 👨‍💻 Author

**Likhith R **

Information Science and Engineering Student

Interested in Artificial Intelligence, Machine Learning, and Python Development.

---

⭐ If you find this project interesting, feel free to explore the repository!
