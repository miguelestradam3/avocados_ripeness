# 🥑 Avocado Ripeness Classification using Machine Learning

This project demonstrates how to build a machine learning model that predicts the **ripeness stage of an avocado** based on its physical characteristics. The notebook follows a complete machine learning workflow, including data exploration, preprocessing, feature encoding, model training, and evaluation.

---

## 📌 Features

- Exploratory Data Analysis (EDA)
- Data visualization with Seaborn and Matplotlib
- Target encoding with `LabelEncoder` and categorical encoding with `OneHotEncoder`
- Feature scaling with `StandardScaler` inside a `ColumnTransformer` + `Pipeline`
- Stratified Train/Test split
- Multiclass Logistic Regression classifier
- Permutation feature importance and multiclass coefficient analysis
- Confusion matrix, classification report, accuracy, and log loss

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Seaborn
- Matplotlib
- Scikit-learn
- Jupyter Notebook

---

## 📚 Libraries

```python
pandas
numpy
seaborn
matplotlib
scikit-learn
```

---

## 📂 Project Structure

```
avocado-ripeness-classification/
│
├── avocado_ripeness_dataset.csv
├── main.ipynb
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

The project uses an **Avocado Ripeness Dataset** containing several characteristics of avocados used to predict their ripeness category.

Example features include:

- Size
- Weight
- Firmness
- Color Category
- Other physical measurements

The target variable represents the avocado's ripeness stage.

---

## ⚙️ Machine Learning Workflow

The notebook performs the following steps:

- Load the dataset
- Explore and visualize the data
- Encode target labels (`ripeness`) using `LabelEncoder`
- Split the dataset into stratified training and testing sets
- Standardize numerical features (`StandardScaler`) and one-hot encode `color_category` (`OneHotEncoder`) inside a `Pipeline`
- Train a multiclass **Logistic Regression** model
- Generate predictions and predicted probabilities
- Inspect permutation feature importance and per-class coefficients
- Evaluate model performance

---

## 📈 Model Evaluation

The trained model is evaluated using:

- Accuracy Score
- Log Loss
- Confusion Matrix
- Classification Report
- Permutation Feature Importance (Multiclass ROC-AUC)

---

## 🚀 Getting Started

### Install dependencies

Install them manually:

```bash
pip install pandas numpy seaborn matplotlib scikit-learn
```

---

## ▶️ Running the Project

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```
main.ipynb
```

Run the notebook cells sequentially to reproduce the complete machine learning workflow.

---

## 🎯 Learning Objectives

This project demonstrates how to:

- Explore tabular datasets
- Visualize feature relationships
- Encode target labels and nominal categorical features properly (`LabelEncoder` + `OneHotEncoder`)
- Prevent data leakage by combining `StandardScaler` and `OneHotEncoder` in a `ColumnTransformer` + `Pipeline`
- Train a multiclass Logistic Regression classifier
- Evaluate classification performance using appropriate classification metrics

---

## 🔮 Future Improvements

- Compare additional classification models (Random Forest, SVM, XGBoost)
- Perform hyperparameter tuning
- Add feature importance analysis
- Implement cross-validation
- Build an interactive prediction app with Streamlit

