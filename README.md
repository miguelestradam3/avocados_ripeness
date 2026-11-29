# Avocado Ripeness Classification

A machine learning project by **Miguel Estrada** that classifies avocado ripeness into five stages using physical, optical, and acoustic measurements with a scikit-learn preprocessing and multiclass Logistic Regression pipeline.

---

## Overview

The notebook (`main.ipynb`) walks step by step through exploratory data analysis, leak-free feature preprocessing, multiclass classification, feature importance analysis, and model evaluation on `avocado_ripeness_dataset.csv`.

---

## Dataset

`avocado_ripeness_dataset.csv` contains **250 observations** across **9 columns** with **0 missing values** and **0 duplicate rows**.

### Input Features (8)

| Feature | Type | Description |
| :--- | :--- | :--- |
| `firmness` | Numerical | Avocado firmness measurement (`10.3` – `98.8`) |
| `hue` | Numerical | Color hue value (`1` – `329`) |
| `saturation` | Numerical | Color saturation (`30` – `99`) |
| `brightness` | Numerical | Surface brightness |
| `color_category` | Categorical | Skin color (`black`, `purple`, `green`, `dark green`) |
| `sound_db` | Numerical | Acoustic response in decibels (`30` – `79`) |
| `weight_g` | Numerical | Weight in grams (`152` – `299`) |
| `size_cm3` | Numerical | Volume in cubic centimeters (`100` – `299`) |

### Target Variable (`ripeness`)

Balanced across **5 classes** (50 samples per class):

- `hard`
- `pre-conditioned`
- `breaking`
- `firm-ripe`
- `ripe`

---

## Project Structure

```text
avocados/
├── avocado_ripeness_dataset.csv   # Tabular dataset (250 rows, 9 columns)
├── main.ipynb                     # Documented EDA, modeling, and evaluation notebook
├── requirements.txt               # Python package dependencies
├── LICENSE                        # MIT License
└── README.md                      # Project documentation
```

---

## Methodology

1. **Exploratory Data Analysis (EDA)**
   - Inspects missing values, duplicate rows, `color_category` counts, and `ripeness` class balance.
   - Visualizes `brightness` distribution and relationships (`weight_g` vs. `size_cm3` and `weight_g` vs. `brightness`).
2. **Preprocessing & Train/Test Split**
   - Encodes the `ripeness` target labels with `LabelEncoder`.
   - Performs a stratified 75/25 split (`random_state=42`, `stratify=Y_encoded`) producing 187 training and 63 test samples.
   - Uses a `ColumnTransformer` inside a scikit-learn `Pipeline` (fit on training data only to prevent data leakage):
     - `StandardScaler` on all 7 numerical features
     - `OneHotEncoder(handle_unknown='ignore')` on `color_category`
3. **Model Training**
   - Fits a multiclass `LogisticRegression(fit_intercept=True, max_iter=1000, random_state=42)` model.
4. **Model Interpretation**
   - Computes test-set **Permutation Importance** (30 repeats, multiclass one-vs-rest macro ROC-AUC).
   - Extracts and plots a heatmap of the learned **multiclass coefficients** across all 5 ripeness stages.
5. **Evaluation**
   - Evaluates predictions on the held-out test set using `classification_report`, `confusion_matrix`, `accuracy_score`, and `log_loss`.

---

## Results

On the held-out stratified test set (63 samples):

- **Accuracy:** `0.9683` (96.83%)
- **Log Loss:** `0.1213`
- **Macro / Weighted F1-Score:** `0.97`
- **Top Features (Permutation Importance):** `sound_db`, `hue`, `firmness`, and `color_category`

---

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Dependencies listed in `requirements.txt`:

- `pandas`
- `numpy`
- `seaborn`
- `matplotlib`
- `scikit-learn`

### 2. Run the notebook

Open `main.ipynb` in Jupyter Notebook, JupyterLab, or VS Code and run all cells sequentially, or execute it from the command line:

```bash
python -m nbconvert --to notebook --execute --inplace main.ipynb
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
