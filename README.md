# Heart Disease Risk Analysis using Machine Learning

## Project Overview

This project analyzes, predicts, and visualizes heart disease risks using machine learning. It includes data preprocessing, feature selection, dimensionality reduction, model training, evaluation, and deployment. Users can interact with the model through a Streamlit UI.

## Features

- Clean and preprocess the UCI Heart Disease dataset
- Dimensionality reduction using PCA
- Feature selection using Random Forest importance, RFE, and Chi-Square test
- Supervised learning models:

  - Logistic Regression
  - Decision Tree
  - Random Forest
  - Support Vector Machine (SVM)

- Unsupervised learning models:

  - K-Means Clustering
  - Hierarchical Clustering

- Hyperparameter optimization using GridSearchCV and RandomizedSearchCV
- Streamlit UI for real-time predictions (optional)
- Models and results saved for reproducibility

## Project Structure

```
Heart_Disease_Project/
│── data/
│   └── heart_disease_selected.csv
│── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_pca_analysis.ipynb
│   ├── 03_feature_selection.ipynb
│   ├── 04_supervised_learning.ipynb
│   ├── 05_unsupervised_learning.ipynb
│   ├── 06_hyperparameter_tuning.ipynb
│   └── 07_save_model.ipynb
│── models/
│   └── heart_disease_model_pipeline.pkl
│── ui/
│   └── app.py
│
│── results/
│   └── evaluation_metrics_optimized.txt
│── README.md
│── requirements.txt
│── .gitignore
```

## Getting Started

### Prerequisites

- Python 3.8+
- Virtual environment (recommended)

### Installation

1. Clone the repository:

```bash
git clone <YOUR_REPO_URL>
cd Heart_Disease_Project
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

### Usage

1. Open Jupyter notebooks in the `notebooks/` folder to explore and train models.
2. Run the Streamlit app:

```bash
streamlit run ui/app.py
```

3. Input your health data in the UI to get real-time heart disease predictions.

### Results

- Trained models are saved in `models/`
- Evaluation metrics are saved in `results/evaluation_metrics.txt`

### Libraries Used

- `pandas`, `numpy` – data handling
- `scikit-learn` – machine learning and preprocessing
- `matplotlib`, `seaborn` – visualization
- `joblib` – saving models
- `streamlit` – UI deployment
