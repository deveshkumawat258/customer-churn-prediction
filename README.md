<h1 align="center">📉 Telecom Customer Churn Prediction</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=for-the-badge&logo=Python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/pandas-150458.svg?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/Jupyter-F37626.svg?style=for-the-badge&logo=Jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge" alt="MIT License" />
</p>

<p align="center">
  An end-to-end Machine Learning pipeline to predict telecommunication customer churn, featuring extensive Exploratory Data Analysis (EDA) and model evaluation.
</p>

---

## 📌 The Problem

Customer churn is a critical issue for telecommunication companies. Retaining an existing customer is significantly cheaper than acquiring a new one. This project leverages **Machine Learning** to predict which customers are at high risk of leaving, enabling companies to take proactive retention measures (like offering targeted discounts).

---

## 🎯 Objectives
* Conduct robust **Exploratory Data Analysis (EDA)** to uncover the underlying reasons for customer attrition.
* Build and compare classification models to predict churn with high accuracy.
* Identify key features driving customer decisions.

---

## 🧠 Key Findings from EDA

1. **Contract Type is Crucial:** Customers on **Month-to-Month contracts** exhibit a dramatically higher churn rate compared to those locked into 1-year or 2-year contracts.
2. **The Tenure Effect:** New customers (low tenure) are highly vulnerable to churning. Customer loyalty solidifies after the first few months.
3. **Pricing Sensitivity:** Higher monthly charges show a slight but noticeable positive correlation with increased churn rates.

---

## ⚙️ Model Performance & Architecture

```text
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│                 │    │                 │    │                 │
│  Raw Telco CSV  │───▶│  Data Cleaning  │───▶│   Feature Eng   │
│                 │    │      & EDA      │    │    & Scaling    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                       │
┌─────────────────┐    ┌─────────────────┐             ▼
│                 │    │                 │    ┌─────────────────┐
│   Predictions   │◀───│ Model Selection │◀───│                 │
│  & Insights     │    │  & Evaluation   │    │  Train Models   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

We evaluated multiple classification models on the processed dataset.

| Model | Accuracy | Notes |
| :--- | :---: | :--- |
| **Logistic Regression** | **~80%** | Excellent baseline, highly interpretable |
| **Random Forest** | **~79%** | Handles non-linear relationships well |

> **💡 Future Improvement (SMOTE):** Since churn datasets are inherently imbalanced (more people stay than leave), applying techniques like **SMOTE** (Synthetic Minority Over-sampling Technique) can significantly improve the *Recall* score for the minority churn class.

---

## 🛠️ Tech Stack

| Category | Tools |
| :--- | :--- |
| **Language** | Python |
| **Data Manipulation** | Pandas, NumPy |
| **Data Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | Scikit-Learn (Logistic Regression, Random Forest) |
| **Environment** | Jupyter Notebook |

---

## 📁 Repository Structure

```text
customer-churn-prediction/
├── telco_churn.csv                # Raw dataset
├── 01_EDA_and_Data_Cleaning.ipynb # Data exploration, cleaning, and visualizations
├── 02_Model_Training.ipynb        # Feature engineering, scaling, and ML models
├── generate_notebooks.py          # Script to generate notebooks
├── requirements.txt               # Dependencies
└── README.md                      # Project documentation
```

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/deveshkumawat258/customer-churn-prediction.git
   cd customer-churn-prediction
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook
   ```

4. **Explore:** Open `01_EDA_and_Data_Cleaning.ipynb` and `02_Model_Training.ipynb` to view the analysis and training process.

---

## 👨‍💻 Author

**Devesh Kumawat**  
Aspiring Data Scientist | ML Enthusiast  
[GitHub Profile](https://github.com/deveshkumawat258)

<p align="center">
  <i>If you found this project insightful, consider giving it a ⭐!</i>
</p>
