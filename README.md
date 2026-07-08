<div align="center">

# 📉 Telecom Customer Churn Prediction

### _Predict which customers are about to leave — before they do._

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

[![GitHub stars](https://img.shields.io/github/stars/deveshkumawat258/customer-churn-prediction?style=social)](https://github.com/deveshkumawat258/customer-churn-prediction)
[![GitHub forks](https://img.shields.io/github/forks/deveshkumawat258/customer-churn-prediction?style=social)](https://github.com/deveshkumawat258/customer-churn-prediction)

<br/>

**Logistic Regression: ~80% Accuracy** &nbsp;•&nbsp; **Random Forest: ~79% Accuracy** &nbsp;•&nbsp; **SMOTE-Ready Pipeline**

---

</div>

## 🔍 Problem Statement

Customer churn is one of the most critical challenges in the telecommunications industry. Acquiring a new customer costs **5–25× more** than retaining an existing one. This project builds a **machine learning pipeline** that:

- 🎯 **Predicts** which customers are likely to churn using historical data
- 🧠 **Identifies** the key drivers behind customer attrition
- 💡 **Empowers** business teams to take proactive retention actions (discounts, plan upgrades, personalized outreach)

> [!IMPORTANT]
> Early identification of at-risk customers can reduce churn rate by **15–20%**, saving telecom companies millions in annual revenue.

---

## 🏗️ ML Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     CUSTOMER CHURN PREDICTION PIPELINE                     │
└─────────────────────────────────────────────────────────────────────────────┘

  ╔══════════════╗     ╔══════════════════╗     ╔═══════════════════════════╗
  ║  📥 INGEST   ║────▶║  🧹 CLEAN & EDA  ║────▶║  ⚙️ FEATURE ENGINEERING  ║
  ║              ║     ║                  ║     ║                           ║
  ║ telco_churn  ║     ║ Missing values   ║     ║ Label Encoding            ║
  ║ .csv         ║     ║ Type conversion  ║     ║ Feature Scaling            ║
  ║ (7,043 rows) ║     ║ EDA + Viz        ║     ║ Train/Test Split (80/20)  ║
  ╚══════════════╝     ╚══════════════════╝     ╚════════════╦══════════════╝
                                                             │
                       ╔══════════════════╗     ╔════════════▼══════════════╗
                       ║  📊 EVALUATE     ║◀────║  🤖 MODEL TRAINING       ║
                       ║                  ║     ║                           ║
                       ║ Accuracy         ║     ║ Logistic Regression       ║
                       ║ Precision/Recall ║     ║ Random Forest Classifier  ║
                       ║ Confusion Matrix ║     ║ (Optional: SMOTE)         ║
                       ╚══════════════════╝     ╚═══════════════════════════╝
```

---

## 📊 Key Findings from EDA

| # | Finding | Insight |
|:-:|---------|---------|
| 1 | 📋 **Contract Type is the #1 Churn Driver** | Month-to-Month contract customers churn at **significantly higher rates** than 1-year or 2-year contract holders |
| 2 | ⏱️ **Low Tenure = High Risk** | New customers (< 6 months) are most vulnerable to churn; loyalty stabilizes after the first year |
| 3 | 💰 **Monthly Charges Correlation** | Higher monthly charges show a slight positive correlation with churn probability |
| 4 | ⚖️ **Class Imbalance** | The dataset is imbalanced (~73% No Churn vs ~27% Churn), making SMOTE a valuable technique |

<details>
<summary>📈 <b>Click to view detailed EDA highlights</b></summary>

<br/>

- **Contract Distribution:** The majority of churned customers were on Month-to-Month plans, while long-term contracts (1-year, 2-year) show strong retention
- **Tenure Histogram:** A clear bimodal pattern — customers either leave very early or stay for 60+ months
- **Payment Method:** Customers using electronic check as payment method show higher churn rates
- **Charge Analysis:** The median monthly charge for churned customers is noticeably higher than retained customers

</details>

---

## ⚙️ Model Performance Comparison

| Metric | Logistic Regression | Random Forest |
|:------:|:-------------------:|:-------------:|
| **Accuracy** | ~80% ✅ | ~79% |
| **Precision (Churn)** | ~65% | ~63% |
| **Recall (Churn)** | ~54% | ~49% |
| **F1-Score (Churn)** | ~59% | ~55% |
| **Training Speed** | ⚡ Fast | 🐢 Moderate |

> [!NOTE]
> **Logistic Regression** outperforms Random Forest on this dataset due to its effectiveness with linearly separable features. Applying **SMOTE** (Synthetic Minority Over-sampling Technique) can significantly boost the **Recall** for the minority churn class — critical for real-world deployment where missing a churner is costly.

---

## 🛠️ Tech Stack

<div align="center">

| Category | Technology | Purpose |
|:--------:|:----------:|:-------:|
| 🐍 Language | **Python 3.9+** | Core programming language |
| 🗃️ Data Manipulation | **Pandas** · **NumPy** | DataFrames, numerical operations |
| 📊 Visualization | **Matplotlib** · **Seaborn** | Charts, heatmaps, distribution plots |
| 🤖 Machine Learning | **scikit-learn** | Models, preprocessing, evaluation |
| 📓 Environment | **Jupyter Notebook** | Interactive development & EDA |

</div>

---

## 📁 Project Structure

```
customer-churn-prediction/
│
├── 📓 01_EDA_and_Data_Cleaning.ipynb   # Exploratory Data Analysis & preprocessing
├── 📓 02_Model_Training.ipynb          # Model training, evaluation & comparison
├── 📊 telco_churn.csv                  # Raw Telco customer dataset (7,043 records)
├── 🐍 generate_notebooks.py           # Script to regenerate notebook files
├── 📋 requirements.txt                # Python dependencies
└── 📄 README.md                       # You are here!
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- pip package manager

### Installation

```bash
# 1️⃣ Clone the repository
git clone https://github.com/deveshkumawat258/customer-churn-prediction.git

# 2️⃣ Navigate to project directory
cd customer-churn-prediction

# 3️⃣ Install dependencies
pip install -r requirements.txt

# 4️⃣ Launch Jupyter Notebook
jupyter notebook
```

### Workflow

```
Step 1  →  Open 01_EDA_and_Data_Cleaning.ipynb  →  Explore & clean data
Step 2  →  Open 02_Model_Training.ipynb          →  Train & evaluate models
```

> [!TIP]
> Run the notebooks in order — the EDA notebook prepares the cleaned data consumed by the model training notebook.

---

## 🔮 Future Improvements

| Priority | Enhancement | Impact |
|:--------:|-------------|--------|
| 🔴 High | Implement **SMOTE** for class imbalance handling | Boost Recall from ~54% to ~70%+ |
| 🔴 High | Add **XGBoost / LightGBM** models | Expected accuracy improvement to ~83-85% |
| 🟡 Medium | Build **Streamlit dashboard** for real-time predictions | End-to-end deployment capability |
| 🟡 Medium | Perform **hyperparameter tuning** (GridSearchCV) | Optimize model configurations |
| 🟢 Low | Add **SHAP** explainability plots | Feature importance transparency |
| 🟢 Low | Implement **CI/CD pipeline** with GitHub Actions | Automated testing & deployment |

---

## 🤝 Contributing

Contributions are welcome! Feel free to:

1. 🍴 Fork the repository
2. 🌿 Create a feature branch (`git checkout -b feature/amazing-feature`)
3. 💾 Commit your changes (`git commit -m 'feat: add amazing feature'`)
4. 📤 Push to the branch (`git push origin feature/amazing-feature`)
5. 🔃 Open a Pull Request

---

## 👨‍💻 Author

<div align="center">

**Devesh Kumawat**

[![GitHub](https://img.shields.io/badge/GitHub-deveshkumawat258-181717?style=for-the-badge&logo=github)](https://github.com/deveshkumawat258)

*Data Science Enthusiast | Machine Learning Engineer*

</div>

---

<div align="center">

### ⭐ If this project helped you, consider giving it a star!

Made with ❤️ and Python 🐍

</div>
