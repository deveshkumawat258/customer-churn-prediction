# Telecom Customer Churn Prediction 📉

## 📌 Project Overview
Customer churn is a major problem for telecommunication companies. Retaining an existing customer is far less expensive than acquiring a new one. This project aims to predict which customers are likely to leave the service (churn) using Machine Learning. By identifying these customers early, companies can take proactive measures (like offering discounts or better plans) to retain them.

## 🎯 Objective
* Build a classification model to predict customer churn.
* Perform Exploratory Data Analysis (EDA) to find out **why** customers are leaving.
* Evaluate models like Logistic Regression and Random Forest to find the best predictor.

## 🛠️ Tech Stack & Tools
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn
* **Machine Learning:** Scikit-Learn (Logistic Regression, Random Forest)

## 📁 Repository Structure
* `/data` : Contains the raw Telco customer dataset and cleaned data.
* `/notebooks` : 
  * `01_EDA_and_Data_Cleaning.ipynb` - Data exploration, handling missing values, and visualizations.
  * `02_Model_Training.ipynb` - Feature engineering, scaling, and training classification models.
* `requirements.txt` - Python dependencies needed to run the notebooks.

## 📊 Key Findings from EDA
1. **Contract Type Matters:** Customers with Month-to-Month contracts are much more likely to churn compared to those with 1-year or 2-year contracts.
2. **Tenure:** New customers (low tenure) have a higher churn rate. Once customers stay for a few months, they become loyal.
3. **Monthly Charges:** Higher monthly charges slightly correlate with higher churn.

## ⚙️ Model Performance
We evaluated multiple models. **Random Forest** and **Logistic Regression** both performed well. 
* **Logistic Regression Accuracy:** ~80%
* **Random Forest Accuracy:** ~79%
* *(Note: Handling class imbalance with techniques like SMOTE can further improve the Recall score for the minority Churn class).*

## 🚀 How to Run Locally
1. Clone this repository: `git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git`
2. Navigate to the project folder: `cd customer-churn-prediction`
3. Install dependencies: `pip install -r requirements.txt`
4. Launch Jupyter Notebook: `jupyter notebook`
5. Open the files in the `notebooks/` folder.

---
*If you liked this project, please consider giving it a ⭐!*
