import json
import os

os.makedirs('notebooks', exist_ok=True)

def create_notebook(filename, cells):
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    with open(filename, 'w') as f:
        json.dump(notebook, f, indent=1)

# EDA Notebook
eda_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 1. Exploratory Data Analysis (EDA) & Data Cleaning\n",
            "In this notebook, we will load the Telco Customer Churn dataset, explore the features, and perform basic data cleaning."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import pandas as pd\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "# Set visualization style\n",
            "sns.set_theme(style=\"darkgrid\")\n",
            "plt.rcParams['figure.figsize'] = (10, 6)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Load the dataset\n",
            "df = pd.read_csv('../data/telco_churn.csv')\n",
            "df.head()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Data Cleaning\n",
            "The `TotalCharges` column is imported as an object (string) because it contains blank spaces for new customers. We need to convert it to numeric and handle missing values."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Convert TotalCharges to numeric, replacing errors with NaN\n",
            "df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')\n",
            "\n",
            "# Fill missing values with 0 (since tenure is 0 for these customers)\n",
            "df['TotalCharges'] = df['TotalCharges'].fillna(0)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Exploratory Data Analysis (EDA)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Churn Distribution\n",
            "sns.countplot(data=df, x='Churn', palette='pastel')\n",
            "plt.title('Customer Churn Distribution')\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Churn vs Contract Type\n",
            "sns.countplot(data=df, x='Contract', hue='Churn', palette='pastel')\n",
            "plt.title('Churn by Contract Type')\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Monthly Charges Distribution by Churn\n",
            "sns.kdeplot(data=df, x='MonthlyCharges', hue='Churn', fill=True, palette='pastel')\n",
            "plt.title('Monthly Charges Distribution by Churn')\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Save the cleaned data for modeling\n",
            "df.to_csv('../data/telco_churn_cleaned.csv', index=False)\n",
            "print('Cleaned data saved successfully!')"
        ]
    }
]

create_notebook('notebooks/01_EDA_and_Data_Cleaning.ipynb', eda_cells)

# Model Training Notebook
model_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 2. Model Training & Evaluation\n",
            "In this notebook, we will preprocess the categorical features, split the data, and train Machine Learning models to predict customer churn."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import pandas as pd\n",
            "from sklearn.model_selection import train_test_split\n",
            "from sklearn.preprocessing import LabelEncoder, StandardScaler\n",
            "from sklearn.ensemble import RandomForestClassifier\n",
            "from sklearn.linear_model import LogisticRegression\n",
            "from sklearn.metrics import classification_report, confusion_matrix\n",
            "import seaborn as sns\n",
            "import matplotlib.pyplot as plt"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "df = pd.read_csv('../data/telco_churn_cleaned.csv')\n",
            "df.drop('customerID', axis=1, inplace=True) # Drop ID column\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Feature Engineering & Encoding"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Convert binary categorical variables using LabelEncoder\n",
            "le = LabelEncoder()\n",
            "for col in ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']:\n",
            "    df[col] = le.fit_transform(df[col])\n",
            "\n",
            "# Convert multi-class variables using One-Hot Encoding (get_dummies)\n",
            "df = pd.get_dummies(df, drop_first=True)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "X = df.drop('Churn', axis=1)\n",
            "y = df['Churn']\n",
            "\n",
            "# Split data into 80% train and 20% test\n",
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
            "\n",
            "# Scale numerical features\n",
            "scaler = StandardScaler()\n",
            "X_train[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.fit_transform(X_train[['tenure', 'MonthlyCharges', 'TotalCharges']])\n",
            "X_test[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.transform(X_test[['tenure', 'MonthlyCharges', 'TotalCharges']])"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Model 1: Logistic Regression"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "lr_model = LogisticRegression(max_iter=1000)\n",
            "lr_model.fit(X_train, y_train)\n",
            "lr_preds = lr_model.predict(X_test)\n",
            "\n",
            "print(\"Logistic Regression Report:\\n\")\n",
            "print(classification_report(y_test, lr_preds))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Model 2: Random Forest Classifier"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "rf_model = RandomForestClassifier(n_estimators=100, random_state=42)\n",
            "rf_model.fit(X_train, y_train)\n",
            "rf_preds = rf_model.predict(X_test)\n",
            "\n",
            "print(\"Random Forest Report:\\n\")\n",
            "print(classification_report(y_test, rf_preds))"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Feature Importance from Random Forest\n",
            "importances = rf_model.feature_importances_\n",
            "indices = np.argsort(importances)[::-1][:10] # Top 10 features\n",
            "\n",
            "plt.figure(figsize=(10,6))\n",
            "sns.barplot(x=importances[indices], y=X.columns[indices], palette='viridis')\n",
            "plt.title('Top 10 Feature Importances (Random Forest)')\n",
            "plt.show()"
        ]
    }
]

create_notebook('notebooks/02_Model_Training.ipynb', model_cells)

print("Notebooks generated successfully!")
