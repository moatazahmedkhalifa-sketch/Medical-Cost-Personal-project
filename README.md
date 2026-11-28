# 🏥 Medical Cost Prediction

<p align="center">
  <img src="assets/project_overview.png" alt="Medical Cost Prediction Dashboard" width="100%">
</p>

<h3 align="center">Machine Learning Based Medical Insurance Cost Prediction</h3>

<p align="center">
  An interactive Machine Learning web application built with Python and Streamlit to predict medical insurance costs based on patient information.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-App-red?logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/Machine-Learning-orange" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Status-Completed-success" alt="Status">
</p>

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Project Preview](#-project-preview)
- [Features](#-features)
- [Machine Learning Models](#-machine-learning-models)
- [Model Evaluation](#-model-evaluation)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Installation](#-installation)
- [Running the Application](#-running-the-application)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 📌 Project Overview

Medical Cost Prediction is a Machine Learning project designed to estimate individual medical insurance charges using patient demographic and health-related information.

The project applies multiple regression algorithms, compares their performance, and provides an interactive web interface through Streamlit.

Users can enter patient information and receive an estimated medical insurance cost through the application.

### 🎯 Project Objectives

- Explore and analyze medical insurance data.
- Understand the relationships between patient features and insurance charges.
- Apply data preprocessing and feature engineering techniques.
- Train and evaluate multiple Machine Learning regression models.
- Compare model performance and identify the most suitable model.
- Build an interactive prediction application using Streamlit.

---

## 📸 Project Preview

### 🏠 1. Project Overview

The main dashboard provides an intuitive interface for navigating through the application and exploring its features.

<p align="center">
  <img src="assets/project_overview.png" alt="Project Overview Dashboard" width="100%">
</p>

---

### 📊 2. Exploratory Data Analysis (EDA)

A comprehensive exploration of the dataset, including feature distributions, statistical analysis, correlations, and relationships between patient information and medical insurance charges.

<p align="center">
  <img src="assets/eda.png" alt="Exploratory Data Analysis" width="100%">
</p>

---

### 🤖 3. Model Training & Comparison

Training and comparing multiple regression algorithms using different evaluation metrics and performance visualizations.

<p align="center">
  <img src="assets/train_compare_models.png" alt="Model Training and Comparison" width="100%">
</p>

---

### 💰 4. Medical Cost Prediction

An interactive prediction interface that allows users to enter patient information and estimate medical insurance charges.

<p align="center">
  <img src="assets/predict_charges.png" alt="Medical Cost Prediction Interface" width="100%">
</p>

---

## 🚀 Features

- Interactive Streamlit Dashboard.
- Medical Insurance Cost Prediction.
- Exploratory Data Analysis (EDA).
- Data Preprocessing Pipeline.
- Multiple Regression Models.
- Model Performance Comparison.
- Actual vs Predicted Visualization.
- Residual Analysis.
- Feature Importance Visualization.
- Interactive Data Visualizations.
- Organized and Modular Project Structure.

---

## 🤖 Machine Learning Models

The project includes several regression algorithms:

| Model | Algorithm |
|---|---|
| Multiple Linear Regression | Linear Regression |
| Decision Tree Regressor | Decision Tree |
| Random Forest Regressor | Ensemble Learning |
| XGBoost Regressor | Gradient Boosting |
| LightGBM Regressor | Gradient Boosting |

**Note:** Support Vector Regression (SVR) was removed due to its comparatively lower performance in the experiments.

---

## 📊 Model Evaluation

The models are evaluated using the following regression metrics:

| Metric | Description |
|---|---|
| R² Score | Measures how well the model explains variance |
| MAE | Mean Absolute Error |
| MSE | Mean Squared Error |
| RMSE | Root Mean Squared Error |

Additional evaluation techniques include:

- Train vs Test Score Comparison.
- Cross Validation.
- Actual vs Predicted Analysis.
- Residual Analysis.
- Overfitting and Underfitting Detection.

---

## 📁 Dataset

The project uses medical insurance data containing the following features:

| Feature | Description |
|---|---|
| Age | Patient's age |
| Sex | Patient's gender |
| BMI | Body Mass Index |
| Children | Number of dependent children |
| Smoker | Smoking status |
| Region | Residential region |
| Charges | Medical insurance cost (Target) |

**Target Variable:** `charges`

---

## 📂 Project Structure

```text
Medical-Cost-Personal-Project/
│
├── assets/
│   ├── project_overview.png
│   ├── eda.png
│   ├── train_compare_models.png
│   └── predict_charges.png
│
├── app/
│
├── data/
│
├── models/
│
├── notebooks/
│
├── src/
│
├── tests/
│
├── main.py
│
├── requirements.txt
│
└── README.md
```

---

## 🛠️ Technologies Used

### Programming Language
- Python

### Data Analysis
- Pandas
- NumPy

### Data Visualization
- Matplotlib
- Seaborn
- Plotly

### Machine Learning
- Scikit-Learn
- XGBoost
- LightGBM

### Web Application
- Streamlit

### Development Tools
- Jupyter Notebook
- Google Colab
- Visual Studio Code
- Git & GitHub

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/moatazahmedkhalifa-sketch/Medical-Cost-Personal-project.git
```

### 2. Navigate to the Project Directory

```bash
cd Medical-Cost-Personal-project
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Application

Run the following command:

```bash
streamlit run main.py
```

The application will open in your default web browser.

---

## 🔮 Future Improvements

- Advanced Hyperparameter Tuning.
- Model Explainability using SHAP.
- Prediction History.
- Export Prediction Reports.
- Deployment using Streamlit Community Cloud.
- User Authentication.

---

## 👨‍💻 Author

**Moataz Ahmed Khalifa**

Computer Science Student

**Specializing in Artificial Intelligence & Data Science**

### Areas of Interest

- Machine Learning
- Data Science
- Data Analysis
- Artificial Intelligence
- Data Engineering

---

## ⭐ Support

If you find this project useful, please consider giving it a ⭐ on GitHub!

<p align="center">
  <b>Thank you for visiting my project! 🚀</b>
</p>
