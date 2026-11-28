# 🏥 Medical Cost Prediction

A Machine Learning web application built with **Streamlit** to predict medical insurance costs based on patient information.

---

## 📌 Project Overview

This project predicts medical insurance charges using multiple Machine Learning regression models and compares their performance through interactive visualizations.

The application allows users to enter patient information and receive predicted medical costs instantly.

---

# 📸 Project Preview

## 🏠 Project Overview

The application's home page provides an intuitive interface for navigating through the project and exploring its features.

![Project Overview](assets/project_overview.png.png)

---

## 📊 Exploratory Data Analysis (EDA)

Comprehensive data analysis and visualizations used to understand the relationships between features and medical insurance charges.

![EDA](assets/eda.png.png)

---

## 🤖 Model Training & Comparison

Comparison of multiple Machine Learning regression models based on evaluation metrics and performance visualizations.

![Model Training & Comparison](assets/train_compare_models.png.png)

---

## 💰 Medical Cost Prediction

Predict medical insurance charges by entering patient information through an interactive Streamlit interface.

![Predict Charges](assets/predict_charges.png.png)

---

## 🚀 Features

- Interactive Streamlit Dashboard
- Predict medical insurance charges
- Compare multiple Machine Learning models
- Beautiful charts and visualizations
- Clean and organized UI
- Responsive design
- Feature importance visualization
- Model performance comparison

---

## 🤖 Machine Learning Models

The project currently includes:

- Multiple Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor ✅
- LightGBM Regressor ✅

> **SVR has been removed** due to lower performance compared to the other models.

---

## 📊 Model Evaluation

The models are evaluated using:

- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

Training and testing performance are compared using clear visualizations.

---

## 📁 Project Structure

```text
Medical Cost Personal Project/
│
├── assets/
│   ├── project_overview.png
│   ├── eda.png
│   ├── train_compare_models.png
│   └── predict_charges.png
│
├── app/
├── data/
├── models/
├── notebooks/
├── src/
├── tests/
├── main.py
├── requirements.txt
└── README.md
```

---

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Plotly
- XGBoost
- LightGBM

---

## 📈 Dataset Features

The model uses the following input features:

- Age
- Sex
- BMI
- Children
- Smoker
- Region

**Target:**

- Medical Insurance Charges

---

## 🎯 Recent Updates

### ✅ Version 2.0

- Added **LightGBM Regressor**
- Added **XGBoost Regressor**
- Removed **Support Vector Regression (SVR)**
- Improved project organization
- Improved code readability
- Enhanced model comparison charts
- Enhanced prediction results page
- Better UI styling
- Cleaner project architecture

---

## ▶️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Medical-Cost-Prediction.git
```

Go to the project directory

```bash
cd Medical-Cost-Prediction
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment

**Windows**

```bash
.venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run main.py
```

---

## 📌 Future Improvements

- Hyperparameter tuning
- Model explainability (SHAP)
- Save prediction history
- Export prediction reports
- Deploy using Streamlit Community Cloud
- Add user authentication

---

## 👨‍💻 Author

**Moataz Ahmed Khalifa**

Computer Science Student

Specializing in Artificial Intelligence & Data Science

Interested in:

- Machine Learning
- Data Science
- Data Analysis
- AI Engineering

---

## ⭐ Support

If you found this project useful, please consider giving it a ⭐ on GitHub!
