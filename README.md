# 🏥 Medical Cost Prediction

A Machine Learning web application built with **Streamlit** to predict medical insurance costs based on patient information.

---

## 📌 Project Overview

This project predicts medical insurance charges using multiple Machine Learning regression models and compares their performance through interactive visualizations.

The application allows users to enter patient information and receive predicted medical costs instantly.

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

```
Medical Cost Personal Project/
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

Target:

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

Go to project directory

```bash
cd Medical-Cost-Prediction
```

Create virtual environment

```bash
python -m venv .venv
```

Activate environment

Windows

```bash
.venv\Scripts\activate
```

Install requirements

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run main.py
```

---

## 📷 Application Preview

You can add screenshots here after uploading them.

---

## 📌 Future Improvements

- Hyperparameter tuning
- Model explainability (SHAP)
- Save prediction history
- Export prediction reports
- Deploy online using Streamlit Cloud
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

## ⭐ If you like this project

Give it a ⭐ on GitHub!
