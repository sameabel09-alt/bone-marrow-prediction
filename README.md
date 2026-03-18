# 🧬 Bone Marrow Transplant Success Predictor

Clinical Decision Support Tool for predicting the success of bone marrow transplants in pediatric patients.

---

## 📌 Overview

This project is a Machine Learning-powered web application designed to assist in predicting the success probability of bone marrow transplants.

The system goes beyond simple prediction by integrating:
- Patient registration
- Prediction history tracking
- Model interpretability (Explainable AI)

Built with Streamlit, it provides an intuitive interface for real-time clinical decision support.

---

## 🚀 Key Features

- 🧑 Patient registration (name-based session)
- 🔮 Real-time prediction (Success / Failure)
- 📊 Probability score visualization
- 💾 Automatic patient data storage (CSV)
- 📁 Patient history dashboard
- 🧠 Explainable AI using SHAP
- 📈 Model comparison (if available)

---

## 🛠️ Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- SHAP
- Joblib

---

## 📂 Project Structure

.
├── app/
│   └── app.py
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   ├── best_model_name.pkl
│   └── model_comparison.csv
├── src/
│   └── train_model.py
├── patients_history.csv
├── requirements.txt
└── README.md

---

## ⚙️ Installation

Clone the repository:

git clone https://github.com/your-username/your-repo.git  
cd your-repo  

Install dependencies:

pip install -r requirements.txt  

---

## ▶️ Usage

Train the model (if needed):

python -m src.train_model  

Run the application:

streamlit run app/app.py  

---

## 🧪 How It Works

1. User enters patient name  
2. Inputs clinical data via sidebar  
3. Data is scaled using a pre-trained scaler  
4. Model predicts:
   - Success / Failure  
   - Probability score  
5. Results are displayed and saved automatically  

---

## 💾 Data Storage

Patient data is automatically saved in:

patients_history.csv  

Stored information includes:
- Patient name  
- Date  
- Input features  
- Prediction result  
- Probability score  

---

## 🧠 Explainable AI

The application uses SHAP (SHapley Additive exPlanations) to:
- Identify the most important features  
- Show their impact on predictions  
- Improve model transparency  

---

## 🎯 Objectives

- Apply Machine Learning in healthcare  
- Build an interactive decision-support tool  
- Ensure interpretability of predictions  
- Simulate real-world clinical workflow  

---

## 🔮 Future Improvements

- User authentication (doctor login)  
- Database integration (instead of CSV)  
- PDF report generation  
- Cloud deployment  

---

## 👨‍💻 Author

Abel SAME  
Engineering Student — École Centrale Casablanca  

---

## ⚠️ Disclaimer

This application is for educational purposes only and must not be used for real medical decisions.

---

## 📸 Demo

Add a screenshot here:

![App Screenshot](screenshot.png)

---

## 🏷️ Tags

Machine Learning • Healthcare AI • Streamlit • Explainable AI • Data Science