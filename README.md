# ⚡ Energy Consumption Prediction Dashboard

This project is a Machine Learning–based web application built using Streamlit that predicts energy consumption (kWh) for a house or building based on environmental and usage parameters.

The prediction is generated using a Random Forest Regressor trained on historical energy consumption data.

---

## 🚀 Features

- Interactive Streamlit dashboard  
- User-friendly sidebar inputs  
- Real-time energy consumption prediction  
- Scaled input handling using saved scalers  
- Model deployment using Pickle  
- Lightweight and deployment-ready application  

---

## 🧠 Machine Learning Model

- Algorithm: Random Forest Regressor  
- Target Variable: Energy Consumption (kWh)  
- Evaluation Metric: RMSE = 0.1161  
- Preprocessing:
  - One-hot encoding for categorical features  
  - MinMax scaling for numerical features  

---

## 📥 Input Parameters

- Temperature (°C)  
- Humidity (%)  
- Square Footage  
- Occupancy  
- Renewable Energy (kW)  
- HVAC Usage (On / Off)  
- Lighting Usage (On / Off)  
- Day of Week  
- Holiday (Yes / No)  

---

## 📤 Output

- Predicted Energy Consumption (kWh)  
- Visual progress indicator for easy interpretation  

---

## 🗂️ Project Structure

Energy-Consumption-Prediction/
│
├── EnergyConsmption.py # Streamlit application
├── model_rf.pkl # Trained ML model
├── scaler_X.pkl # Feature scaler
├── scaler_y.pkl # Target scaler
├── requirements.txt # Project dependencies
└── README.md # Project documentation


---

## ⚙️ Installation & Run

### 1️⃣ Clone the repository
```bash
git clone <repository-link>
cd Energy-Consumption-Prediction
pip install -r requirements.txt
streamlit run EnergyConsmption.py
