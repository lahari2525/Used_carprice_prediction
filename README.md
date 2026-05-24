#  Used Car Price Prediction

A Machine Learning web application that predicts the selling price of a used car based on vehicle details such as fuel type, transmission, ownership history, and kilometers driven.

Built using **Python, Scikit-Learn, Pandas, and Streamlit**.

---

##  Project Overview

Buying or selling a used car often involves estimating a fair market price. This project uses Machine Learning to predict the expected selling price of a used car based on historical vehicle data.

The application provides a simple and interactive web interface where users can enter car details and instantly receive a predicted price.

---

##  Features

- Predicts used car selling price in real-time
- Interactive Streamlit web interface
- Feature engineering using car age
- Data preprocessing and label encoding
- Machine Learning regression model
- Clean and user-friendly UI

---

##  Tech Stack

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-Learn**
- **Streamlit**
- **Joblib**

---

##  Project Structure

```text
Used_carprice_prediction/
│
├── app.py                 # Streamlit application
├── preprocess.py          # Data preprocessing pipeline
├── train.py               # Model training script
├── model.pkl              # Trained ML model
├── encoders.pkl           # Saved label encoders
├── requirements.txt       # Project dependencies
├── dataset.csv            # Dataset
└── README.md
```

---

##  Machine Learning Workflow

### 1. Data Collection

The dataset contains information about used cars, including:

- Year
- Kilometers Driven
- Fuel Type
- Seller Type
- Transmission
- Owner History
- Selling Price

### 2. Data Preprocessing

- Missing value handling
- Feature engineering
- Conversion of manufacturing year into car age
- Label encoding of categorical features


### 3. Model Training

The processed data is used to train a regression model that learns relationships between car attributes and selling price.

### 4. Model Deployment

The trained model is deployed using Streamlit, allowing users to make predictions through a web browser.

---


##  Input Features

| Feature | Description |
|----------|------------|
| KM Driven | Total distance traveled by the car |
| Fuel Type | Petrol, Diesel, CNG, LPG |
| Seller Type | Dealer or Individual |
| Transmission | Manual or Automatic |
| Owner | Ownership history |
| Car Age | Age of the vehicle |

---


## 🧠 Learning Outcomes

Through this project, I gained hands-on experience in:

- Data preprocessing
- Feature engineering
- Label encoding
- Regression modeling
- Model serialization using Joblib
- Building web applications with Streamlit
- End-to-end Machine Learning deployment

---

## 🔮 Future Improvements

- Advanced regression models
- Model explainability using SHAP
- Cloud deployment
- Support for additional vehicle features


---




