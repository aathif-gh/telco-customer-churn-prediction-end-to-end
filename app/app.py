from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

#Load model and preprocessor once at startup

model = joblib.load("../models/churn_model.joblib")
preprocessor = joblib.load('../models/preprocessor.joblib')

@app.route('/')
def home() :
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict() :
    #Get the form data from the request 
    try:
        data = {
            'gender': request.form['gender'],
            'SeniorCitizen': int(request.form['SeniorCitizen']),
            'Partner': request.form['Partner'],
            'Dependents': request.form['Dependents'],
            'tenure': int(request.form['tenure']),
            'PhoneService': request.form['PhoneService'],
            'MultipleLines': request.form['MultipleLines'],
            'InternetService': request.form['InternetService'],
            'OnlineSecurity': request.form['OnlineSecurity'],
            'OnlineBackup': request.form['OnlineBackup'],
            'DeviceProtection': request.form['DeviceProtection'],
            'TechSupport': request.form['TechSupport'],
            'StreamingTV': request.form['StreamingTV'],
            'StreamingMovies': request.form['StreamingMovies'],
            'Contract': request.form['Contract'],
            'PaperlessBilling': request.form['PaperlessBilling'],
            'PaymentMethod': request.form['PaymentMethod'],
            'MonthlyCharges': float(request.form['MonthlyCharges']),
            'TotalCharges': float(request.form['TotalCharges'])
        }

        df = pd.DataFrame([data])

        #Preprocess and predict 
        transformed = preprocessor.transform(df)
        prediction = model.predict(transformed)[0]
        probability = model.predict_proba(transformed)[0][1]


        result = "Yes (Likely to Churn)" if prediction == 1 else "No (Unlikely to Churn)"
        confidence = round(probability * 100, 2)

        return render_template('home.html', prediction=result, confidence=confidence, probability=probability)
    
    except Exception as e:
        return f"Error: {str(e)}", 400
    
if __name__ == "__main__":
    app.run(debug=True)

