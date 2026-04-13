import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from src.data.preprocess import load_and_preprocess
import os

X_train, X_test, y_train, y_test, preprocessor = load_and_preprocess()

model = RandomForestClassifier(
    n_estimators = 200,
    random_state=42,
    max_depth = 10,
    class_weight = 'balanced'
)

model.fit(X_train, y_train)

#Evaluation
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n=== Model Performance ===")
print(classification_report(y_test, y_pred))
print(f"Roc Auc Score : {roc_auc_score(y_test, y_prob):.4f}")

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/churn_model.joblib")

print("Model training and saving successful")
