import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

def evaluate_model():

    # Load dataset
    df = pd.read_csv("data/bone_marrow.csv")

    # Load artifacts
    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    feature_names = joblib.load("models/feature_names.pkl")
    target = joblib.load("models/target_col.pkl")

    # Split features and target
    X = df[feature_names]
    y = df[target]

    # transformer les colonnes texte en nombres
    X = pd.get_dummies(X)

    # s'assurer que les colonnes correspondent au modèle
    X = X.reindex(columns=feature_names, fill_value=0)

    # scaling
    X_scaled = scaler.transform(X)
    # Predictions
    y_pred = model.predict(X_scaled)
    y_prob = model.predict_proba(X_scaled)[:, 1]

    # Metrics
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred)
    recall = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    roc_auc = roc_auc_score(y, y_prob)

    # Display results
    print("Model Evaluation Results")
    print("------------------------")
    print(f"Accuracy  : {accuracy:.3f}")
    print(f"Precision : {precision:.3f}")
    print(f"Recall    : {recall:.3f}")
    print(f"F1 Score  : {f1:.3f}")
    print(f"ROC-AUC   : {roc_auc:.3f}")


if __name__ == "__main__":
    evaluate_model()