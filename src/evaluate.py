import pandas as pd
import joblib
from sklearn.metrics import r2_score

print("Evaluation started...")

def evaluate():
    df = pd.read_csv("data/processed/processed.csv")

    X = df.drop("Production", axis=1)
    y = df["Production"]

    model = joblib.load("models/trained_model.pkl")

    preds = model.predict(X)

    print("R2 Score:", r2_score(y, preds))

if __name__ == "__main__":
    evaluate()