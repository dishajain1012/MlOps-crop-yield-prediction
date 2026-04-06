import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import joblib
import mlflow
import mlflow.sklearn

print("Training with MLflow started...")

def train():
    df = pd.read_csv("data/processed/processed.csv")

    X = df.drop("Production", axis=1)
    y = df["Production"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    with mlflow.start_run():

        model = RandomForestRegressor(n_estimators=50)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        r2 = r2_score(y_test, preds)

        # Log parameters & metrics
        mlflow.log_param("n_estimators", 50)
        mlflow.log_metric("r2_score", r2)

        # Save model
        joblib.dump(model, "models/trained_model.pkl")

        # Log model in MLflow
        mlflow.sklearn.log_model(model, "model")

        print("R2 Score:", r2)
        print("Model trained and logged in MLflow!")

if __name__ == "__main__":
    train()