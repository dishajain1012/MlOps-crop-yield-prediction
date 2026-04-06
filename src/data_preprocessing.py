import pandas as pd
from sklearn.preprocessing import LabelEncoder

print("Script started...")

def preprocess_data(input_path, output_path):
    print("Reading dataset...")

    df = pd.read_csv(input_path)

    print("Dataset loaded. Shape:", df.shape)

    # Drop missing values
    df = df.dropna()

    # Encode categorical columns
    le = LabelEncoder()
    for col in ["State_Name", "District_Name", "Season", "Crop"]:
        df[col] = le.fit_transform(df[col])

    # Features & target
    X = df.drop("Production", axis=1)
    y = df["Production"]

    # Save processed data
    processed_df = pd.concat([X, y], axis=1)
    processed_df.to_csv(output_path, index=False)

    print("Preprocessing done! File saved.")

if __name__ == "__main__":
    preprocess_data("data/raw/crop_data.csv", "data/processed/processed.csv")