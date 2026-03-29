from src.ingest import load_train_data
from src.features import feature_engineering
from src.train import train_model

def main():

    df = load_train_data("data/train.csv")

    df = feature_engineering(df)

    train_model(df)

    print("Training selesai!")

if __name__ == "__main__":
    main()