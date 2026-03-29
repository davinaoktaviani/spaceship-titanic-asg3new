from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib

from src.pipeline import create_preprocessing_pipeline

RANDOM_STATE = 42

def train_model(df):

    X = df.drop(columns=['Transported','Name','Cabin','PassengerId'])
    y = df['Transported'].astype(int)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    model_pipeline = Pipeline([
        ('preprocessing', create_preprocessing_pipeline()),
        ('model', LogisticRegression(max_iter=1000))
    ])

    model_pipeline.fit(X_train, y_train)

    print("Train Accuracy:", model_pipeline.score(X_train, y_train))
    print("Validation Accuracy:", model_pipeline.score(X_val, y_val))

    joblib.dump(model_pipeline, "models/logistic_regression.pkl")

    return model_pipeline