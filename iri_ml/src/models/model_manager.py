import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from pathlib import Path

def train_model (x_train, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    Path("models/").mkdir(exist_ok=True)
    joblib.dump(model, "models/iris_model.pkl")
    return model

def evaluate_model(model, x_test, y_test):
    preds = model.predict(x_test)
    return accuracy_score(y_test, preds)

def load_model():
    return joblib.load("models/iris_model.pkl")