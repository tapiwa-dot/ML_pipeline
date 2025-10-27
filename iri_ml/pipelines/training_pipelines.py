from sklearn.model_selection import train_test_split
from src.data.versioned_dataset import load_iris
from src.features.transformers import transform_features
from src.models.model_manager import train_model, evaluate_model

def run_training_pipeline():
    data = load_data()
    x_scaled, y, _ = transform_features(data)
    x_train, x_test, y_train, y_test = train_test_split(x_scaled, y, test_size=0.2, random_state=42)
    
    model = train_model(x_train, y_train)
    acc = evaluate_model(model, x_test, y_test)
    print(f"Training complete. Accuracy : {acc:.4f}")
    return acc

if __name__ == "__main__":
    run_training_pipeline()