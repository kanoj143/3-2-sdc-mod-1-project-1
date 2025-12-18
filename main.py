from src.train import train_and_select_model
from src.evaluate import evaluate_classifier

def main():
    best_model, data_splits, best_params, best_score = train_and_select_model()
    X_train, X_test, y_train, y_test = data_splits

    metrics = evaluate_classifier(best_model, X_test, y_test)

    print("Best hyperparameters:", best_params)
    print("Best CV ROC-AUC:", best_score)
    print("Test metrics:")
    for k, v in metrics.items():
        if k not in ["confusion_matrix", "classification_report"]:
            print(f"  {k}: {v}")
    print("Confusion matrix:")
    print(metrics["confusion_matrix"])
    print("Classification report:")
    print(metrics["classification_report"])

if __name__ == "__main__":
    main()
