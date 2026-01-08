import joblib 
import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.datasets import load_iris 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

def main():
    bundle = joblib.load("model/iris_best_model.pkl")
    model = bundle["model"] 
    target_names = bundle["target_names"] 
    iris = load_iris() 
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
        )

    y_pred = model.predict(X_test) 
    acc = accuracy_score(y_test, y_pred) 
    print("Model:", bundle["model_name"]) 
    print("Accuracy:", acc) 
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=target_names)) 
    cm = confusion_matrix(y_test, y_pred) 
    print("\nConfusion Matrix:\n", cm)

    # Plot confusion matrix (simple) 
    plt.figure() 
    plt.imshow(cm) 
    plt.title("Confusion Matrix") 
    plt.xlabel("Predicted") 
    plt.ylabel("Actual") 
    plt.xticks(range(len(target_names)), target_names, rotation=45) 
    plt.yticks(range(len(target_names)), target_names)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout() 
    plt.show()

if __name__ == "__main__":
    main() 
