import os 
import joblib 
import numpy as np 
from sklearn.datasets import load_iris 
from sklearn.model_selection import train_test_split 
from sklearn.pipeline import Pipeline 
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import accuracy_score 
from sklearn.linear_model import LogisticRegression 
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.ensemble import RandomForestClassifier

def main():
    os.makedirs("model", exist_ok=True) 
    iris = load_iris() 
    X = iris.data 
    y = iris.target 
    X_train, X_test, y_train, y_test = train_test_split( 
     X, y, test_size=0.2, random_state=42, stratify=y 
    ) 
    # 3 beginner-friendly models 
    candidates = { 
      "LogisticRegression": Pipeline([ 
        ("scaler", StandardScaler()), 
        ("model", LogisticRegression(max_iter=200, random_state=42)) 
      ]), 
      "KNN": Pipeline([ 
        ("scaler", StandardScaler()), 
        ("model", KNeighborsClassifier(n_neighbors=5)) 
      ]), 
      "RandomForest": Pipeline([ 
        ("model", RandomForestClassifier(random_state=42)) 
      ]) 
     }
    best_name = None 
    best_model = None 
    best_acc = -1.0 
    print("Training models...\n") 
    for name, pipe in candidates.items(): 
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test) 
        acc = accuracy_score(y_test, preds) 
        print(f"{name} Accuracy: {acc:.4f}")

        if acc > best_acc:
            best_acc = acc 
            best_name = name 
            best_model = pipe

    bundle ={
            "model_name": best_name, 
            "model": best_model, 
            "target_names": iris.target_names.tolist(), 
            "feature_names": iris.feature_names,     
          }

    save_path = "model/iris_best_model.pkl" 
    joblib.dump(bundle, save_path)

    print("\nBest Model:", best_name) 
    print("Best Accuracy:", round(best_acc, 4)) 
    print("Saved:", save_path)

if __name__ == "__main__": 
    main()
     
