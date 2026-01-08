import joblib 

def main():
    bundle = joblib.load("model/iris_best_model.pkl") 
    model = bundle["model"] 
    names = bundle["target_names"] 

    print("Enter 4 values:") 
    sepal_len = float(input("Sepal length: ")) 
    sepal_wid = float(input("Sepal width: ")) 
    petal_len = float(input("Petal length: ")) 
    petal_wid = float(input("Petal width: ")) 

    sample = [[sepal_len, sepal_wid, petal_len, petal_wid]] 
    pred = model.predict(sample)[0] 
    print("\nPredicted class:", names[pred]) 
    print("Using model:", bundle["model_name"])

if __name__ == "__main__": 
    main()    
