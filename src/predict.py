# src/predict.py
import os
import pickle
from preprocess import clean_text  # importing preprocess.py clean_text

# Load pickle files
MODELS_DIR = "models"
print("\nLoading saved models from:", MODELS_DIR)

# Load vectorizer
with open(os.path.join(MODELS_DIR,"tfidf_vectorizer.pkl"), "rb") as file:
    tfidf = pickle.load(file)
print("✔ TF-IDF vectorizer loaded")

# Load Naive bayes model
with open(os.path.join(MODELS_DIR,"nb_model.pkl"), "rb") as file:
    nb_model = pickle.load(file)
print("✔ Naive Bayes model loaded")
    
# Load Linear SVM model
with open(os.path.join(MODELS_DIR,"svm_model.pkl"), "rb") as file:
    svm_model = pickle.load(file)
print("✔ Linear SVM model loaded")    


def predict_cyberbullying_all(tweet):
    """
    Predict cyberbullying using:
    - Linear SVM (Main output)
    """
    
    cleaned_tweet = clean_text(tweet)
    X_new = tfidf.transform([cleaned_tweet])

    # Linear SVM Prediction
    svm_pred = svm_model.predict(X_new)[0]

    if svm_pred == "not_cyberbullying":
        main_msg = "✅ This tweet is safe (not cyberbullying)."
    else:
        main_msg = f"⚠️ This tweet is likely cyberbullying of type: {svm_pred}"

   
    return main_msg, svm_pred

# Interactive Prediction Loop
if __name__ == "__main__":
    while True:
        tweet = input("Enter a tweet to check (or type 'exit' to quit): ")

        if tweet.lower() == "exit":
            print("Exiting...")
            break
        main_output, svm_output = predict_cyberbullying_all(tweet)

        print("\nRESULT:")
        print(main_output)
        print(f"(Linear SVM Prediction: {svm_output})")
        print("-" * 50)