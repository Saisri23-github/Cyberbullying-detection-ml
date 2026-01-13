
import os
import pickle
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

from data_loader import load_and_clean  #importing data_loader.py 
from preprocess import clean_text # importing preprocess.py clean_text

# ------------------ EDA FUNCTION ------------------
def run_eda(df):    
    # Value counts
    print("\nLabel distribution:\n", df["cyberbullying_type"].value_counts())
    
    # Simple countplot
    print("\nPlotting label distribution...")
    sns.countplot(data=df, x='cyberbullying_type', hue='cyberbullying_type', palette=['#0091ea', '#ff5722', '#673ab7', '#ec407a', 'green'], legend=False)
    plt.title("Label counts")
    plt.show()
    
    # Top words per class (plotly)
    print("\nPlotting top 15 words per class...")
    for cyber_type in df.cyberbullying_type.unique():
        top15_words = df.cleaned_text[df.cyberbullying_type==cyber_type].str.split(expand=True).stack().value_counts()[:15]
   
        fig = px.bar(top15_words, color=top15_words.values, color_continuous_scale=px.colors.sequential.RdPu, custom_data=[top15_words.values])  
        fig.update_traces(marker_color='red')
        fig.update_traces(hovertemplate='<b>Count: </b>%{customdata[0]}')
        fig.update_layout(title=f"Top 15 words for {cyber_type}",
                     template='simple_white',
                     hovermode='x unified')
        fig.show()


# ------------------ TRAINING FUNCTION -----------------
def train_and_save(df):
    print("\n TRAINING STARTED.............")
   
    X = df['cleaned_text']  # Feature (raw data)
    y = df['cyberbullying_type']  # Target Label

    # train/test split
    print("\nSplitting train and test data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.1, random_state = 42)
    # Performing the train|test split. This test set is essentially a hold out test set as we'll be performing Cross Validation
    # using Grid Search which will split our training data into a training and validation split
    print("Train size:", X_train.shape[0])
    print("Test size:", X_test.shape[0])
    
    # TF-IDF vectorizer (use ngrams)
    print("\nCreating TF-IDF vectorizer...")
    tfidf = TfidfVectorizer(max_features = 20000,
                        ngram_range=(1,2),
                        min_df=2)  # Using the TF - IDF Vectorizer to extract top 5000 most important features from text data
    # Feature Extraction
    X_train_tfidf = tfidf.fit_transform(X_train)  # Creating the vocabulary only from the training set to avoid data leakage from 
    X_test_tfidf = tfidf.transform(X_test)        # the test set.
    print("TF-IDF transformation completed.")
    
    #----Train NAIVE-BAYES-----
    print("\nTraining Naive Bayes model...")
    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)
    nb_pred = nb_model.predict(X_test_tfidf)
    nb_accuracy = accuracy_score(y_test, nb_pred)
    print("\n Naive Bayes Classification Report:\n", classification_report(y_test, nb_pred))
    print("Naive Bayes Accuracy:", nb_accuracy)
    
    #confusion matrix
    print("Plotting Naive Bayes confusion matrix...")
    cm = confusion_matrix(y_test, nb_pred)
    labels = ['age', 'ethnicity', 'gender', 'not_cyberbullying','religion']
    sns.heatmap(cm, annot=True, cmap="Blues", fmt="d", xticklabels=labels, yticklabels=labels)
    plt.title("Naive Bayes Confusion Matrix")
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.show()


    # -----Train Linear SVM-------
    print("\nTraining Linear SVM model...")
    svm_model = LinearSVC(class_weight="balanced")
    svm_model.fit(X_train_tfidf, y_train)
    
    # Make predictions
    svm_pred = svm_model.predict(X_test_tfidf)
    
    # Evaluate
    svm_accuracy = accuracy_score(y_test, svm_pred)
    print("\n Linear SVM Classification Report:\n", classification_report(y_test, svm_pred))
    print("Linear SVM Accuracy:", svm_accuracy)

    # Confusion matrix
    print("Plotting Linear SVM confusion matrix...")
    cm = confusion_matrix(y_test, svm_pred)
    labels = ['age', 'ethnicity', 'gender', 'not_cyberbullying', 'religion']
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
    plt.title("Linear SVM Confusion Matrix")
    plt.show()


    # -------- Save models & vectorizer --------
    
    #config/path for saving models
    MODELS_DIR = "models"
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Save TF-IDF vectorizer
    print("\nSaving models and vectorizer...")
    with open(os.path.join(MODELS_DIR,'tfidf_vectorizer.pkl'), 'wb') as file:
        pickle.dump(tfidf, file)
        
    # Save Naive Bayes
    with open(os.path.join(MODELS_DIR,'nb_model.pkl'), 'wb') as file:   # wb = write binary
        pickle.dump(nb_model, file)            # dump saves the object

    # Save SVM model
    with open(os.path.join(MODELS_DIR,'svm_model.pkl'), 'wb') as file:
        pickle.dump(svm_model, file)

    print("\nModels and vectorizer saved successfully to:", MODELS_DIR)

if __name__ == "__main__":
    print("Loading and preparing dataset...")
    df = load_and_clean()
    
    print("Dataset loaded successfully.")
    print("Final dataset shape:", df.shape)
    
    RUN_EDA = True
    if RUN_EDA:
        run_eda(df)
        
    print("\nTraining models...")
    train_and_save(df)