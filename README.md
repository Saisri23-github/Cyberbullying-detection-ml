#-------- Cyberbullying Detection System---------


A machine learning project that detects 'category-based cyberbullying'
in tweets using "TF-IDF feature extraction" and "Linear SVM classification".

This project is designed with a 'modular pipeline' covering preprocessing,
exploratory data analysis (EDA), model training, evaluation, and prediction.

-------


## Problem Statement

Cyberbullying on social media platforms can target individuals or groups
based on attributes such as "age, gender, religion, and ethnicity".
This system aims to automatically classify tweets into cyberbullying
categories using machine learning techniques.

-------


## Approach

- Text preprocessing (cleaning, stopword removal, stemming, emoji handling)
- Feature extraction using "TF-IDF (unigrams + bigrams)"
- Classification using:
        - Multinomial Naive Bayes
        - Linear Support Vector Machine (SVM)
- Model evaluation using accuracy and confusion matrix
- Interactive prediction via command line

-------


## Cyberbullying Categories

- age
- gender
- religion
- ethnicity
- not_cyberbullying

------


## Project Structure

Cyberbullying-project/
│
├── src/
│   ├── data_loader.py      # Dataset loading and preparation
│   ├── preprocess.py       # Text preprocessing and cleaning
│   ├── train.py            # EDA, model training, evaluation, and saving
│   └── predict.py          # Load trained models and predict new inputs
│
├── models/                 # Saved models and vectorizer (.pkl files)
├── requirements.txt        # Project dependencies
├── README.md               # Project documentation

-------


## How to Run

1. Install dependencies
     -> pip install -r requirements.txt

2. Train the models
     -> cd src
     -> python train.py

3. Predict cyberbullying for new input
     -> python predict.py

Example:
Enter a tweet to check: people like you don't belong here
⚠️ This tweet is likely cyberbullying of type: ethnicity

--------


## Note on Dataset Limitation

This model is trained to detect category-based cyberbullying
(age, gender, religion, ethnicity). General profanity or abusive
language without a specific target group may be classified as
'not_cyberbullying', as per the dataset definition.

Future improvements may include a profanity detection layer
or multi-stage classification.

-----------

This project is intended for learning and demonstration purposes.

