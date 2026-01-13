# src/data_loader.py
import pandas as pd

from preprocess import clean_text # importing preprocess.py clean_text

def load_and_clean(path="C:\\Users\\saisr\\cyberbullying_tweets.csv"):
    df = pd.read_csv(path) #import dataset
    print("Dataset Loaded Successfully!\n")
    print("Dataset shape:", df.shape)
    print("\nFirst five rows of dataset:")
    print(df.head())
    print("\nLast five rows of dataset:")
    print(df.tail())
    print("\nDataset Info:")
    print(df.info())
    # cleaning text data
    print("\nCleaning text...")
    df['cleaned_text']= df['tweet_text'].apply(lambda text: clean_text(text)) 
    print("\nSample cleaned rows:")
    print(df.head())
    #checking for missing values
    print("\nMissing values in each column:")
    print(df.isnull().sum()) 
    #checking for duplicates values
    duplicate_count = df['cleaned_text'].duplicated().sum()
    print(f"\nNumber of duplicate cleaned_text entries: {duplicate_count}")
    # Dropping duplicates
    df.drop_duplicates("cleaned_text",inplace=True)
    print("\nDuplicates removed.")
    #checking for tweets with only whitespaces
    whitespace_count = df['cleaned_text'].str.isspace().sum() 
    print(f"\nTweets containing only whitespace: {whitespace_count}")
    df = df[df["cyberbullying_type"]!="other_cyberbullying"]
    # Reset index
    df = df.reset_index(drop=True)
    print("\nIndex reset. Final dataset shape:", df.shape)
    
    return df

if __name__ == "__main__":
    df = load_and_clean()

