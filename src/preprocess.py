# Importing libraries

import re
import demoji
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer

nltk.download('stopwords', quiet=True)

STOPWORDS = set(stopwords.words('english'))
STOPWORDS.update(['rt','mkr','bc','n','m',
                  'p','t','s','kp','o','kat',
                  'de','re','amp','e'])

stemmer = SnowballStemmer('english')

# Pre-compiled regex patterns (much faster)
URL_MENTION_HASHTAG_PATTERN = re.compile(
    r"(https?://\S+|www\.\S+|@[A-Za-z0-9_]+|#[A-Za-z0-9_]+|\S+\.[a-z]+)"
)
PUNCT_PATTERN = re.compile("[%s]" % re.escape(string.punctuation))


#Cleaning Function

def clean_text(text):
    
    if not isinstance(text, str):      #  minimal safety check
        return ""
    
    #remove hashtags, mentions, URLs
    text = URL_MENTION_HASHTAG_PATTERN.sub('', text)
    text = " ".join(text.split()) #Normalize whitespace
    
    # Make all text lowercase
    text = text.lower()
    
    # Handle emojis
    emoji = demoji.findall(text)
    for emot, desc in emoji.items():
        text = text.replace(emot, desc.replace(" ", "_"))
        
    # Removing Punctuations
    text = PUNCT_PATTERN.sub(' ', text)
    
    # Removing stopwords
    text = " ".join([word for word in str(text).split() if word not in STOPWORDS])
     
    # Stemming
    text = " ".join([stemmer.stem(word) for word in text.split()])
    
    
    return text.strip()
