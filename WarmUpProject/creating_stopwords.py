import json
import re
import math
import nltk
from collections import Counter
from tokenization import Tokenization
from nltk.corpus import stopwords # To compare it with my punctuations


def load_corpus_from_json(filepath):
    """Load cranfield dataset and create the corpus of documents."""
    try:
        with open(filepath, 'r') as file:
            data_json = json.load(file)
            docs = [item["body"] for item in data_json]            
            return docs
    except Exception as e:
        print(f"Error occured while loading data: {e}")

def clean_and_tokenize(documents):

    """Clean the data, remove punctuations and tokenize them."""
    clean_documents = []

    # Remove Punctuation and lowercasing the data
    for document in documents:
        document = document.lower()
        document = re.sub(r'[.,:;!?]', ' ', document)
        clean_documents.append(document)

    # Tokenizing the data
    tokenizer = Tokenization()
    clean_and_tokenized_data = tokenizer.pennTreeBank(clean_documents)
    
    return clean_and_tokenized_data
    

def count_tokens(tokenized_data):
    """Create a dictionary of token-counts"""
    all_tokens = [token for doc in tokenized_data for token in doc]
    token_counts = Counter(all_tokens)

    sorted_tokens = sorted(token_counts.items(), key = lambda x: x[1], reverse = True)
    return dict(sorted_tokens)

def calculate_idf(tokenized_docs, token_counts):
    """Calculate IDF of tokens"""

    N = len(tokenized_docs)
    idf_values = dict()
    for token in token_counts.keys():
        df = sum(1 for doc in tokenized_docs if token in doc)
        idf_values[token] = math.log(N/(df+1))

    return idf_values

def select_stopwords(token_counts, idf_values, idf_threshold = 0.8):

    """Select stopwords from different tokens based on the threshld value of the idf"""

    stopwords = []
    for token, count in token_counts.items():
        idf = idf_values.get(token, 0)
        if idf < idf_threshold:
            stopwords.append(token)
    return stopwords


def main(filepath):
    # Load the data
    corpus = load_corpus_from_json(filepath)

    # Clean and tokenize the data
    tokenized_docs = clean_and_tokenize(corpus)

    # Count token frequency
    token_counts = count_tokens(tokenized_docs)

    # Calculate idf values
    idf_values = calculate_idf(tokenized_docs, token_counts)

    # Selece stopwords
    my_stopwords = select_stopwords(token_counts, idf_values)
    print("My Stopwords: ", my_stopwords)


    try:
        nltk.data.find("stopwords")
    except LookupError:
        nltk.download("stopwords")

    nltk_stopwords = set(stopwords.words("english"))
    print("NLTK stopwords: ", nltk_stopwords)

    # NOTE- Better stopwords could be generated if the code is provided with better corpus
    #  and some more refinement to the code can also be done


if __name__ == "__main__":
    main("cranfield\\cran_docs.json")