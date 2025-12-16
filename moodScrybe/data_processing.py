import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer

# Download necessary NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

def load_data(training_file, validation_file, test_file):
    """
    Load data from CSV files
    
    Parameters:
    training_file (str): Path to the training CSV file
    validation_file (str): Path to the validation CSV file
    test_file (str): Path to the test CSV file
    
    Returns:
    tuple: (training_data, validation_data, test_data)
    """
    training_data = pd.read_csv(training_file)
    validation_data = pd.read_csv(validation_file)
    test_data = pd.read_csv(test_file)
    
    return training_data, validation_data, test_data

def preprocess_text(text):
    """
    Preprocess text data
    
    Parameters:
    text (str): Input text
    
    Returns:
    str: Preprocessed text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs, mentions, hashtags, and special characters
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Tokenize text
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # Lemmatize tokens
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    # Join tokens back into text
    processed_text = ' '.join(tokens)
    
    return processed_text

def prepare_data(df):
    """
    Prepare DataFrame for model training
    
    Parameters:
    df (DataFrame): Pandas DataFrame with 'text' and 'label' columns
    
    Returns:
    tuple: (X, y) - features and labels
    """
    # Apply preprocessing to text column
    X = df['text'].apply(preprocess_text)
    y = df['label']
    
    return X, y

def create_feature_vectors(X_train, X_val, X_test):
    """
    Convert text data to TF-IDF feature vectors
    
    Parameters:
    X_train (Series): Training text data
    X_val (Series): Validation text data
    X_test (Series): Test text data
    
    Returns:
    tuple: (X_train_vec, X_val_vec, X_test_vec, vectorizer)
    """
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    
    # Fit and transform training data
    X_train_vec = vectorizer.fit_transform(X_train)
    
    # Transform validation and test data
    X_val_vec = vectorizer.transform(X_val)
    X_test_vec = vectorizer.transform(X_test)
    
    return X_train_vec, X_val_vec, X_test_vec, vectorizer

def process_all_data(training_file='data/training.csv', 
                    validation_file='data/validation.csv', 
                    test_file='data/test.csv'):
    """
    Process all data files and prepare for model training
    
    Parameters:
    training_file (str): Path to training file
    validation_file (str): Path to validation file
    test_file (str): Path to test file
    
    Returns:
    tuple: All processed data and vectorizer
    """
    # Load data
    train_df, val_df, test_df = load_data(training_file, validation_file, test_file)
    
    # Prepare data
    X_train, y_train = prepare_data(train_df)
    X_val, y_val = prepare_data(val_df)
    X_test, y_test = prepare_data(test_df)
    
    # Create feature vectors
    X_train_vec, X_val_vec, X_test_vec, vectorizer = create_feature_vectors(
        X_train, X_val, X_test
    )
    
    return (X_train_vec, y_train, X_val_vec, y_val, 
            X_test_vec, y_test, vectorizer)

if __name__ == "__main__":
    # Example usage:
    print("Processing data...")
    (X_train_vec, y_train, X_val_vec, y_val, 
     X_test_vec, y_test, vectorizer) = process_all_data()
    print(f"Training data shape: {X_train_vec.shape}")
    print(f"Validation data shape: {X_val_vec.shape}")
    print(f"Test data shape: {X_test_vec.shape}")
