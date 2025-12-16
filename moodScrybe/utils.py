import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Make sure NLTK data is downloaded
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

def preprocess_text(text):
    """
    Preprocess text for prediction
    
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

def get_emotion_label(emotion_id):
    """
    Convert numeric emotion ID to human-readable label
    
    Parameters:
    emotion_id (int): Emotion ID from model prediction
    
    Returns:
    tuple: (emotion_label, emoji)
    """
    emotion_mapping = {
        0: ("Sadness/Negativity", "😔"),
        1: ("Joy/Happiness", "😊"),
        2: ("Nostalgia/Reflection", "🤔"),
        3: ("Anger/Irritation", "😠"),
        4: ("Fear/Anxiety", "😨")
    }
    
    return emotion_mapping.get(emotion_id, ("Unknown", "❓"))

def get_emotion_color(emotion_id):
    """
    Get color for emotion visualization
    
    Parameters:
    emotion_id (int): Emotion ID
    
    Returns:
    str: Hex color code
    """
    emotion_colors = {
        0: "#3498db",  # Blue for Sadness
        1: "#2ecc71",  # Green for Joy
        2: "#9b59b6",  # Purple for Nostalgia
        3: "#e74c3c",  # Red for Anger
        4: "#f39c12"   # Orange for Fear
    }
    
    return emotion_colors.get(emotion_id, "#95a5a6")  # Default gray
