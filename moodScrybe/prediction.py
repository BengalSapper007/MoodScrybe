import joblib
from utils import preprocess_text, get_emotion_label

def load_model(model_path="models/emotion_model.pkl"):
    """
    Load the trained model and vectorizer
    
    Parameters:
    model_path (str): Path to the saved model file
    
    Returns:
    tuple: (model, vectorizer)
    """
    model_data = joblib.load(model_path)
    model = model_data["model"]
    vectorizer = model_data["vectorizer"]
    
    return model, vectorizer

def predict_emotion(text, model=None, vectorizer=None):
    """
    Predict emotion from text
    
    Parameters:
    text (str): Input text
    model: Pre-loaded model (optional)
    vectorizer: Pre-loaded vectorizer (optional)
    
    Returns:
    dict: Prediction results with emotion and confidence
    """
    # Load model if not provided
    if model is None or vectorizer is None:
        model, vectorizer = load_model()
    
    # Preprocess text
    processed_text = preprocess_text(text)
    
    # Vectorize text
    text_vec = vectorizer.transform([processed_text])
    
    # Predict emotion
    emotion_id = model.predict(text_vec)[0]
    
    # Get prediction probabilities
    proba = model.predict_proba(text_vec)[0]
    confidence = proba[emotion_id]
    
    # Get emotion label and emoji
    emotion_label, emoji = get_emotion_label(emotion_id)
    
    # Create result dictionary
    result = {
        "text": text,
        "emotion_id": int(emotion_id),
        "emotion": emotion_label,
        "emoji": emoji,
        "confidence": float(confidence),
        "probabilities": {get_emotion_label(i)[0]: float(p) for i, p in enumerate(proba)}
    }
    
    return result

def batch_predict(texts):
    """
    Predict emotions for multiple texts
    
    Parameters:
    texts (list): List of text strings
    
    Returns:
    list: List of prediction results
    """
    # Load model once
    model, vectorizer = load_model()
    
    # Make predictions for each text
    results = [predict_emotion(text, model, vectorizer) for text in texts]
    
    return results

if __name__ == "__main__":
    # Example usage
    test_texts = [
        "I'm feeling so happy today!",
        "I'm really frustrated with this situation",
        "I miss the good old days",
        "I'm worried about the future"
    ]
    
    results = batch_predict(test_texts)
    
    for result in results:
        print(f"Text: {result['text']}")
        print(f"Emotion: {result['emotion']} {result['emoji']}")
        print(f"Confidence: {result['confidence']:.2f}")
        print("---")
