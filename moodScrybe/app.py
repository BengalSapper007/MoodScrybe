import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import joblib

# Ensure directory path is correctly set
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from prediction import predict_emotion, load_model
from utils import get_emotion_color

# Page configuration
st.set_page_config(
    page_title="MoodScrybe - Text Emotion Detector",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 36px;
        font-weight: bold;
        color: #1E88E5;
        margin-bottom: 20px;
    }
    .sub-header {
        font-size: 20px;
        color: #424242;
        margin-bottom: 20px;
    }
    .emotion-box {
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        text-align: center;
    }
    .emotion-emoji {
        font-size: 50px;
        margin-bottom: 10px;
    }
    .emotion-label {
        font-size: 24px;
        font-weight: bold;
        margin-bottom: 5px;
    }
    .confidence {
        font-size: 18px;
        margin-bottom: 10px;
    }
    .footer {
        margin-top: 50px;
        text-align: center;
        color: #9E9E9E;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<p class="main-header">MoodScrybe: Text Emotion Detector</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Enter text to analyze the emotional tone</p>', unsafe_allow_html=True)

# Load model
@st.cache_resource
def get_model():
    try:
        return load_model()
    except FileNotFoundError:
        st.error("Model file not found. Please train the model first.")
        return None, None

model, vectorizer = get_model()

# Sidebar information
with st.sidebar:
    st.header("About MoodScrybe")
    st.write("""
    MoodScrybe uses machine learning to detect emotions in text.
    
    The model is trained to recognize five emotional states:
    - 😔 Sadness/Negativity
    - 😊 Joy/Happiness
    - 🤔 Nostalgia/Reflection
    - 😠 Anger/Irritation
    - 😨 Fear/Anxiety
    
    Enter your text in the main panel to see what emotion it expresses!
    """)
    
    st.header("How it Works")
    st.write("""
    1. Your text is processed to remove noise and extract important features
    2. A machine learning model analyzes patterns associated with different emotions
    3. The model predicts the most likely emotion behind your text
    4. Confidence scores show how certain the model is about its prediction
    """)

# Text input area
user_input = st.text_area("Enter text to analyze:", height=150)

# Set up columns for layout
col1, col2 = st.columns([3, 2])

# Analysis button
if st.button("Analyze Emotion"):
    if not user_input:
        st.warning("Please enter some text to analyze.")
    elif len(user_input) < 3:
        st.warning("Please enter a longer text for better analysis.")
    else:
        # Show spinner during prediction
        with st.spinner("Analyzing text..."):
            # Make prediction
            result = predict_emotion(user_input, model, vectorizer)
            
            # Get results
            emotion = result["emotion"]
            emoji = result["emoji"]
            confidence = result["confidence"]
            emotion_id = result["emotion_id"]
            probabilities = result["probabilities"]
            
            # Display results in the first column
            with col1:
                # Emotion result box with dynamic color
                color = get_emotion_color(emotion_id)
                st.markdown(f"""
                <div class="emotion-box" style="background-color: {color}20; border: 1px solid {color};">
                    <div class="emotion-emoji">{emoji}</div>
                    <div class="emotion-label">{emotion}</div>
                    <div class="confidence">Confidence: {confidence:.2f}</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Text analysis
                st.subheader("Text Analysis")
                st.write(f"Your text expresses {emotion.lower()} with {confidence:.2f} confidence.")
                
                # Explanation based on emotion
                explanations = {
                    0: "Your text contains elements of sadness, disappointment, or general negativity.",
                    1: "Your text expresses happiness, positivity, or satisfaction.",
                    2: "Your text reflects thoughtfulness, reminiscence, or contemplation.",
                    3: "Your text shows frustration, anger, or irritation.",
                    4: "Your text indicates worry, anxiety, or apprehension."
                }
                
                st.write(explanations.get(emotion_id, ""))
            
            # Display visualization in the second column
            with col2:
                # Create probability visualization
                fig, ax = plt.subplots(figsize=(6, 4))
                
                # Get emotion labels and values
                emotions = list(probabilities.keys())
                values = list(probabilities.values())
                
                # Get colors for each emotion
                colors = [get_emotion_color(i) for i in range(len(emotions))]
                
                # Create horizontal bar chart
                bars = ax.barh(emotions, values, color=colors)
                
                # Add percentage labels
                for bar in bars:
                    width = bar.get_width()
                    ax.text(max(width + 0.01, 0.05), 
                            bar.get_y() + bar.get_height()/2, 
                            f'{width:.0%}', 
                            va='center')
                
                # Set chart properties
                ax.set_xlim(0, 1)
                ax.set_title('Emotion Probabilities')
                ax.set_xlabel('Probability')
                
                # Display the chart
                st.pyplot(fig)

# Example section
st.markdown("---")
st.subheader("Try these examples:")

example_texts = [
    "I'm feeling so happy and excited today!",
    "This situation is making me so angry and frustrated.",
    "I miss the good old days when things were simpler.",
    "I'm worried about what might happen in the future.",
    "I feel so down and disappointed with how things turned out."
]

# Create clickable examples
for example in example_texts:
    if st.button(f"{example[:40]}...", key=example):
        # Set the text in the text area
        st.session_state['user_input'] = example
        # Rerun the app to update the text area
        st.experimental_rerun()

# Footer
st.markdown('<div class="footer">MoodScrybe © 2024 | AI Emotion Detection System</div>', unsafe_allow_html=True)
