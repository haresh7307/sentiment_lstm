import streamlit as st
import tensorflow as tf
import numpy as np
import json
import re
from tensorflow.keras.preprocessing.sequence import pad_sequences

import os

st.set_page_config(
    page_title="ReviewLens: LSTM Sentiment Analyzer",
    page_icon="🎬",
    layout="centered",
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgb(11, 10, 18) 0%, rgb(24, 21, 38) 90%);
        color: #f1f5f9;
    }
    
    .header-container {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2.5rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        margin-bottom: 2rem;
        text-align: center;
    }
    
    .title-gradient {
        background: linear-gradient(135deg, #f472b6 0%, #db2777 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        color: #cbd5e1;
        font-size: 1.2rem;
        font-weight: 300;
    }
    
    .card {
        background: rgba(255, 255, 255, 0.02);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 1rem;
    }
    
    .sentiment-box {
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-top: 1.5rem;
        font-weight: 600;
        animation: fadeIn 0.5s ease;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <div class='header-container'>
        <div class='title-gradient'>🎬 ReviewLens: LSTM Sentiment Analyzer</div>
        <div class='subtitle'>Recurrent Neural Network with LSTM to classify Review Sentiments</div>
    </div>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(os.path.join(BASE_DIR, 'sentiment_model.keras'))
    with open(os.path.join(BASE_DIR, 'word_index.json'), 'r') as f:
        word_index = json.load(f)
    return model, word_index

try:
    model, word_index = load_assets()
except Exception as e:
    st.error(f"Error loading model or word index: {e}. Run the Jupyter Notebook first.")
    st.stop()

def preprocess_text(text):
    words = re.sub(r'[^a-zA-Z\s]', '', text.lower()).split()
    sequence = []
    for word in words:
        if word in word_index:
            sequence.append(word_index[word] + 3)
        else:
            sequence.append(2)
    return pad_sequences([[1] + sequence], maxlen=150)

st.markdown("<div class='card'>", unsafe_allow_html=True)
review_text = st.text_area("Write or paste a movie review below:", height=150, 
                           placeholder="This movie was absolutely fantastic! The storyline, acting, and visuals were incredible. Highly recommended!")

if st.button("🎭 Analyze Sentiment", use_container_width=True):
    if review_text.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        processed_input = preprocess_text(review_text)
        prob = model.predict(processed_input)[0][0]
        
        st.markdown("<hr style='border-color: rgba(255,255,255,0.05)'>", unsafe_allow_html=True)
        
        if prob > 0.5:
            st.markdown(f"""
                <div class='result-box' style='background: linear-gradient(135deg, rgba(16,185,129,0.1) 0%, rgba(16,185,129,0.2) 100%); border: 1px solid #10b981; color: #a7f3d0;'>
                    <h2 style='margin:0; color:#10b981;'>💚 Positive Review ({(prob):.2%})</h2>
                    <p style='margin:10px 0 0 0; font-size:1.1rem;'>The reviewer enjoyed the movie and expressed positive feelings.</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class='result-box' style='background: linear-gradient(135deg, rgba(244,63,94,0.1) 0%, rgba(244,63,94,0.2) 100%); border: 1px solid #f43f5e; color: #fda4af;'>
                    <h2 style='margin:0; color:#f43f5e;'>❤️ Negative Review ({(1-prob):.2%})</h2>
                    <p style='margin:10px 0 0 0; font-size:1.1rem;'>The reviewer did not enjoy the movie and expressed negative feelings.</p>
                </div>
            """, unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)
