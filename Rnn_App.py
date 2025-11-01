import streamlit as st
import re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.datasets import imdb

model = load_model('RNN_Model_IMDB.h5')

word_index = imdb.get_word_index()
vocab_size = 10000
maxlen = 500

def preprocess_text(data):
    data = re.sub(r"[^a-zA-Z']", ' ', data.lower())
    words = data.split()
    encoded = []
    for w in words:
        idx = word_index.get(w)
        if idx is not None and idx < vocab_size:
            encoded.append(idx + 3)  
        else:
            encoded.append(2)        
    return sequence.pad_sequences([encoded], maxlen=maxlen)


st.title('🎬 Sentiment Analysis using RNN (IMDB Dataset)')
st.write('Enter a movie review below to analyze its sentiment:')

input_feedback = st.text_area('Movie Review:')

if st.button('Analyze Sentiment'):
    if input_feedback.strip():
        feedback = preprocess_text(input_feedback)
        response = model.predict(feedback)
        sentiment = "Positive 😊" if response[0][0] > 0.5 else "Negative 😞"
        st.success(f'Sentiment: {sentiment}')
        st.write(f"Raw score: {response[0][0]:.4f}")
    else:
        st.warning('Please enter a review before submitting.')
