import os
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load model from local folder by default, or from a Hugging Face repo if provided
model_path = os.getenv("HF_MODEL_REPO", "TohitPst555/multilingual-sentiment-analysis")

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

labels = {
    0: "Negative 😡",
    1: "Neutral 😐",
    2: "Positive 😊"
}

st.set_page_config(page_title="Multilingual Sentiment Analysis", page_icon="🌍")

st.title("🌍 Multilingual Sentiment Analysis")
st.write("Enter a review in any supported language.")

review = st.text_area("Enter Review")

if st.button("Predict Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")
    else:

        inputs = tokenizer(
            review,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        with torch.no_grad():
            outputs = model(**inputs)

        prediction = torch.argmax(outputs.logits, dim=1).item()

        st.success(f"Prediction: {labels[prediction]}")