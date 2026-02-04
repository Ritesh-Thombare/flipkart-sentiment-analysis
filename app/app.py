import streamlit as st
import joblib

# Load saved model & vectorizer
model = joblib.load("app/model.pkl")
tfidf = joblib.load("app/tfidf.pkl")

st.title("Flipkart Sentiment Analysis")

# User input
review = st.text_area("Enter a product review:")

if st.button("Predict Sentiment"):
    if review.strip() == "":
        st.warning("Please enter some text")
    else:
        review_vec = tfidf.transform([review])
        prediction = model.predict(review_vec)[0]
        st.success(f"Predicted Sentiment: {prediction}")
