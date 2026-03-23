import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# Load data
data = pd.read_csv("news.csv")

X = data["text"]
y = data["label"]

# Convert text
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression()
model.fit(X_vectorized, y)

# UI
st.title("📰 Fake News Detection App")

st.write("Enter a news headline to check if it is real or fake.")

user_input = st.text_input("Enter News:")

if st.button("Predict"):
    if user_input:
        input_vec = vectorizer.transform([user_input])
        prediction = model.predict(input_vec)
        st.success(f"Prediction: {prediction[0]}")
    else:
        st.warning("Please enter some text")