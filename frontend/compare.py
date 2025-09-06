import streamlit as st
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import pandas as pd

# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Initialize lemmatizer and stop words
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Load the two models and their vectorizers
vectorizer_bayes = joblib.load('../demo/million_vectorize_bayes.pkl')
model_bayes = joblib.load('../demo/million_model_bayes.pkl')

vectorizer_regression = joblib.load('../demo/million_vectorize.pkl')
model_regression = joblib.load('../demo/million_model.pkl')

# UI Title
st.title("Sentiment Analysis with Naive Bayes and Linear Regression")

# Text input from the user
user_input = st.text_area("Enter a sentence for sentiment analysis:")

# Function to predict sentiment using Naive Bayes
def predict_sentiment_bayes(text):
    X_input = vectorizer_bayes.transform([text])
    prob = model_bayes.predict_proba(X_input)[0]
    negative_prob = prob[0] * 100
    positive_prob = prob[1] * 100
    return negative_prob, positive_prob

# Function to predict sentiment using Linear Regression
def predict_sentiment_regression(text):
    X_input = vectorizer_regression.transform([text])
    prediction = model_regression.predict(X_input)[0]
    # In regression, classify based on prediction value
    positive_prob = prediction * 25  # Assuming regression output between 0 to 4
    negative_prob = 100 - positive_prob
    return negative_prob, positive_prob

# Preprocess text: tokenize, remove stop words, lemmatize
def preprocess_text(text):
    tokens = word_tokenize(text.lower())
    cleaned_tokens = [lemmatizer.lemmatize(word) for word in tokens if word.isalpha() and word not in stop_words]
    return cleaned_tokens

# Show pie chart based on probabilities
def plot_pie_chart(positive_prob, negative_prob, title):
    labels = ['Positive', 'Negative']
    sizes = [positive_prob, negative_prob]
    colors = ['#ff9999', '#66b3ff']
    fig, ax = plt.subplots()
    ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax.axis('equal')  # Equal aspect ratio ensures that pie chart is drawn as a circle.
    st.pyplot(fig)

# Show bar chart based on probabilities
def plot_bar_chart(positive_prob, negative_prob, title):
    df = pd.DataFrame({
        'Sentiment': ['Positive', 'Negative'],
        'Percentage': [positive_prob, negative_prob]
    })
    fig, ax = plt.subplots()
    ax = df.plot.bar(x='Sentiment', y='Percentage', legend=False, color=['#ff9999', '#66b3ff'])
    plt.title(title)
    st.pyplot(fig)

# Main logic to analyze sentiment
if st.button("Analyze Sentiment"):
    if user_input:
        # Preprocess input text
        cleaned_text = preprocess_text(user_input)
        
        # Get predictions for Naive Bayes
        negative_prob_bayes, positive_prob_bayes = predict_sentiment_bayes(user_input)
        
        # Get predictions for Linear Regression
        negative_prob_regression, positive_prob_regression = predict_sentiment_regression(user_input)
        
        # Display Naive Bayes and Linear Regression results side by side
        col1, col2 = st.columns(2)
        
        # Naive Bayes results
        with col1:
            st.subheader("Naive Bayes Sentiment Analysis")
            st.write(f"**Positive Sentiment:** {positive_prob_bayes:.2f}%")
            st.write(f"**Negative Sentiment:** {negative_prob_bayes:.2f}%")
            plot_pie_chart(positive_prob_bayes, negative_prob_bayes, "Naive Bayes")
        
        # Linear Regression results
        with col2:
            st.subheader("Linear Regression Sentiment Analysis")
            # st.write(f"**Positive Sentiment:** {positive_prob_regression:.2f}%")
            # st.write(f"**Negative Sentiment:** {negative_prob_regression:.2f}%")
            # Clamping the values
            positive_prob_regression = min(positive_prob_regression, 100)  # Ensures it doesn't exceed 100
            negative_prob_regression = max(negative_prob_regression, 0)    # Ensures it doesn't drop below 0

            # Display the clamped values
            st.write(f"**Positive Sentiment:** {positive_prob_regression:.2f}%")
            st.write(f"**Negative Sentiment:** {negative_prob_regression:.2f}%")

            # Plot the pie chart with clamped values
            plot_pie_chart(positive_prob_regression, negative_prob_regression, "Linear Regression")

        
        # Create 3 columns to center the image
        col1, col2, col3 = st.columns([1, 2, 1])  # Wider center column for better centering effect

        # Display conditional images in the center column
        with col2:  # Place the image in the center column
            if positive_prob_bayes > 50 and positive_prob_regression > 50:
                st.image("assets/1.png", caption="Positive Sentiment", use_column_width=True)
            elif negative_prob_bayes > 50 and negative_prob_regression > 50:
                st.image("assets/2.png", caption="Negative Sentiment", use_column_width=True)
            else:
                st.image("assets/3.png", caption="Neutral Sentiment", use_column_width=True)

        
        # Separate and display cleaned words side by side for both models
        col3, col4 = st.columns(2)
        
        with col3:
            st.subheader("Words Separated by Sentiment - Naive Bayes")
            st.write("**Processed Text:**", cleaned_text)  # Show cleaned words
        
        with col4:
            st.subheader("Words Separated by Sentiment - Linear Regression")
            st.write("**Processed Text:**", cleaned_text)  # Show cleaned words
        
    else:
        st.write("Please enter some text to analyze.")
