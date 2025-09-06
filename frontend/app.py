import streamlit as st
import pickle
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import matplotlib.pyplot as plt
from PIL import Image

def load_model():
    with open('../pkl/comment_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('../pkl//vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

# Load the model and vectorizer
cmnt_model, td_vectorize = load_model()

# Preprocess function
def preprocess_text(text):
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()

    tokens = word_tokenize(text.lower())
    filtered_tokens = [lemmatizer.lemmatize(word) for word in tokens if word.isalnum() and word not in stop_words]
    return ' '.join(filtered_tokens)

# Streamlit UI
st.title('Sentiment Analysis')
st.write('Enter a comment and get the sentiment prediction:')

# Input text box
input_text = st.text_input('Enter your comment:')

# Predict sentiment
if st.button('Predict'):
    input_text = input_text.strip()
    if input_text:
        # Preprocess the input
        processed_input = preprocess_text(input_text)
        
        # Display the preprocessed text for debugging
        st.write(f"Processed Text: {processed_input}")

        # Transform input and predict probabilities
        transformed_input = td_vectorize.transform([processed_input])
        prediction_proba = cmnt_model.predict_proba(transformed_input)

        # Extract probabilities
        negative_proba = prediction_proba[0][0] * 100
        positive_proba = prediction_proba[0][1] * 100
        st.write(f"Negative: {round(negative_proba, 2)}")
        st.write(f"Positive: {round(positive_proba, 2)}")

        # Display prediction
        if round(positive_proba) > round(negative_proba):
            sentiment = 'Positive'
        elif round(positive_proba) < round(negative_proba):
            sentiment = 'Negative'
        else:
            sentiment = 'Neutral'

        # Display the result
        st.write(f"Predicted Sentiment: {sentiment}")

        # image
        if sentiment == "Positive":
            image_path = 'assets/1.png'
        elif sentiment == "Negative":
            image_path = 'assets/2.png'
        else:
            image_path = 'assets/3.png'
        
        # Show the image
        image = Image.open(image_path)
        col1, col2, col3 = st.columns(3)
        col2.image(image, width=250)

        # Generate bar chart
        fig, ax = plt.subplots()
        fig.patch.set_facecolor('#f0f0f0')
        ax.bar(['Positive', 'Negative'], [positive_proba, negative_proba], color=['#a6d189', '#e78284'])
        ax.set_ylim(0, 100)
        ax.set_ylabel('Probability (%)')
        ax.set_title('Sentiment Probability')

        st.pyplot(fig)

        # Generate pie chart
        fig, ax = plt.subplots()
        fig.patch.set_facecolor('#f0f0f0')
        ax.pie([positive_proba, negative_proba], labels=['Positive', 'Negative'], autopct='%1.1f%%', colors=['#a6d189', '#e78284'])
        ax.set_title('Sentiment Distribution')

        st.pyplot(fig)

    else:
        st.write("Please enter a comment!")