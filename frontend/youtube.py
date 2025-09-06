from googleapiclient.discovery import build

import streamlit as st
import pickle
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import matplotlib.pyplot as plt
from PIL import Image

def get_video_id(url):
    from urllib.parse import urlparse, parse_qs
    query = urlparse(url)
    if query.hostname == 'youtu.be':
        return query.path[1:]
    if query.hostname in {'www.youtube.com', 'youtube.com'}:
        if query.path == '/watch':
            return parse_qs(query.query)['v'][0]
        if query.path[:7] == '/embed/':
            return query.path.split('/')[2]
        if query.path[:3] == '/v/':
            return query.path.split('/')[2]
    return None

def fetch_youtube_comments(video_id, api_key, max_results=1000):
    youtube = build('youtube', 'v3', developerKey=api_key)

    comments = []
    response = youtube.commentThreads().list(
        part='snippet',
        videoId=video_id,
        maxResults=min(max_results, 100),
        textFormat='plainText'
    ).execute()

    while response:
        for item in response['items']:
            comment = item['snippet']['topLevelComment']['snippet']['textDisplay']
            comments.append(comment)

        # Check for next page token
        if 'nextPageToken' in response and len(comments) < max_results:
            response = youtube.commentThreads().list(
                part='snippet',
                videoId=video_id,
                pageToken=response['nextPageToken'],
                maxResults=min(max_results - len(comments), 100)
            ).execute()
        else:
            break

    return comments

def get_video_info(url):
    from urllib.parse import urlparse, parse_qs
    query = urlparse(url)
    video_id = None
    thumbnail_url = None

    if query.hostname == 'youtu.be':
        video_id = query.path[1:]
    elif query.hostname in {'www.youtube.com', 'youtube.com'}:
        if query.path == '/watch':
            video_id = parse_qs(query.query)['v'][0]
        elif query.path[:7] == '/embed/':
            video_id = query.path.split('/')[2]
        elif query.path[:3] == '/v/':
            video_id = query.path.split('/')[2]

    if video_id:
        thumbnail_url = f'https://img.youtube.com/vi/{video_id}/maxresdefault.jpg'

    return video_id, thumbnail_url

def load_model():
    with open('../pkl/comment_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('../pkl//vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

cmnt_model, td_vectorize = load_model()

def preprocess_text(text):
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()

    tokens = word_tokenize(text.lower())
    filtered_tokens = [lemmatizer.lemmatize(word) for word in tokens if word.isalnum() and word not in stop_words]
    return ' '.join(filtered_tokens)

API_KEY = ''

st.title('YouTube Comment Sentiment Analysis')
st.write('Enter a YouTube video URL and analyze the comments for sentiment:')

youtube_url = st.text_input('Enter YouTube video URL:')

num_comments = st.slider('Number of comments to fetch:', min_value=10, max_value=1000, value=100)

if st.button('Analyze Comments'):
    if youtube_url:
        video_id, thumbnail_url = get_video_info(youtube_url)

        if video_id:
            st.image(thumbnail_url, width=300)  # Display the thumbnail

            comments = fetch_youtube_comments(video_id, API_KEY, num_comments)

            if comments:
                st.write(f"Fetched {len(comments)} comments. Analyzing sentiment...")

                # Preprocess and analyze comments
                processed_comments = [preprocess_text(comment) for comment in comments]
                transformed_comments = td_vectorize.transform(processed_comments)
                predictions_proba = cmnt_model.predict_proba(transformed_comments)

                # Calculate positive and negative sentiments
                positive_count = sum(pred[1] > pred[0] for pred in predictions_proba)
                negative_count = len(predictions_proba) - positive_count

                positive_percentage = (positive_count / len(predictions_proba)) * 100
                negative_percentage = 100 - positive_percentage

                st.write(f"Positive Sentiment: {positive_percentage:.2f}%")
                st.write(f"Negative Sentiment: {negative_percentage:.2f}%")

                # Determine overall sentiment
                sentiment = ""
                if positive_percentage > negative_percentage:
                    sentiment = "Positive"
                elif negative_percentage > positive_percentage:
                    sentiment = "Negative"
                else:
                    sentiment = "Neutral"

                # Display corresponding image based on sentiment
                image_path = f'assets/{1 if sentiment == "Positive" else 2 if sentiment == "Negative" else 3}.png'
                image = Image.open(image_path)
                col1, col2, col3 = st.columns(3)
                col2.image(image, width=250)

                # Visualization
                fig, ax = plt.subplots()
                fig.patch.set_facecolor('#f0f0f0')
                ax.bar(['Positive', 'Negative'], [positive_percentage, negative_percentage], color=['#a6d189', '#e78284'])
                ax.set_ylim(0, 100)
                ax.set_ylabel('Percentage (%)')
                ax.set_title('Overall Sentiment')

                st.pyplot(fig)

                fig, ax = plt.subplots()
                fig.patch.set_facecolor('#f0f0f0')
                ax.pie([positive_percentage, negative_percentage], labels=['Positive', 'Negative'], autopct='%1.1f%%', colors=['#a6d189', '#e78284'])
                ax.set_title('Sentiment Distribution')

                st.pyplot(fig)
            else:
                st.write("No comments found for this video.")
        else:
            st.write("Invalid YouTube URL.")
    else:
        st.write("Please enter a valid YouTube video URL.")
