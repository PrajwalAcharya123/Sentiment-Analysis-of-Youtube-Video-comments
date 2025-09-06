# Sentiment Analysis of YouTube Video Comments

## 📌 Project Overview
This project is an **interactive sentiment analysis application** that predicts the sentiment (Positive, Negative, or Neutral) of text entered by the user.  
The text can be any sentence or phrase extracted from YouTube comments. The model uses **Natural Language Processing (NLP)** techniques to preprocess text and classify sentiment.

---

## 🎯 Features
- Accepts **user input** (words or sentences) from YouTube comments.
- Predicts sentiment as **Positive**, **Negative**, or **Neutral**.
- Uses **Machine Learning models** such as Logistic Regression and Naive Bayes.
- Supports text preprocessing:
  - Tokenization
  - Stopword removal
  - Lemmatization
  - TF-IDF vectorization
- Displays results in an easy-to-understand format.

---

## 🛠 Tech Stack
- **Programming Language:** Python 3.x
- **Libraries:**
  - `nltk` – Natural Language Toolkit for text preprocessing
  - `scikit-learn` – ML algorithms and vectorization
  - `matplotlib` – Data visualization
  - `pickle` – Model and vectorizer persistence
- **Environment:** Virtual Environment (`venv`)
- **Data Source:** YouTube comments dataset (pre-collected or via API)

---

## 📂 Project Structure
```
final_project-main/
│── frontend/                # Application interface code
│── manual/                  # Experimentation scripts & models
│── pkl/                     # Pre-trained model and vectorizer files
│── training/                # Model training scripts and datasets
│── output/                  # Output results
│── README.md                # Project documentation
│── sentiment_analysis_of_youtube_videos.ipynb  # Main Jupyter Notebook
│── requirements.txt         # Dependencies list
```

---

## 🚀 Installation & Setup
1. **Clone the repository**
   ```bash
   git clone https://github.com/YourUsername/Sentiment-Analysis-of-Youtube-Video-comments.git
   cd Sentiment-Analysis-of-Youtube-Video-comments
   ```

2. **Create & activate virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate   # Linux/Mac
   venv\Scripts\activate      # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download necessary NLTK datasets**
   ```bash
   python -m nltk.downloader stopwords
   python -m nltk.downloader wordnet omw-1.4
   ```

---

## 📌 Usage
1. **Run the application**
   ```bash
   cd frontend
   python app.py
   ```
2. Enter a sentence or phrase (e.g., *"I love this video!"*).
3. The application will display:
   - Predicted sentiment (Positive / Negative / Neutral)
   - Confidence score

---

## 📊 Example
**Input:**  
```
This tutorial was extremely helpful!
```
**Output:**  
```
Sentiment: Positive  
Confidence: 92.4%
```

---

## 🔮 Future Improvements
- Integrate **YouTube API** for automatic comment extraction.
- Improve model with **deep learning** (e.g., LSTM, BERT).
- Deploy as a **web app** for easier access.
- Add **batch processing** for multiple comments at once.

---


## 🙌 Acknowledgements
- [NLTK](https://www.nltk.org/) – for text preprocessing tools
- [Scikit-learn](https://scikit-learn.org/) – for ML algorithms
- [YouTube API](https://developers.google.com/youtube) – for data source
