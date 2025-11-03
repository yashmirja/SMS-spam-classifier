📩 SMS Spam Classifier App

The SMS Spam Classifier App is a simple and powerful web application built using Machine Learning and Natural Language Processing (NLP) techniques to detect whether a given message is Spam or Ham (Not Spam).

It provides both single message prediction and bulk prediction features through a clean, interactive Streamlit interface.

🚀 Features

🔹 Single Message Prediction – Enter a message to instantly check if it’s spam.

🔹 Bulk Prediction – Upload a CSV file containing text messages for spam detection in bulk.

🔹 Automatic Column Detection – Detects the message column automatically (no need to name it “message”).

🔹 User-Friendly Interface – Simple, clean, and responsive Streamlit UI.

🔹 Real-Time Results – Fast predictions powered by trained ML models.

🧠 Technologies Used

Python – Core programming language

Streamlit – Web app framework

Scikit-learn – Machine Learning model training and prediction

NLTK – Text preprocessing and NLP tasks

Pandas – Data manipulation and analysis

TF-IDF Vectorizer – Text-to-numeric feature extraction

🧩 Machine Learning Algorithm

The app uses the Multinomial Naive Bayes algorithm — a popular choice for text classification tasks.
It processes messages by:

Cleaning and lowercasing text

Removing punctuation, stopwords, and special characters

Applying stemming using NLTK

Converting text into numerical features using TF-IDF

Classifying the message as Spam or Ham

⚙️ Installation & Setup

Clone this repository:

git clone https://github.com/yourusername/sms-spam-classifier.git
cd sms-spam-classifier


Install dependencies:

pip install -r requirements.txt


Run the app:

streamlit run app.py


Open the local URL shown in the terminal (usually http://localhost:8501).

📊 Dataset

The model is trained on the popular Spam SMS Dataset available on Kaggle, containing thousands of labeled spam and ham messages.

🎯 Project Objective

To develop an intelligent system that detects and filters spam messages automatically using NLP and ML techniques, improving communication reliability and data security.

🏁 Conclusion

This project demonstrates the practical application of NLP and machine learning in real-world spam detection. It is simple, fast, and effective — a great learning project for beginners in Data Science and AI.
