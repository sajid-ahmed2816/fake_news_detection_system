import streamlit as st
import joblib

# Load trained machine learning model
model = joblib.load("models/best_model.pkl")

# Load TF-IDF vectorizer
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Configure Streamlit page
st.set_page_config(
  page_title="Fake News Detection System",
  page_icon="📰",
  layout="centered"
)

# Application title
st.title("📰 Fake News Detection System")

# Application description
st.write("Enter a news article below to check whether it is Fake News or Real News.")

# Add a visual divider
st.divider()

# Project introduction
st.markdown("""
This application uses **Natural Language Processing (NLP)** 
and a **Machine Learning model (Linear SVM)** to classify 
news articles as Fake or Real.

Enter a news article below and click the Detect News button 
to get the prediction.
""")

# Input field for news article
news_text = st.text_area(
  "Enter News Article:",
  height=250,
  placeholder="Paste your news article here..."
)

# Prediction button
if st.button("Detect News"):

  if news_text.strip():
    # Convert input text into TF-IDF features
    transformed_text = vectorizer.transform([news_text])

    # Predict news category
    prediction = model.predict(transformed_text)

    # Display prediction result
    
    if prediction[0] == 0:
      st.error("🚨 FAKE NEWS DETECTED")
    
    else:
      st.success("✅ REAL NEWS DETECTED")
 
  else:
    st.warning("Please enter a news article first.")
    
# About section
st.divider()

with st.expander("About This Project"):
    st.write("""
    This Fake News Detection System was developed using
    Natural Language Processing and Machine Learning.

    **Technologies Used:**
    - Python
    - Pandas
    - Scikit-learn
    - NLTK
    - TF-IDF Vectorization
    - Linear Support Vector Machine (SVM)
    - Streamlit

    **Dataset:** Real and Fake News Dataset

    **Best Model:** Linear SVM
    """)