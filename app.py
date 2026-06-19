import streamlit as st
import joblib

model = joblib.load("lr_model.jb")
vectorizer = joblib.load("vectorizer.jb")

st.set_page_config(page_title="Fake News Detector", layout = "centered")

st.markdown(
  "<h1 style= 'text-align:center; color:#FF4B4B; '>🕵️ Fake News Detector</h1>",
  unsafe_allow_html=True
)

st.markdown(
  "<p style = 'text-align:center;'>Paste a news article to find out if it is <b>Real</b> or <b>Fake</b>.</p>",
  unsafe_allow_html=True
)

news_input = st.text_area(
  "📰 Paste News Article Here",
  placeholder="Copy and paste any news article...",
  height=250
)

if st.button("🔍 Check News"):
  if news_input.strip():

    transformed_input = vectorizer.transform([news_input])

    prediction = model.predict(transformed_input)

    if prediction[0] == 1:
      st.success("✅ This news appears to be REAL.")

    else:
      st.error("🚨 This news appears to be FAKE.")

  else:
    st.warnings("⚠️ Please paste a news article first.")
    
