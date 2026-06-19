# 🕵️ Fake News Detection

A Machine Learning web application that detects whether a news article is **Real** or **Fake** using **Logistic Regression** and **TF-IDF Vectorization**, built with **Streamlit**.

---

## 📌 Table of Contents

- [About the Project](#about-the-project)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [How It Works](#how-it-works)
- [Installation & Setup](#installation--setup)
- [Running the App](#running-the-app)
- [Screenshots](#screenshots)
- [Model Performance](#model-performance)
- [Future Improvements](#future-improvements)

---

## 📖 About the Project

Fake news has become a major problem in today's digital world. This project uses **Natural Language Processing (NLP)** and **Machine Learning** to automatically classify news articles as either **Real** or **Fake**.

You simply paste any news article into the web app, click a button, and the model tells you whether it's real or fake within seconds.

### ✅ Key Features
- Clean and simple web interface built with Streamlit
- Trained on over 40,000 real-world news articles
- Achieves ~98% accuracy on test data
- Fast predictions — results in under a second
- No internet required after setup (runs fully offline)

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| **Python 3.10+** | Programming language |
| **Pandas** | Loading and processing the dataset |
| **Scikit-learn** | TF-IDF Vectorizer + Logistic Regression model |
| **Joblib** | Saving and loading the trained model |
| **Streamlit** | Building the web app interface |
| **NumPy** | Numerical operations |

---

## 📁 Project Structure

```
Fake News Detection/
│
├── Dataset/
│   ├── Fake.csv          # Dataset containing fake news articles
│   └── True.csv          # Dataset containing real news articles
│
├── venv/                 # Virtual environment (auto-created, don't edit)
│
├── train_model.py        # Script to train and save the ML model
├── app.py                # Streamlit web app
├── requirements.txt      # List of required Python libraries
├── lr_model.jb           # Saved Logistic Regression model (auto-created)
└── vectorizer.jb         # Saved TF-IDF Vectorizer (auto-created)
```

> **Note:** `lr_model.jb` and `vectorizer.jb` are automatically generated when you run `train_model.py`. You don't need to create them manually.

---

## 📊 Dataset

The dataset used in this project is the **Fake and Real News Dataset** from Kaggle.

- 📥 **Download:** https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
- **Fake.csv** — Contains ~23,500 fake news articles
- **True.csv** — Contains ~21,400 real news articles
- Each file has columns: `title`, `text`, `subject`, `date`

> After downloading, place both `Fake.csv` and `True.csv` inside the `Dataset/` folder.

---

## ⚙️ How It Works

The project follows a standard Machine Learning pipeline:

```
Raw Text Articles
       ↓
  Data Labeling
  (0=Fake, 1=Real)
       ↓
  Text Cleaning
  (remove stopwords)
       ↓
  TF-IDF Vectorization
  (text → numbers)
       ↓
  Logistic Regression
  (train the model)
       ↓
  Save Model (joblib)
       ↓
  Streamlit Web App
  (load model + predict)
```

### Step-by-step explanation:

1. **Load Data** — Both CSV files are loaded using Pandas and labeled (0 = Fake, 1 = Real)
2. **Combine & Shuffle** — Merged into one DataFrame and shuffled randomly
3. **Split Data** — 80% used for training, 20% for testing
4. **TF-IDF Vectorization** — Converts article text into numerical vectors. Common words like "the", "is" are removed. Rare but important words get higher scores.
5. **Train Model** — Logistic Regression learns the pattern difference between fake and real articles
6. **Save Model** — The trained model and vectorizer are saved using Joblib
7. **Web App** — Streamlit loads the saved model and predicts on new user input

---

## 🚀 Installation & Setup

Follow these steps carefully to set up the project on your machine.

### Prerequisites
- Python 3.10 or above → https://python.org/downloads
- VS Code (recommended) → https://code.visualstudio.com

---

### Step 1 — Create Project Folder

Create a folder called `Fake News Detection` on your Desktop. Inside it, create a subfolder called `Dataset`.

---

### Step 2 — Download Dataset

Download `Fake.csv` and `True.csv` from Kaggle and place them inside the `Dataset/` folder.

---

### Step 3 — Create a Virtual Environment

Open VS Code, open the terminal (View → Terminal), and run:

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

You'll see `(venv)` at the start of your terminal — that means it's active.

---

### Step 4 — Install Dependencies

Make sure `requirements.txt` is in your main project folder (not inside `Dataset/`), then run:

```bash
pip install -r requirements.txt
```

---

### Step 5 — Train the Model

Run the training script to build and save the model:

```bash
python train_model.py
```

You'll see the model accuracy printed (~98%) and two new files will appear:
- `lr_model.jb`
- `vectorizer.jb`

---

## ▶️ Running the App

After training the model, start the web app:

```bash
streamlit run app.py
```

Your browser will automatically open at:
```
http://localhost:8501
```

Paste any news article into the text box and click **🔍 Check News** to get the result.

---

## 📈 Model Performance

| Metric | Score |
|---|---|
| **Accuracy** | ~98% |
| **Algorithm** | Logistic Regression |
| **Vectorizer** | TF-IDF (max_df=0.7, English stopwords removed) |
| **Train/Test Split** | 80% / 20% |

---

## 🔮 Future Improvements

- [ ] Add support for URL input (paste a news link instead of full text)
- [ ] Try deep learning models like LSTM or BERT for higher accuracy
- [ ] Add confidence score (e.g., "87% likely Fake")
- [ ] Support multiple languages
- [ ] Deploy the app online using Streamlit Cloud

---


