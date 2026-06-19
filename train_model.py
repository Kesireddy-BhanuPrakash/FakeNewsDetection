import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

fake_df = pd.read_csv("Dataset/Fake.csv")
true_df = pd.read_csv("Dataset/True.csv")

fake_df["label"] = 0
true_df["label"] = 1

df = pd.concat([fake_df, true_df], ignore_index = True)

df = df[["text", "label"]]

df = df.dropna()

df = df.sample(frac = 1, random_state = 42).reset_index(drop = True)

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

vectorizer = TfidfVectorizer(stop_words = "english", max_df = 0.7)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

predictions = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

joblib.dump(model, "lr_model.jb")
joblib.dump(vectorizer, "vectorizer.jb")

print("✅ Model saved as lr_model.jb")
print("✅ Vectorizer saved as vectorizer.jb")