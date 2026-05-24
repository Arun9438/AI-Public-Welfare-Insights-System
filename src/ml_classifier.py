import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

print("🤖 Loading dataset and initializing classification modules...")

# Load the data
df = pd.read_csv("data/synthetic_citizen_feedback.csv")

X = df['Citizen_Feedback']
y = df['True_Sentiment']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Engineering (Vectorization)
tfidf = TfidfVectorizer(stop_words='english')
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Train Classifier
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Evaluate
y_pred = model.predict(X_test_tfidf)
print("\n--- 🎯 System Success! ---")
print(f"Model Baseline Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("--------------------------")