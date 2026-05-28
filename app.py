import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Read dataset
data = pd.read_csv("emails.csv")

# Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data["text"])

# Labels
y = data["label"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# User input
email = input("Enter email text: ")

# Predict
test = vectorizer.transform([email])
result = model.predict(test)

print("Prediction:", result[0])