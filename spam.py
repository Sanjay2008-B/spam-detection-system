from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Training data
emails = [
    "Win money now",
    "Limited offer claim prize",
    "Congratulations you won lottery",
    "Meeting schedule for tomorrow",
    "Project discussion today",
    "Let's have lunch together"
]

labels = ["spam", "spam", "spam", "not spam", "not spam", "not spam"]

# Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

# Train model
model = MultinomialNB()
model.fit(X, labels)

# User input
msg = input("Enter email message: ")

# Convert input
msg_vector = vectorizer.transform([msg])

# Prediction
result = model.predict(msg_vector)

print("Prediction:", result[0])