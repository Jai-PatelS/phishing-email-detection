import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# Sample dataset
data = {
    "text": [
        "Your bank account is locked. Click here to verify immediately.",
        "Congratulations! You won a lottery. Claim your prize now.",
        "Urgent action required. Verify your account now.",
        "Meeting scheduled for tomorrow at 10 AM.",
        "Please find the attached project report.",
        "Your order has been shipped successfully.",
        "Update your password immediately by clicking this link.",
        "Free gift card available. Click here now.",
        "Team meeting postponed until next week.",
        "Thank you for your application."
    ],
    "label": [
        "phishing",
        "phishing",
        "phishing",
        "safe",
        "safe",
        "safe",
        "phishing",
        "phishing",
        "safe",
        "safe"
    ]
}

# Create DataFrame
df = pd.DataFrame(data)

# Convert text into numerical features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", round(accuracy * 100, 2), "%")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Test custom email
print("\n----- Email Prediction -----")
email = input("Enter an email message: ")

email_features = vectorizer.transform([email])
prediction = model.predict(email_features)

print("\nResult:", prediction[0].upper())

if prediction[0] == "phishing":
    print("⚠ Warning: This email may be a phishing attempt.")
else:
    print("✓ This email appears to be safe.")