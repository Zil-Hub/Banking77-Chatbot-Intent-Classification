import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load the official training dataset
train_data = pd.read_csv("data/banking77_train.csv")

# Separate input text (X) and target categories (y)
X = train_data["text"]
y = train_data["category"]

# Convert category names into numerical labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Split training data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# Display the results
print("Training examples:", len(X_train))
print("Validation examples:", len(X_val))
print("Number of intent categories:", len(label_encoder.classes_))

print("\nOriginal text example:")
print(X_train.iloc[0])

print("\nEncoded intent label:")
print(y_train[0])

# Logistic Regression model using TF-IDF. Converts text into numerical features
from sklearn.feature_extraction.text import TfidfVectorizer

# Create TF-IDF vectorizer
tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words="english"
)

# Learn vocabulary and transform training text
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)

# Transform validation text using the same vocabulary
X_val_tfidf = tfidf_vectorizer.transform(X_val)

# Display feature dimensions
print("\nTF-IDF training shape:", X_train_tfidf.shape)
print("TF-IDF validation shape:", X_val_tfidf.shape)

# Display some learned vocabulary terms
print("\nExample vocabulary terms:")
print(list(tfidf_vectorizer.vocabulary_.keys())[:20])


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Create Logistic Regression model
logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# Train the model
logistic_model.fit(X_train_tfidf, y_train)

# Predict validation labels
y_val_pred = logistic_model.predict(X_val_tfidf)

# Calculate accuracy
accuracy = accuracy_score(y_val, y_val_pred)

print("\nLogistic Regression Validation Accuracy:")
print(f"{accuracy:.4f}")

# Display precision, recall and F1-score
print("\nClassification Report:")
print(classification_report(
    y_val,
    y_val_pred,
    target_names=label_encoder.classes_
))

# Save the Logistic Regression model
joblib.dump(
    logistic_model,
    "models/banking77_logistic_regression.pkl"
)

# Save the TF-IDF vectorizer
joblib.dump(
    tfidf_vectorizer,
    "models/banking77_tfidf_vectorizer.pkl"
)

print("Logistic Regression model saved.")
print("TF-IDF vectorizer saved.")