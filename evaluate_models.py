import matplotlib.pyplot as plt
import os

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import tensorflow as tf
import pandas as pd
import numpy as np
import joblib
from tensorflow import keras
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load the official Banking77 test dataset
test_data = pd.read_csv("data/banking77_test.csv")

X_test = test_data["text"].astype(str)
y_test = test_data["category"]

# 2. Load the saved label encoder
label_encoder = joblib.load("models/banking77_label_encoder.pkl")

# Encode the official test labels
y_test_encoded = label_encoder.transform(y_test)

# 3. Load Logistic Regression and TF-IDF
logistic_model = joblib.load("models/banking77_logistic_regression.pkl")
tfidf_vectorizer = joblib.load("models/banking77_tfidf_vectorizer.pkl")

# 4. Evaluate Logistic Regression
X_test_tfidf = tfidf_vectorizer.transform(X_test)

logistic_predictions = logistic_model.predict(X_test_tfidf)

logistic_accuracy = accuracy_score(
    y_test_encoded,
    logistic_predictions
)

# 5. Load and evaluate Deep Learning model
deep_model = keras.models.load_model(
    "models/banking77_deep_learning.keras"
)

test_tensor = tf.constant(X_test.to_numpy(), dtype=tf.string)
deep_probabilities = deep_model.predict(test_tensor, verbose=0)

deep_predictions = np.argmax(deep_probabilities, axis=1)

deep_accuracy = accuracy_score(
    y_test_encoded,
    deep_predictions
)

# 6. Display results
print("\nOFFICIAL TEST SET RESULTS")
print("------------------------")

print(f"Logistic Regression: {logistic_accuracy:.4f} "
      f"({logistic_accuracy * 100:.2f}%)")

print(f"Deep Learning:       {deep_accuracy:.4f} "
      f"({deep_accuracy * 100:.2f}%)")

print("\nDeep Learning Classification Report:")
print(classification_report(
    y_test_encoded,
    deep_predictions,
    labels=range(len(label_encoder.classes_)),
    target_names=label_encoder.classes_,
    zero_division=0
))

# 7. Additional evaluation metrics

models = {
    "Logistic Regression": logistic_predictions,
    "Deep Learning": deep_predictions
}

for model_name, predictions in models.items():

    print(f"\n{model_name.upper()} ADDITIONAL METRICS")
    print("------------------------")

    print(f"Precision: {precision_score(y_test_encoded, predictions, average='macro', zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test_encoded, predictions, average='macro', zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(y_test_encoded, predictions, average='macro', zero_division=0):.4f}")

# 8. Generate confusion matrices

os.makedirs("graphs", exist_ok=True)

models = {
    "Logistic Regression": logistic_predictions,
    "Deep Learning": deep_predictions
}

for model_name, predictions in models.items():

    cm = confusion_matrix(
        y_test_encoded,
        predictions,
        labels=range(len(label_encoder.classes_))
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_encoder.classes_
    )

    fig, ax = plt.subplots(figsize=(22, 20))

    display.plot(
        ax=ax,
        xticks_rotation="vertical",
        cmap="Blues",
        include_values=False
    )

    ax.set_title(f"{model_name} Confusion Matrix")

    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")
    plt.savefig(
        f"graphs/{filename}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print(f"\nSaved {model_name} confusion matrix.")

# 9. Model performance comparison graph

metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

logistic_scores = [0.8084, 0.8238, 0.8084, 0.8079]
deep_learning_scores = [0.8614, 0.8675, 0.8614, 0.8616]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(
    x - width / 2,
    logistic_scores,
    width,
    label="Logistic Regression"
)

bars2 = ax.bar(
    x + width / 2,
    deep_learning_scores,
    width,
    label="Deep Learning"
)

ax.set_ylabel("Score")
ax.set_title("Model Performance Comparison")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1)
ax.legend()

ax.bar_label(bars1, fmt="%.3f", padding=3)
ax.bar_label(bars2, fmt="%.3f", padding=3)

plt.tight_layout()

plt.savefig(
    "graphs/model_comparison.png",
    dpi=300
)

plt.close()

print("\nModel comparison graph saved.")