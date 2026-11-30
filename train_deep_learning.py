import joblib
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

from tensorflow import keras
from tensorflow.keras import layers

# 1. Load the Banking77 training dataset
train_data = pd.read_csv("data/banking77_train.csv")

X = train_data["text"].astype(str)
y = train_data["category"]

# 2. Encode the intent categories
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# 3. Split data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# 4. Convert text into numerical sequences
text_vectorizer = layers.TextVectorization(
    max_tokens=10000,
    output_mode="int",
    output_sequence_length=40
)

text_vectorizer.adapt(X_train.to_numpy())

# 5. Build the neural network
model = keras.Sequential([
    keras.Input(shape=(), dtype=tf.string),
    text_vectorizer,
    layers.Embedding(
        input_dim=len(text_vectorizer.get_vocabulary()),
        output_dim=64,
        mask_zero=True
    ),
    layers.GlobalAveragePooling1D(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(77, activation="softmax")
])

# 6. Configure the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 7. Train the neural network
early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

history = model.fit(
    X_train.to_numpy(),
    y_train,
    validation_data=(X_val.to_numpy(), y_val),
    epochs=15,
    batch_size=32,
    callbacks=[early_stopping]
)

# 8. Evaluate validation performance
y_probabilities = model.predict(X_val.to_numpy())
y_predictions = y_probabilities.argmax(axis=1)

accuracy = accuracy_score(y_val, y_predictions)

print("\nDeep Learning Validation Accuracy:")
print(f"{accuracy:.4f} ({accuracy * 100:.2f}%)")

print("\nClassification Report:")
print(classification_report(
    y_val,
    y_predictions,
    labels=range(len(label_encoder.classes_)),
    target_names=label_encoder.classes_,
    zero_division=0
))

# 9. Save the trained model
model.save("models/banking77_deep_learning.keras")

print("\nDeep Learning model saved successfully.")

# 10. Save the label encoder
joblib.dump(label_encoder, "models/banking77_label_encoder.pkl")

print("Label encoder saved successfully.")