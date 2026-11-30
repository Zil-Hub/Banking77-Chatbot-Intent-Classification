

import tensorflow as tf
import joblib
from tensorflow import keras

# 1. Load the saved neural network
model = keras.models.load_model("models/banking77_deep_learning.keras")

# 2. Load the saved label encoder
label_encoder = joblib.load("models/banking77_label_encoder.pkl")

# 3. Ask the user to enter a banking question
question = input("\nEnter a banking question: ")

# 4. Convert the question into a TensorFlow string tensor
question_tensor = tf.constant([question], dtype=tf.string)

# 5. Make a prediction
probabilities = model.predict(question_tensor, verbose=0)

predicted_index = probabilities.argmax(axis=1)[0]

# 6. Convert the prediction into an intent name
predicted_intent = label_encoder.inverse_transform(
    [predicted_index]
)[0]

confidence = probabilities[0][predicted_index] * 100

# 7. Display the result
print("\nCUSTOMER QUERY RESULT")
print("---------------------")
print("Customer question:", question)
print("Predicted intent:", predicted_intent)
print(f"Prediction confidence: {confidence:.2f}%")
