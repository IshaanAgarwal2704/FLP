import tensorflow as tf

# Load the final renamed global model
model = tf.keras.models.load_model(
    "C:/Users/ishaa/Desktop/FLP/saved_models/global_model.h5"
)

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save the TFLite file next to it
with open("C:/Users/ishaa/Desktop/FLP/saved_models/global_model.tflite", "wb") as f:
    f.write(tflite_model)

print("TFLite model saved as global_model.tflite")
