import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np


# -------------------------------
# Load and preprocess MNIST
# -------------------------------
def get_mnist_data():
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # normalize to [0,1]
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    return (x_train, y_train), (x_test, y_test)


# -------------------------------
# Build CNN model for MNIST
# -------------------------------
def build_model():
    model = keras.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation='relu'),
        layers.MaxPool2D(),
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPool2D(),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# -------------------------------
# Partition dataset into clients (IID)
# -------------------------------
def partition_data_iid(x, y, num_clients=5, seed=42):
    np.random.seed(seed)
    data_per_client = len(x) // num_clients
    client_data = []

    idx = np.arange(len(x))
    np.random.shuffle(idx)

    for i in range(num_clients):
        start = i * data_per_client
        end = (i + 1) * data_per_client if i < num_clients - 1 else len(x)
        sel = idx[start:end]
        client_data.append((x[sel], y[sel]))

    return client_data
