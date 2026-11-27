import json
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os

import argparse

def main():
    parser = argparse.ArgumentParser(description="Train Sign Language Gesture Model")
    parser.add_argument("--data", type=str, default="dataset_landmarks.json", help="Path to JSON dataset (default: dataset_landmarks.json)")
    args = parser.parse_args()
    
    DATA_FILE = args.data
    MODEL_FILE = 'model.keras'

    if not os.path.exists(DATA_FILE):
        print(f"Error: {DATA_FILE} not found. Please run extract_landmarks.py or record data first.")
        # Fallback to the other file if default was used
        if DATA_FILE == "dataset_landmarks.json" and os.path.exists("training_data.json"):
            print("Falling back to training_data.json...")
            DATA_FILE = "training_data.json"
        else:
            return

    with open(DATA_FILE, 'r') as f:
        data = json.load(f)

    if not data:
        print("Training data is empty.")
        return

    X = []
    y = []

    for item in data:
        landmarks = item.get('landmarks')
        label = item.get('label')
        if landmarks and label and len(landmarks) == 63:
            X.append(landmarks)
            y.append(label)

    X = np.array(X)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    num_classes = len(label_encoder.classes_)
    
    # Convert to categorical (one-hot)
    y_categorical = tf.keras.utils.to_categorical(y_encoded, num_classes)

    # Split into train and validation
    X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

    print(f"Loaded {len(X)} samples across {num_classes} classes: {label_encoder.classes_}")

    # Build the Model
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(256, activation='relu', input_shape=(63,)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Train
    print("Training model...")
    model.fit(X_train, y_train, epochs=60, validation_data=(X_test, y_test), batch_size=64)

    # Save
    model.save(MODEL_FILE)
    print(f"Model saved to {MODEL_FILE}")

    # Save the label encoder classes to be loaded by app.py
    with open('classes.json', 'w') as f:
        json.dump(label_encoder.classes_.tolist(), f)
    print("Saved classes.json")

if __name__ == '__main__':
    main()
