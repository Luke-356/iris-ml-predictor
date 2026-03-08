# iris_ml_interactive.py
# Beginner-friendly ML project with interactive prediction

# ------------------------------
# Step 1: Import libraries
# ------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models

# ------------------------------
# Step 2: Load the dataset
# ------------------------------
iris = load_iris()
X = iris.data
y = iris.target

df = pd.DataFrame(X, columns=iris.feature_names)
df['species'] = y
print("First 5 rows of dataset:")
print(df.head())

# ------------------------------
# Step 3: Split the dataset
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# ------------------------------
# Step 4: Build the neural network
# ------------------------------
model = models.Sequential([
    layers.Dense(16, activation='relu', input_shape=(X_train.shape[1],)),
    layers.Dense(16, activation='relu'),
    layers.Dense(3, activation='softmax')
])

# ------------------------------
# Step 5: Compile the model
# ------------------------------
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ------------------------------
# Step 6: Train the model
# ------------------------------
history = model.fit(
    X_train, y_train,
    epochs=50,
    validation_split=0.2,
    verbose=1
)

# ------------------------------
# Step 7: Evaluate the model
# ------------------------------
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\nTest accuracy: {test_acc:.2f}")

# ------------------------------
# Step 8: Visualize training
# ------------------------------
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Model Accuracy During Training')
plt.legend()
plt.show()

# ------------------------------
# Step 9: Interactive prediction
# ------------------------------
print("\n=== Interactive Iris Prediction ===")
print("Enter your flower measurements to predict its species.\n")

while True:
    try:
        # Ask user for measurements
        sepal_length = float(input("Sepal length (cm): "))
        sepal_width  = float(input("Sepal width (cm): "))
        petal_length = float(input("Petal length (cm): "))
        petal_width  = float(input("Petal width (cm): "))

        # Create a NumPy array for the model
        sample = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        prediction = model.predict(sample)
        predicted_class = iris.target_names[np.argmax(prediction)]

        print(f"\nPredicted species: {predicted_class}\n")

        # Ask if user wants to continue
        cont = input("Predict another flower? (y/n): ").strip().lower()
        if cont != 'y':
            print("Goodbye!")
            break

    except ValueError:
        print("Invalid input. Please enter numbers only.\n")