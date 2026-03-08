# 🌸 Iris Flower Species Predictor

A beginner-friendly machine learning project that predicts the species of an Iris flower based on its physical measurements using **TensorFlow**.

This project trains a simple neural network on the classic Iris dataset and allows users to input flower measurements interactively through the terminal to get predictions.

---

## 📊 Dataset

The model is trained using the **Iris dataset**, a well-known dataset in machine learning containing measurements of three Iris species:

* Setosa
* Versicolor
* Virginica

Each flower sample includes four features:

* Sepal length
* Sepal width
* Petal length
* Petal width

---

## 🧠 Technologies Used

* Python
* TensorFlow
* Scikit-learn
* NumPy
* Pandas
* Matplotlib

---

## ⚙️ Machine Learning Workflow

The program follows a typical machine learning pipeline:

1. Load the Iris dataset
2. Convert data into a DataFrame for inspection
3. Split data into training and testing sets
4. Build a neural network model
5. Train the model
6. Evaluate model performance
7. Visualize training accuracy
8. Allow interactive predictions through the terminal

---

## 📂 Project Structure

```
iris-ml-project
│
├── iris_ml_interactive.py
├── README.md
└── requirements.txt
```

---

## 🚀 How to Run the Project

### 1. Clone the repository

```
git clone https://github.com/yourusername/iris-ml-project.git
cd iris-ml-project
```

### 2. Create a virtual environment

```
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```
pip install tensorflow scikit-learn pandas matplotlib numpy
```

### 4. Run the program

```
python iris_ml_interactive.py
```

---

## 🧪 Example Input

```
Sepal length (cm): 5.1
Sepal width (cm): 3.5
Petal length (cm): 1.4
Petal width (cm): 0.2
```

### Output

```
Predicted species: setosa
```

---

## 📈 Example Output Graph

During training, the program plots training accuracy vs validation accuracy so you can visualize how the model learns over time.

---

## 🎯 Learning Goals

This project demonstrates:

* Basic machine learning workflow
* Neural network construction with TensorFlow
* Dataset preprocessing
* Model evaluation
* Interactive prediction systems

This project is intended for **beginners learning machine learning with Python**.

---

## 📌 Future Improvements

Possible improvements to the project:

* Add a web interface using Flask
* Save and load trained models
* Add dataset visualization
* Deploy the model as a small web application

---

## 👨‍💻 Author

Nyi Nyi Lwin
Master’s Student in Computer Science
