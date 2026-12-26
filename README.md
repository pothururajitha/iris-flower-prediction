# 🌸 Iris Flower Prediction Web App

## Project Description
This project uses Machine Learning to predict Iris flower species based on four flower measurements.

The application is developed using Python, Scikit-learn and Gradio.

## Features
- Predict Iris flower species.
- Simple web interface.
- Displays prediction confidence.
- Validates user inputs.
- Shows helpful error messages.

## Dataset Information
- Dataset: Iris Flower Dataset
- Source: Scikit-learn
- Total Samples: 150
- Features: 4
- Classes: Setosa, Versicolor and Virginica.

## Machine Learning Algorithm
Random Forest Classifier.

## Model Evaluation
- Accuracy: Add the actual accuracy printed by train_model.py.
- Precision: Add measured result.
- Recall: Add measured result.
- F1-score: Add measured result.

## Model Card

### Purpose
To classify Iris flowers into three species using their measurements.

### Training Data
The model uses the built-in Iris dataset from Scikit-learn.

### Limitations
1. The model only recognises three Iris species.
2. Predictions may be inaccurate for unusual or incorrect measurements.
3. The model is trained on a small dataset of 150 samples.

### Where Not to Use
This model should not be used for professional botanical research or identifying plant species outside its training classes.

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Run the Project

First train the model:

```bash
python train_model.py
```

Then start the web application:

```bash
python app.py
```

## Screenshots

### 1. Valid Input Prediction

![Valid Input](screenshots/valid-input.png)

### 2. Invalid Input Message

![Invalid Input](screenshots/invalid-input.png)

## Technologies Used
- Python
- Machine Learning
- Scikit-learn
- Random Forest
- Gradio
- NumPy
- Joblib

## Author
Pothuru Rajitha