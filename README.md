# 🧠 Student Depression Predictor

## 📌 About the Project

Student Depression Predictor is a Machine Learning-based web application developed using Python and Streamlit. It predicts the likelihood of depression among students based on different factors related to their academic performance, lifestyle, personal background and mental health history.

The project uses a Random Forest Classifier to make predictions and provides an interactive interface where users can enter their details and view the prediction results.

## 🎯 Project Objectives

- To understand the factors associated with student depression.
- To apply Machine Learning algorithms for prediction.
- To compare different classification models.
- To explore relationships between student characteristics and depression rates.
- To build a simple and interactive web application for prediction.

## ✨ Features

- **Depression Prediction:** Predicts the likelihood of depression using a Random Forest model.
- **Test with Presets:** Tests the model using sample records from the test dataset.
- **Model Comparison:** Compares KNN, Naive Bayes, Decision Tree and Random Forest algorithms.
- **Data Exploration:** Displays depression rates based on different student-related factors.
- **Model Evaluation:** Shows Accuracy, Precision and Recall.
- **Feature Importance:** Displays the most important features influencing model predictions.

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Machine Learning
- Random Forest Classifier
- Matplotlib / Data Visualization

## 🤖 Machine Learning Models

The project compares four classification algorithms:

1. K-Nearest Neighbors (KNN)
2. Naive Bayes
3. Decision Tree
4. Random Forest

Random Forest is used as the primary prediction model.

### Model Workflow

1. Load the student depression dataset.
2. Handle missing values.
3. Remove unnecessary columns.
4. Perform categorical encoding using One-Hot Encoding.
5. Split the dataset into training and testing sets (80:20).
6. Apply feature scaling using StandardScaler.
7. Train the classification models.
8. Evaluate model performance using different metrics.
9. Generate predictions through the Streamlit application.

## 📊 Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/student-depression-predictor.git
```

### 2. Navigate to the Project Folder

```bash
cd student-depression-predictor
```

### 3. Install Required Libraries

```bash
pip install streamlit pandas scikit-learn
```

### 4. Add the Dataset

Place `Student_Depression_Dataset.csv` in the same folder as `app.py`.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 📁 Project Structure

```text
Student-Depression-Predictor/
│
├── app.py
├── Student_Depression_Dataset.csv
├── README.md
└── requirements.txt
```

## ⚠️ Disclaimer

This application is developed for educational and learning purposes. The predictions are based on patterns in the available dataset and should not be considered a medical diagnosis or a substitute for professional mental health advice.

## 👩‍💻 Developed By

**Arshiya C**

B.Tech Computer Science and Engineering
