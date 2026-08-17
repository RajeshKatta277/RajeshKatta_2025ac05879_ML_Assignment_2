# Bank Marketing Classification – ML Assignment 2

## 1. Problem Statement

The objective of this project is to predict whether a client will subscribe to a term deposit based on information collected during a bank's marketing campaign.

This is a **binary classification problem**, where the target variable indicates whether the client subscribed to a term deposit (`yes` or `no`).

A reliable predictive model can help the bank identify customers who are more likely to subscribe, allowing the bank to focus its marketing efforts on potential customers and improve campaign efficiency.

---

## 2. Dataset Description

The project uses the **Bank Marketing Dataset** from the UCI Machine Learning Repository.

- **Dataset:** `bank.csv`
- **Number of instances:** 45,211
- **Number of input features:** 16
- **Target variable:** `deposit`
- **Problem type:** Binary classification
- **Target classes:** `yes` / `no`

The dataset contains customer and campaign-related information such as:

- Age
- Job
- Marital status
- Education
- Account balance
- Default status
- Housing loan
- Personal loan
- Contact method
- Day and month of contact
- Duration of the contact
- Number of contacts during the campaign
- Number of previous contacts
- Previous campaign outcome

The target variable, `deposit`, indicates whether the client subscribed to a term deposit.

---

## 3. Models Used

Five machine learning classification models were implemented and evaluated:

1. Logistic Regression
2. Decision Tree
3. K-Nearest Neighbors (KNN)
4. Naive Bayes
5. Random Forest

The models were evaluated using the following metrics:

- Accuracy
- AUC Score
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

### Model Performance

| ML Model | Accuracy | AUC Score | Precision | Recall | F1 Score | MCC Score |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7971 | 0.8729 | 0.7957 | 0.7694 | 0.7823 | 0.5928 |
| Decision Tree | 0.7828 | 0.7808 | 0.7868 | 0.7429 | 0.7642 | 0.5640 |
| KNN | 0.7900 | 0.8520 | 0.7966 | 0.7476 | 0.7713 | 0.5785 |
| Naive Bayes | 0.7515 | 0.8110 | 0.7216 | 0.7741 | 0.7469 | 0.5045 |
| **Random Forest** | **0.8509** | **0.9156** | **0.8269** | **0.8667** | **0.8463** | **0.7024** |

---

## 4. Model Observations

### Logistic Regression

Logistic Regression achieved an accuracy of **79.71%** and an AUC of **0.8729**. It provides a relatively balanced precision and recall and performs well despite being a linear model.

### Decision Tree

The Decision Tree achieved an accuracy of **78.28%** and an AUC of **0.7808**. Although it can capture non-linear relationships, its performance was lower than the ensemble-based Random Forest. Decision Trees can also be prone to overfitting without appropriate regularization.

### K-Nearest Neighbors

KNN achieved an accuracy of **79.00%** and an AUC of **0.8520**. The model performed reasonably well, although its performance can be affected by the representation and scaling of the input features, particularly when categorical variables are encoded into a larger feature space.

### Naive Bayes

Naive Bayes achieved the lowest accuracy at **75.15%**. Its recall of **77.41%** was relatively high, but its precision was lower at **72.16%**. This indicates that the model identifies a reasonable number of positive cases but also generates more false positives.

### Random Forest

Random Forest was the best-performing model across the main evaluation metrics.

It achieved:

- **Accuracy:** 85.09%
- **AUC:** 0.9156
- **Precision:** 82.69%
- **Recall:** 86.67%
- **F1 Score:** 84.63%
- **MCC:** 0.7024

The ensemble approach allows Random Forest to capture non-linear relationships and interactions between features more effectively than the other evaluated models.

### Overall Winner

**Random Forest** was selected as the final model because it achieved the strongest overall performance across accuracy, AUC, F1 score, recall, and MCC.

---

## 5. Live Streamlit Application

The trained models are integrated into an interactive Streamlit application.

**Live Application:**  
[Open Streamlit App](https://rajeshkatta2025ac05879mlassignment2.streamlit.app/)


---

## 6. GitHub Repository

**GitHub Repository:**  
[View Repository](https://github.com/RajeshKatta277/RajeshKatta_2025ac05879_ML_Assignment_2)


---

## 7. How to Run Locally

### Prerequisites

Make sure Python is installed on your system.

**Recommended:** Python 3.9 or later.

### Step 1: Clone the repository

    git clone https://github.com/RajeshKatta277/RajeshKatta_2025ac05879_ML_Assignment_2.git
    cd RajeshKatta_2025ac05879_ML_Assignment_2

### Step 2: Create a virtual environment

#### macOS / Linux

    python3 -m venv venv
    source venv/bin/activate

#### Windows

    python -m venv venv
    venv\Scripts\activate

### Step 3: Install dependencies

    pip install -r requirements.txt

### Step 4: Prepare the dataset

Place `bank.csv` in the expected project directory.

If the dataset is already included in the repository, no additional download is required.

### Step 5: Train the models

Run:

    python train_models.py

This script trains the five classification models and saves the trained model artifacts in the `models/` directory.

### Step 6: Run the Streamlit application

Start the application using:

    streamlit run app.py

The application will be available at:

    http://localhost:8501

Open the URL in your browser to interact with the application.

---

## 8. Repository Structure

    .
    ├── app.py
    ├── train_models.py
    ├── requirements.txt
    ├── README.md
    ├── bank.csv
    ├── models/
    │   ├── ...
    ├── screenshots/
    │   └── ...
    └── ...

### File Descriptions

| File / Directory | Description |
|---|---|
| `app.py` | Streamlit application used for interactive predictions |
| `train_models.py` | Script used to train and save the classification models |
| `requirements.txt` | Python dependencies required to run the project |
| `README.md` | Project documentation and setup instructions |
| `bank.csv` | Bank Marketing dataset |
| `models/` | Directory containing trained model artifacts |
| `screenshots/` | Screenshots related to the project/application |

---

## 9. Results Summary

Five classification algorithms were implemented and evaluated on the Bank Marketing dataset.

The **Random Forest** model achieved the best overall performance:

| Metric | Score |
|---|---:|
| Accuracy | **85.09%** |
| AUC | **91.56%** |
| Precision | **82.69%** |
| Recall | **86.67%** |
| F1 Score | **84.63%** |
| MCC | **0.7024** |

The results indicate that Random Forest was able to capture the non-linear relationships and feature interactions in the dataset more effectively than the other evaluated models.

---

## 10. Conclusion

Based on the evaluation results, **Random Forest was selected as the final model** for this classification task.

It provided the best combination of accuracy, AUC, precision, recall, F1 score, and MCC among the five evaluated models.

The trained model is integrated with a Streamlit application, allowing users to provide customer information and obtain a prediction interactively.

---

## 11. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Joblib

---

## 12. Assignment Information

**Course:** Machine Learning  
**Program:** M.Tech Artificial Intelligence and Machine Learning  
**Institution:** BITS Pilani – WILP  
**Assignment:** Machine Learning Assignment 2
