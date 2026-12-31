# Fake Job Posting Detector

An AI-powered job posting screening application that uses Natural Language Processing (NLP) and Machine Learning to identify potentially fraudulent job advertisements.

The project combines a trained text classification model, a FastAPI backend and an interactive web interface to analyse job descriptions and estimate their likelihood of being fraudulent.

## Project Overview

Online recruitment platforms can expose job seekers to misleading advertisements and fraudulent employment opportunities.

**Fake Job Posting Detector** explores how machine learning can support preliminary screening by analysing the textual content of job postings.

Users can submit a job description through the web interface and receive:
- Predicted classification: Likely Genuine or Potentially Fraudulent.
- Estimated fraud probability.
- Automated screening disclaimer.

The application is intended as a screening aid, not a replacement for independent verification.

## Key Features

- Machine learning-based job posting classification.
- NLP-based text feature extraction using TF-IDF.
- Multinomial Naive Bayes classification.
- Trained model integrated with a FastAPI backend.
- REST API endpoint for job description predictions.
- Interactive browser-based frontend.
- Fraud probability estimation.
- Input validation and error handling.
- Responsive interface with a modern dark-themed design.

## Machine Learning Approach

The project uses a supervised text classification pipeline.

**Model architecture:**

1. Text preprocessing: Combines relevant job posting text fields and handles missing values.
2. Feature extraction: TF-IDF converts textual information into numerical features.
3. Classification: Multinomial Naive Bayes predicts whether a job posting is genuine or fraudulent.
4. Threshold-based prediction: A classification threshold of 0.20 is used to identify potentially fraudulent postings.
5. Evaluation: Performance is assessed using accuracy, precision, recall, F1-score and a confusion matrix.

### Dataset

The model was developed using the Employment Scam Aegean Dataset (EMSCAD), containing historical job advertisements.

| Dataset information | Details |
|---|---|
| Total records | 17,880 |
| Total features | 18 |
| Target column | `fraudulent` |
| Genuine postings | 17,014 |
| Fraudulent postings | 866 |
| Training split | 70% |
| Validation split | 15% |
| Testing split | 15% |

The dataset includes job titles, company profiles, descriptions, requirements, benefits and other job-related attributes.

**Note:** The dataset contains historical job postings and may not represent current recruitment fraud patterns.

### Model Evaluation

The final model was evaluated on a held-out test set of 2,682 records.

| Evaluation metric | Genuine | Fraudulent |
|---|---:|---:|
| Precision | 0.97 | 0.67 |
| Recall | 0.99 | 0.46 |
| F1-score | 0.98 | 0.55 |

**Overall test accuracy: 96.31%**

The model demonstrates strong performance in identifying genuine postings. However, fraudulent-posting recall is comparatively lower, meaning some fraudulent advertisements may be classified as genuine.

This limitation is important when interpreting predictions.

## Technologies Used

### Frontend
- HTML5
- CSS3
- JavaScript

### Backend
- Python
- FastAPI
- Uvicorn
- REST API

### Machine Learning and NLP
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Pandas
- NumPy
- Joblib

### Development Tools
- Visual Studio Code
- Git and GitHub
- Python Virtual Environment

## Project Structure

```text
fake-job-posting-detector/
│
├── assets/
│   └── css/
│       ├── style.css
│       └── js/
│           └── script.js
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   └── main.py
│   │
│   ├── data/
│   │   └── .gitkeep
│   │
│   ├── ml/
│   │   ├── __init__.py
│   │   └── train_model.py
│   │
│   └── models/
│       ├── .gitkeep
│       └── fake_job_detector.joblib
│
├── index.html
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10 or later.
- pip package manager.
- Git.
- A modern web browser.

### 1. Clone the Repository

```bash
git clone https://github.com/Poorvabetwar17/fake-job-posting-detector.git
cd fake-job-posting-detector
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the FastAPI Backend

From the project root, execute:

```bash
uvicorn backend.app.main:app --reload
```

The backend will be available at:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 5. Start the Frontend

Open a second terminal in the project root and execute:

```bash
python -m http.server 5500
```

Open the application in your browser:

`http://127.0.0.1:5500/`

Both the frontend and backend must be running for predictions to work.

**Note:** The repository includes the trained model file. The original dataset is not included and is not required to run the existing prediction application.

## API Endpoint

**POST `/predict`**

Accepts a job description and returns a classification result.

Example response:

```json
{
  "prediction": 0,
  "result": "Likely Genuine",
  "fraud_probability": 0.0012,
  "threshold": 0.2,
  "disclaimer": "This is an automated screening result, not a guarantee of job authenticity."
}
```

The prediction and probability are model-generated estimates and should not be interpreted as verified facts.

## Future Improvements

- Improve fraudulent-posting recall and reduce false negatives.
- Experiment with additional machine learning algorithms.
- Explore advanced NLP and transformer-based models.
- Incorporate explainability techniques to highlight suspicious textual patterns.
- Evaluate the model using more recent job posting datasets.
- Improve model generalisation and robustness.
- Deploy the application to a cloud platform.

## Disclaimer

This project is developed for educational and research purposes.

The model provides automated predictions based on historical training data. It cannot guarantee the authenticity or legitimacy of any job advertisement. Users should independently verify employers, recruitment channels and employment offers before sharing personal information or accepting opportunities.

## Author

**Poorva Betwar**

AI & Data Science Undergraduate

- GitHub: [Poorvabetwar17](https://github.com/Poorvabetwar17)
- Project Repository: [Fake Job Posting Detector](https://github.com/Poorvabetwar17/fake-job-posting-detector)