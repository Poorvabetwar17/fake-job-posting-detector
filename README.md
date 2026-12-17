# Fake Job Posting Detector

A browser-based application that identifies potentially fraudulent job postings using Natural Language Processing (NLP) and a Naive Bayes classification approach.

## Project Overview

Online job platforms can contain misleading or fraudulent job advertisements. This project explores how machine learning and text classification can help identify suspicious job listings.

The application allows users to enter job descriptions and receive a prediction based on the implemented classification logic.

## Features

- Job description input and classification.
- Naive Bayes-based text classification.
- Basic NLP and text preprocessing.
- Prediction of potentially fake or genuine job postings.
- Sample job descriptions for testing.
- Browser-based user interface.
- Ability to add sample training examples within the application.

## Technologies Used

- HTML5
- CSS3
- JavaScript
- Natural Language Processing (NLP)
- Naive Bayes Classification

## How It Works

1. The user enters a job description.
2. The application processes the text using its implemented text-processing logic.
3. The Naive Bayes classification approach evaluates the input against the available training examples.
4. The application displays the predicted classification.

## Getting Started

### Prerequisites

- A modern web browser.
- Git (optional, for cloning the repository).

### Installation

Clone the repository:

```bash
git clone https://github.com/Poorvabetwar17/fake-job-posting-detector.git
```

Navigate to the project directory:

```bash
cd fake-job-posting-detector
```

Open `index.html` in your web browser.

No additional dependencies or backend setup are currently required.

## Project Structure

```text
fake-job-posting-detector/
│
├── index.html
└── README.md
```

## Current Limitations

- The current implementation uses a small set of sample training examples.
- It operates as a browser-based demonstration.
- It does not currently use a large, independently validated job-posting dataset.
- Predictions should not be treated as definitive verification of a job's authenticity.

## Future Improvements

- Train and evaluate the model using a larger real-world job-posting dataset.
- Improve text preprocessing and feature extraction.
- Evaluate classification performance using precision, recall, F1-score and a confusion matrix.
- Develop a dedicated Python-based machine learning backend.
- Integrate a more comprehensive user interface and prediction explanations.

## Disclaimer

This project is developed for educational and demonstration purposes. Its predictions are not a guarantee that a job posting is genuine or fraudulent.

## Author

**Poorva Betwar**

AI & Data Science Undergraduate

[GitHub](https://github.com/Poorvabetwar17)
