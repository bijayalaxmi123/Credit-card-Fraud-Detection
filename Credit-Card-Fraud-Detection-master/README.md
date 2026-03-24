# Credit Card Fraud Detection System

## Overview

This project implements a machine learning-based credit card fraud detection system using Python. It includes data preprocessing, model training, evaluation, and deployment through both a Flask web application for individual predictions and a Streamlit dashboard for comprehensive analysis and visualization.

The system uses the Kaggle Credit Card Fraud Detection dataset, which contains transactions made by credit cards in September 2013 by European cardholders. The dataset is highly imbalanced, with fraudulent transactions representing only 0.172% of all transactions.

## Features

- **Data Inspection and Preprocessing**: Comprehensive analysis of the dataset, handling missing values, and understanding data distributions.
- **Imbalance Handling**: Techniques like SMOTE (Synthetic Minority Over-sampling Technique) to address class imbalance.
- **Model Training**: Initial Random Forest model with subsequent improvements through feature selection and hyperparameter tuning.
- **Model Evaluation**: Detailed classification reports, ROC curves, and AUC scores.
- **Flask Web App**: User-friendly interface for making individual fraud predictions with real-time results and model metrics.
- **Streamlit Dashboard**: Interactive dashboard with:
  - Model performance metrics (Precision, Recall, F1-Score, AUC)
  - Visualizations (Class distribution, Confusion matrix, ROC curve, Feature importance)
  - Real-time prediction interface with risk assessment
  - Cyberpunk-themed UI for enhanced user experience

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd credit-card-fraud-detection
   ```

2. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

   Note: If `requirements.txt` is not present, install the following packages:
   - flask
   - streamlit
   - pandas
   - scikit-learn
   - joblib
   - matplotlib
   - imbalanced-learn

3. Ensure the following files are in the project directory:
   - `creditcard.csv` (original dataset)
   - `fraud_detection_model.pkl` (trained model)
   - `improved_fraud_model.pkl` (improved model, if available)
   - `feature_selector.pkl` (feature selector, if available)
   - `test.csv`, `train.csv`, `val.csv` (split datasets)

## Usage

### Flask Web Application

1. Run the Flask app:
   ```bash
   python app.py
   ```

2. Open your browser and navigate to `http://localhost:5000`

3. Enter transaction features and click "Predict" to get fraud detection results.

### Streamlit Dashboard

1. Run the Streamlit dashboard:
   ```bash
   streamlit run dashboard.py
   ```

2. The dashboard will open in your default browser, displaying model metrics and providing an interactive prediction interface.

### Project Scripts

- `data_inspection.py`: Analyze and visualize the dataset
- `handle_imbalance.py`: Apply balancing techniques to the training data
- `model_improvement.py`: Perform feature selection and hyperparameter tuning
- `test_fraud_detection.py`: Evaluate model performance on test data
- `get_fraud_samples.py`: Utility script for extracting fraud samples

## Project Structure

```
├── app.py                          # Flask web application
├── dashboard.py                    # Streamlit dashboard
├── data_inspection.py              # Data analysis script
├── handle_imbalance.py             # Imbalance handling script
├── model_improvement.py            # Model improvement script
├── test_fraud_detection.py         # Model testing script
├── get_fraud_samples.py            # Fraud sample extraction utility
├── project_flowchart.md            # Project workflow documentation
├── templates/
│   ├── index.html                  # Flask app home page
│   └── result.html                 # Flask app results page
├── creditcard.csv                  # Original dataset
├── train.csv                       # Training data
├── val.csv                         # Validation data
├── test.csv                        # Test data
├── train_balanced.csv              # Balanced training data
├── fraud_detection_model.pkl       # Trained Random Forest model
├── improved_fraud_model.pkl        # Improved model (if available)
├── feature_selector.pkl            # Feature selector (if available)
└── README.md                       # This file
```

## Model Performance

The system achieves high performance in fraud detection:

- **Precision**: High accuracy in identifying true fraudulent transactions
- **Recall**: Effective in catching most fraudulent activities
- **F1-Score**: Balanced measure of precision and recall
- **AUC Score**: Excellent discriminatory ability between fraud and legitimate transactions

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Dataset from Kaggle: [Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- Inspired by various machine learning tutorials and best practices in fraud detecton
