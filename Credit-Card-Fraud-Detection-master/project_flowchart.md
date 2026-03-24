# Credit Card Fraud Detection Project Flowchart

This flowchart outlines the end-to-end workflow of the project. It can be rendered using Mermaid syntax (e.g., in Mermaid.live or VSCode Mermaid extension).

```mermaid
flowchart TD
    A[Start: Load Dataset creditcard.csv] --> B[Data Inspection data_inspection.py: Check missing values, imbalance ratio, scale features StandardScaler]
    B --> C[Split Data: train.csv, val.csv, test.csv]
    C --> D[Handle Imbalance handle_imbalance.py: SMOTE oversampling → train_balanced.csv]
    D --> E[Baseline Model Training model_training.py: RandomForestClassifier class_weight='balanced', fit on train_balanced.csv]
    E --> F[Evaluate Baseline: classification_report, ROC-AUC on val/test → fraud_detection_model.pkl]
    F --> G[Model Improvement model_improvement.py: Feature Selection SelectFromModel, GridSearchCV tuning, Threshold Adjustment precision-recall curve]
    G --> H[Evaluate Improved: Adjusted predictions on val/test → improved_fraud_model.pkl, feature_selector.pkl]
    H --> I[Flask Web App app.py: Load model, predict on user input features via index.html → result.html with fraud/safe styling]
    H --> J[Streamlit Dashboard dashboard.py: Load models/data, display metrics precision/recall/F1/AUC, visualizations class dist/confusion matrix/ROC/feature importance, interactive prediction form with cyberpunk theme]
    I --> K[End: Prediction Output probability, binary class, explanations]
    J --> K
    L[Utility: get_fraud_samples.py for test samples] -.-> J

    style A fill:#e1f5fe
    style K fill:#c8e6c9
    style J fill:#f3e5f5
    style I fill:#fff3e0
```

## Description
- **Data Flow**: Starts with raw data inspection and preprocessing, then splits and balances for training.
- **Model Pipeline**: Baseline Random Forest → Improved with selection/tuning/threshold for better fraud recall.
- **Deployment**: Two interfaces – Flask for simple web prediction, Streamlit for interactive dashboard with plots and themed UI.
- **Key Metrics**: Focus on AUC ~0.97, high recall for fraud class.
- Run `python model_training.py` or `python model_improvement.py` to train; `streamlit run dashboard.py` for visualization; `python app.py` for web app.
