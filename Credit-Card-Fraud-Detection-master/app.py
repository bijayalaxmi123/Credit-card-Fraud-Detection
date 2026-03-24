from flask import Flask, request, render_template
import joblib
import pandas as pd
from sklearn.metrics import classification_report

app = Flask(__name__)


try:
    model = joblib.load('improved_fraud_model.pkl')
    selector = joblib.load('feature_selector.pkl')
    use_selector = True
except:
    model = joblib.load('fraud_detection_model.pkl')
    use_selector = False

# Load test data for metrics
test_df = pd.read_csv('test.csv')
X_test = test_df.drop('Class', axis=1)
y_test = test_df['Class']

if use_selector:
    X_test = X_test.iloc[:, selector.get_support()]

# Calculate metrics
y_pred = model.predict(X_test)
report = classification_report(y_test, y_pred, output_dict=True)
accuracy = report['accuracy']
precision = report['1']['precision']
recall = report['1']['recall']
f1 = report['1']['f1-score']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get form data
    features = ['Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
                'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
                'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount']

    input_data = []
    for feature in features:
        value = float(request.form[feature])
        input_data.append(value)

    # Create DataFrame
    input_df = pd.DataFrame([input_data], columns=features)

    if use_selector:
        input_df = pd.DataFrame(selector.transform(input_df), columns=input_df.columns[selector.get_support()])

    # Make prediction
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    result = "Fraud" if prediction == 1 else "Not Fraud"

    return render_template('result.html', result=result, probability=f"{probability:.4f}",
                           accuracy=f"{accuracy:.4f}", precision=f"{precision:.4f}",
                           recall=f"{recall:.4f}", f1=f"{f1:.4f}")

if __name__ == '__main__':
    app.run(debug=True)
