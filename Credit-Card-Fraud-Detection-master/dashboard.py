import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt


st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 50%, #16213e 100%);
        color: #ffffff;
    }
    .stMetric > label {
        color: #00bfff;
    }
    .stMetric > div > div {
        color: #ff1493;
    }
    .stTextInput > div > div > input {
        background-color: #2a2a4a;
        color: #ffffff;
        border: 1px solid #00bfff;
    }
    .stButton > button {
        background-color: #00bfff;
        color: white;
        border: 1px solid #ff1493;
    }
    .stButton > button:hover {
        background-color: #ff1493;
        color: white;
    }
    .stDataFrame {
        background-color: #2a2a4a;
        color: #ffffff;
    }
    h1, h2, h3 {
        color: #00bfff;
        text-shadow: 0 0 10px #00bfff;
    }
    .stError {
        background-color: rgba(255, 20, 147, 0.2);
        border-left: 4px solid #ff1493;
    }
    .stSuccess {
        background-color: rgba(0, 191, 255, 0.2);
        border-left: 4px solid #00bfff;
    }
</style>
""", unsafe_allow_html=True)

# Load the model (try improved, fallback to original)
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
    X_test = selector.transform(X_test)

# Calculate metrics
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]
report = classification_report(y_test, y_pred, output_dict=True)
auc = roc_auc_score(y_test, y_proba)

st.title("Credit Card Fraud Detection Dashboard")

st.header("Model Performance Metrics")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Precision (Fraud)", f"{report['1']['precision']:.2f}")
with col2:
    st.metric("Recall (Fraud)", f"{report['1']['recall']:.2f}")
with col3:
    st.metric("F1-Score (Fraud)", f"{report['1']['f1-score']:.2f}")

st.metric("AUC Score", f"{auc:.4f}")

st.header("Model Visualizations")

# Class Distribution
fig1, ax1 = plt.subplots(figsize=(6, 4))
class_counts = y_test.value_counts()
ax1.bar(['Non-Fraud', 'Fraud'], class_counts.values, color=['#00bfff', '#ff1493'])
ax1.set_title('Class Distribution', color='#00bfff')
ax1.set_ylabel('Count', color='#ffffff')
ax1.tick_params(colors='#ffffff')
fig1.patch.set_facecolor('#0f0f23')
ax1.set_facecolor('#0f0f23')
st.pyplot(fig1)

# Confusion Matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
fig2, ax2 = plt.subplots(figsize=(6, 4))
im = ax2.imshow(cm, interpolation='nearest', cmap='Blues', aspect='auto')
ax2.set_title('Confusion Matrix', color='#00bfff')
ax2.set_ylabel('True Label', color='#ffffff')
ax2.set_xlabel('Predicted Label', color='#ffffff')
ax2.tick_params(colors='#ffffff')
fig2.patch.set_facecolor('#0f0f23')
ax2.set_facecolor('#0f0f23')
st.pyplot(fig2)

# ROC Curve
from sklearn.metrics import roc_curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
fig3, ax3 = plt.subplots(figsize=(6, 4))
ax3.plot(fpr, tpr, color='#00bfff', lw=2, label=f'ROC Curve (AUC = {auc:.2f})')
ax3.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
ax3.set_xlim([0.0, 1.0])
ax3.set_ylim([0.0, 1.05])
ax3.set_xlabel('False Positive Rate', color='#ffffff')
ax3.set_ylabel('True Positive Rate', color='#ffffff')
ax3.set_title('ROC Curve', color='#00bfff')
ax3.legend(loc="lower right")
ax3.tick_params(colors='#ffffff')
fig3.patch.set_facecolor('#0f0f23')
ax3.set_facecolor('#0f0f23')
st.pyplot(fig3)

# Feature Importance (if Random Forest)
if hasattr(model, 'feature_importances_'):
    import numpy as np
    original_features = test_df.drop('Class', axis=1).columns
    feature_names = original_features if not use_selector else original_features[selector.get_support()]
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:10]  # Top 10
    fig4, ax4 = plt.subplots(figsize=(8, 5))
    ax4.bar(range(len(indices)), importances[indices], color='#ff1493')
    ax4.set_title('Top 10 Feature Importances', color='#00bfff')
    ax4.set_xlabel('Features', color='#ffffff')
    ax4.set_ylabel('Importance', color='#ffffff')
    ax4.set_xticks(range(len(indices)))
    ax4.set_xticklabels([feature_names[i] for i in indices], rotation=45)
    ax4.tick_params(colors='#ffffff')
    fig4.patch.set_facecolor('#0f0f23')
    ax4.set_facecolor('#0f0f23')
    st.pyplot(fig4)

st.header("Predict Fraud for a Transaction")
st.write("Enter the transaction features:")

# Input form
features = ['Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
            'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
            'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount']

input_data = {}
cols = st.columns(3)
for i, feature in enumerate(features):
    with cols[i % 3]:
        input_data[feature] = st.number_input(feature, value=0.0, key=feature)

if st.button("Predict"):
    input_df = pd.DataFrame([input_data])
    if use_selector:
        input_df = pd.DataFrame(selector.transform(input_df), columns=input_df.columns[selector.get_support()])
    
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    if prediction == 1:
        # Fraud detected
        st.error("⚠️ Fraud Detected")
        st.markdown("**Recommended Action:** Block the transaction and notify the customer.")
        
        # Probability chart with neon theme
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(['Not Fraud', 'Fraud'], [1-probability, probability], color=['#00bfff', '#ff1493'])
        ax.set_ylabel('Probability', color='#ffffff')
        ax.set_title('Fraud Probability', color='#00bfff')
        ax.tick_params(colors='#ffffff')
        fig.patch.set_facecolor('#0f0f23')
        ax.set_facecolor('#0f0f23')
        st.pyplot(fig)
        
        # Transaction details in danger mode
        st.subheader("Transaction Details (High Risk)")
        styled_df = pd.DataFrame(input_data, index=[0]).style.applymap(lambda x: 'background-color: rgba(255, 20, 147, 0.3); color: white;', subset=pd.IndexSlice[:, :])
        st.dataframe(styled_df)
        
    else:
        # Safe transaction
        st.success("✔️ Safe Transaction")
        st.info(f"Risk Score: {probability:.4f} (Low risk)")
        
        # Normal layout
        st.subheader("Transaction Details")
        styled_df = pd.DataFrame(input_data, index=[0]).style.applymap(lambda x: 'background-color: rgba(0, 191, 255, 0.1); color: white;', subset=pd.IndexSlice[:, :])
        st.dataframe(styled_df)
