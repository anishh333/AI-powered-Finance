import streamlit as st
import pandas as pd
import numpy as np
import random
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# ==========================================
# 0️⃣ CSS & PAGE CONFIG
# ==========================================
st.set_page_config(page_title="Smart Loan System", page_icon="💳", layout="wide")

def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

try:
    local_css("style.css")
except FileNotFoundError:
    st.warning("style.css not found. Please ensure the file exists.")

# ==========================================
# 1️⃣ CUSTOM ANIMATION: RISING HEARTS BURST
# ==========================================
def celebrate():
    # CSS for Rising + Growing + Bursting Hearts
    st.markdown("""
    <style>
    @keyframes floatAndBurst {
        0% {
            /* Start at bottom, tiny size */
            transform: translateY(110vh) scale(0.2);
            opacity: 0; 
        }
        10% {
            opacity: 1; /* Fade in quickly */
        }
        80% {
            /* Reach middle of screen, grown to normal size */
            transform: translateY(50vh) scale(1.5);
            opacity: 1;
        }
        100% {
            /* Move slightly higher, explode in size, and disappear */
            transform: translateY(45vh) scale(3.5); 
            opacity: 0; 
        }
    }
    .heart-particle {
        position: fixed;
        top: 0;
        z-index: 9999;
        font-size: 2rem; /* Base size */
        user-select: none;
        pointer-events: none;
        will-change: transform, opacity;
    }
    </style>
    """, unsafe_allow_html=True)

    # Generate 40 random hearts
    html_elements = ""
    for _ in range(40):
        left_pos = random.randint(5, 95) # Random horizontal position
        delay = random.uniform(0, 1.5)   # Random start time
        duration = random.uniform(2.5, 4.5) # Random speed
        
        # Only Hearts ❤️
        html_elements += f"""
        <div class="heart-particle" 
             style="left: {left_pos}%; animation: floatAndBurst {duration}s ease-out {delay}s forwards;">
            ❤️
        </div>
        """
    
    st.markdown(html_elements, unsafe_allow_html=True)


# ==========================================
# 2️⃣ Model Training (Cached)
# ==========================================
@st.cache_resource
def train_model():
    try:
        df = pd.read_csv('Loan-train.csv')
    except FileNotFoundError:
        return None, None, None

    # Preprocessing
    for col in ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Loan_Amount_Term', 'Credit_History']:
        df[col].fillna(df[col].mode()[0], inplace=True)
    df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)

    feature_cols = ['ApplicantIncome', 'LoanAmount', 'Credit_History', 'Self_Employed', 'Property_Area']
    target_col = 'Loan_Status'
    
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    X['Self_Employed'] = X['Self_Employed'].map({'Yes': 1, 'No': 0})
    X['Property_Area'] = X['Property_Area'].map({'Rural': 0, 'Semiurban': 1, 'Urban': 2})
    y = y.map({'Y': 1, 'N': 0})

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    models = {}
    for k in ['linear', 'poly', 'rbf']:
        clf = SVC(kernel=k, probability=True, random_state=42)
        clf.fit(X_scaled, y)
        models[k] = clf

    return models, scaler, feature_cols

models_dict, scaler, feature_names = train_model()

if models_dict is None:
    st.error("❌ Dataset 'Loan-train.csv' not found. Please upload it.")
    st.stop()

# ==========================================
# 3️⃣ UI Implementation
# ==========================================

with st.sidebar:
    st.header("⚙️ Configuration")
    kernel_choice = st.radio("SVM Kernel", ("Linear SVM", "Polynomial SVM", "RBF SVM"), index=2)
    st.info("Tip: 'RBF' handles complex patterns best.")

# Header
st.markdown("### 🤖 AI-Powered Finance")
st.title("Smart Loan Approval System")
st.markdown("---")

# Inputs: Row 1
st.subheader("💰 Financial Details")
col_fin1, col_fin2 = st.columns(2, gap="medium")
with col_fin1:
    income = st.number_input("Monthly Income ($)", min_value=0, value=5000, step=500)
with col_fin2:
    loan_amount = st.number_input("Loan Amount ($K)", min_value=0, value=140, step=10)

st.markdown("") 

# Inputs: Row 2
st.subheader("📝 Personal Background")
col_pers1, col_pers2, col_pers3 = st.columns(3, gap="medium")
with col_pers1:
    credit_history_status = st.selectbox("Credit History", ("Repaid Debts (Clear)", "Unpaid Debts (Default)"), index=0)
with col_pers2:
    employment_status = st.selectbox("Employment Type", ("Salaried", "Self-Employed"))
with col_pers3:
    property_area = st.selectbox("Property Location", ("Urban", "Semiurban", "Rural"))

st.markdown("") 
st.markdown("") 
analyze_btn = st.button("🚀 Analyze Risk Profile", use_container_width=True)

# Prediction Logic
kernel_map = {"Linear SVM": "linear", "Polynomial SVM": "poly", "RBF SVM": "rbf"}
selected_model = models_dict[kernel_map[kernel_choice]]

if analyze_btn:
    # Prepare Data
    c_hist = 1.0 if "Clear" in credit_history_status else 0.0
    s_emp = 1 if employment_status == "Self-Employed" else 0
    p_area = {'Rural': 0, 'Semiurban': 1, 'Urban': 2}[property_area]

    input_data = np.array([[income, loan_amount, c_hist, s_emp, p_area]])
    input_scaled = scaler.transform(input_data)
    prediction = selected_model.predict(input_scaled)[0]
    probability = selected_model.predict_proba(input_scaled)[0][prediction]
    
    st.markdown("---")
    st.subheader("📊 Analysis Report")

    row1_col1, row1_col2 = st.columns(2, gap="large")

    # BLOCK 1: DECISION
    with row1_col1:
        st.markdown("##### 1️⃣ Final Decision")
        if prediction == 1:
            # TRIGGER CUSTOM HEARTS ANIMATION
            celebrate() 
            st.toast("✅ Loan Approved!", icon="❤️")
            
            st.markdown(f"""
            <div style="background-color: #064e3b; padding: 25px; border-radius: 12px; border: 2px solid #059669; text-align: center;">
                <h1 style="color: #ecfdf5; margin:0; font-size: 32px;">✅ APPROVED</h1>
                <p style="color: #a7f3d0; margin:0; margin-top: 5px;">Low Risk Profile</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.toast("❌ Loan Rejected", icon="💔")
            st.markdown(f"""
            <div style="background-color: #7f1d1d; padding: 25px; border-radius: 12px; border: 2px solid #dc2626; text-align: center;">
                <h1 style="color: #fef2f2; margin:0; font-size: 32px;">❌ REJECTED</h1>
                <p style="color: #fecaca; margin:0; margin-top: 5px;">High Risk Profile</p>
            </div>
            """, unsafe_allow_html=True)

    # BLOCK 2: CONFIDENCE
    with row1_col2:
        st.markdown("##### 2️⃣ AI Confidence")
        bar_color = "#10b981" if prediction == 1 else "#ef4444"
        st.markdown(f"""
        <div style="background-color: #1e293b; padding: 20px; border-radius: 12px; border: 1px solid #334155;">
            <div style="display:flex; justify-content:space-between; margin-bottom:10px;">
                <span style="color:#cbd5e1;">Probability:</span>
                <span style="color:white; font-weight:bold;">{probability:.1%}</span>
            </div>
            <div style="width: 100%; background-color: #334155; height: 12px; border-radius: 6px; overflow: hidden;">
                <div style="width: {probability*100}%; background-color: {bar_color}; height: 100%;"></div>
            </div>
            <p style="color: #94a3b8; margin-top:10px; font-size: 13px;">Model certainty score.</p>
        </div>
        """, unsafe_allow_html=True)

    # BLOCK 3: INSIGHT
    st.write("") 
    st.markdown("##### 3️⃣ Strategic Insight")
    
    if prediction == 1:
        status_color = "#10b981"
        insight_body = "The automated underwriting system has evaluated the applicant's profile as **Low Risk**. Income levels comfortably support the requested loan obligations."
    else:
        status_color = "#ef4444"
        insight_body = "The application has been flagged due to **High Risk** factors. Usually, this is driven by credit history issues or a high debt-to-income ratio."

    st.markdown(f"""
    <div style="background-color: #1e293b; padding: 25px; border-radius: 12px; border-left: 6px solid {status_color}; box-shadow: 0 4px 6px rgba(0,0,0,0.2);">
        <div style="display: flex; align-items: center; margin-bottom: 15px;">
             <span style="font-size: 24px; margin-right: 12px;">⚖️</span>
            <h3 style="margin: 0; color: white;">AI Explanation</h3>
        </div>
        <p style="color: #cbd5e1; font-size: 16px; line-height: 1.6; margin: 0;">{insight_body}</p>
    </div>
    """, unsafe_allow_html=True)