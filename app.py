import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import dice_ml
from dice_ml import Dice

# ---------------- LOAD ----------------
model = joblib.load("model.pkl")
encoders = joblib.load("encoders.pkl")
columns = joblib.load("columns.pkl")

st.set_page_config(
    page_title="Loan Predictor Pro", 
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
    /* Main container styling */
    .main {
        padding: 0rem 1rem;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    
    /* Card styling */
    .card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
    }
    
    /* Metric styling */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 8px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: bold;
        border-radius: 8px;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    
    /* Success/Error message styling */
    .stAlert {
        border-radius: 8px;
        border-left: 4px solid;
    }
    
    /* Feature importance bar */
    .positive-bar {
        background: linear-gradient(90deg, #10b981, #34d399);
        height: 4px;
        border-radius: 2px;
        margin: 0.5rem 0;
    }
    
    .negative-bar {
        background: linear-gradient(90deg, #ef4444, #f87171);
        height: 4px;
        border-radius: 2px;
        margin: 0.5rem 0;
    }
    
    /* Footer styling */
    .footer {
        text-align: center;
        padding: 2rem;
        background: #f8f9fa;
        border-radius: 10px;
        margin-top: 2rem;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 0.5rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px;
        padding: 0.5rem 1rem;
        font-weight: 500;
    }
    
    /* Input field styling */
    .stNumberInput > div > div > input, .stSelectbox > div > div {
        border-radius: 8px;
        border: 1px solid #e5e7eb;
    }
    
    /* Info box styling */
    .info-box {
        background: #f0f9ff;
        border-left: 4px solid #3b82f6;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("""
<div class="main-header">
    <h1 style="margin:0; font-size:2.5rem;">🏦 Smart Loan Predictor</h1>
    <p style="margin:0.5rem 0 0 0; opacity:0.9;">AI-Powered Loan Approval Intelligence</p>
</div>
""", unsafe_allow_html=True)



# ---------------- INPUT SECTION ----------------
st.markdown("### 📋 Applicant Information")

# Create tabs for organized input
tab1, tab2, tab3 = st.tabs(["💰 Financial Details", "🏠 Assets", "👤 Personal Info"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        dependents = st.number_input("👨‍👩‍👧‍👦 Number of Dependents", min_value=0, value=1, help="Number of people financially dependent on you")
        income = st.number_input("💵 Annual Income (₹)", value=500000, help="Your total annual income in Rupees")
        loan_amount = st.number_input("💰 Loan Amount (₹)", value=100000, help="Amount you wish to borrow")
    
    with col2:
        loan_term = st.number_input("📅 Loan Term (months)", value=12, help="Duration of loan repayment in months")
        cibil = st.number_input("📊 CIBIL Score", value=700, help="Your credit score (300-900)", min_value=300, max_value=900)

with tab2:
    col1, col2 = st.columns(2)
    with col1:
        res_assets = st.number_input("🏠 Residential Assets (₹)", value=100000, help="Value of residential properties owned")
        com_assets = st.number_input("🏢 Commercial Assets (₹)", value=50000, help="Value of commercial properties owned")
    
    with col2:
        lux_assets = st.number_input("💎 Luxury Assets (₹)", value=20000, help="Value of luxury items (cars, jewelry, etc.)")
        bank_assets = st.number_input("🏦 Bank Assets (₹)", value=100000, help="Total savings and investments in bank")

with tab3:
    col1, col2 = st.columns(2)
    with col1:
        education = st.selectbox("🎓 Education", ["Graduate", "Not Graduate"], help="Your highest educational qualification")
    
    with col2:
        self_emp = st.selectbox("💼 Self Employed", ["Yes", "No"], help="Are you self-employed?")

# ---------------- PREDICTION BUTTON ----------------
st.markdown("---")
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button("🔍 Analyze & Predict Loan Status", use_container_width=True)

# ---------------- ENCODING ----------------
education_enc = encoders["education"].transform([education])[0]
self_emp_enc = encoders["self_employed"].transform([self_emp])[0]

# ---------------- CREATE INPUT ----------------
input_data = pd.DataFrame({
    'no_of_dependents': [dependents],
    'income_annum': [income],
    'loan_amount': [loan_amount],
    'loan_term': [loan_term],
    'cibil_score': [cibil],
    'residential_assets_value': [res_assets],
    'commercial_assets_value': [com_assets],
    'luxury_assets_value': [lux_assets],
    'bank_asset_value': [bank_assets],
    'education': [education_enc],
    'self_employed': [self_emp_enc]
})

input_data = input_data[columns]

# ---------------- PREDICTION LOGIC ----------------
if predict_button:
    
    # ---------------- PREDICTION ----------------
    result = model.predict(input_data)[0]
    
    # Animated result display
    if result == 0:
        # st.balloons()
        st.markdown("""
        <div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); 
                    padding: 2rem; border-radius: 10px; text-align: center; margin: 1rem 0;">
            <h2 style="color: white; margin: 0;">✅ LOAN APPROVED!</h2>
            <p style="color: white; margin: 0.5rem 0 0 0;">Congratulations! Your loan application has been approved.</p>
        </div>
        """, unsafe_allow_html=True)
        decision_label = "approval"
    else:
        # st.snow()
        st.markdown("""
        <div style="background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); 
                    padding: 2rem; border-radius: 10px; text-align: center; margin: 1rem 0;">
            <h2 style="color: white; margin: 0;">❌ LOAN REJECTED</h2>
            <p style="color: white; margin: 0.5rem 0 0 0;">We regret to inform you that your loan application has been rejected.</p>
        </div>
        """, unsafe_allow_html=True)
        decision_label = "rejection"
    
    # ---------------- SHAP ANALYSIS ----------------
    st.markdown("---")
    st.markdown("### 🔍 Why This Decision?")
    st.markdown("*AI-powered analysis of your application factors*")
    
    try:
        explainer = shap.TreeExplainer(model)
        shap_output = explainer.shap_values(input_data)
        
        n_feat = input_data.shape[1]
        APPROVAL_CLASS = 0
        
        if isinstance(shap_output, list):
            n_classes = len(shap_output)
            cls_idx = APPROVAL_CLASS if APPROVAL_CLASS < n_classes else 0
            class_arr = np.array(shap_output[cls_idx])
            values = class_arr[0] if class_arr.ndim == 2 else class_arr
        else:
            arr = np.array(shap_output)
            if arr.ndim == 3:
                if arr.shape[2] == n_feat:
                    cls_idx = APPROVAL_CLASS if APPROVAL_CLASS < arr.shape[0] else 0
                    values = arr[cls_idx, 0, :]
                else:
                    cls_idx = APPROVAL_CLASS if APPROVAL_CLASS < arr.shape[2] else 0
                    values = arr[0, :, cls_idx]
            elif arr.ndim == 2:
                values = arr[0]
            else:
                values = arr
        
        values = np.array(values).flatten()
        
        if values.shape[0] != n_feat:
            raise ValueError(f"SHAP value count ({values.shape[0]}) does not match feature count ({n_feat})")
        
        shap_df = pd.DataFrame({
            "Feature": input_data.columns.tolist(),
            "SHAP (toward approval)": values
        }).sort_values(by="SHAP (toward approval)", key=abs, ascending=False)
        
        helps = shap_df[shap_df["SHAP (toward approval)"] > 0].head(3)
        hurts = shap_df[shap_df["SHAP (toward approval)"] < 0].head(3)
        
        # Create two columns for helps and hurts
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### ✅ Positive Factors")
            if helps.empty:
                st.info("No strong positive factors found.")
            else:
                for _, row in helps.iterrows():
                    feature_name = row['Feature'].replace('_', ' ').title()
                    st.markdown(f"""
                    <div style="background: #f0fdf4; padding: 0.75rem; border-radius: 8px; margin: 0.5rem 0; border-left: 4px solid #10b981;">
                        <strong>🔺 {feature_name}</strong><br>
                        <small style="color: #059669;">Working in your favour</small>
                    </div>
                    """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("#### ❌ Negative Factors")
            if hurts.empty:
                st.info("No strong negative factors found.")
            else:
                for _, row in hurts.iterrows():
                    feature_name = row['Feature'].replace('_', ' ').title()
                    st.markdown(f"""
                    <div style="background: #fef2f2; padding: 0.75rem; border-radius: 8px; margin: 0.5rem 0; border-left: 4px solid #ef4444;">
                        <strong>🔻 {feature_name}</strong><br>
                        <small style="color: #dc2626;">Working against you</small>
                    </div>
                    """, unsafe_allow_html=True)
        
        # Chart
        st.markdown("#### 📊 Feature Impact Analysis")
        chart_df = shap_df.set_index("Feature")
        st.bar_chart(chart_df)
        
    except Exception as e:
        st.error(f"Analysis Error: {e}")
    
    # ---------------- DICE SUGGESTIONS ----------------
    st.markdown("---")
    st.markdown("### 💡 How to Improve Approval Chances")
    
    if result == 1:
        try:
            df = joblib.load("dice_data.pkl")
            df["loan_status"] = df["loan_status"].astype(int)
            
            data_dice = dice_ml.Data(
                dataframe=df,
                continuous_features=[
                    'no_of_dependents', 'income_annum', 'loan_amount', 'loan_term',
                    'cibil_score', 'residential_assets_value', 'commercial_assets_value',
                    'luxury_assets_value', 'bank_asset_value'
                ],
                outcome_name='loan_status'
            )
            
            model_dice = dice_ml.Model(model=model, backend="sklearn")
            dice_exp = Dice(data_dice, model_dice, method="random")
            
            actionable_features = [
                'income_annum', 'loan_amount', 'loan_term', 'cibil_score',
                'residential_assets_value', 'commercial_assets_value',
                'luxury_assets_value', 'bank_asset_value'
            ]
            permitted_range = {
                'cibil_score': [300, 900],
                'income_annum': [int(income * 0.5), int(income * 5)],
                'loan_amount': [int(loan_amount * 0.1), int(loan_amount * 2)],
                'loan_term': [6, 360],
                'no_of_dependents': [0, 10],
                'residential_assets_value': [0, int(max(res_assets * 5, 5_000_000))],
                'commercial_assets_value': [0, int(max(com_assets * 5, 5_000_000))],
                'luxury_assets_value': [0, int(max(lux_assets * 5, 5_000_000))],
                'bank_asset_value': [0, int(max(bank_assets * 5, 5_000_000))],
            }
            
            cf = dice_exp.generate_counterfactuals(
                input_data,
                total_CFs=3,
                desired_class=0,
                features_to_vary=actionable_features,
                permitted_range=permitted_range
            )
            
            cf_df = None
            if cf and cf.cf_examples_list:
                example = cf.cf_examples_list[0]
                if (example is not None and hasattr(example, "final_cfs_df") 
                    and example.final_cfs_df is not None and not example.final_cfs_df.empty):
                    cf_df = example.final_cfs_df
            
            if cf_df is not None:
                st.markdown("#### 🎯 Actionable Recommendations")
                st.markdown("*Based on AI-generated counterfactual analysis*")
                
                feature_labels = {
                    "cibil_score": ("CIBIL Score", "Increase", "Aim for 750+ for best results"),
                    "income_annum": ("Annual Income", "Increase", "Higher income improves debt-to-income ratio"),
                    "loan_amount": ("Loan Amount", "Reduce", "Lower loan amount reduces risk"),
                    "loan_term": ("Loan Term", "Adjust", "Choose optimal repayment period"),
                    "no_of_dependents": ("Number of Dependents", "Reduce", "Fewer dependents improves financial stability"),
                    "residential_assets_value": ("Residential Assets", "Increase", "More assets strengthen your application"),
                    "commercial_assets_value": ("Commercial Assets", "Increase", "Commercial assets show business stability"),
                    "luxury_assets_value": ("Luxury Assets", "Adjust", "Optimize asset portfolio"),
                    "bank_asset_value": ("Bank Assets", "Increase", "Higher savings improve approval chances"),
                }
                
                found_any = False
                for col in input_data.columns:
                    if col not in cf_df.columns:
                        continue
                    old_val = input_data[col].values[0]
                    new_val = cf_df[col].values[0]
                    
                    if abs(float(old_val) - float(new_val)) < 1e-3:
                        continue
                    
                    label, direction, tip = feature_labels.get(col, (col, "Change", ""))
                    direction_word = "Increase 📈" if new_val > old_val else "Decrease 📉"
                    icon = "💰" if "Income" in label else "📊" if "CIBIL" in label else "🏦" if "Assets" in label else "⚙️"
                    
                    st.markdown(f"""
                    <div style="background: #f8f9fa; padding: 1rem; border-radius: 8px; margin: 0.75rem 0; border-left: 4px solid #3b82f6;">
                        <strong>{icon} {direction_word} {label}</strong><br>
                        <span style="color: #6b7280;">From </span>
                        <span style="color: #ef4444; font-weight: bold;">{int(old_val) if float(old_val).is_integer() else round(float(old_val), 2)}</span>
                        <span style="color: #6b7280;"> → </span>
                        <span style="color: #10b981; font-weight: bold;">{int(new_val) if float(new_val).is_integer() else round(float(new_val), 2)}</span>
                        <br><small style="color: #6b7280;">💡 {tip}</small>
                    </div>
                    """, unsafe_allow_html=True)
                    found_any = True
                
                if not found_any:
                    st.warning("No specific changes suggested. Try improving your CIBIL score or reducing loan amount.")
            else:
                st.warning("No counterfactual found. Tips: increase CIBIL score, reduce loan amount, or increase income to improve chances.")
                
        except Exception as e:
            st.error(f"Analysis Error: {e}")
            st.info("💡 **Quick Tips:**\n- Aim for CIBIL score above 750\n- Reduce loan-to-income ratio\n- Increase asset values")
    
    else:
        st.markdown("""
        <div class="info-box">
            <strong>✨ Great Profile!</strong><br>
            Your financial profile meets our approval criteria. Maintain these good financial habits:
            <ul>
                <li>Keep CIBIL score above 750</li>
                <li>Maintain healthy savings in bank assets</li>
                <li>Keep debt-to-income ratio low</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

