"""
NIDS (Network Intrusion Detection System) - Streamlit Application
Detects network intrusion attacks using ensemble of ML models
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
import os
import sys
from pathlib import Path

# ============================================================================
# Configuration & Constants
# ============================================================================

APP_TITLE = "Network Intrusion Detection System (NIDS)"
MODEL_DIR = Path(__file__).parent / "models"

# Feature names and categorical mappings (from preprocessing)
CATEGORICAL_COLS = ['protocol_type', 'service', 'flag']

# Load feature columns dynamically
try:
    import json
    with open(MODEL_DIR / "feature_columns.json", "r") as f:
        _features_data = json.load(f)
    _all_feats = _features_data["all_features"]
    PROTOCOL_TYPES = sorted(list(set(col.split("protocol_type_")[1] for col in _all_feats if col.startswith("protocol_type_"))))
    SERVICES = sorted(list(set(col.split("service_")[1] for col in _all_feats if col.startswith("service_"))))
    FLAGS = sorted(list(set(col.split("flag_")[1] for col in _all_feats if col.startswith("flag_"))))
except Exception as e:
    PROTOCOL_TYPES = ['tcp', 'udp', 'icmp']
    SERVICES = ['http', 'private', 'domain_u']
    FLAGS = ['SF', 'S0', 'REJ']

# Numerical feature constraints (min, max) from dataset
NUMERICAL_CONSTRAINTS = {
    'duration': (0, 58329),
    'src_bytes': (0, 4294967295),
    'dst_bytes': (0, 4294967295),
    'land': (0, 1),
    'wrong_fragment': (0, 3),
    'urgent': (0, 14),
    'hot': (0, 101),
    'num_failed_logins': (0, 5),
    'logged_in': (0, 1),
    'num_compromised': (0, 7479),
    'root_shell': (0, 1),
    'su_attempted': (0, 1),
    'num_root': (0, 7468),
    'num_file_creations': (0, 100),
    'num_outbound_cmds': (0, 0),
    'is_host_login': (0, 1),
    'is_guest_login': (0, 1),
    'count': (0, 511),
    'srv_count': (0, 511),
    'serror_rate': (0.0, 1.0),
    'srv_serror_rate': (0.0, 1.0),
    'rerror_rate': (0.0, 1.0),
    'srv_rerror_rate': (0.0, 1.0),
    'same_srv_rate': (0.0, 1.0),
    'diff_srv_rate': (0.0, 1.0),
    'srv_diff_host_rate': (0.0, 1.0),
}

# ============================================================================
# Model & Scaler Loading
# ============================================================================

@st.cache_resource
def load_models():
    """Load all 5 trained ML models"""
    models = {}
    model_files = {
        'Logistic Regression': 'lr_model.pkl',
        'Random Forest': 'rf_model.pkl',
        'XGBoost': 'xgb_model.pkl',
        'K-Nearest Neighbors': 'knn_model.pkl',
        'Isolation Forest': 'iso_forest_model.pkl',
    }
    
    for model_name, filename in model_files.items():
        model_path = MODEL_DIR / filename
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        model = joblib.load(model_path)
        if model_name == 'Logistic Regression' and not hasattr(model, 'multi_class'):
            model.multi_class = 'deprecated'
            
        models[model_name] = model
    
    return models

@st.cache_resource
def load_scaler():
    """Load the fitted StandardScaler"""
    scaler_path = MODEL_DIR / "scaler.pkl"
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler not found: {scaler_path}")
    return joblib.load(scaler_path)

@st.cache_resource
def load_feature_columns():
    """Load lists of feature columns for each model type"""
    import json
    json_path = MODEL_DIR / "feature_columns.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Feature columns JSON not found: {json_path}")
    with open(json_path, 'r') as f:
        return json.load(f)

# ============================================================================
# Data Preprocessing
# ============================================================================

def get_all_feature_names():
    """Get complete list of features after one-hot encoding"""
    features_data = load_feature_columns()
    return features_data['all_features']

def preprocess_input(data_dict):
    """
    Convert user input to scaled features for models.
    
    Args:
        data_dict: Dictionary with user inputs
        
    Returns:
        DataFrame containing all 122 scaled features.
    """
    features_data = load_feature_columns()
    all_features = features_data['all_features']
    
    scaler = load_scaler()
    
    raw_vector = {}
    for col in all_features:
        if col.startswith('protocol_type_'):
            proto = col.split('protocol_type_')[1]
            raw_vector[col] = 1.0 if data_dict.get('protocol_type') == proto else 0.0
        elif col.startswith('service_'):
            serv = col.split('service_')[1]
            raw_vector[col] = 1.0 if data_dict.get('service') == serv else 0.0
        elif col.startswith('flag_'):
            flg = col.split('flag_')[1]
            raw_vector[col] = 1.0 if data_dict.get('flag') == flg else 0.0
        else:
            # Numerical feature
            raw_vector[col] = float(data_dict.get(col, 0.0))
            
    df_raw = pd.DataFrame([raw_vector], columns=all_features)
    
    scaled_values = scaler.transform(df_raw.values)
    df_scaled = pd.DataFrame(scaled_values, columns=all_features)
    
    return df_scaled

def validate_numerical_input(feature_name, value):
    """Validate numerical input against constraints"""
    if feature_name not in NUMERICAL_CONSTRAINTS:
        return True, None
    
    min_val, max_val = NUMERICAL_CONSTRAINTS[feature_name]
    if value < min_val or value > max_val:
        return False, f"Value must be between {min_val} and {max_val}"
    return True, None

# ============================================================================
# Prediction & Ensemble Logic
# ============================================================================

def make_predictions(X):
    """Get predictions from all models"""
    models = load_models()
    features_data = load_feature_columns()
    
    uncorr_features = features_data['uncorr_features']
    top30_features = features_data['top30_features']
    
    predictions = {}
    
    model_mapping = {
        'Logistic Regression': uncorr_features,
        'Random Forest': uncorr_features,
        'XGBoost': uncorr_features,
        'K-Nearest Neighbors': top30_features,
        'Isolation Forest': None
    }
    
    try:
        for model_name, model in models.items():
            try:
                feature_cols = model_mapping.get(model_name)
                X_model = X[feature_cols] if feature_cols is not None else X
                
                pred = model.predict(X_model)[0]
                prob = None
                
                if hasattr(model, 'predict_proba'):
                    probs = model.predict_proba(X_model)[0]
                    prob = max(probs)
                elif hasattr(model, 'score_samples'):  # Isolation Forest
                    prob = 1 / (1 + np.exp(model.score_samples(X_model)[0]))
                
                if model_name == 'Isolation Forest':
                    pred = 1 if pred == -1 else 0
                
                predictions[model_name] = {
                    'prediction': pred,
                    'confidence': prob,
                    'status': 'success'
                }
            except Exception as e:
                predictions[model_name] = {
                    'prediction': None,
                    'confidence': None,
                    'status': f'error: {str(e)}'
                }
    except Exception as e:
        st.error(f"Failed to load models: {str(e)}")
        return None
    
    return predictions

def ensemble_decision(predictions):
    """Make ensemble decision from all models"""
    valid_preds = [p['prediction'] for p in predictions.values() 
                   if p['status'] == 'success' and p['prediction'] is not None]
    
    if not valid_preds:
        return None, 0.0
    
    attack_votes = sum(valid_preds)
    total_votes = len(valid_preds)
    confidence = attack_votes / total_votes
    
    ensemble_pred = 1 if attack_votes >= (total_votes / 2) else 0
    return ensemble_pred, confidence

# ============================================================================
# UI Components
# ============================================================================

def render_header():
    """Render app header"""
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title("🔒 " + APP_TITLE)
    st.markdown("---")
    st.write("Detect network intrusion attacks using ensemble machine learning models")

def render_input_form():
    """Render input form for network connection features"""
    st.subheader("📊 Network Connection Features")
    
    input_data = {}
    
    # Categorical inputs (columns)
    col1, col2, col3 = st.columns(3)
    
    with col1:
        input_data['protocol_type'] = st.selectbox(
            "Protocol Type",
            PROTOCOL_TYPES,
            help="Network protocol (TCP, UDP, ICMP)"
        )
    
    with col2:
        input_data['service'] = st.selectbox(
            "Service",
            SERVICES,
            help="Network service type"
        )
    
    with col3:
        input_data['flag'] = st.selectbox(
            "Flag",
            FLAGS,
            help="TCP connection flag"
        )
    
    st.write("---")
    
    # Numerical inputs
    st.subheader("🔢 Traffic Statistics")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        input_data['duration'] = st.number_input(
            "Duration (seconds)", min_value=0, max_value=58329, value=0
        )
    with col2:
        input_data['src_bytes'] = st.number_input(
            "Source Bytes", min_value=0, max_value=4294967295, value=0
        )
    with col3:
        input_data['dst_bytes'] = st.number_input(
            "Dest Bytes", min_value=0, max_value=4294967295, value=0
        )
    with col4:
        input_data['land'] = st.number_input(
            "Land", min_value=0, max_value=1, value=0
        )
    with col5:
        input_data['hot'] = st.number_input(
            "Hot", min_value=0, max_value=101, value=0
        )
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        input_data['count'] = st.number_input(
            "Count", min_value=0, max_value=511, value=1
        )
    with col2:
        input_data['srv_count'] = st.number_input(
            "Srv Count", min_value=0, max_value=511, value=1
        )
    with col3:
        input_data['serror_rate'] = st.slider(
            "Serror Rate", 0.0, 1.0, 0.0
        )
    with col4:
        input_data['srv_serror_rate'] = st.slider(
            "Srv Serror Rate", 0.0, 1.0, 0.0
        )
    with col5:
        input_data['rerror_rate'] = st.slider(
            "Rerror Rate", 0.0, 1.0, 0.0
        )
    
    # Additional numerical features (with default 0)
    for feat in ['wrong_fragment', 'urgent', 'num_failed_logins', 'logged_in',
                 'num_compromised', 'root_shell', 'su_attempted', 'num_root',
                 'num_file_creations', 'num_outbound_cmds', 'is_host_login',
                 'is_guest_login', 'srv_rerror_rate', 'same_srv_rate',
                 'diff_srv_rate', 'srv_diff_host_rate']:
        input_data[feat] = 0
    
    return input_data

def render_predictions(predictions, ensemble_result):
    """Render prediction results"""
    st.subheader("🎯 Prediction Results")
    
    # Ensemble result
    ensemble_pred, ensemble_conf = ensemble_result
    
    if ensemble_pred is not None:
        result_col, conf_col = st.columns(2)
        
        with result_col:
            if ensemble_pred == 1:
                st.error("🚨 **ATTACK DETECTED**")
            else:
                st.success("✅ **NORMAL CONNECTION**")
        
        with conf_col:
            st.metric("Ensemble Confidence", f"{ensemble_conf*100:.1f}%")
    
    # Individual model predictions
    st.subheader("Individual Model Predictions")
    pred_cols = st.columns(5)
    
    for idx, (model_name, pred_result) in enumerate(predictions.items()):
        with pred_cols[idx % 5]:
            if pred_result['status'] == 'success':
                pred = pred_result['prediction']
                label = "🚨 Attack" if pred == 1 else "✅ Normal"
                conf = pred_result.get('confidence', 0)
                st.write(f"**{model_name}**")
                st.write(label)
                if conf is not None:
                    st.write(f"Conf: {conf*100:.1f}%" if isinstance(conf, float) else "")
            else:
                st.write(f"**{model_name}**")
                st.warning(f"Error: {pred_result['status']}")

# ============================================================================
# Main App
# ============================================================================

def main():
    """Main application"""
    render_header()
    
    try:
        # Load models at startup
        with st.spinner("Loading models..."):
            models = load_models()
        st.success(f"✓ Loaded {len(models)} models successfully")
    except FileNotFoundError as e:
        st.error(f"❌ {str(e)}")
        return
    
    # Input form
    st.write("")
    with st.form("prediction_form"):
        input_data = render_input_form()
        
        col1, col2 = st.columns(2)
        with col1:
            submitted = st.form_submit_button("🔍 Analyze Connection", use_container_width=True)
        with col2:
            st.form_submit_button("🔄 Clear Form", use_container_width=True)
    
    # Process predictions
    if submitted:
        try:
            # Preprocess input
            X = preprocess_input(input_data)
            
            # Make predictions
            st.write("")
            with st.spinner("Analyzing..."):
                predictions = make_predictions(X)
                ensemble_result = ensemble_decision(predictions)
            
            # Render results
            render_predictions(predictions, ensemble_result)
            
            # Show feature values (for debugging)
            with st.expander("📋 Feature Values (Debug)"):
                st.write(input_data)
        
        except Exception as e:
            st.error(f"Error during prediction: {str(e)}")
            import traceback
            st.write(traceback.format_exc())

if __name__ == "__main__":
    main()
