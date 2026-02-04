import os
import streamlit as st
import joblib
import pandas as pd
from datetime import datetime

from nlp.symptom_extractor import extract_symptoms
from ml.risk_logic import calculate_risk
from chatbot.llm_chat import generate_response
from config.translations import get_text

# Load model if available; otherwise continue without ML prediction
MODEL_PATH = os.path.join("ml", "model.pkl")
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
    except Exception:
        model = None

st.set_page_config(page_title="AI Healthcare Chatbot", layout="centered")

# Initialize session state
if "language" not in st.session_state:
    st.session_state.language = "en"
if "symptom_history" not in st.session_state:
    st.session_state.symptom_history = []

# Language selector in sidebar
with st.sidebar:
    st.session_state.language = st.selectbox(
        get_text("language", st.session_state.language),
        ["English", "Tamil"],
        key="lang_selector"
    )
    st.session_state.language = "en" if st.session_state.language == "English" else "ta"
    
    if st.button(get_text("clear_history", st.session_state.language)):
        st.session_state.symptom_history = []
        st.success(get_text("no_symptoms", st.session_state.language))
    
    if st.session_state.symptom_history:
        st.subheader(get_text("symptom_history", st.session_state.language))
        for i, entry in enumerate(st.session_state.symptom_history, 1):
            st.write(f"{i}. {entry['timestamp']} - {', '.join(entry['symptoms'])}")

st.title(get_text("title", st.session_state.language))
st.markdown(get_text("disclaimer", st.session_state.language))

# Main input section
col1, col2 = st.columns([4, 1])
with col1:
    user_input = st.text_area(
        get_text("describe_symptoms", st.session_state.language),
        height=100
    )
with col2:
    severity = st.slider(
        get_text("severity", st.session_state.language),
        1, 10, 5
    )

if st.button(get_text("analyze_btn", st.session_state.language), type="primary"):
    if user_input.strip():
        symptoms = extract_symptoms(user_input, st.session_state.language)
        
        if not symptoms:
            st.warning(get_text("no_symptoms", st.session_state.language))
        else:
            # Save to history
            st.session_state.symptom_history.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "symptoms": symptoms,
                "severity": severity,
                "language": st.session_state.language
            })
            
            if model is not None and hasattr(model, "feature_names_in_"):
                try:
                    input_data = pd.DataFrame(
                        [[1 if col in symptoms else 0 for col in model.feature_names_in_]],
                        columns=model.feature_names_in_
                    )
                    disease = model.predict(input_data)[0]
                except Exception:
                    disease = "Unknown (prediction failed)"
            else:
                disease = "Unknown (model unavailable)"
            
            risk = calculate_risk(len(symptoms) + (severity - 5) // 2)
            response = generate_response(symptoms, disease, risk, st.session_state.language)
            
            st.subheader(get_text("ai_response", st.session_state.language))
            st.write(response)
            
            st.subheader(get_text("summary", st.session_state.language))
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    get_text("possible_condition", st.session_state.language),
                    disease
                )
            with col2:
                st.metric(
                    get_text("risk_level", st.session_state.language),
                    get_text(risk.lower() if risk.lower() in ["low", "medium", "high"] else risk, st.session_state.language)
                )
            with col3:
                st.metric(
                    get_text("severity", st.session_state.language),
                    f"{severity}/10"
                )
            
            # Export report
            if st.button(get_text("export_report", st.session_state.language)):
                report = f"""
HEALTHCARE CHATBOT REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Language: {st.session_state.language}

SYMPTOMS: {', '.join(symptoms)}
SEVERITY: {severity}/10
POSSIBLE CONDITION: {disease}
RISK LEVEL: {risk}

FULL RESPONSE:
{response}
                """
                st.download_button(
                    label="Download Report",
                    data=report,
                    file_name=f"health_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain"
                )
                st.success(get_text("report_generated", st.session_state.language))
    else:
        st.warning(get_text("describe_symptoms", st.session_state.language))

