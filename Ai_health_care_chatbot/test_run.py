from nlp.symptom_extractor import extract_symptoms
from chatbot.llm_chat import generate_response
from ml.risk_logic import calculate_risk

if __name__ == '__main__':
    s = "I have fever and shortness of breath and chest pain"
    sym = extract_symptoms(s)
    print('SYM:', sym)
    disease = 'Common Cold'
    risk = calculate_risk(len(sym))
    print(generate_response(sym,disease,risk))
