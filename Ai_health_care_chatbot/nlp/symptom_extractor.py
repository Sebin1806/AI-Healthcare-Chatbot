import os

# Import spaCy only if available; otherwise continue without it
try:
    import spacy
except ImportError:
    spacy = None

# Try to load small English model when spaCy is present, otherwise leave nlp None
nltk_like = None
if spacy is not None:
    try:
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        nlp = spacy.blank("en")
else:
    nlp = None

# Symptom patterns in English
SYMPTOMS_EN = [
    "fever", "cough", "headache", "fatigue", "nausea",
    "vomiting", "diarrhea", "chest pain", "shortness of breath",
    "itching", "skin rash", "nodal skin eruptions", "dischromic patches"
]

# Symptom patterns in Tamil (mapped to English equivalents)
SYMPTOMS_TA = {
    "காய்ச்சல்": "fever",
    "இருமல்": "cough",
    "தலைவலி": "headache",
    "சோர்வு": "fatigue",
    "குமட்டல்": "nausea",
    "வாந்தி": "vomiting",
    "வயிற்றுப்போக்கு": "diarrhea",
    "மார்பு வலி": "chest pain",
    "சுவாசிப்பதில் சிரமம்": "shortness of breath",
    "அரிப்பு": "itching",
    "தோல் வெடிப்பு": "skin rash",
}

def extract_symptoms(text: str, language: str = "en"):
    """Return a list of detected symptoms from free text.

    Supports both English and Tamil input text.
    """
    if not text:
        return []

    text_low = text.lower()
    extracted = set()

    if language == "ta":
        # Match Tamil symptoms and convert to English equivalents
        for tamil_symptom, english_symptom in SYMPTOMS_TA.items():
            if tamil_symptom in text:
                extracted.add(english_symptom.replace(" ", "_"))
    else:
        # Match English symptoms
        for pattern in SYMPTOMS_EN:
            if pattern in text_low:
                extracted.add(pattern.replace(" ", "_"))

    return list(extracted)
