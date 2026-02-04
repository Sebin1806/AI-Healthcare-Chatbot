import sys
sys.path.append(r'C:\Users\Asus\OneDrive\Desktop\Ai_health_care_chatbot')

from nlp.symptom_extractor import extract_symptoms
from config.translations import get_text

# Test English
print("=== ENGLISH TEST ===")
symptoms_en = extract_symptoms("I have fever and chest pain", "en")
print(f"Symptoms detected (English): {symptoms_en}")
print(f"Title: {get_text('title', 'en')}")

# Test Tamil
print("\n=== TAMIL TEST ===")
symptoms_ta = extract_symptoms("எனக்கு காய்ச்சல் மற்றும் மார்பு வலி உள்ளது", "ta")
print(f"Symptoms detected (Tamil): {symptoms_ta}")
print(f"Title: {get_text('title', 'ta')}")

print("\n✅ Tests completed successfully!")
