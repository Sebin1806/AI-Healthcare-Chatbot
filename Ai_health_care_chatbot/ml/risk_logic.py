def calculate_risk(symptom_count):
    if symptom_count <= 2:
        return "Low"
    elif symptom_count <= 4:
        return "Medium"
    else:
        return "High"
