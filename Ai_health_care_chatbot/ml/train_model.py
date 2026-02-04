import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
df = pd.read_csv("C:\\Users\\Asus\\OneDrive\\Desktop\\Ai_health_care_chatbot\\data\\dataset.csv")

# Get all unique symptoms from all symptom columns
symptom_cols = [col for col in df.columns if col.startswith("Symptom_")]
all_symptoms = set()

for col in symptom_cols:
    symptoms_in_col = df[col].dropna().unique()
    for symptom in symptoms_in_col:
        # Clean up symptom names (strip whitespace)
        symptom_clean = str(symptom).strip()
        if symptom_clean:
            all_symptoms.add(symptom_clean)

all_symptoms = sorted(list(all_symptoms))
print(f"Found {len(all_symptoms)} unique symptoms")

# Create binary features for each symptom
X = pd.DataFrame(0, index=df.index, columns=all_symptoms)

for col in symptom_cols:
    for idx, row in df.iterrows():
        if pd.notna(row[col]):
            symptom = str(row[col]).strip()
            if symptom in all_symptoms:
                X.loc[idx, symptom] = 1

y = df["Disease"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Save model
joblib.dump(model, "ml/model.pkl")
print("Model saved to ml/model.pkl")

