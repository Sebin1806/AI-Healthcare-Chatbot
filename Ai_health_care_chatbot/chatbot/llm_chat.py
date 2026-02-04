import os
import pandas as pd
from config.translations import get_text

# Use correct CSV filenames from the data/ folder
DESC_CSV = os.path.join("data", "symptom_Description.csv")
PREC_CSV = os.path.join("data", "symptom_precaution.csv")

desc = pd.read_csv(DESC_CSV)
prec = pd.read_csv(PREC_CSV)


def _find_row_by_disease(df, disease_name):
    if not disease_name:
        return None
    match = df[df["Disease"].str.lower() == disease_name.strip().lower()]
    if match.empty:
        return None
    return match.iloc[0]


def generate_response(symptoms, disease, risk, language="en"):
    """Build a textual response using description and precautions CSVs.
    
    Supports both English and Tamil output (Tamil uses translated keys).
    """
    desc_row = _find_row_by_disease(desc, disease)
    prec_row = _find_row_by_disease(prec, disease)

    description_text = desc_row["Description"] if desc_row is not None else "Information not available."

    response = f"""
{get_text("possible_condition", language)} {disease}

{get_text("description", language)}
{description_text}

{get_text("risk_level", language)} {risk}

{get_text("precautions", language)}
"""

    if prec_row is not None:
        for col in ["Precaution_1", "Precaution_2", "Precaution_3", "Precaution_4"]:
            val = prec_row.get(col, "")
            if pd.notna(val) and str(val).strip():
                response += f"- {val}\n"

    response += f"\n{get_text('medical_disclaimer', language)}"

    return response

