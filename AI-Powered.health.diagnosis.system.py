import os
import json
import csv
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from collections import defaultdict

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

try:
    from colorama import Fore, Style, init
    init(autoreset=True)
    C = {
        "title":  Fore.CYAN + Style.BRIGHT,
        "ok":     Fore.GREEN + Style.BRIGHT,
        "warn":   Fore.YELLOW + Style.BRIGHT,
        "err":    Fore.RED + Style.BRIGHT,
        "info":   Fore.WHITE,
        "reset":  Style.RESET_ALL,
        "accent": Fore.MAGENTA + Style.BRIGHT,
        "header": Fore.BLUE + Style.BRIGHT,
    }
except ImportError:
    C = defaultdict(str)

DISEASE_KB = {
    "Influenza (Flu)": {
        "description": "A contagious respiratory illness caused by influenza viruses.",
        "treatments": ["Rest and hydration", "Antiviral medications (Oseltamivir)", "Acetaminophen for fever/pain"],
        "precautions": ["Annual flu vaccine", "Wash hands frequently", "Avoid close contact with sick people"],
        "severity": "Moderate",
        "specialist": "General Physician",
    },
    "Common Cold": {
        "description": "A viral infection of the upper respiratory tract.",
        "treatments": ["Rest", "Stay hydrated", "OTC decongestants", "Saline nasal drops"],
        "precautions": ["Hand hygiene", "Avoid touching face", "Maintain distance from infected people"],
        "severity": "Mild",
        "specialist": "General Physician",
    },
    "Dengue Fever": {
        "description": "A mosquito-borne viral disease common in tropical climates.",
        "treatments": ["Fluid replacement therapy", "Acetaminophen (avoid aspirin/NSAIDs)", "Hospitalization if severe"],
        "precautions": ["Use mosquito repellent", "Wear long-sleeved clothes", "Eliminate standing water"],
        "severity": "Severe",
        "specialist": "Infectious Disease Specialist",
    },
    "Malaria": {
        "description": "A life-threatening disease caused by Plasmodium parasites via mosquito bites.",
        "treatments": ["Chloroquine / Artemisinin-based therapy", "IV Quinine for severe cases"],
        "precautions": ["Prophylactic antimalarials", "Insecticide-treated bed nets", "Indoor spraying"],
        "severity": "Severe",
        "specialist": "Infectious Disease Specialist",
    },
    "Typhoid": {
        "description": "A bacterial infection from Salmonella typhi via contaminated food/water.",
        "treatments": ["Ciprofloxacin / Azithromycin antibiotics", "Fluid and electrolyte replacement"],
        "precautions": ["Typhoid vaccine", "Safe drinking water", "Proper food hygiene"],
        "severity": "Severe",
        "specialist": "Gastroenterologist / Infectious Disease",
    },
    "Diabetes (Type 2)": {
        "description": "A chronic condition affecting how the body processes blood sugar.",
        "treatments": ["Metformin / Insulin therapy", "Low-carb diet", "Regular exercise"],
        "precautions": ["Monitor blood glucose", "Maintain healthy weight", "Avoid sugary foods"],
        "severity": "Chronic",
        "specialist": "Endocrinologist",
    },
    "Hypertension": {
        "description": "Chronically elevated blood pressure that increases risk of heart disease.",
        "treatments": ["ACE inhibitors / Beta-blockers", "Low-sodium diet", "Aerobic exercise"],
        "precautions": ["Monitor BP regularly", "Reduce stress", "Limit alcohol and sodium"],
        "severity": "Chronic",
        "specialist": "Cardiologist",
    },
    "Asthma": {
        "description": "Chronic inflammation of airways causing breathing difficulties.",
        "treatments": ["Inhaled corticosteroids", "Bronchodilators (Salbutamol)", "Avoid triggers"],
        "precautions": ["Carry rescue inhaler", "Avoid allergens/smoke", "Monitor peak flow"],
        "severity": "Chronic",
        "specialist": "Pulmonologist",
    },
    "Pneumonia": {
        "description": "Infection that inflames air sacs in one or both lungs.",
        "treatments": ["Antibiotics (Amoxicillin)", "Oxygen therapy if needed", "Rest and fluids"],
        "precautions": ["Pneumococcal vaccine", "Flu vaccine", "No smoking"],
        "severity": "Severe",
        "specialist": "Pulmonologist",
    },
    "Migraine": {
        "description": "Recurring headaches causing severe throbbing pain, often with nausea.",
        "treatments": ["Triptans (Sumatriptan)", "Ibuprofen / Aspirin", "Preventive therapy for chronic cases"],
        "precautions": ["Identify and avoid triggers", "Maintain sleep schedule", "Stress management"],
        "severity": "Moderate",
        "specialist": "Neurologist",
    },
    "Appendicitis": {
        "description": "Inflammation of the appendix — a medical emergency.",
        "treatments": ["Emergency appendectomy (surgery)", "IV antibiotics pre/post surgery"],
        "precautions": ["Seek immediate medical care", "Do NOT apply heat to abdomen"],
        "severity": "Critical",
        "specialist": "Emergency Surgeon",
    },
    "Gastroenteritis": {
        "description": "Inflammation of stomach and intestines, usually from infection.",
        "treatments": ["Oral rehydration salts", "BRAT diet", "Antiemetics if needed"],
        "precautions": ["Hand hygiene", "Safe food handling", "Avoid raw/undercooked food"],
        "severity": "Mild-Moderate",
        "specialist": "Gastroenterologist",
    },
}

ALL_SYMPTOMS = [
    "fever", "high_fever", "chills", "sweating", "headache", "severe_headache",
    "body_ache", "fatigue", "weakness", "cough", "dry_cough", "productive_cough",
    "sore_throat", "runny_nose", "nasal_congestion", "sneezing", "shortness_of_breath",
    "chest_pain", "chest_tightness", "wheezing", "rapid_breathing", "nausea",
    "vomiting", "diarrhea", "abdominal_pain", "severe_abdominal_pain", "loss_of_appetite",
    "weight_loss", "joint_pain", "muscle_pain", "rash", "skin_rash", "bleeding",
    "nosebleed", "low_platelet", "eye_pain", "sensitivity_to_light", "dizziness",
    "confusion", "frequent_urination", "excessive_thirst", "blurred_vision",
    "slow_healing", "high_blood_pressure", "palpitations", "ankle_swelling",
    "neck_stiffness", "right_lower_abdomen_pain", "rebound_tenderness",
    "night_sweats", "dark_urine", "yellow_skin",
]

SYMPTOM_ALIASES = {
    "temperature": "fever", "hot": "fever", "pyrexia": "fever",
    "high temperature": "high_fever", "very hot": "high_fever", "very high fever": "high_fever",
    "shiver": "chills", "shivering": "chills", "cold": "chills", "rigors": "chills",
    "sweat": "sweating", "perspiring": "sweating", "night sweat": "night_sweats",
    "head pain": "headache", "head ache": "headache",
    "bad headache": "severe_headache", "intense headache": "severe_headache",
    "migraine headache": "severe_headache",
    "pain in body": "body_ache", "body pain": "body_ache", "aching": "body_ache",
    "tired": "fatigue", "tiredness": "fatigue", "exhausted": "fatigue",
    "lethargy": "fatigue", "lethargic": "fatigue", "no energy": "fatigue",
    "weak": "weakness", "no strength": "weakness", "feeling weak": "weakness",
    "coughing": "cough", "coughs": "cough",
    "dry cough": "dry_cough", "no phlegm": "dry_cough",
    "wet cough": "productive_cough", "phlegm": "productive_cough",
    "throat pain": "sore_throat", "painful throat": "sore_throat", "scratchy throat": "sore_throat",
    "blocked nose": "nasal_congestion", "stuffy nose": "nasal_congestion", "congested": "nasal_congestion",
    "sneezes": "sneezing", "sneezing a lot": "sneezing",
    "breathless": "shortness_of_breath", "cant breathe": "shortness_of_breath",
    "breathing difficulty": "shortness_of_breath", "difficulty breathing": "shortness_of_breath",
    "out of breath": "shortness_of_breath",
    "chest ache": "chest_pain", "chest hurts": "chest_pain", "heart pain": "chest_pain",
    "tight chest": "chest_tightness", "pressure in chest": "chest_tightness",
    "feel sick": "nausea", "sick feeling": "nausea", "queasy": "nausea", "nauseous": "nausea",
    "throwing up": "vomiting", "puking": "vomiting", "vomit": "vomiting",
    "loose stool": "diarrhea", "loose motion": "diarrhea", "watery stool": "diarrhea",
    "stomach pain": "abdominal_pain", "belly pain": "abdominal_pain", "tummy ache": "abdominal_pain",
    "stomach ache": "abdominal_pain", "stomach cramps": "abdominal_pain",
    "severe stomach pain": "severe_abdominal_pain",
    "no appetite": "loss_of_appetite", "not eating": "loss_of_appetite", "cant eat": "loss_of_appetite",
    "losing weight": "weight_loss", "weight loss": "weight_loss",
    "joint ache": "joint_pain", "joints hurt": "joint_pain", "painful joints": "joint_pain",
    "muscle ache": "muscle_pain", "muscles hurt": "muscle_pain", "muscle cramps": "muscle_pain",
    "skin rash": "rash", "spots": "rash", "itchy skin": "rash", "hives": "rash",
    "bleeding gums": "bleeding", "blood": "bleeding", "bleeds": "bleeding",
    "nose bleed": "nosebleed", "bleeding nose": "nosebleed",
    "eye ache": "eye_pain", "eyes hurt": "eye_pain", "pain behind eyes": "eye_pain",
    "light sensitivity": "sensitivity_to_light", "sensitive to light": "sensitivity_to_light",
    "dizzy": "dizziness", "vertigo": "dizziness", "lightheaded": "dizziness",
    "urinating a lot": "frequent_urination", "peeing a lot": "frequent_urination",
    "urinate frequently": "frequent_urination",
    "very thirsty": "excessive_thirst", "always thirsty": "excessive_thirst",
    "blurry vision": "blurred_vision", "vision blurry": "blurred_vision", "vision problems": "blurred_vision",
    "wounds not healing": "slow_healing", "slow wound healing": "slow_healing",
    "high bp": "high_blood_pressure", "blood pressure": "high_blood_pressure", "bp high": "high_blood_pressure",
    "heart pounding": "palpitations", "racing heart": "palpitations", "irregular heartbeat": "palpitations",
    "swollen ankles": "ankle_swelling", "ankles swollen": "ankle_swelling", "swollen feet": "ankle_swelling",
    "stiff neck": "neck_stiffness", "neck pain": "neck_stiffness",
    "lower right pain": "right_lower_abdomen_pain", "right side pain": "right_lower_abdomen_pain",
    "urine dark": "dark_urine", "brown urine": "dark_urine", "dark yellow urine": "dark_urine",
    "yellow eyes": "yellow_skin", "jaundice": "yellow_skin", "yellow skin": "yellow_skin",
    "low platelets": "low_platelet", "platelet low": "low_platelet",
    "confusion": "confusion", "confused": "confusion", "disoriented": "confusion",
}

def fuzzy_match_symptom(token):
    token_norm = token.strip().lower()
    token_underscore = token_norm.replace(" ", "_").replace("-", "_")

    if token_underscore in ALL_SYMPTOMS:
        return token_underscore
    if token_norm in ALL_SYMPTOMS:
        return token_norm

    for alias, mapped in SYMPTOM_ALIASES.items():
        if alias == token_norm or alias.replace(" ", "_") == token_underscore:
            return mapped

    for sym in ALL_SYMPTOMS:
        if token_underscore in sym or sym in token_underscore:
            return sym
        if token_norm in sym.replace("_", " ") or sym.replace("_", " ") in token_norm:
            return sym

    for alias, mapped in SYMPTOM_ALIASES.items():
        alias_norm = alias.replace(" ", "_")
        if token_underscore in alias_norm or alias_norm in token_underscore:
            return mapped

    return None

def parse_user_symptoms(raw_input: str):
    comma_tokens = [t.strip().lower() for t in raw_input.split(",") if t.strip()]
    matched = {}
    unmatched = []

    for token in comma_tokens:
        result = fuzzy_match_symptom(token)
        if result:
            matched[result] = 1
        else:
            for word in token.split():
                r2 = fuzzy_match_symptom(word)
                if r2:
                    matched[r2] = 1
                else:
                    unmatched.append(word)

    return matched, unmatched

def build_training_data():
    si = {s: i for i, s in enumerate(ALL_SYMPTOMS)}
    n = len(ALL_SYMPTOMS)

    def row(disease, symptoms_present):
        vec = [0] * n
        for s in symptoms_present:
            if s in si:
                vec[si[s]] = 1
        return vec + [disease]

    records = []
    np.random.seed(42)

    disease_patterns = {
        "Influenza (Flu)": [
            "fever", "high_fever", "chills", "headache", "body_ache", "fatigue",
            "cough", "sore_throat", "runny_nose", "muscle_pain"
        ],
        "Common Cold": [
            "runny_nose", "nasal_congestion", "sneezing", "sore_throat",
            "cough", "headache", "fatigue"
        ],
        "Dengue Fever": [
            "high_fever", "severe_headache", "eye_pain", "rash", "joint_pain",
            "muscle_pain", "nausea", "vomiting", "bleeding", "nosebleed",
            "low_platelet", "fatigue"
        ],
        "Malaria": [
            "high_fever", "chills", "sweating", "headache", "nausea",
            "vomiting", "muscle_pain", "fatigue", "diarrhea", "night_sweats"
        ],
        "Typhoid": [
            "fever", "headache", "abdominal_pain", "loss_of_appetite",
            "nausea", "diarrhea", "fatigue", "weakness", "rash", "dark_urine"
        ],
        "Diabetes (Type 2)": [
            "frequent_urination", "excessive_thirst", "blurred_vision",
            "fatigue", "slow_healing", "weight_loss"
        ],
        "Hypertension": [
            "high_blood_pressure", "headache", "dizziness", "palpitations",
            "chest_pain", "ankle_swelling", "blurred_vision"
        ],
        "Asthma": [
            "wheezing", "shortness_of_breath", "chest_tightness",
            "cough", "dry_cough", "fatigue"
        ],
        "Pneumonia": [
            "fever", "productive_cough", "chest_pain", "shortness_of_breath",
            "rapid_breathing", "fatigue", "chills", "nausea"
        ],
        "Migraine": [
            "severe_headache", "nausea", "vomiting", "sensitivity_to_light",
            "dizziness", "weakness", "fatigue"
        ],
        "Appendicitis": [
            "severe_abdominal_pain", "right_lower_abdomen_pain",
            "rebound_tenderness", "fever", "nausea", "vomiting", "loss_of_appetite"
        ],
        "Gastroenteritis": [
            "nausea", "vomiting", "diarrhea", "abdominal_pain",
            "fever", "fatigue", "weakness"
        ],
    }

    for disease, core_symptoms in disease_patterns.items():
        for _ in range(80):
            n_core = max(3, int(len(core_symptoms) * np.random.uniform(0.75, 1.0)))
            chosen = list(np.random.choice(core_symptoms, size=n_core, replace=False))
            noise_count = np.random.randint(0, 3)
            noise = list(np.random.choice(ALL_SYMPTOMS, size=noise_count, replace=False))
            records.append(row(disease, chosen + noise))

    return pd.DataFrame(records, columns=ALL_SYMPTOMS + ["disease"])


class HealthDiagnosisSystem:
    def __init__(self):
        self.model = None
        self.label_encoder = LabelEncoder()
        self.accuracy = 0.0
        self._train()

    def _train(self):
        print(f"\n{C['info']}  ⚙  Training Decision Tree model...")
        df = build_training_data()

        X = df[ALL_SYMPTOMS].values
        y = self.label_encoder.fit_transform(df["disease"].values)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        self.model = DecisionTreeClassifier(
            max_depth=15,
            min_samples_split=4,
            min_samples_leaf=2,
            criterion="gini",
            random_state=42,
        )
        self.model.fit(X_train, y_train)
        self.accuracy = accuracy_score(y_test, self.model.predict(X_test))
        print(f"{C['ok']}  ✔  Model trained! Accuracy: {self.accuracy * 100:.1f}%\n")

    def predict(self, symptoms_dict: dict) -> dict:
        vec = np.zeros(len(ALL_SYMPTOMS))
        for i, sym in enumerate(ALL_SYMPTOMS):
            vec[i] = symptoms_dict.get(sym, 0)

        proba = self.model.predict_proba([vec])[0]
        pred_idx = np.argmax(proba)
        confidence = proba[pred_idx]
        disease = self.label_encoder.inverse_transform([pred_idx])[0]

        top3_idx = np.argsort(proba)[::-1][:3]
        alternatives = [
            {"disease": self.label_encoder.inverse_transform([i])[0], "probability": float(proba[i])}
            for i in top3_idx
        ]

        kb = DISEASE_KB.get(disease, {})
        return {
            "predicted_disease": disease,
            "confidence": float(confidence),
            "severity": kb.get("severity", "Unknown"),
            "description": kb.get("description", ""),
            "treatments": kb.get("treatments", []),
            "precautions": kb.get("precautions", []),
            "specialist": kb.get("specialist", "General Physician"),
            "top3_alternatives": alternatives,
            "symptoms_used": [s for s, v in symptoms_dict.items() if v == 1],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    def show_model_info(self):
        print(f"\n{C['header']}{'═'*60}")
        print(f"  📊  MODEL INFORMATION")
        print(f"{'═'*60}{C['reset']}")
        print(f"  Algorithm      : Decision Tree (GINI Criterion)")
        print(f"  Max Depth      : {self.model.max_depth}")
        print(f"  Total Symptoms : {len(ALL_SYMPTOMS)} (+ 80+ plain English aliases)")
        print(f"  Total Diseases : {len(self.label_encoder.classes_)}")
        print(f"  Test Accuracy  : {C['ok']}{self.accuracy * 100:.1f}%{C['reset']}")
        print(f"  Diseases Known : {', '.join(self.label_encoder.classes_)}\n")


def print_banner():
    print(f"""
{C['title']}
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║      🩺  AI-POWERED HEALTH DIAGNOSIS SYSTEM  🩺              ║
║          Decision Tree Disease Predictor                     ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
{C['reset']}""")
    print(f"{C['warn']}  ⚠  DISCLAIMER: This is a demonstration tool only.")
    print(f"     Always consult a qualified medical professional.{C['reset']}\n")


def print_result(result: dict, patient_name: str = "Patient"):
    sev_colors = {
        "Mild": C["ok"], "Moderate": C["warn"],
        "Severe": C["err"], "Critical": C["err"],
        "Chronic": C["accent"],
    }
    sev_col = sev_colors.get(result["severity"], C["info"])
    conf_pct = result["confidence"] * 100
    conf_bar = "█" * int(conf_pct / 5) + "░" * (20 - int(conf_pct / 5))

    print(f"\n{C['header']}{'═'*60}")
    print(f"  🔬  DIAGNOSIS REPORT — {patient_name}")
    print(f"{'═'*60}{C['reset']}")
    print(f"\n  🏥  Predicted Disease : {C['title']}{result['predicted_disease']}{C['reset']}")
    print(f"  📊  Confidence        : {C['ok']}{conf_pct:.1f}%{C['reset']}  [{conf_bar}]")
    print(f"  ⚡  Severity          : {sev_col}{result['severity']}{C['reset']}")
    print(f"  👨‍⚕️  See Specialist    : {C['accent']}{result['specialist']}{C['reset']}")
    print(f"\n  📝  Description:\n      {result['description']}")
    print(f"\n  💊  Recommended Treatments:")
    for t in result["treatments"]:
        print(f"      • {t}")
    print(f"\n  🛡  Precautions:")
    for p in result["precautions"]:
        print(f"      • {p}")
    print(f"\n  🔍  Symptoms Detected  : {', '.join(result['symptoms_used']) or 'None'}")
    print(f"  🕐  Timestamp         : {result['timestamp']}")
    print(f"\n  📈  Top-3 Differential Diagnoses:")
    for i, alt in enumerate(result["top3_alternatives"], 1):
        bar = "▓" * int(alt["probability"] * 20)
        print(f"      {i}. {alt['disease']:<30} {alt['probability']*100:5.1f}%  {bar}")
    print(f"{C['header']}{'═'*60}{C['reset']}\n")


def manual_input_mode(system: HealthDiagnosisSystem):
    print(f"\n{C['title']}━━━  MANUAL SYMPTOM INPUT  ━━━{C['reset']}")
    name   = input(f"  Patient Name (or press Enter to skip): ").strip() or "Anonymous"
    age    = input(f"  Age: ").strip()
    gender = input(f"  Gender (M/F/Other): ").strip()

    print(f"\n{C['info']}  Type symptoms in ANY form — plain English OR exact names.")
    print(f"  Separate multiple symptoms with commas.\n")
    print(f"  Plain English examples (all accepted):")
    print(f"    tired, feel sick, cant breathe, throwing up, dizzy")
    print(f"    loose motion, body pain, bleeding nose, stiff neck")
    print(f"    high bp, blurry vision, very thirsty, peeing a lot")
    print(f"\n  All 53 exact symptom names:{C['reset']}")

    cols = 3
    rows_list = [ALL_SYMPTOMS[i:i+cols] for i in range(0, len(ALL_SYMPTOMS), cols)]
    for r in rows_list:
        print("  " + "  |  ".join(f"{s:<28}" for s in r))

    print()
    raw = input(f"  Enter your symptoms: ").strip().lower()

    if not raw:
        print(f"{C['err']}  ✘  No symptoms entered. Cannot diagnose.{C['reset']}")
        return

    matched, unmatched = parse_user_symptoms(raw)

    if unmatched:
        print(f"\n{C['warn']}  ⚠  Could not map these to known symptoms: {', '.join(set(unmatched))}{C['reset']}")
    if matched:
        print(f"{C['ok']}  ✔  Matched symptoms: {', '.join(matched.keys())}{C['reset']}")
    else:
        print(f"\n{C['warn']}  ⚠  No symptoms matched. Predicting from baseline (low confidence expected).{C['reset']}")

    result = system.predict(matched)
    print_result(result, f"{name} (Age: {age}, {gender})")

    save = input("  Save this report to JSON? (y/n): ").strip().lower()
    if save == "y":
        fname = f"report_{name.replace(' ','_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        result["patient"] = {"name": name, "age": age, "gender": gender}
        with open(fname, "w") as f:
            json.dump(result, f, indent=2)
        print(f"{C['ok']}  ✔  Report saved: {fname}{C['reset']}")


def file_upload_mode(system: HealthDiagnosisSystem):
    print(f"\n{C['title']}━━━  PATIENT HISTORY FILE UPLOAD  ━━━{C['reset']}")
    print(f"\n  Supported formats:")
    print(f"   CSV  — columns: name, age, gender, <symptom columns as 0 or 1>")
    print(f"   JSON — list of patient objects with symptom keys set to 0 or 1\n")

    path = input("  Enter file path (CSV or JSON): ").strip().strip('"').strip("'")

    if not Path(path).exists():
        print(f"{C['err']}  ✘  File not found: {path}{C['reset']}")
        return

    ext = Path(path).suffix.lower()
    patients = []

    try:
        if ext == ".csv":
            df = pd.read_csv(path)
            df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
            for _, row in df.iterrows():
                sym_dict = {sym: int(row.get(sym, 0)) for sym in ALL_SYMPTOMS if sym in df.columns}
                patients.append({
                    "name": str(row.get("name", "Unknown")),
                    "age": str(row.get("age", "N/A")),
                    "gender": str(row.get("gender", "N/A")),
                    "symptoms": sym_dict,
                })
        elif ext == ".json":
            with open(path, "r") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data = [data]
            for p in data:
                sym_dict = {s: int(p.get(s, 0)) for s in ALL_SYMPTOMS}
                patients.append({
                    "name": p.get("name", "Unknown"),
                    "age": str(p.get("age", "N/A")),
                    "gender": p.get("gender", "N/A"),
                    "symptoms": sym_dict,
                })
        else:
            print(f"{C['err']}  ✘  Unsupported file type. Use .csv or .json{C['reset']}")
            return
    except Exception as e:
        print(f"{C['err']}  ✘  Error reading file: {e}{C['reset']}")
        return

    print(f"\n{C['ok']}  ✔  Loaded {len(patients)} patient record(s).{C['reset']}")

    batch_results = []
    for p in patients:
        result = system.predict(p["symptoms"])
        result["patient"] = {"name": p["name"], "age": p["age"], "gender": p["gender"]}
        print_result(result, f"{p['name']} (Age: {p['age']}, {p['gender']})")
        batch_results.append(result)

    print(f"\n{C['header']}{'═'*60}")
    print(f"  📋  BATCH SUMMARY")
    print(f"{'═'*60}{C['reset']}")
    print(f"  {'Name':<20} {'Disease':<28} {'Confidence':>10}  {'Severity'}")
    print(f"  {'-'*20} {'-'*28} {'-'*10}  {'-'*10}")
    for r in batch_results:
        print(f"  {r['patient']['name'][:19]:<20} {r['predicted_disease'][:27]:<28} {r['confidence']*100:>9.1f}%  {r['severity']}")

    save = input(f"\n  Save batch report to JSON? (y/n): ").strip().lower()
    if save == "y":
        fname = f"batch_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(fname, "w") as f:
            json.dump(batch_results, f, indent=2)
        print(f"{C['ok']}  ✔  Batch report saved: {fname}{C['reset']}")


def generate_sample_files():
    print(f"\n{C['info']}  Generating sample files...{C['reset']}")

    sample_csv = [["name", "age", "gender"] + ALL_SYMPTOMS]
    sample_csv.extend([
        ["Alice", 28, "F"] + [1 if s in ["fever","headache","body_ache","fatigue","chills","high_fever","muscle_pain","cough"] else 0 for s in ALL_SYMPTOMS],
        ["Bob",   45, "M"] + [1 if s in ["frequent_urination","excessive_thirst","blurred_vision","fatigue","weight_loss"] else 0 for s in ALL_SYMPTOMS],
        ["Carol", 33, "F"] + [1 if s in ["high_fever","eye_pain","rash","joint_pain","nausea","low_platelet","bleeding"] else 0 for s in ALL_SYMPTOMS],
    ])
    with open("sample_patients.csv", "w", newline="") as f:
        csv.writer(f).writerows(sample_csv)

    with open("sample_patients.json", "w") as f:
        json.dump([
            {"name": "David", "age": 52, "gender": "M",
             "high_blood_pressure": 1, "headache": 1, "dizziness": 1, "palpitations": 1, "chest_pain": 1},
            {"name": "Eva", "age": 22, "gender": "F",
             "severe_headache": 1, "nausea": 1, "vomiting": 1, "sensitivity_to_light": 1, "fatigue": 1},
        ], f, indent=2)

    print(f"{C['ok']}  ✔  Created: sample_patients.csv")
    print(f"  ✔  Created: sample_patients.json{C['reset']}\n")


def symptom_search():
    print(f"\n{C['title']}━━━  SYMPTOM SEARCH  ━━━{C['reset']}")
    query = input("  Search (partial word OK): ").strip().lower()
    matches = [s for s in ALL_SYMPTOMS if query in s]
    alias_matches = [f"{a}  →  {m}" for a, m in SYMPTOM_ALIASES.items() if query in a]
    if matches:
        print(f"\n{C['ok']}  Exact symptom matches:{C['reset']}")
        for m in matches:
            print(f"    • {m}")
    if alias_matches:
        print(f"\n{C['ok']}  Plain English aliases that contain '{query}':{C['reset']}")
        for a in alias_matches[:12]:
            print(f"    • {a}")
    if not matches and not alias_matches:
        print(f"{C['warn']}  No matches found for '{query}'{C['reset']}")


def main():
    print_banner()
    system = HealthDiagnosisSystem()
    system.show_model_info()

    while True:
        print(f"{C['header']}{'─'*50}")
        print(f"  MAIN MENU")
        print(f"{'─'*50}{C['reset']}")
        print(f"  {C['ok']}[1]{C['reset']} Manual Symptom Input  (plain English or exact names)")
        print(f"  {C['ok']}[2]{C['reset']} Upload Patient History File  (CSV / JSON)")
        print(f"  {C['ok']}[3]{C['reset']} Generate Sample Input Files")
        print(f"  {C['ok']}[4]{C['reset']} Search Symptoms")
        print(f"  {C['ok']}[5]{C['reset']} Show Model Info")
        print(f"  {C['ok']}[6]{C['reset']} Exit\n")

        choice = input("  Select option [1-6]: ").strip()

        if choice == "1":
            manual_input_mode(system)
        elif choice == "2":
            file_upload_mode(system)
        elif choice == "3":
            generate_sample_files()
        elif choice == "4":
            symptom_search()
        elif choice == "5":
            system.show_model_info()
        elif choice == "6":
            print(f"\n{C['accent']}  👋  Goodbye! Stay healthy! 🩺{C['reset']}\n")
            break
        else:
            print(f"{C['warn']}  ⚠  Invalid option. Choose 1-6.{C['reset']}")


if __name__ == "__main__":
    main()
