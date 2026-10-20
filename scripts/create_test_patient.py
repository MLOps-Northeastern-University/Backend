"""Act as the nurse at discharge: create a patient and print the one-time code.

Usage:
    python -m scripts.create_test_patient "Ayush Test"
    python -m scripts.create_test_patient "Ayush Test" heart_failure hypertension
"""
import sys

from app.config import settings
from app.db import SessionLocal
from app.enrollment import create_patient_with_code

name = sys.argv[1] if len(sys.argv) > 1 else "Test Patient"
conditions = sys.argv[2:] or ["heart_failure"]

with SessionLocal() as db:
    patient, code = create_patient_with_code(
        db, full_name=name, phone="+1-555-0100", age=67, sex="male", conditions=conditions
    )
    print(f"Created {name} ({patient.id}) with {', '.join(conditions)}")
    print(f"One-time code for the discharge sheet: {code}")
    print(f"Valid for {settings.code_valid_hours} hours")
