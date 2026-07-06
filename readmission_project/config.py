import os
from pathlib import Path


# Define project-wide paths and environment settings in one place.
BASE_DIR = Path(__file__).resolve().parent.parent
os.environ["MPLCONFIGDIR"] = str(BASE_DIR / ".matplotlib")

DATA_PATH = BASE_DIR / "dataset" / "diabetic_data.csv"
DB_PATH = BASE_DIR / "patient_readmission.sqlite"
OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_NAME = "patient_data"

MEDICATION_COLUMNS = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "examide",
    "citoglipton",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
]
