"""Payer-policy knowledge used by the simulator and by the rule layer.

Procedure (CPT) and diagnosis (ICD-10-CM) codes are real code-system entries.
Payer names and payer rules are FICTIONAL and simplified for demonstration.
Denial reason codes follow real CARC (Claim Adjustment Reason Code) meanings.
"""
from __future__ import annotations

PROCEDURES: dict[str, dict] = {
    "70553": {"desc": "MRI brain without and with contrast", "base_cost": 2600, "imaging": True},
    "72148": {"desc": "MRI lumbar spine without contrast", "base_cost": 1800, "imaging": True},
    "93306": {"desc": "Transthoracic echocardiography, complete", "base_cost": 1500, "imaging": True},
    "45378": {"desc": "Colonoscopy, diagnostic", "base_cost": 2200, "imaging": False},
    "29881": {"desc": "Knee arthroscopy with meniscectomy", "base_cost": 6500, "imaging": False},
    "99214": {"desc": "Office visit, established patient, moderate", "base_cost": 180, "imaging": False},
    "71046": {"desc": "Chest X-ray, 2 views", "base_cost": 120, "imaging": True},
    "97110": {"desc": "Therapeutic exercise, each 15 minutes", "base_cost": 90, "imaging": False},
    "80053": {"desc": "Comprehensive metabolic panel", "base_cost": 60, "imaging": False},
    "77067": {"desc": "Screening mammography, bilateral", "base_cost": 250, "imaging": True},
}

DIAGNOSES: dict[str, str] = {
    "G43.909": "Migraine, unspecified, not intractable",
    "G40.909": "Epilepsy, unspecified, not intractable",
    "R51.9": "Headache, unspecified",
    "M54.50": "Low back pain, unspecified",
    "M51.26": "Other intervertebral disc displacement, lumbar region",
    "I50.9": "Heart failure, unspecified",
    "I48.91": "Unspecified atrial fibrillation",
    "R07.9": "Chest pain, unspecified",
    "K92.1": "Melena",
    "Z12.11": "Encounter for screening for malignant neoplasm of colon",
    "S83.241A": "Other tear of medial meniscus, current injury, right knee, initial encounter",
    "M17.11": "Unilateral primary osteoarthritis, right knee",
    "E11.9": "Type 2 diabetes mellitus without complications",
    "I10": "Essential (primary) hypertension",
    "J18.9": "Pneumonia, unspecified organism",
    "R05.9": "Cough, unspecified",
    "Z12.31": "Encounter for screening mammogram for malignant neoplasm of breast",
}

# Diagnoses that support each procedure (simplified medical-necessity table).
SUPPORTED_DX: dict[str, set[str]] = {
    "70553": {"G43.909", "G40.909", "R51.9"},
    "72148": {"M54.50", "M51.26"},
    "93306": {"I50.9", "I48.91", "R07.9"},
    "45378": {"K92.1", "Z12.11"},
    "29881": {"S83.241A", "M17.11"},
    "99214": {"E11.9", "I10", "M54.50", "R07.9", "R05.9", "G43.909", "M17.11"},
    "71046": {"J18.9", "R05.9", "R07.9", "I50.9"},
    "97110": {"M54.50", "M51.26", "M17.11", "S83.241A"},
    "80053": {"E11.9", "I10", "I50.9"},
    "77067": {"Z12.31"},
}

# Diagnosis that is supported but weak on its own for advanced imaging
# (raises medical-necessity risk, CARC 50).
WEAK_DX_FOR: dict[str, set[str]] = {
    "70553": {"R51.9"},
    "72148": {"M54.50"},
    "93306": {"R07.9"},
}

PAYERS: dict[str, dict] = {
    # FICTIONAL payers with simplified rules.
    "Northwind Health": {"prior_auth": {"70553", "72148", "29881", "93306"}, "timely_filing_days": 90},
    "Bluepeak Insurance": {"prior_auth": {"70553", "72148", "29881"}, "timely_filing_days": 180},
    "Crescent Care": {"prior_auth": {"29881", "45378"}, "timely_filing_days": 120},
    "Harbor Mutual": {"prior_auth": {"70553", "29881", "93306", "97110"}, "timely_filing_days": 365},
    "Summit Benefit Plan": {"prior_auth": {"72148", "29881"}, "timely_filing_days": 90},
}

CARC = {
    "CO-197": "Precertification/authorization/notification/pre-treatment absent.",
    "CO-11": "The diagnosis is inconsistent with the procedure.",
    "CO-16": "Claim/service lacks information or has submission/billing error(s).",
    "CO-29": "The time limit for filing has expired.",
    "CO-50": "These are non-covered services because this is not deemed a 'medical necessity' by the payer.",
}

SPECIALTIES = ["Radiology", "Cardiology", "Gastroenterology", "Orthopedics", "Primary Care", "Physical Therapy"]
PLACES_OF_SERVICE = {"11": "Office", "22": "On-campus outpatient hospital", "24": "Ambulatory surgical center"}
