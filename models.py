from pydantic import BaseModel, Field
from typing import List, Literal

class ClinicalAssessment(BaseModel):
    primary_diagnosis: str = Field(description="Most likely diagnosis")
    icd11_code: str = Field(description="ICD-11 code if available")
    differential_diagnoses: List[str] = Field(description="Up to 3 alternative diagnoses")
    severity: Literal["Mild", "Moderate", "Severe", "Critical"]
    severity_justification: str
    appointment_priority: Literal["Within 24hrs", "Within 1 week", "Routine (2-4 weeks)"]
    priority_reasoning: str
    recommended_interventions: List[str]
    risk_flags: List[str] = Field(description="Any immediate safety concerns")
    sources: List[str] = Field(description="Which fact sheets were referenced")
    disclaimer: str = "This is clinical decision support only. Diagnosis and treatment remain the sole responsibility of the treating psychiatrist."