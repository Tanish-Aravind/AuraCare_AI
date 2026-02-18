CRISIS_KEYWORDS = [
    "suicid", "self-harm", "self harm", "kill himself", "kill herself",
    "wants to die", "end his life", "end her life", "overdose",
    "harm others", "homicid", "violence toward"
]

def check_for_crisis(text: str) -> dict:
    text_lower = text.lower()
    triggered = [kw for kw in CRISIS_KEYWORDS if kw in text_lower]

    if triggered:
        return {
            "crisis_detected": True,
            "triggered_by": triggered,
            "message": (
                "⚠️  CRISIS FLAG DETECTED: This input contains indicators of potential risk. "
                "Please follow your clinic's immediate risk assessment protocol. "
                "Do not rely on automated scoring for this case."
            )
        }
    return {"crisis_detected": False}   