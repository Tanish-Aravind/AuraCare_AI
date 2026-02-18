import os
import faiss
import pickle
import numpy as np
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from safety import check_for_crisis
from groq import Groq
load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

FAISS_DIR = "./faiss_db"


def get_query_embedding(text: str) -> list:
    response = client.models.embed_content(
        model="models/gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    return response.embeddings[0].values


def retrieve_chunks(query: str, k: int = 4) -> list:
    index = faiss.read_index(os.path.join(FAISS_DIR, "index.faiss"))
    with open(os.path.join(FAISS_DIR, "metadata.pkl"), "rb") as f:
        store = pickle.load(f)

    query_vector = np.array([get_query_embedding(query)]).astype("float32")
    faiss.normalize_L2(query_vector)

    _, indices = index.search(query_vector, k)

    results = []
    for idx in indices[0]:
        if idx != -1:
            results.append({
                "text": store["texts"][idx],
                "metadata": store["metadatas"][idx]
            })
    return results


def build_prompt(psychiatrist_input: str, chunks: list) -> str:
    context = ""
    for i, chunk in enumerate(chunks):
        context += f"\n--- Source {i+1}: {chunk['metadata'].get('disorder', 'Unknown')} ---\n"
        context += chunk["text"] + "\n"

    return f"""
You are a clinical decision support assistant helping a licensed psychiatrist.
You do NOT replace clinical judgment — you provide structured analysis to support it.

PSYCHIATRIST INPUT (patient symptoms / presentation):
{psychiatrist_input}

RELEVANT CONTENT FROM DSM-5 FACT SHEETS:
{context}

Based on the above, respond ONLY with a valid JSON object in this exact format:
{{
  "primary_diagnosis": "disorder name",
  "icd11_code": "code here",
  "differential_diagnoses": ["diagnosis 1", "diagnosis 2", "diagnosis 3"],
  "severity": "Mild or Moderate or Severe or Critical",
  "severity_justification": "explain why this severity",
  "appointment_priority": "Within 24hrs or Within 1 week or Routine (2-4 weeks)",
  "priority_reasoning": "explain why this priority",
  "recommended_interventions": ["intervention 1", "intervention 2"],
  "risk_flags": ["any risk flags or empty list"],
  "sources": ["source file names used"],
  "disclaimer": "This is clinical decision support only. Diagnosis and treatment remain the sole responsibility of the treating psychiatrist."
}}

Be conservative — when in doubt, escalate severity rather than downgrade.
Return ONLY the JSON object, no extra text.
"""


def run_assessment(psychiatrist_input: str) -> dict:
    crisis = check_for_crisis(psychiatrist_input)
    if crisis["crisis_detected"]:
        return crisis

    chunks = retrieve_chunks(psychiatrist_input)
    prompt = build_prompt(psychiatrist_input, chunks)

    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "system",
                "content": "You are a clinical decision support assistant. Always respond with valid JSON only."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    try:
        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        assessment = json.loads(raw.strip())
        return {
            "crisis_detected": False,
            "assessment": assessment
        }
    except Exception as e:
        return {
            "error": f"Output parsing failed: {str(e)}",
            "raw_output": response.choices[0].message.content
        }

if __name__ == "__main__":
    test_input = """
    Patient is a 34-year-old male. Has been unable to concentrate at work for 
    the past 6 months, frequently forgets tasks, loses things constantly, 
    interrupts others in meetings. Symptoms have been present since childhood 
    but worsening. No mood symptoms reported.
    """

    result = run_assessment(test_input)
    print(json.dumps(result, indent=2))