
# ============================================================
# LOCAL GENAI ENGINE
# Evidence-Grounded Parcel Match Explanation
# ============================================================

import json
import requests


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"
REQUEST_TIMEOUT = (10, 240)


# ------------------------------------------------------------
# SAFE SERIALIZATION
# ------------------------------------------------------------

def _safe_serialize(data, max_length=6000):
    """Convert input evidence into bounded JSON."""

    try:
        serialized = json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            default=str
        )
    except (TypeError, ValueError):
        serialized = str(data)

    return serialized[:max_length]


# ------------------------------------------------------------
# PROMPT GENERATION
# ------------------------------------------------------------


def _build_prompt(parcel_id, match_data, conflicts):

    evidence = _safe_serialize(match_data)
    conflict_data = _safe_serialize(conflicts)

    return f"""
You are an evidence-grounded AI analyst for an
urban land record harmonization platform.

Analyze only the supplied parcel matching information.

PARCEL ID:
{parcel_id}

MATCHING EVIDENCE:
{evidence}

DETECTED CONFLICTS:
{conflict_data}

STRICT ANALYSIS RULES:

1. Use only the supplied evidence.
2. Never invent parcel details, owners, areas or locations.
3. Never claim parcel IDs match unless the supplied
   evidence explicitly confirms an exact match.
4. If parcel IDs differ, report that they differ.
5. If parcel similarity is unavailable, say it is unavailable.
6. Never treat geographic similarity as proof of identity.
7. A high ML probability does not prove ownership.
8. A high match score does not establish legal ownership.
9. Never ignore supplied conflicts.
10. Recommend human verification when evidence is insufficient.
11. Never recommend legal ownership changes.
12. Do not invent missing measurements or coordinates.
13. Use the supplied anomaly severity classification.
14. A LOW anomaly score indicates lower detected
    inconsistency, not high uncertainty.
15. Do not describe a low anomaly score as a serious risk.
16. Distinguish confirmed conflicts from possible conflicts
    and harmless variations.
17. Abbreviated owner names require identity verification.
    Do not automatically treat them as different owners.

18. In Supporting Evidence, explicitly report:
    - Owner Similarity (%)
    - Area Similarity (%)
    - Geographic Similarity (%)
    Use the exact supplied values.

19. Never write "Source 1 and Source 2 match"
    without explaining what evidence supports that statement.

20. If parcel IDs differ, explicitly state both IDs
    and say they are different.

21. Do not omit important numerical evidence
    when it is available.

22. Describe ML probability as a model-generated
    score, not a verified real-world probability.

23. Never describe parcel ID differences as owner conflicts.

24. Keep parcel ID evidence and owner-name evidence
    strictly separate.

25. For an Owner Conflict, report the actual owner
    names supplied in the evidence. Never substitute
    parcel IDs for owner names.

Return ONLY valid JSON using exactly these five fields.
EVERY FIELD MUST BE A STRING.

{{
    "match_assessment": "Explanation of the match",
    "supporting_evidence": "Evidence supporting the result",
    "detected_conflicts": "Conflict classification and details",
    "recommended_action": "Practical next action",
    "confidence_note": "Limitations and uncertainty"
}}

Keep every field concise and professional.
Do not include Markdown or text outside the JSON.
"""


# ------------------------------------------------------------
# RESPONSE VALIDATION
# ------------------------------------------------------------

def _validate_response(response_text):
    """
    Validate JSON and normalize list/dictionary values
    into strings so the formatter can handle them.
    """

    try:

        result = json.loads(response_text)

        required_fields = [
            "match_assessment",
            "supporting_evidence",
            "detected_conflicts",
            "recommended_action",
            "confidence_note"
        ]

        if not isinstance(result, dict):
            return None

        for field in required_fields:

            if field not in result:
                return None

            value = result[field]

            if isinstance(value, (list, dict)):

                value = json.dumps(
                    value,
                    indent=2,
                    ensure_ascii=False
                )

            elif isinstance(value, (int, float)):
                value = str(value)

            elif not isinstance(value, str):
                return None

            if not value.strip():
                return None

            result[field] = value

        return result

    except (json.JSONDecodeError, TypeError, ValueError):
        return None


# ------------------------------------------------------------
# EXPLANATION FORMATTING
# ------------------------------------------------------------

def _format_explanation(result):

    sections = [
        ("Match Assessment", "match_assessment"),
        ("Supporting Evidence", "supporting_evidence"),
        ("Detected Conflicts", "detected_conflicts"),
        ("Recommended Action", "recommended_action"),
        ("Confidence and Limitations", "confidence_note")
    ]

    output = []

    for heading, field in sections:

        value = result[field].strip()

        # Convert JSON conflict data into readable text
        if field == "detected_conflicts":

            try:
                conflict_data = json.loads(value)

                if isinstance(conflict_data, list):
                    readable = []

                    for conflict in conflict_data:
                        if isinstance(conflict, dict):
                            readable.append(
                                f"- {conflict.get('Conflict Type', 'Unknown Conflict')}: "
                                f"{conflict.get('Description', 'No description available')}\n"
                                f"  Severity: {conflict.get('Severity', 'Unknown')}\n"
                                f"  Score: {conflict.get('Score', 'Not available')}"
                            )

                    if readable:
                        value = "\n".join(readable)

            except (json.JSONDecodeError, TypeError):
                pass

        output.append(f"### {heading}\n{value}")

    return "\n\n".join(output)
# ------------------------------------------------------------
# MAIN LOCAL AI FUNCTION
# ------------------------------------------------------------

def generate_local_explanation(
    parcel_id,
    match_data,
    conflicts
):
    """
    Generate an evidence-grounded local AI explanation
    for parcel matching using Ollama.
    """

    prompt = _build_prompt(
        parcel_id,
        match_data,
        conflicts
    )

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.1,
            "num_predict": 500,
            "num_ctx": 4096
        },
        "keep_alive": "10m"
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()

        generated_text = result.get("response", "")

        if not isinstance(generated_text, str):
            return "Local AI returned an invalid response."

        if not generated_text.strip():

            return (
                "Local AI returned an empty response."
            )

        validated_result = _validate_response(
            generated_text
        )

        if validated_result is None:

            return (
                "Local AI generated an invalid structured "
                "response. Please retry the explanation."
            )

        return _format_explanation(validated_result)

    except requests.exceptions.ConnectionError:

        return (
            "Local AI is unavailable. "
            "Please make sure Ollama is running."
        )

    except requests.exceptions.Timeout:

        return (
            "Local AI request timed out. "
            "Please retry."
        )

    except requests.exceptions.HTTPError:

        return (
            "Local AI request failed. "
            "Check the Ollama model and server."
        )

    except (ValueError, KeyError):

        return (
            "Local AI returned an invalid response."
        )

    except Exception:

        return (
            "Local AI explanation failed. "
            "Please check the application logs."
        )
