# ============================================================
# LOCAL GENAI ENGINE
# ============================================================

import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"


def generate_local_explanation(
    parcel_id,
    match_data,
    conflicts
):

    prompt = f"""
You are an expert assistant for an urban land
record harmonization system.

Analyze the following parcel matching result.

Parcel ID:
{parcel_id}

Matching Evidence:
{match_data}

Detected Conflicts:
{conflicts}

Explain the result in simple professional language.

Your response must contain:

1. Match assessment
2. Main supporting evidence
3. Detected conflicts
4. Recommended action

Do not invent facts.
Use only the information provided.
Keep the explanation concise.
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        result = response.json()

        return result.get(
            "response",
            "No explanation generated."
        ).strip()

    except requests.exceptions.ConnectionError:

        return (
            "Local AI is unavailable. "
            "Please make sure Ollama is running."
        )

    except Exception as error:

        return (
            "Local AI explanation failed: "
            + str(error)
        )