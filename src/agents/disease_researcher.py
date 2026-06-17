# disease_researcher agent

import os
import json

from openai import OpenAI
from dotenv import load_dotenv


def research_disease(analysis: dict) -> dict:
    """Research a detected crop disease using GPT-4o.

    Takes the analysis dict from analyze_crop_image() and queries the
    OpenAI model for detailed disease research information including
    pathogen type, spread risk, urgency level, and prevention tips.

    Args:
        analysis: Dict returned by analyze_crop_image() containing keys:
            crop_type, disease_detected, disease_name, confidence_score,
            severity_level, affected_area_percent, symptoms_observed,
            healthy_area_percent.

    Returns:
        A dict with disease research results containing keys:
            disease_full_name, pathogen_type, spread_risk, urgency_level,
            how_it_spreads, crops_at_risk, yield_loss_if_untreated_percent,
            prevention_tips.
        If no disease was detected, returns a dict with no_disease_found
        and a message indicating the crop is healthy.

    Raises:
        ValueError: If the OpenAI response cannot be parsed as valid JSON.
    """
    # --- Early return if no disease detected ---
    if not analysis.get("disease_detected"):
        return {
            "no_disease_found": True,
            "message": "Crop appears healthy. No disease treatment required.",
        }

    # --- Load environment variables and initialize Gemini ---
    load_dotenv()
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # --- Build the user message from the analysis dict ---
    symptoms_list = ", ".join(analysis.get("symptoms_observed", []))
    user_message = (
        f"The following crop disease has been detected:\n"
        f"- Crop type: {analysis['crop_type']}\n"
        f"- Disease name: {analysis['disease_name']}\n"
        f"- Severity level: {analysis['severity_level']}\n"
        f"- Affected area: {analysis['affected_area_percent']}%\n"
        f"- Observed symptoms: {symptoms_list}\n\n"
        f"Based on this information, return a JSON object with these exact keys:\n"
        f"- disease_full_name: complete scientific name and common name\n"
        f"- pathogen_type: one of 'fungal','bacterial','viral','pest','nutritional_deficiency'\n"
        f"- spread_risk: one of 'low', 'medium', 'high'\n"
        f"- urgency_level: one of 'monitor', 'treat_within_one_week', 'treat_immediately'\n"
        f"- how_it_spreads: one sentence explaining the spread mechanism\n"
        f"- crops_at_risk: list of 3-5 crop types this disease can also affect\n"
        f"- yield_loss_if_untreated_percent: integer estimate of yield loss without treatment\n"
        f"- prevention_tips: list of exactly 3 actionable prevention tips"
    )

    # --- Send request to OpenAI ---
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert agricultural disease researcher with deep "
                        "knowledge of crops grown in Pakistan including cotton, wheat, "
                        "rice, maize, sugarcane, and vegetables. Return ONLY a raw JSON "
                        "object with no markdown and no explanation."
                    )
                },
                {
                    "role": "user",
                    "content": user_message
                }
            ],
            max_tokens=1024,
        )

        # --- Parse the response ---
        raw_text = response.choices[0].message.content

        # Strip markdown code fences if present (```json ... ``` or ``` ... ```)
        cleaned_text = raw_text.strip()
        if cleaned_text.startswith("```"):
            first_newline = cleaned_text.index("\n")
            cleaned_text = cleaned_text[first_newline + 1 :]
            if cleaned_text.endswith("```"):
                cleaned_text = cleaned_text[:-3]
            cleaned_text = cleaned_text.strip()

        try:
            result = json.loads(cleaned_text)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Failed to parse disease research response as JSON: {e}\n"
                f"Raw response: {raw_text}"
            )

        # --- Success output ---
        urgency = result.get("urgency_level", "unknown")
        print(f"Disease research complete. Urgency: {urgency}")

        return result

    except ValueError:
        # Re-raise ValueError as-is so callers receive a clear message
        raise
    except Exception as e:
        raise ValueError(f"Disease research failed: {e}")
