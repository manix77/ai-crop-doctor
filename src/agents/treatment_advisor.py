# treatment_advisor agent

import os
import json
import re

from openai import OpenAI
from dotenv import load_dotenv


def recommend_treatment(analysis: dict, research: dict) -> dict:
    """Recommend a treatment plan based on crop analysis and disease research.

    Uses GPT-4o to generate a targeted, cost-effective treatment
    plan that minimizes pesticide use for Pakistani farmers while maximizing
    crop protection.

    Args:
        analysis: Dict returned by analyze_crop_image() containing keys:
            crop_type, disease_detected, disease_name, confidence_score,
            severity_level, affected_area_percent, symptoms_observed,
            healthy_area_percent.
        research: Dict returned by research_disease() containing keys:
            disease_full_name, pathogen_type, spread_risk, urgency_level,
            how_it_spreads, crops_at_risk, yield_loss_if_untreated_percent,
            prevention_tips. May contain no_disease_found key if crop is
            healthy.

    Returns:
        A dict with the treatment plan containing keys:
            treatment_approach, targeted_pesticide_name,
            targeted_pesticide_dosage, organic_alternative,
            application_zone, application_method, application_timing,
            conventional_cost_pkr, recommended_cost_pkr,
            pesticide_reduction_percent, savings_pkr, application_steps.
        If no disease was found, returns a dict with no_treatment_needed
        and a monitoring message.

    Raises:
        ValueError: If the OpenAI response cannot be parsed as valid JSON
            or if application_steps does not contain exactly 4 items.
    """
    # --- Early return if no disease found ---
    if research.get("no_disease_found") is True:
        return {
            "no_treatment_needed": True,
            "message": "No treatment required. Continue regular monitoring every 3 days.",
        }

    # --- Load environment variables and initialize Gemini ---
    load_dotenv()
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # --- Build the user message from analysis and research dicts ---
    user_message = (
        f"Crop: {analysis['crop_type']}, Disease: {analysis['disease_name']}, Severity: {analysis['severity_level']}\n"
        f"Return JSON with keys: treatment_approach, targeted_pesticide_name, targeted_pesticide_dosage, organic_alternative, application_zone, application_method, application_timing, conventional_cost_pkr, recommended_cost_pkr, pesticide_reduction_percent, savings_pkr, application_steps (list of exactly 4 steps)."
    )
    
    system_prompt = "You are an agricultural expert. Return ONLY raw JSON with no markdown."

    # --- Send request to OpenAI ---
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            max_tokens=8192,
            temperature=0.1,
        )

        # --- Parse the response ---
        text = response.choices[0].message.content
        text = re.sub(r'```json', '', text)
        text = re.sub(r'```', '', text)
        text = text.strip()
        result = json.loads(text)

        # --- Validate application_steps count ---
        steps = result.get("application_steps", [])
        if len(steps) != 4:
            raise ValueError(
                f"Expected 4 application steps, got {len(steps)}"
            )

        # --- Success output ---
        reduction = result.get("pesticide_reduction_percent", "unknown")
        print(f"Treatment plan ready. Pesticide reduction: {reduction}%")

        return result

    except ValueError:
        # Re-raise ValueError as-is so callers receive a clear message
        raise
    except Exception as e:
        raise ValueError(f"Treatment recommendation failed: {e}")
