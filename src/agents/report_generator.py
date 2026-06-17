# report_generator agent

import os
import json

from openai import OpenAI
from dotenv import load_dotenv


def generate_urdu_report(analysis: dict, research: dict, treatment: dict) -> dict:
    """Generate a farmer-friendly Urdu report from analysis, research, and treatment data.

    Translates the English diagnosis and treatment plan into simple, warm
    Urdu that a farmer in Punjab or Sindh would understand. Also produces
    a voice_script suitable for text-to-speech playback.

    Args:
        analysis: Dict returned by analyze_crop_image() containing keys:
            crop_type, disease_detected, disease_name, confidence_score,
            severity_level, affected_area_percent, symptoms_observed,
            healthy_area_percent.
        research: Dict returned by research_disease() containing keys:
            disease_full_name, pathogen_type, spread_risk, urgency_level,
            how_it_spreads, crops_at_risk, yield_loss_if_untreated_percent,
            prevention_tips. May contain no_disease_found key if healthy.
        treatment: Dict returned by recommend_treatment() containing keys:
            treatment_approach, targeted_pesticide_name,
            targeted_pesticide_dosage, organic_alternative,
            application_zone, application_method, application_timing,
            conventional_cost_pkr, recommended_cost_pkr,
            pesticide_reduction_percent, savings_pkr, application_steps.
            May contain no_treatment_needed key if healthy.

    Returns:
        A dict with the Urdu report containing keys:
            urdu_disease_name, urdu_severity_label, urdu_summary,
            urdu_treatment_steps (list of 4), urdu_warning,
            urdu_savings_message, voice_script.

    Raises:
        ValueError: If the OpenAI response cannot be parsed as valid JSON.
    """
    # --- Early return if no treatment is needed (healthy crop) ---
    if treatment.get("no_treatment_needed") is True:
        return {
            "urdu_disease_name": "کوئی بیماری نہیں",
            "urdu_severity_label": "صحت مند",
            "urdu_summary": "آپ کی فصل بالکل صحت مند ہے۔ کوئی بیماری یا کیڑا نہیں ملا۔",
            "urdu_treatment_steps": [
                "ہر تین دن بعد فصل کا معائنہ کریں۔",
                "پانی کا مناسب انتظام رکھیں۔",
                "زمین کی صحت برقرار رکھیں۔",
                "کوئی سپرے کی ضرورت نہیں۔",
            ],
            "urdu_warning": "",
            "urdu_savings_message": "آج کوئی اخراجات نہیں ہوئے۔ آپ کی فصل محفوظ ہے۔",
            "voice_script": "آپ کی فصل بالکل ٹھیک ہے۔ کوئی بیماری نہیں ملی۔ نگرانی جاری رکھیں۔",
        }

    # --- Load environment variables and initialize Gemini ---
    load_dotenv()
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # --- Build the application steps string ---
    application_steps = treatment.get("application_steps", [])
    steps_text = "\n".join(
        f"  Step {i}: {step}" for i, step in enumerate(application_steps, 1)
    )

    # --- Build the user message from all three dicts ---
    user_message = (
        f"Here is the complete diagnosis and treatment plan for a farmer's crop:\n"
        f"- Crop type: {analysis['crop_type']}\n"
        f"- Disease name: {analysis['disease_name']}\n"
        f"- Severity level: {analysis['severity_level']}\n"
        f"- Urgency level: {research['urgency_level']}\n"
        f"- Treatment approach: {treatment['treatment_approach']}\n"
        f"- Application zone: {treatment['application_zone']}\n"
        f"- Pesticide reduction: {treatment['pesticide_reduction_percent']}%\n"
        f"- Savings: {treatment['savings_pkr']} PKR\n"
        f"- Application steps:\n{steps_text}\n\n"
        f"Translate everything into simple, warm Urdu and return a JSON object "
        f"with these exact keys:\n"
        f"- urdu_disease_name: disease name in Urdu script\n"
        f"- urdu_severity_label: severity in Urdu script e.g. 'شدید', 'ہلکی', 'درمیانی'\n"
        f"- urdu_summary: 2-3 sentences in Urdu summarizing the diagnosis\n"
        f"- urdu_treatment_steps: list of EXACTLY 4 treatment steps in Urdu script "
        f"matching the steps from the treatment advisor\n"
        f"- urdu_warning: one urgent sentence in Urdu if urgency_level is "
        f"'treat_immediately', otherwise empty string ''\n"
        f"- urdu_savings_message: one Urdu sentence telling the farmer how much "
        f"money they saved and how\n"
        f"- voice_script: a complete 4-6 sentence natural spoken Urdu paragraph "
        f"combining greeting + diagnosis + treatment + savings — "
        f"this will be read aloud by text-to-speech"
    )

    # --- Send request to OpenAI ---
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert agricultural advisor who communicates with "
                        "Pakistani farmers in simple, warm, everyday Urdu that a farmer "
                        "in Punjab or Sindh would understand. All text values in your "
                        "response must be written in Urdu script only. Return ONLY a raw "
                        "JSON object with no markdown and no explanation."
                    )
                },
                {
                    "role": "user",
                    "content": user_message
                }
            ],
            max_tokens=1500,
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
                f"Failed to parse Urdu report response as JSON: {e}\n"
                f"Raw response: {raw_text}"
            )

        # --- Success output ---
        print("Urdu report generated. Voice script ready.")

        return result

    except ValueError:
        # Re-raise ValueError as-is so callers receive a clear message
        raise
    except Exception as e:
        raise ValueError(f"Urdu report generation failed: {e}")
