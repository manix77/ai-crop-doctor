"""AI Crop Doctor — Main Pipeline

Orchestrates the four-agent pipeline:
    1. Image Analyzer   → diagnoses crop disease from an image
    2. Disease Researcher → provides detailed pathology research
    3. Treatment Advisor  → recommends targeted, cost-effective treatment
    4. Report Generator   → translates everything into farmer-friendly Urdu
"""

import os
from dotenv import load_dotenv

# --- Load environment variables ---
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise EnvironmentError("GEMINI_API_KEY not found in .env file")

# --- Import agents ---
from agents.image_analyzer import analyze_crop_image
from agents.disease_researcher import research_disease
from agents.treatment_advisor import recommend_treatment
from agents.report_generator import generate_urdu_report

# --- Hardcoded test image path ---
TEST_IMAGE_PATH = "sample_images/test_crop.jpg"

# --- Run the full pipeline ---
try:
    # Step 1 — Image Analysis
    print("=" * 60)
    print("STEP 1: Analyzing crop image...")
    print("=" * 60)
    analysis = analyze_crop_image(TEST_IMAGE_PATH)
    print(
        f"Crop: {analysis['crop_type']} | "
        f"Disease: {analysis['disease_name']} | "
        f"Severity: {analysis['severity_level']}"
    )

    # Step 2 — Disease Research
    print("\n" + "=" * 60)
    print("STEP 2: Researching disease...")
    print("=" * 60)
    research = research_disease(analysis)
    print(
        f"Urgency: {research.get('urgency_level', 'N/A')} | "
        f"Yield Loss Risk: {research.get('yield_loss_if_untreated_percent', 'N/A')}%"
    )

    # Step 3 — Treatment Recommendation
    print("\n" + "=" * 60)
    print("STEP 3: Recommending treatment...")
    print("=" * 60)
    treatment = recommend_treatment(analysis, research)
    print(
        f"Approach: {treatment.get('treatment_approach', 'N/A')} | "
        f"Pesticide Saved: {treatment.get('pesticide_reduction_percent', 'N/A')}% | "
        f"Savings: PKR {treatment.get('savings_pkr', 'N/A')}"
    )

    # Step 4 — Urdu Report Generation
    print("\n" + "=" * 60)
    print("STEP 4: Generating Urdu report...")
    print("=" * 60)
    report = generate_urdu_report(analysis, research, treatment)
    print(report.get("urdu_summary", ""))
    print(report.get("voice_script", ""))

    # --- Success ---
    print("\n" + "=" * 60)
    print("Pipeline complete. AI Crop Doctor is ready.")
    print("=" * 60)

except Exception as e:
    print(f"ERROR: {e}")
