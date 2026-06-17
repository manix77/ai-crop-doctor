"""AI Crop Doctor — Streamlit UI

Provides a bilingual (English / Urdu) web interface for uploading crop
images and running the four-agent diagnosis pipeline:
    1. Image Analyzer
    2. Disease Researcher
    3. Treatment Advisor
    4. Urdu Report Generator
"""

import io
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from gtts import gTTS

# --- Load environment variables (ensures GEMINI_API_KEY is available) ---
load_dotenv()

# --- Import agents ---
from agents.image_analyzer import analyze_crop_image
from agents.disease_researcher import research_disease
from agents.treatment_advisor import recommend_treatment
from agents.report_generator import generate_urdu_report

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="AI Crop Doctor | فصل کا ڈاکٹر",
    layout="centered",
    page_icon="🌾",
)

# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
st.title("🌾 AI Crop Doctor")
st.caption(
    "اپنی فصل کی تصویر لگائیں اور فوری تشخیص پائیں — "
    "Upload your crop photo for instant AI diagnosis"
)

# ──────────────────────────────────────────────
# File uploader
# ──────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload crop image / فصل کی تصویر اپلوڈ کریں",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    # Show the uploaded image
    st.image(uploaded_file, width="stretch")

    # Diagnose button
    if st.button("🔍 Diagnose My Crop / تشخیص کریں", type="primary"):
        try:
            # --- Save uploaded file to a temp file ---
            ext = os.path.splitext(uploaded_file.name)[1]
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
            tmp.write(uploaded_file.getbuffer())
            tmp.close()
            tmp_path = tmp.name

            # --- Agent 1: Image Analyzer ---
            with st.spinner("🔬 Analyzing your crop image..."):
                analysis = analyze_crop_image(tmp_path)
            st.session_state["analysis"] = analysis

            # --- Agent 2: Disease Researcher ---
            with st.spinner("📚 Researching the disease..."):
                research = research_disease(analysis)
            st.session_state["research"] = research

            # --- Agent 3: Treatment Advisor ---
            with st.spinner("💊 Building your treatment plan..."):
                treatment = recommend_treatment(analysis, research)
            st.session_state["treatment"] = treatment

            # --- Agent 4: Urdu Report Generator ---
            with st.spinner("🗣️ Generating Urdu voice report..."):
                urdu_report = generate_urdu_report(analysis, research, treatment)
            st.session_state["urdu_report"] = urdu_report

            # --- Cleanup temp file ---
            os.unlink(tmp_path)

        except Exception as e:
            st.error(f"Something went wrong: {str(e)}")

# ──────────────────────────────────────────────
# Display results (only if all four keys exist)
# ──────────────────────────────────────────────
if all(
    k in st.session_state
    for k in ("analysis", "research", "treatment", "urdu_report")
):
    analysis = st.session_state["analysis"]
    research = st.session_state["research"]
    treatment = st.session_state["treatment"]
    urdu_report = st.session_state["urdu_report"]

    # --- Healthy crop early exit ---
    if treatment.get("no_treatment_needed") is True:
        st.success(
            "✅ آپ کی فصل بالکل صحت مند ہے — "
            "Your crop is healthy! No treatment needed."
        )
    else:
        # --- Urdu warning (if urgent) ---
        if urdu_report["urdu_warning"]:
            st.error(urdu_report["urdu_warning"])

        # --- Metric cards row 1: 2 columns × 2 metrics ---
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Crop Type / فصل", analysis.get("crop_type", "—"))
            st.metric("Disease / بیماری", analysis.get("disease_name", "—"))
        with col2:
            st.metric(
                "Confidence / اعتماد",
                f"{analysis.get('confidence_score', '—')}%",
            )
            st.metric("Severity / شدت", analysis.get("severity_level", "—"))

        # --- Urdu summary ---
        st.info(urdu_report["urdu_summary"])

        # ── Treatment Plan ──
        st.subheader("💊 Treatment Plan / علاج")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric(
                "Approach / طریقہ",
                treatment.get("treatment_approach", "—"),
            )
        with c2:
            st.metric(
                "Zone / علاقہ",
                treatment.get("application_zone", "—"),
            )
        with c3:
            st.metric(
                "Timing / وقت",
                treatment.get("application_timing", "—"),
            )

        st.success(urdu_report["urdu_savings_message"])

        # ── Application Steps ──
        st.subheader("📋 Application Steps / اقدامات")
        for i, step in enumerate(urdu_report.get("urdu_treatment_steps", [])):
            st.markdown(f"{i+1}. {step}")

        # ── Urdu Voice Report ──
        st.subheader("🔊 Urdu Voice Report")
        if st.button("▶ سنیں — Play Urdu Audio"):
            tts = gTTS(text=urdu_report["voice_script"], lang="ur")
            audio_buffer = io.BytesIO()
            tts.write_to_fp(audio_buffer)
            audio_buffer.seek(0)
            st.audio(audio_buffer, format="audio/mp3")

        # ── Disease Research Expander ──
        with st.expander("📊 Disease Research Details"):
            st.markdown(
                f"**How it spreads:** {research.get('how_it_spreads', '—')}"
            )
            st.metric(
                "Yield loss if untreated",
                f"{research.get('yield_loss_if_untreated_percent', '—')}%",
            )
            tips = research.get("prevention_tips", [])
            if tips:
                st.markdown("**Prevention Tips:**")
                for tip in tips:
                    st.markdown(f"- {tip}")

    # ── Reset button (always shown after results) ──
    if st.button("🔄 Analyze Another Crop"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
