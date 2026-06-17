# AI Crop Doctor

An AI-powered crop disease diagnosis system using Google Gemini and multi-agent architecture.

## Setup

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and add your Gemini API key:
   ```bash
   cp .env.example .env
   ```
4. Verify setup:
   ```bash
   python src/main.py
   ```

## Project Structure

```
ai-crop-doctor/
├── src/
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── image_analyzer.py
│   │   ├── disease_researcher.py
│   │   ├── treatment_advisor.py
│   │   └── report_generator.py
│   ├── main.py
│   └── app.py
├── sample_images/
├── .env
├── .env.example
├── requirements.txt
└── README.md
```
