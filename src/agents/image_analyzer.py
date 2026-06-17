# image_analyzer agent

import os
import json

from PIL import Image
import base64
from openai import OpenAI


def analyze_crop_image(image_path: str) -> dict:
    """Analyze a crop image for disease detection using GPT-4o.

    Opens the image at the given path, verifies it is a valid JPEG or PNG,
    encodes it to base64, and sends it to the OpenAI GPT-4o model for
    agricultural disease analysis.

    Args:
        image_path: Local file path to a crop image (jpg, jpeg, or png).

    Returns:
        A dict containing diagnosis keys: crop_type, disease_detected,
        disease_name, confidence_score, severity_level,
        affected_area_percent, symptoms_observed, healthy_area_percent.

    Raises:
        ValueError: If the image cannot be opened or the model response
                    cannot be parsed as valid JSON.
    """
    try:
        # --- Validate and detect image format ---
        try:
            img = Image.open(image_path)
            img.verify()  # Verify it is a valid image
        except Exception as e:
            raise ValueError(
                f"Cannot open or verify image at '{image_path}': {e}"
            )

        # Detect format and set the appropriate media type
        img_format = img.format  # "JPEG" or "PNG"
        if img_format in ("JPEG", "MPO"):
            media_type = "image/jpeg"
        elif img_format == "PNG":
            media_type = "image/png"
        else:
            raise ValueError(
                f"Unsupported image format '{img_format}'. "
                "Only JPEG and PNG are supported."
            )

        # --- Encode raw file bytes to base64 ---
        with open(image_path, "rb") as f:
            image_bytes = f.read()

        # --- Initialize the OpenAI client ---
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        # --- Build the prompt ---
        analysis_prompt = (
            "You are an expert agricultural plant pathologist. Analyze this crop image\n"
            " carefully and return ONLY a raw JSON object with no markdown and no\n"
            " explanation with these exact keys:\n"
            "  - crop_type: the crop in the image e.g. 'cotton', 'wheat', 'rice', 'tomato'\n"
            "  - disease_detected: boolean true or false\n"
            "  - disease_name: disease or pest name if found, or 'none' if healthy\n"
            "  - confidence_score: integer 0-100 showing diagnosis confidence\n"
            "  - severity_level: one of 'none', 'mild', 'moderate', 'severe'\n"
            "  - affected_area_percent: integer % of visible crop that is affected\n"
            "  - symptoms_observed: list of 3-5 specific visual symptoms in the image\n"
            "  - healthy_area_percent: integer % of visible crop that looks healthy"
        )

        # --- Send request to OpenAI ---
        base64_image = base64.b64encode(image_bytes).decode('utf-8')
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": analysis_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{media_type};base64,{base64_image}"}
                        }
                    ]
                }
            ],
            max_tokens=8192
        )

        # --- Parse the response ---
        raw_text = response.choices[0].message.content

        # Strip markdown code fences if present (```json ... ``` or ``` ... ```)
        cleaned_text = raw_text.strip()
        if cleaned_text.startswith("```"):
            # Remove opening fence (possibly with language hint like ```json)
            first_newline = cleaned_text.index("\n")
            cleaned_text = cleaned_text[first_newline + 1:]
            # Remove closing fence
            if cleaned_text.endswith("```"):
                cleaned_text = cleaned_text[:-3]
            cleaned_text = cleaned_text.strip()

        try:
            result = json.loads(cleaned_text)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Failed to parse model response as JSON: {e}\n"
                f"Raw response: {raw_text}"
            )

        # --- Success output ---
        disease_name = result.get("disease_name", "unknown")
        print(f"Image analysis complete. Disease detected: {disease_name}")

        return result

    except ValueError:
        # Re-raise ValueError as-is so callers receive a clear message
        raise
    except Exception as e:
        raise ValueError(f"Image analysis failed: {e}")
