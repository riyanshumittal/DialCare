from __future__ import annotations

from pathlib import Path

import pytest

from app.i18n import REQUIRED_PHRASES, LanguageCatalog
from app.red_flags import detect_red_flag, red_flag_categories

BACKEND_DIR = Path(__file__).resolve().parents[1]
LANGUAGES_DIR = BACKEND_DIR / "app" / "content" / "languages"


def test_red_flag_categories_cover_core_emergencies():
    categories = set(red_flag_categories())
    assert {
        "breathing",
        "unconscious",
        "chest_pain",
        "bleeding",
        "poisoning_or_bite",
        "seizure",
        "heat_stroke",
        "stroke",
        "allergy",
        "electrical_or_drowning",
        "severe_burn",
        "severe_injury",
        "pregnancy_emergency",
        "self_harm",
    } <= categories


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ("My child is choking and cannot speak.", "breathing"),
        ("He is not breathing", "breathing"),
        ("She is unconscious and not responding", "unconscious"),
        ("Severe chest pain and pressure", "chest_pain"),
        ("There is heavy bleeding from the wound", "bleeding"),
        ("He swallowed poison from a bottle", "poisoning_or_bite"),
        ("Snake bite on the leg", "poisoning_or_bite"),
        ("She is having a seizure", "seizure"),
        ("Face drooping and slurred speech", "stroke"),
        ("Heat stroke after working in the sun", "heat_stroke"),
        ("Throat swelling after a bee sting", "allergy"),
        ("Electric shock from a live wire", "electrical_or_drowning"),
        ("Deep burn on his arm", "severe_burn"),
        ("Broken bone sticking out of the leg", "severe_injury"),
        ("She is pregnant and bleeding", "pregnancy_emergency"),
        ("He is talking about suicide", "self_harm"),
        # Hindi
        ("बच्चा साँस नहीं ले रहा", "breathing"),
        ("मेरे पिता बेहोश हैं", "unconscious"),
        ("सीने में दर्द हो रहा है", "chest_pain"),
        ("बहुत खून बह रहा है", "bleeding"),
        ("उन्होंने ज़हर खा लिया", "poisoning_or_bite"),
        ("उन्हें दौरा पड़ा है", "seizure"),
        ("चेहरा टेढ़ा हो गया है", "stroke"),
        # Marathi
        ("त्याला श्वास घेता येत नाही", "breathing"),
        ("तो बेशुद्ध आहे", "unconscious"),
        ("छातीत दुखत आहे", "chest_pain"),
        ("साप चावला आहे", "poisoning_or_bite"),
        ("त्याला पक्षाघात झाला आहे", "stroke"),
        # Bengali
        ("সে শ্বাস নিতে পারছে না", "breathing"),
        ("সে অচেতন হয়ে পড়েছে", "unconscious"),
        ("বুকে ব্যথা হচ্ছে", "chest_pain"),
        ("সাপে কামড়েছে", "poisoning_or_bite"),
        ("তার খিঁচুনি হচ্ছে", "seizure"),
    ],
)
def test_red_flag_detection_multilingual(text, category):
    match = detect_red_flag(text)
    assert match is not None, f"expected a red flag for {text!r}"
    assert match.category == category
    assert match.matched


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "My father has a nosebleed",
        "I have a minor cut on my finger",
        "My child has a mild fever",
        "मेरे पिता को नाक से खून आ रहा है",
        "बच्चे का हाथ जल गया है",
        "माझ्या मुलाचा हात भाजला आहे",
        "আমার বাচ্চার হাত পুড়ে গেছে",
        "This movie benefits from good acting",
    ],
)
def test_benign_or_minor_problems_do_not_trigger_red_flags(text):
    assert detect_red_flag(text) is None


def test_red_flag_matching_is_case_punctuation_and_whitespace_tolerant():
    match = detect_red_flag("  CHOKING!!  Cannot   SPEAK...  ")
    assert match is not None
    assert match.category == "breathing"
    assert "choking" in match.matched
    assert "cannot speak" in match.matched


@pytest.mark.parametrize("language", ["en", "hi", "mr", "bn"])
def test_language_packs_have_localized_safety_phrases(language):
    catalog = LanguageCatalog.load(LANGUAGES_DIR, "mr")
    pack = catalog.get_pack(language)
    for key in REQUIRED_PHRASES:
        assert pack.phrase(key).strip(), f"{language} phrase {key} is blank"
    for key in (
        "red_flag_escalation",
        "no_source_fallback",
        "service_fallback",
        "red_flag_escalation",
    ):
        phrase = pack.phrase(key)
        assert "108" in phrase and "112" in phrase, f"{language} {key} must mention 108 and 112"
    assert pack.phrase("avoid_prefix").strip()
    for key in ("red_flag_escalation", "no_source_fallback", "grounding_fallback"):
        lowered = pack.phrase(key).lower()
        assert "demo" not in lowered and "placeholder" not in lowered
