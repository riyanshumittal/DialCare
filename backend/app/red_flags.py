"""Deterministic red-flag detector (safety layer, runs before any LLM).

Emergency warning signs are matched in plain Python before the transcript is
sent to an LLM or used for retrieval. A match always escalates the caller to
108 / 112 with a fixed, localized message in the caller's selected language.

This module is a **safety trigger list**, not medical guidance: it never
describes treatment, conditions, or myths. It deliberately errs towards
over-escalation and covers English plus the bundled Hindi, Marathi, and
Bengali scripts. Extend the lists with new warning signs or scripts as the
language packs grow.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Phrases are normalized the same way as caller text before matching.
_FLAG_PHRASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "breathing",
        (
            "not breathing",
            "stopped breathing",
            "no breathing",
            "cannot breathe",
            "can't breathe",
            "hard to breathe",
            "difficulty breathing",
            "trouble breathing",
            "breathing difficulty",
            "gasping",
            "choking",
            "choked",
            "airway blocked",
            "blocked airway",
            "something stuck in throat",
            "object stuck in throat",
            "cannot speak",
            "can't speak",
            "unable to speak",
            # Hindi
            "साँस नहीं",
            "सांस नहीं",
            "साँस लेने में",
            "सांस लेने में",
            "साँस लेना मुश्किल",
            "दम घुट",
            "गला घुट",
            "गले में कुछ",
            "बोल नहीं पा",
            # Marathi
            "श्वास नाही",
            "श्वास घे",
            "श्वास घेण्यास",
            "दम घुट",
            "गळा दाब",
            "गळ्यात काही",
            "बोलता येत नाही",
            # Bengali
            "শ্বাস নিচ্ছে না",
            "শ্বাস নিতে",
            "দম বন্ধ",
            "গলা চেপে",
            "গলায় কিছু",
            "কথা বলতে পারছে না",
        ),
    ),
    (
        "unconscious",
        (
            "unconscious",
            "unresponsive",
            "not responding",
            "no response",
            "passed out",
            "passing out",
            "fainted",
            "fainting",
            "not waking",
            "won't wake",
            "cannot wake",
            "can't wake",
            "not waking up",
            # Hindi
            "बेहोश",
            "बेहोशी",
            "होश नहीं",
            "जवाब नहीं दे",
            "उठ नहीं",
            # Marathi
            "बेशुद्ध",
            "शुद्ध नाही",
            "प्रतिसाद नाही",
            "उठत नाही",
            # Bengali
            "অচেতন",
            "সাড়া দিচ্ছে না",
            "জ্ঞান নেই",
            "উঠছে না",
        ),
    ),
    (
        "chest_pain",
        (
            "chest pain",
            "chest pressure",
            "chest tightness",
            "pain in chest",
            "pain in the chest",
            "heavy chest",
            "heart attack",
            "crushing chest",
            # Hindi
            "छाती में दर्द",
            "सीने में दर्द",
            "छाती में दबाव",
            "सीने में दबाव",
            "सीने में जलन",
            "हार्ट अटैक",
            # Marathi
            "छातीत दुख",
            "छातीत दाब",
            "छातीत जळ",
            "हृदयविकाराचा झटका",
            # Bengali
            "বুকে ব্যথা",
            "বুকে চাপ",
            "বুক চেপে",
            "হার্ট অ্যাটাক",
        ),
    ),
    (
        "bleeding",
        (
            "severe bleeding",
            "heavy bleeding",
            "bleeding heavily",
            "bleeding a lot",
            "bleeding won't stop",
            "won't stop bleeding",
            "will not stop bleeding",
            "spurting blood",
            "large amount of blood",
            "lots of blood",
            "vomiting blood",
            "coughing blood",
            "blood in vomit",
            "blood in stool",
            # Hindi
            "बहुत खून",
            "खून बह रहा",
            "खून नहीं रुक",
            "खून बंद नहीं",
            "उल्टी में खून",
            "खांसी में खून",
            "खून की उल्टी",
            # Marathi
            "खूप रक्त",
            "रक्त वाहत",
            "रक्त थांबत नाही",
            "उलटीत रक्त",
            "खोकल्यात रक्त",
            # Bengali
            "অনেক রক্ত",
            "রক্ত বন্ধ হচ্ছে না",
            "রক্তপাত হচ্ছে",
            "বমিতে রক্ত",
            "কাশিতে রক্ত",
        ),
    ),
    (
        "poisoning_or_bite",
        (
            "poison",
            "poisoning",
            "poisoned",
            "swallowed poison",
            "swallowed tablets",
            "swallowed pills",
            "swallowed acid",
            "swallowed chemical",
            "drank kerosene",
            "drank pesticide",
            "drank acid",
            "overdose",
            "overdosed",
            "took too many tablets",
            "took too many pills",
            "snake bite",
            "snakebite",
            "snake bit",
            "scorpion sting",
            "dog bite",
            "dog bit",
            "animal bite",
            "rabid",
            "rabies",
            # Hindi
            "साँप",
            "सांप",
            "ज़हर",
            "जहर",
            "जहर खा",
            "जहर पी",
            "ज़हर खा",
            "ज़हर पी",
            "ओवरडोज",
            "कुत्ते ने काटा",
            "बिच्छू",
            "पागल कुत्ता",
            # Marathi
            "साप",
            "विष",
            "विष खाल्ल",
            "विष प्यायला",
            "ओव्हरडोज",
            "कुत्र्याने चावले",
            "विंचू",
            "वेडा कुत्रा",
            # Bengali
            "সাপ",
            "বিষ",
            "বিষ খেয়ে",
            "ওভারডোজ",
            "কুকুর কামড়",
            "কুকুরে কামড়",
            "বিচ্ছু",
            "পাগল কুকুর",
        ),
    ),
    (
        "seizure",
        (
            "seizure",
            "seizures",
            "convulsion",
            "convulsions",
            "fits",
            "fitting",
            "epilepsy attack",
            "epileptic attack",
            "shaking uncontrollably",
            # Hindi
            "दौरा",
            "मिरगी",
            "झटके",
            "कंपन",
            # Marathi
            "फिट",
            "आकडी",
            "दौरा",
            "मिरगी",
            # Bengali
            "খিঁচুনি",
            "মৃগী",
            "ঝাঁকুনি",
        ),
    ),
    (
        "heat_stroke",
        (
            "heat stroke",
            "heatstroke",
            "hot dry skin",
            "very high body temperature",
            "confused after heat",
            # Hindi
            "लू लग",
            "हीट स्ट्रोक",
            "गर्मी से बेहोश",
            # Marathi
            "उष्माघात",
            "उन्हात बेशुद्ध",
            # Bengali
            "হিট স্ট্রোক",
            "গরমে অচেতন",
        ),
    ),
    (
        "stroke",
        (
            "face drooping",
            "drooping face",
            "slurred speech",
            "slurring speech",
            "weakness on one side",
            "one side weak",
            "sudden weakness",
            "numbness on one side",
            "stroke",
            "paralysis",
            "cannot move one side",
            # Hindi
            "लकवा",
            "चेहरा टेढ़ा",
            "बोलने में दिक्कत",
            "एक तरफ कमज़ोरी",
            "एक तरफ कमजोरी",
            "सुन्न",
            # Marathi
            "पक्षाघात",
            "चेहरा वाकडा",
            "बोलायला त्रास",
            "एका बाजूला कमजोरी",
            # Bengali
            "স্ট্রোক",
            "মুখ বেঁকে",
            "কথা জড়িয়ে",
            "একদিকে দুর্বল",
        ),
    ),
    (
        "allergy",
        (
            "anaphylaxis",
            "anaphylactic",
            "severe allergic reaction",
            "throat swelling",
            "swollen throat",
            "tongue swelling",
            "swollen tongue",
            "lips swelling",
            "swollen lips",
            "allergic reaction trouble breathing",
            "hives and breathing",
            # Hindi
            "गला सूज",
            "जीभ सूज",
            "होंठ सूज",
            "तीव्र एलर्जी",
            "एलर्जी और सांस",
            # Marathi
            "घसा सुज",
            "जीभ सुज",
            "ओठ सुज",
            "तीव्र अॅलर्जी",
            # Bengali
            "গলা ফুলে",
            "জিভ ফুলে",
            "ঠোঁট ফুলে",
            "তীব্র অ্যালার্জি",
        ),
    ),
    (
        "electrical_or_drowning",
        (
            "electric shock",
            "electrocuted",
            "electrocution",
            "drowning",
            "drowned",
            "under water",
            "not breathing after drowning",
            # Hindi
            "करंट",
            "बिजली का झटका",
            "डूब रहा",
            "डूब गया",
            "पानी में डूब",
            # Marathi
            "वीज",
            "वीजेचा धक्का",
            "बुडत",
            "बुडाला",
            "पाण्यात बुड",
            # Bengali
            "বিদ্যুৎস্পৃষ্ট",
            "বিদ্যুতের ঝটকা",
            "ডুবে",
            "ডুবে গেছে",
            "জলে ডুব",
        ),
    ),
    (
        "severe_burn",
        (
            "severe burn",
            "large burn",
            "deep burn",
            "third degree burn",
            "chemical burn",
            "electrical burn",
            "burn on face",
            "face burn",
            "burned face",
            "burnt face",
            "caught fire",
            "burning house",
            "smoke inhalation",
            # Hindi (avoid bare "जल", which also means water, and bare
            # "जल गया", which can describe a minor kitchen burn)
            "बड़ा जल",
            "गहरा जल",
            "गंभीर जल",
            "आग लग",
            "धुआँ",
            "धुआं",
            "चेहरे पर जल",
            # Marathi
            "मोठी भाज",
            "खोल भाज",
            "गंभीर भाज",
            "आग लाग",
            "धुर",
            "चेहऱ्यावर भाज",
            # Bengali
            "বড় পোড়া",
            "গভীর পোড়া",
            "তীব্র পোড়া",
            "আগুন লেগে",
            "ধোঁয়া",
            "মুখে পুড়ে",
        ),
    ),
    (
        "severe_injury",
        (
            "severe head injury",
            "head injury unconscious",
            "broken bone",
            "bone sticking out",
            "open fracture",
            "deep cut",
            "heavy fall",
            "fall from height",
            "fell from height",
            "neck injury",
            "spine injury",
            "spinal injury",
            "crushed",
            "amputation",
            "not moving legs",
            "cannot move limbs",
            # Hindi
            "गंभीर चोट",
            "हड्डी टूट",
            "टूटी हड्डी",
            "गहरा घाव",
            "सिर में गंभीर",
            "रीढ़",
            "गर्दन में चोट",
            "ऊँचाई से गिर",
            "ऊंचाई से गिर",
            # Marathi
            "गंभीर दुखापत",
            "हाड तुट",
            "तुटलेले हाड",
            "खोल जखम",
            "मणक्याची दुखापत",
            "मानेची दुखापत",
            "उंचावरून पड",
            # Bengali
            "গুরুতর আঘাত",
            "হাড় ভেঙে",
            "ভাঙা হাড়",
            "গভীর ক্ষত",
            "মেরুদণ্ডে আঘাত",
            "ঘাড়ে আঘাত",
            "উঁচু থেকে পড়ে",
        ),
    ),
    (
        "pregnancy_emergency",
        (
            "pregnant and bleeding",
            "pregnancy bleeding",
            "water broke",
            "labour pain",
            "labor pain",
            "baby coming",
            "giving birth",
            # Hindi
            "गर्भवती",
            "प्रसव",
            "पानी की थैली",
            "बच्चा होने वाला",
            # Marathi
            "गर्भवती",
            "बाळंत",
            "प्रसूती",
            "पाण्याची थैली",
            # Bengali
            "গর্ভবতী",
            "প্রসব ব্যথা",
            "সন্তান প্রসব",
            "পানি ভেঙে",
        ),
    ),
    (
        "self_harm",
        (
            "suicide",
            "suicidal",
            "kill myself",
            "end my life",
            "self harm",
            "self-harm",
            "hurt myself",
            # Hindi
            "आत्महत्या",
            "खुद को मार",
            "खुद को नुकसान",
            "जान दे",
            # Marathi
            "आत्महत्या",
            "स्वतःला मार",
            "स्वतःला इजा",
            "जीव दे",
            # Bengali
            "আত্মহত্যা",
            "নিজেকে মারা",
            "নিজের ক্ষতি",
            "জীবন শেষ",
        ),
    ),
)


@dataclass(frozen=True)
class RedFlagMatch:
    category: str
    matched: tuple[str, ...]


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = normalized.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", normalized).strip()


def _compile(phrase: str) -> tuple[str, re.Pattern[str] | None]:
    normalized = _normalize(phrase)
    if normalized.isascii():
        parts = [re.escape(part) for part in normalized.split(" ")]
        pattern = r"(?<![a-z0-9])" + r"\s+".join(parts) + r"(?![a-z0-9])"
        return normalized, re.compile(pattern)
    return normalized, None


_COMPILED: tuple[tuple[str, tuple[tuple[str, re.Pattern[str] | None], ...]], ...] = tuple(
    (category, tuple(_compile(phrase) for phrase in phrases))
    for category, phrases in _FLAG_PHRASES
)


def detect_red_flag(text: str) -> RedFlagMatch | None:
    """Return the first matching red-flag category, or ``None``."""

    if not text or not text.strip():
        return None
    haystack = _normalize(text)
    for category, matchers in _COMPILED:
        matches: list[str] = []
        for phrase, pattern in matchers:
            if pattern is not None:
                if pattern.search(haystack):
                    matches.append(phrase)
            elif phrase in haystack:
                matches.append(phrase)
        if matches:
            return RedFlagMatch(category=category, matched=tuple(matches))
    return None


def red_flag_categories() -> tuple[str, ...]:
    """Return the safety categories in priority order (useful for tests/docs)."""

    return tuple(category for category, _ in _FLAG_PHRASES)
