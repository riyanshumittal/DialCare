"""Language packs and fixed spoken phrases.

Every language pack is a plain JSON file under app/content/languages. The
keypad is always: 1 -> Hindi, 2 -> English, 3 -> the configured third language.
Once a caller picks a language, every bot reply for that call uses that pack.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

REQUIRED_PHRASES: tuple[str, ...] = (
    "listening",
    "next_step_none",
    "please_describe_first",
    "new_problem",
    "emergency_numbers",
    "goodbye",
    "unused_key",
    "not_understood_retry",
    "service_fallback",
    "red_flag_escalation",
    "no_source_fallback",
    "grounding_fallback",
    "avoid_prefix",
)

KEYPAD_DIGITS: tuple[str, ...] = ("1", "2", "3")


class LanguageCatalogError(ValueError):
    """Raised when language packs or THIRD_LANGUAGE are misconfigured."""


@dataclass(frozen=True)
class LanguagePack:
    digit: str
    code: str
    name: str
    native_name: str
    speech_lang: str
    phrases: Mapping[str, str]

    def phrase(self, key: str) -> str:
        try:
            return self.phrases[key]
        except KeyError as exc:  # pragma: no cover - guarded at load time
            raise LanguageCatalogError(
                f"Language pack '{self.code}' is missing phrase '{key}'."
            ) from exc


class LanguageCatalog:
    """Loaded language packs plus the keypad assignment for this process."""

    def __init__(
        self,
        packs: Mapping[str, LanguagePack],
        keypad: Mapping[str, LanguagePack],
        third_language: LanguagePack,
    ) -> None:
        self._packs = MappingProxyType(dict(packs))
        self._keypad = MappingProxyType(dict(keypad))
        self.third_language = third_language

    @classmethod
    def load(cls, languages_dir: Path, third_language: str) -> "LanguageCatalog":
        directory = Path(languages_dir)
        if not directory.is_dir():
            raise LanguageCatalogError(f"Languages directory not found: {directory}")

        raw_packs: dict[str, dict[str, Any]] = {}
        for path in sorted(directory.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise LanguageCatalogError(f"Could not read language pack {path.name}: {exc}") from exc
            if not isinstance(data, dict):
                raise LanguageCatalogError(f"Language pack {path.name} must contain a JSON object.")

            code = str(data.get("code") or "").strip().lower()
            if not code or code != path.stem.lower():
                raise LanguageCatalogError(
                    f"Language pack {path.name} must have a 'code' matching its filename."
                )
            for field_name in ("name", "native_name", "speech_lang"):
                if not str(data.get(field_name) or "").strip():
                    raise LanguageCatalogError(f"Language pack {path.name} is missing '{field_name}'.")
            phrases = data.get("phrases")
            if not isinstance(phrases, dict):
                raise LanguageCatalogError(f"Language pack {path.name} is missing a 'phrases' object.")
            missing = [key for key in REQUIRED_PHRASES if not str(phrases.get(key) or "").strip()]
            if missing:
                raise LanguageCatalogError(
                    f"Language pack {path.name} is missing phrase(s): {', '.join(missing)}"
                )
            raw_packs[code] = data

        missing_core = [code for code in ("hi", "en") if code not in raw_packs]
        if missing_core:
            raise LanguageCatalogError(
                f"Core language pack(s) missing from {directory}: {', '.join(missing_core)}"
            )

        third_code = (third_language or "").strip().lower()
        if third_code in ("hi", "en"):
            raise LanguageCatalogError("THIRD_LANGUAGE must be different from hi and en.")
        if third_code not in raw_packs:
            available = ", ".join(sorted(raw_packs))
            raise LanguageCatalogError(
                f"THIRD_LANGUAGE='{third_code}' has no language pack. Available packs: {available}"
            )

        digits_by_code = {"hi": "1", "en": "2", third_code: "3"}
        packs: dict[str, LanguagePack] = {}
        for code, data in raw_packs.items():
            packs[code] = LanguagePack(
                digit=digits_by_code.get(code, ""),
                code=code,
                name=str(data["name"]).strip(),
                native_name=str(data["native_name"]).strip(),
                speech_lang=str(data["speech_lang"]).strip(),
                phrases=MappingProxyType({str(k): str(v) for k, v in data["phrases"].items()}),
            )

        keypad = {
            "1": packs["hi"],
            "2": packs["en"],
            "3": packs[third_code],
        }
        return cls(packs=packs, keypad=keypad, third_language=packs[third_code])

    def get_pack(self, language: str) -> LanguagePack:
        try:
            return self._packs[language]
        except KeyError as exc:
            raise LanguageCatalogError(f"Unsupported language: {language}") from exc

    def by_digit(self, digit: str) -> LanguagePack | None:
        return self._keypad.get(digit)

    def choice_list(self) -> list[dict[str, str]]:
        return [
            {
                "digit": digit,
                "code": pack.code,
                "name": pack.name,
                "native_name": pack.native_name,
                "speech_lang": pack.speech_lang,
            }
            for digit, pack in self._keypad.items()
        ]

    def greeting(self) -> str:
        options = " ".join(
            f"For {pack.name}, press {digit}." for digit, pack in self._keypad.items()
        )
        return (
            "Welcome to FirstAid Voice. I give first aid guidance only. "
            "I am not a doctor, and this is not a diagnosis. "
            "If this is an emergency, call 108 or 112 now. "
            f"{options} To end the call, press hash."
        )

    def language_prompt(self) -> str:
        options = " ".join(
            f"For {pack.name}, press {digit}." for digit, pack in self._keypad.items()
        )
        return f"Please choose a language. {options} To end the call, press hash."
