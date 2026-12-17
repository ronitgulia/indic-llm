"""
Indic LLM — Multi-Script & Phonetic Transliteration Engine
==========================================================
Enables cross-lingual processing across 8 major Indic scripts and Romanized (Hinglish) text:
  - ScriptType      : Enum representing Indic scripts and Unicode blocks
  - detect_script   : Identifies predominant script using Unicode range heuristics
  - roman_to_indic  : Phonetic mapping for Romanized (Hinglish/IAST) text to Devanagari
  - cross_indic     : Converts between Devanagari and regional Indic scripts
"""

from __future__ import annotations

import argparse
import logging
import unicodedata
from enum import Enum
from typing import Dict, Tuple

try:
    from dravidian_fallbacks import TAMIL_ASPIRATE_FALLBACKS
except ImportError:
    from src.dravidian_fallbacks import TAMIL_ASPIRATE_FALLBACKS  # type: ignore[no-redef]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("transliterate")


class ScriptType(str, Enum):
    DEVANAGARI = "Devanagari"
    BENGALI = "Bengali"
    GURMUKHI = "Gurmukhi"
    GUJARATI = "Gujarati"
    TAMIL = "Tamil"
    TELUGU = "Telugu"
    KANNADA = "Kannada"
    MALAYALAM = "Malayalam"
    LATIN = "Latin"
    UNKNOWN = "Unknown"


UNICODE_RANGES: Dict[ScriptType, Tuple[int, int]] = {
    ScriptType.DEVANAGARI: (0x0900, 0x097F),
    ScriptType.BENGALI: (0x0980, 0x09FF),
    ScriptType.GURMUKHI: (0x0A00, 0x0A7F),
    ScriptType.GUJARATI: (0x0A80, 0x0AFF),
    ScriptType.TAMIL: (0x0B80, 0x0BFF),
    ScriptType.TELUGU: (0x0C00, 0x0C7F),
    ScriptType.KANNADA: (0x0C80, 0x0CFF),
    ScriptType.MALAYALAM: (0x0D00, 0x0D7F),
    ScriptType.LATIN: (0x0041, 0x007A),
}


def detect_script(text: str) -> ScriptType:
    counts: Dict[ScriptType, int] = {st: 0 for st in UNICODE_RANGES}
    for ch in text:
        cp = ord(ch)
        for st, (start, end) in UNICODE_RANGES.items():
            if st == ScriptType.LATIN:
                if (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A):
                    counts[st] += 1
                    break
            elif start <= cp <= end:
                counts[st] += 1
                break

    sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    if sorted_counts[0][1] > 0:
        return sorted_counts[0][0]
    return ScriptType.UNKNOWN


ROMAN_TO_DEV_MAP = {
    "aa": "ा", "ee": "ी", "oo": "ू", "ai": "ै", "au": "ौ",
    "kh": "ख", "gh": "घ", "ch": "च", "chh": "छ", "jh": "झ",
    "th": "थ", "dh": "ध", "ph": "फ", "bh": "भ", "sh": "श",
    "k": "क", "g": "ग", "j": "ज", "t": "त", "d": "द",
    "n": "न", "p": "प", "b": "ब", "m": "म", "y": "य",
    "r": "र", "l": "ल", "v": "व", "w": "व", "s": "स",
    "h": "ह", "a": "", "i": "ि", "u": "ु", "e": "े", "o": "ो",
}

ROMAN_INITIAL_VOWELS = {
    "aa": "आ", "ee": "ई", "oo": "ऊ", "ai": "ऐ", "au": "औ",
    "a": "अ", "i": "इ", "u": "उ", "e": "ए", "o": "ओ",
}


def roman_to_devanagari(text: str) -> str:
    words = text.split()
    converted_words = []

    for word in words:
        clean_w = word.lower()
        res = ""
        idx = 0
        w_len = len(clean_w)
        is_first = True

        while idx < w_len:
            matched = False
            for ngram_len in (3, 2, 1):
                sub = clean_w[idx : idx + ngram_len]
                if is_first and sub in ROMAN_INITIAL_VOWELS:
                    res += ROMAN_INITIAL_VOWELS[sub]
                    idx += ngram_len
                    matched = True
                    is_first = False
                    break
                elif sub in ROMAN_TO_DEV_MAP:
                    res += ROMAN_TO_DEV_MAP[sub]
                    idx += ngram_len
                    matched = True
                    is_first = False
                    break
            if not matched:
                res += clean_w[idx]
                idx += 1
                is_first = False
        converted_words.append(res)

    return " ".join(converted_words)


SCRIPT_OFFSETS = {
    ScriptType.DEVANAGARI: 0x00,
    ScriptType.BENGALI: 0x80,
    ScriptType.GURMUKHI: 0x100,
    ScriptType.GUJARATI: 0x180,
    ScriptType.TAMIL: 0x280,
    ScriptType.TELUGU: 0x300,
    ScriptType.KANNADA: 0x380,
    ScriptType.MALAYALAM: 0x400,
}


_EXTRA_TAMIL_FALLBACKS: Dict[str, str] = {
    **TAMIL_ASPIRATE_FALLBACKS,
    "ठ": "ட",
    "ढ": "ட",
    "थ": "த",
    "ध": "த",
    "फ": "ப",
    "भ": "ப",
    "श": "ச",
}


def devanagari_to_script(text: str, target_script: ScriptType) -> str:
    if target_script == ScriptType.DEVANAGARI or target_script not in SCRIPT_OFFSETS:
        return text

    offset = SCRIPT_OFFSETS[target_script]
    converted = []

    for ch in text:
        if target_script == ScriptType.TAMIL and ch in _EXTRA_TAMIL_FALLBACKS:
            converted.append(_EXTRA_TAMIL_FALLBACKS[ch])
            continue
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            target_cp = cp + offset
            try:
                mapped = chr(target_cp)
                if unicodedata.category(mapped) != "Cn":
                    converted.append(mapped)
                else:
                    converted.append(ch)
            except ValueError:
                converted.append(ch)
        else:
            converted.append(ch)

    return "".join(converted)


class IndicTransliterator:
    """High-level transliteration interface for Indic and Latin scripts."""

    def transliterate(self, text: str, source_script: str = "Latin", target_script: str = "Devanagari") -> str:
        """Transliterate text between Romanized Latin and target Indic scripts."""
        src_lower = source_script.lower()
        tgt_lower = target_script.lower()

        if src_lower in ("latin", "roman"):
            dev = roman_to_devanagari(text)
            if tgt_lower in ("devanagari", "hindi", "marathi"):
                return dev
            for st in ScriptType:
                if st.value.lower() == tgt_lower:
                    return devanagari_to_script(dev, st)
            return dev

        if tgt_lower in ("devanagari", "hindi", "marathi"):
            return text

        for st in ScriptType:
            if st.value.lower() == tgt_lower:
                return devanagari_to_script(text, st)

        return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Indic LLM Multi-Script Transliteration CLI")
    parser.add_argument("--text", type=str, required=True, help="Input text")
    parser.add_argument("--to_devanagari", action="store_true", help="Convert Romanized Hinglish to Devanagari")
    parser.add_argument("--to_script", type=str, choices=[s.value for s in ScriptType], default=None)

    args = parser.parse_args()
    script = detect_script(args.text)
    print(f"Detected script: {script.value}")

    if args.to_devanagari:
        res = roman_to_devanagari(args.text)
        print(f"Devanagari: {res}")
    elif args.to_script:
        target = ScriptType(args.to_script)
        res = devanagari_to_script(args.text, target)
        print(f"{target.value}: {res}")


if __name__ == "__main__":
    main()
