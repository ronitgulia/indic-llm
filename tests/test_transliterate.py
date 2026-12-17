"""
Unit tests for Indic Multi-Script Transliteration:
  - Script identification across 8 Indic scripts
  - Romanized Hinglish to Devanagari phonetic conversion
  - Cross-script Brahmic Unicode offset transliteration
"""

from __future__ import annotations

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

from transliterate import (  # noqa: E402
    ScriptType,
    detect_script,
    devanagari_to_script,
    roman_to_devanagari,
)


def test_detect_script():
    assert detect_script("भारत एक महान देश है") == ScriptType.DEVANAGARI
    assert detect_script("আমার সোনার বাংলা") == ScriptType.BENGALI
    assert detect_script("Hello world") == ScriptType.LATIN


def test_roman_to_devanagari():
    res = roman_to_devanagari("bharat")
    assert "भ" in res
    assert "र" in res
    assert "त" in res

    res2 = roman_to_devanagari("namaste")
    assert "न" in res2


def test_devanagari_to_script():
    dev_text = "भारत"
    bengali_text = devanagari_to_script(dev_text, ScriptType.BENGALI)
    assert detect_script(bengali_text) == ScriptType.BENGALI

    gujarati_text = devanagari_to_script(dev_text, ScriptType.GUJARATI)
    assert detect_script(gujarati_text) == ScriptType.GUJARATI


def test_detect_script_ignores_ascii_punctuation():
    assert detect_script("___[\\]^`") == ScriptType.UNKNOWN
    assert detect_script("___[भारत]") == ScriptType.DEVANAGARI


def test_tamil_aspirate_fallback_avoids_unassigned_codepoints():
    import unicodedata

    tamil = devanagari_to_script("भारत खबर", ScriptType.TAMIL)
    assert detect_script(tamil) == ScriptType.TAMIL
    for ch in tamil:
        if not ch.isspace():
            assert unicodedata.category(ch) != "Cn"
