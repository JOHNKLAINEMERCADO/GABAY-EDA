from __future__ import annotations

import ast
import json
import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

# Canonical 18-region lookup (includes NIR / Region XVIII under RA 12000)
REGION_ALIASES: dict[str, tuple[str, str]] = {
    "ncr": ("R13", "NCR"),
    "national capital region": ("R13", "NCR"),
    "metro manila": ("R13", "NCR"),
    "13": ("R13", "NCR"),
    "car": ("R14", "CAR"),
    "cordillera administrative region": ("R14", "CAR"),
    "14": ("R14", "CAR"),
    "region i": ("R01", "Region I (Ilocos)"),
    "region 1": ("R01", "Region I (Ilocos)"),
    "ilocos": ("R01", "Region I (Ilocos)"),
    "ilocos region": ("R01", "Region I (Ilocos)"),
    "01": ("R01", "Region I (Ilocos)"),
    "region ii": ("R02", "Region II (Cagayan Valley)"),
    "region 2": ("R02", "Region II (Cagayan Valley)"),
    "cagayan valley": ("R02", "Region II (Cagayan Valley)"),
    "02": ("R02", "Region II (Cagayan Valley)"),
    "region iii": ("R03", "Region III (Central Luzon)"),
    "region 3": ("R03", "Region III (Central Luzon)"),
    "central luzon": ("R03", "Region III (Central Luzon)"),
    "03": ("R03", "Region III (Central Luzon)"),
    "region iv-a": ("R04A", "Region IV-A (CALABARZON)"),
    "region 4a": ("R04A", "Region IV-A (CALABARZON)"),
    "region 4-a": ("R04A", "Region IV-A (CALABARZON)"),
    "calabarzon": ("R04A", "Region IV-A (CALABARZON)"),
    "04": ("R04A", "Region IV-A (CALABARZON)"),
    "mimaropa": ("R17", "MIMAROPA"),
    "region iv-b": ("R17", "MIMAROPA"),
    "region 4b": ("R17", "MIMAROPA"),
    "17": ("R17", "MIMAROPA"),
    "region v": ("R05", "Region V (Bicol)"),
    "region 5": ("R05", "Region V (Bicol)"),
    "bicol": ("R05", "Region V (Bicol)"),
    "bicol region": ("R05", "Region V (Bicol)"),
    "05": ("R05", "Region V (Bicol)"),
    "region vi": ("R06", "Region VI (Western Visayas)"),
    "region 6": ("R06", "Region VI (Western Visayas)"),
    "western visayas": ("R06", "Region VI (Western Visayas)"),
    "06": ("R06", "Region VI (Western Visayas)"),
    "region vii": ("R07", "Region VII (Central Visayas)"),
    "region 7": ("R07", "Region VII (Central Visayas)"),
    "central visayas": ("R07", "Region VII (Central Visayas)"),
    "07": ("R07", "Region VII (Central Visayas)"),
    "region viii": ("R08", "Region VIII (Eastern Visayas)"),
    "region 8": ("R08", "Region VIII (Eastern Visayas)"),
    "eastern visayas": ("R08", "Region VIII (Eastern Visayas)"),
    "08": ("R08", "Region VIII (Eastern Visayas)"),
    "region ix": ("R09", "Region IX (Zamboanga Peninsula)"),
    "region 9": ("R09", "Region IX (Zamboanga Peninsula)"),
    "zamboanga peninsula": ("R09", "Region IX (Zamboanga Peninsula)"),
    "09": ("R09", "Region IX (Zamboanga Peninsula)"),
    "region x": ("R10", "Region X (Northern Mindanao)"),
    "region 10": ("R10", "Region X (Northern Mindanao)"),
    "northern mindanao": ("R10", "Region X (Northern Mindanao)"),
    "10": ("R10", "Region X (Northern Mindanao)"),
    "region xi": ("R11", "Region XI (Davao)"),
    "region 11": ("R11", "Region XI (Davao)"),
    "davao": ("R11", "Region XI (Davao)"),
    "davao region": ("R11", "Region XI (Davao)"),
    "11": ("R11", "Region XI (Davao)"),
    "region xii": ("R12", "Region XII (SOCCSKSARGEN)"),
    "region 12": ("R12", "Region XII (SOCCSKSARGEN)"),
    "soccsksargen": ("R12", "Region XII (SOCCSKSARGEN)"),
    "12": ("R12", "Region XII (SOCCSKSARGEN)"),
    "region xiii": ("R16", "Region XIII (Caraga)"),
    "region 13": ("R16", "Region XIII (Caraga)"),
    "caraga": ("R16", "Region XIII (Caraga)"),
    "16": ("R16", "Region XIII (Caraga)"),
    "barmm": ("R15", "BARMM"),
    "armm": ("R15", "BARMM"),
    "bangsamoro": ("R15", "BARMM"),
    "bangsamoro autonomous region in muslim mindanao": ("R15", "BARMM"),
    "15": ("R15", "BARMM"),
    "nir": ("R18", "NIR (Negros Island Region)"),
    "negros island region": ("R18", "NIR (Negros Island Region)"),
    "region xviii": ("R18", "NIR (Negros Island Region)"),
    "18": ("R18", "NIR (Negros Island Region)"),
}

# Provinces reassigned to NIR under RA 12000 (useful when harmonizing pre-2024 files)
NIR_PROVINCES = {
    "NEGROS OCCIDENTAL",
    "BACOLOD CITY",
    "NEGROS ORIENTAL",
    "SIQUIJOR",
}


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalize_area_name(value: Any) -> str:
    """Standardize province/LGU names for reliable joins."""
    if pd.isna(value):
        return ""
    s = strip_accents(str(value)).upper().strip()
    s = re.sub(r"\(.*?\)", "", s)  # remove parenthetical notes like "(Capital)"
    s = re.sub(r"^PROVINCE OF\s+", "", s)
    s = re.sub(r"^CITY OF\s+(.+)$", r"\1 CITY", s)
    s = re.sub(r"^MUNICIPALITY OF\s+", "", s)
    s = re.sub(r"[^A-Z0-9\s\-]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def standardize_region(value: Any) -> tuple[str, str]:
    """Map raw region strings or 2-digit PSGC prefixes to (region_code, region_label)."""
    if pd.isna(value):
        return ("UNK", "Unknown")
    raw = strip_accents(str(value)).lower().strip()
    # Extract leading 2-digit code if a 9- or 10-digit PSGC string was passed
    if raw.isdigit() and len(raw) >= 2:
        raw = raw[:2]
    # Remove parenthetical descriptions like "Region IV-A (CALABARZON)"
    base = re.sub(r"\(.*?\)", "", raw).strip()
    if base in REGION_ALIASES:
        return REGION_ALIASES[base]
    # Fallback substring match
    for key, mapped in REGION_ALIASES.items():
        if len(key) > 3 and key in raw:
            return mapped
    return ("UNK", str(value).strip())


def normalize_percentage(series: pd.Series) -> pd.Series:
    """Ensure percentage columns are on a 0–100 scale rather than 0–1."""
    s = pd.to_numeric(series, errors="coerce")
    if s.dropna().empty:
        return s
    if s.dropna().max() <= 1.0:
        return (s * 100.0).round(2)
    return s.round(2)


def parse_list_field(value: Any) -> list[str]:
    """Safely parse JSON arrays, Python list strings, or semicolon-delimited strings."""
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if pd.isna(value) or str(value).strip() in ("", "[]", "None", "null"):
        return []
    text = str(value).strip()
    for loader in (json.loads, ast.literal_eval):
        try:
            parsed = loader(text)
            if isinstance(parsed, list):
                return [str(v).strip() for v in parsed if str(v).strip()]
        except Exception:
            pass
    return [part.strip() for part in re.split(r"[;|]", text) if part.strip()]


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized Haversine distance in kilometers."""
    r = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(a))