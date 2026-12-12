from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from geo_normalizer import (
    NIR_PROVINCES,
    normalize_area_name,
    normalize_percentage,
    standardize_region,
)

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/eda_clean")


def _pick_col(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(f"Could not find {label} column. Available columns: {list(df.columns)}")


def _filter_heigit_level_and_range(
    df: pd.DataFrame,
    target_admin_level: int,
    target_minutes: int,
    label: str,
) -> pd.DataFrame:
    """
    Filter HeiGIT healthcare access CSVs with schema:
    ['name', 'iso', 'id', 'country', 'admin_level', 'category', 'range_type', 'range', 'population', ..., 'population_share']
    Handles both minute (30, 60) and second (1800, 3600) range encodings.
    """
    sub = df.copy()

    # 1. Filter admin_level (e.g., 1 = Region, 2 = Province)
    if "admin_level" in sub.columns:
        lvl_str = sub["admin_level"].astype(str).str.lower().str.strip()
        lvl_digits = lvl_str.str.extract(r"(\d+)", expand=False)
        matched_lvl = sub[lvl_digits == str(target_admin_level)]
        if not matched_lvl.empty:
            sub = matched_lvl.copy()
        else:
            print(
                f"[WARN] {label}: No rows matched admin_level={target_admin_level}. "
                f"Unique admin_level values: {sub['admin_level'].unique().tolist()}"
            )

    # 2. If multiple range_type modes exist (e.g., driving vs walking), prefer motorized/time
    if "range_type" in sub.columns:
        rt_values = sub["range_type"].dropna().astype(str).str.lower().str.strip().unique().tolist()
        if len(rt_values) > 1:
            preferred = ["driving", "car", "motorized", "time"]
            chosen = next((p for p in preferred if p in rt_values), rt_values[0])
            print(f"[INFO] {label}: Multiple range_type values {rt_values}; selecting '{chosen}'")
            sub = sub[sub["range_type"].astype(str).str.lower().str.strip() == chosen].copy()

    # 3. Convert range to minutes (supports seconds like 1800/3600 or minutes like 30/60)
    r_num = pd.to_numeric(sub["range"], errors="coerce")
    if r_num.dropna().max() > 300:
        sub["range_min"] = (r_num / 60.0).round(1)
    else:
        sub["range_min"] = r_num.round(1)

    avail_ranges = sorted(sub["range_min"].dropna().unique().tolist())
    matched_range = sub[sub["range_min"] == float(target_minutes)].copy()
    if matched_range.empty:
        raise ValueError(
            f"{label}: Could not find range={target_minutes} min. Available ranges (min): {avail_ranges}"
        )

    matched_range["within_target_pct"] = normalize_percentage(matched_range["population_share"])
    return matched_range


def clean_slide2_3_poverty_vs_isolation() -> None:
    """
    Inputs:
      - data/raw/psa_poverty_incidence.csv
      - data/raw/PHL_hospitals_access_wide.csv
    Output:
      - data/eda_clean/slide2_3_poverty_hospital_isolation.csv
    """
    pov_path = RAW_DIR / "psa_poverty_incidence.csv"
    hosp_path = RAW_DIR / "PHL_hospitals_access_wide.csv"
    if not (pov_path.exists() and hosp_path.exists()):
        print("[SKIP] Slide 2–3 inputs not found in data/raw/")
        return

    pov = pd.read_csv(pov_path)
    hosp = pd.read_csv(hosp_path)

    pov_prov_col = _pick_col(pov, ["province", "ADM2_EN", "area_name", "name"], "poverty province")
    pov_val_col = _pick_col(pov, ["poverty_incidence_pct", "poverty_incidence", "pct"], "poverty %")
    pov_reg_col = next(
        (c for c in pov.columns if c.lower() in {"region", "adm1_en", "reg_name"}), None
    )

    pov["province_key"] = pov[pov_prov_col].map(normalize_area_name)
    pov["poverty_incidence_pct"] = normalize_percentage(pov[pov_val_col])
    if pov_reg_col:
        mapped = pov[pov_reg_col].map(standardize_region)
        pov["region_code"] = [m[0] for m in mapped]
        pov["region_label"] = [m[1] for m in mapped]
    else:
        pov["region_code"] = "UNK"
        pov["region_label"] = "Unknown"

    nir_mask = pov["province_key"].isin(NIR_PROVINCES)
    pov.loc[nir_mask, "region_code"] = "R18"
    pov.loc[nir_mask, "region_label"] = "NIR (Negros Island Region)"

    # Filter HeiGIT hospitals file to admin_level=2 (provinces) and range=60 min
    hosp_60 = _filter_heigit_level_and_range(
        hosp, target_admin_level=2, target_minutes=60, label="Slide 2–3 Hospitals"
    )
    hosp_name_col = _pick_col(hosp_60, ["name", "ADM2_EN", "province", "NAME_2"], "HeiGIT province")
    hosp_60["province_key"] = hosp_60[hosp_name_col].map(normalize_area_name)
    hosp_60["pct_pop_gt_60min"] = (100.0 - hosp_60["within_target_pct"]).clip(0.0, 100.0).round(2)

    hosp_clean = hosp_60.groupby("province_key", as_index=False)["pct_pop_gt_60min"].mean()
    pov_clean = (
        pov.groupby(["province_key", "region_code", "region_label"], as_index=False)[
            "poverty_incidence_pct"
        ]
        .mean()
    )

    merged = pd.merge(pov_clean, hosp_clean, on="province_key", how="inner").dropna()

    # Log any unmatched provinces so user can inspect boundary differences (e.g., NCR districts vs HUCs)
    unmatched_pov = sorted(set(pov_clean["province_key"]) - set(hosp_clean["province_key"]))
    if unmatched_pov:
        print(f"[INFO] Slide 2–3 unmatched PSA rows ({len(unmatched_pov)}): {unmatched_pov[:10]}")

    med_iso = merged["pct_pop_gt_60min"].median()
    med_pov = merged["poverty_incidence_pct"].median()

    def classify_quadrant(row: pd.Series) -> str:
        high_pov = row["poverty_incidence_pct"] >= med_pov
        high_iso = row["pct_pop_gt_60min"] >= med_iso
        if high_pov and high_iso:
            return "Critical Underserved (High Poverty + High Isolation)"
        if high_pov and not high_iso:
            return "High Poverty / Accessible"
        if not high_pov and high_iso:
            return "Low Poverty / Isolated"
        return "Lower Risk (Low Poverty + Accessible)"

    merged["quadrant"] = merged.apply(classify_quadrant, axis=1)
    merged["is_batangas"] = merged["province_key"] == "BATANGAS"
    merged = merged.sort_values(
        ["poverty_incidence_pct", "pct_pop_gt_60min"], ascending=False
    )

    out_path = OUT_DIR / "slide2_3_poverty_hospital_isolation.csv"
    merged.to_csv(out_path, index=False)
    print(f"[OK] Saved {len(merged)} matched provinces -> {out_path}")


def clean_slide4_5_primary_vs_hospital_access() -> None:
    """
    Inputs:
      - data/raw/PHL_primary_healthcare_access_wide.csv
      - data/raw/PHL_hospitals_access_wide.csv
    Output:
      - data/eda_clean/slide4_5_primary_vs_hospital_access.csv
    """
    prim_path = RAW_DIR / "PHL_primary_healthcare_access_wide.csv"
    hosp_path = RAW_DIR / "PHL_hospitals_access_wide.csv"
    if not (prim_path.exists() and hosp_path.exists()):
        print("[SKIP] Slide 4–5 HeiGIT files not found in data/raw/")
        return

    prim_raw = pd.read_csv(prim_path)
    hosp_raw = pd.read_csv(hosp_path)

    prim = _filter_heigit_level_and_range(
        prim_raw, target_admin_level=1, target_minutes=30, label="Slide 4–5 Primary Care"
    )
    hosp = _filter_heigit_level_and_range(
        hosp_raw, target_admin_level=1, target_minutes=30, label="Slide 4–5 Hospitals"
    )

    prim_reg = _pick_col(prim, ["name", "ADM1_EN", "region", "NAME_1"], "primary region")
    hosp_reg = _pick_col(hosp, ["name", "ADM1_EN", "region", "NAME_1"], "hospital region")

    for df, reg_col, out_col in [
        (prim, prim_reg, "primary_within_30min_pct"),
        (hosp, hosp_reg, "hospital_within_30min_pct"),
    ]:
        mapped = df[reg_col].map(standardize_region)
        df["region_code"] = [m[0] for m in mapped]
        df["region_label"] = [m[1] for m in mapped]
        df[out_col] = df["within_target_pct"]

    prim_grp = prim.groupby(["region_code", "region_label"], as_index=False)[
        "primary_within_30min_pct"
    ].mean()
    hosp_grp = hosp.groupby(["region_code", "region_label"], as_index=False)[
        "hospital_within_30min_pct"
    ].mean()

    merged = pd.merge(prim_grp, hosp_grp, on=["region_code", "region_label"], how="inner")
    merged = merged[merged["region_code"] != "UNK"].copy()
    merged["access_gap_pct_pts"] = (
        merged["primary_within_30min_pct"] - merged["hospital_within_30min_pct"]
    ).round(2)
    merged["is_calabarzon"] = merged["region_code"] == "R04A"
    merged = merged.sort_values("access_gap_pct_pts", ascending=False)

    out_path = OUT_DIR / "slide4_5_primary_vs_hospital_access.csv"
    merged.to_csv(out_path, index=False)
    print(f"[OK] Saved {len(merged)} regions -> {out_path}")


def clean_slide6_7_che_and_apr() -> None:
    """
    Inputs:
      - data/raw/psa_che_breakdown.csv
      - data/raw/regional_utilization_popcen.csv
    Outputs:
      - data/eda_clean/slide6_che_financing.csv
      - data/eda_clean/slide7_regional_apr.csv
    """
    che_path = RAW_DIR / "psa_che_breakdown.csv"
    if che_path.exists():
        che = pd.read_csv(che_path)
        src_col = _pick_col(che, ["financing_source", "source", "category"], "CHE source")
        pct_col = _pick_col(che, ["share_pct", "pct", "percentage"], "CHE share %")
        che_clean = pd.DataFrame(
            {
                "financing_source": che[src_col].astype(str).str.strip(),
                "share_pct": normalize_percentage(che[pct_col]),
            }
        ).sort_values("share_pct", ascending=False)
        che_out = OUT_DIR / "slide6_che_financing.csv"
        che_clean.to_csv(che_out, index=False)
        print(f"[OK] Saved CHE breakdown -> {che_out}")
    else:
        print("[SKIP] Slide 6 psa_che_breakdown.csv not found in data/raw/")

    util_path = RAW_DIR / "regional_utilization_popcen.csv"
    if util_path.exists():
        util = pd.read_csv(util_path)
        reg_col = _pick_col(util, ["region", "ADM1_EN", "Region"], "region")
        pop_col = _pick_col(util, ["population", "pop_2024", "popcen_2024"], "population")

        mapped = util[reg_col].map(standardize_region)
        util["region_code"] = [m[0] for m in mapped]
        util["region_label"] = [m[1] for m in mapped]
        util = util[util["region_code"] != "UNK"].copy()
        util["population"] = pd.to_numeric(util[pop_col], errors="coerce")

        total_pop = util["population"].sum()
        util["pop_share_pct"] = (util["population"] / total_pop * 100.0).round(3)

        for metric_col, prefix in [
            ("dswd_aics_clients", "aics"),
            ("philhealth_claims", "philhealth"),
        ]:
            if metric_col in util.columns:
                vals = pd.to_numeric(util[metric_col], errors="coerce").fillna(0)
                total_vals = vals.sum()
                share = (vals / total_vals * 100.0) if total_vals > 0 else 0.0
                util[f"{prefix}_share_pct"] = share.round(3)
                util[f"{prefix}_apr"] = (share / util["pop_share_pct"]).round(3)
                util[f"{prefix}_per_10k"] = (vals / util["population"] * 10000.0).round(2)

        util["is_calabarzon"] = util["region_code"] == "R04A"
        apr_out = OUT_DIR / "slide7_regional_apr.csv"
        util.to_csv(apr_out, index=False)
        print(f"[OK] Saved regional APR table -> {apr_out}")
    else:
        print("[SKIP] Slide 7 regional_utilization_popcen.csv not found in data/raw/")


def clean_slide10_national_healthsites() -> None:
    """
    Input:
      - data/raw/philippines-healthsites.csv
    Output:
      - data/eda_clean/slide10_national_healthsites_clean.csv
    """
    hs_path = RAW_DIR / "philippines-healthsites.csv"
    if not hs_path.exists():
        print("[SKIP] Slide 10 philippines-healthsites.csv not found in data/raw/")
        return

    df = pd.read_csv(hs_path, low_memory=False)
    lat_col = _pick_col(df, ["Y", "lat", "latitude"], "latitude")
    lon_col = _pick_col(df, ["X", "lon", "lng", "longitude"], "longitude")
    type_col = _pick_col(df, ["amenity", "healthcare", "type", "facility_type"], "facility type")
    name_col = next((c for c in df.columns if c.lower() in {"name", "facility_name"}), None)

    df["lat"] = pd.to_numeric(df[lat_col], errors="coerce")
    df["lon"] = pd.to_numeric(df[lon_col], errors="coerce")

    df = df.dropna(subset=["lat", "lon"])
    df = df[(df["lat"].between(4.5, 21.5)) & (df["lon"].between(116.0, 127.0))].copy()

    raw_type = df[type_col].fillna("other").astype(str).str.lower().str.strip()
    type_map = {
        "hospital": "Hospital",
        "clinic": "Clinic / Health Center",
        "doctors": "Clinic / Health Center",
        "health_post": "Clinic / Health Center",
        "pharmacy": "Pharmacy",
        "dentist": "Dental",
    }
    df["facility_category"] = raw_type.map(lambda x: type_map.get(x, "Other"))
    df["name"] = df[name_col].fillna("Unnamed Facility") if name_col else "Unnamed Facility"

    df = df.drop_duplicates(subset=["lat", "lon", "facility_category"])

    keep_cols = ["name", "facility_category", "lat", "lon"]
    out_path = OUT_DIR / "slide10_national_healthsites_clean.csv"
    df[keep_cols].to_csv(out_path, index=False)
    print(f"[OK] Saved {len(df)} cleaned healthsites -> {out_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clean_slide2_3_poverty_vs_isolation()
    clean_slide4_5_primary_vs_hospital_access()
    clean_slide6_7_che_and_apr()
    clean_slide10_national_healthsites()


if __name__ == "__main__":
    main()