#!/usr/bin/env python3
"""
Standalone 300-DPI Chart Generator for GABAY Nationwide EDA (Slides 2–10).
Includes non-overlapping provincial labels, legend placement fixes, and exact metric sync.

Usage:
    python3 generate_slide_charts.py --input-dir data/eda_clean --output-dir charts_output --dpi 300
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

# GABAY Visual Palette (matches Flutter AppColors)
PALETTE = {
    "phthalo": "#0B3B2E",      # Primary dark green
    "deep_space": "#1B365D",   # Secondary navy
    "mustard": "#D4A017",      # Highlight / Batangas & Region IV-A callout
    "moonstone": "#5C9EAD",    # Accent teal
    "coral": "#C84B31",        # Alert / Out-of-pocket / Deficit highlight
    "muted": "#9AA5B1",        # Background regions/provinces
    "light_gray": "#E5E7EB",   # Gridlines & borders
    "text_dark": "#1F2937",
    "text_muted": "#4B5563",
    "bg": "#FFFFFF",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": PALETTE["light_gray"],
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": PALETTE["light_gray"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.titlesize": 13.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
        }
    )


def _save_fig(fig: plt.Figure, out_path: Path, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"[OK] Exported {out_path}")


def plot_slide2_3_poverty_vs_isolation(in_dir: Path, out_dir: Path, dpi: int) -> None:
    """Slide 2–3: Quadrant Scatter Plot of Provincial Poverty Incidence vs. >60 min Hospital Travel Time."""
    csv_path = in_dir / "slide2_3_poverty_hospital_isolation.csv"
    if not csv_path.exists():
        print(f"[SKIP] Missing {csv_path.name}")
        return

    df = pd.read_csv(csv_path).dropna(subset=["pct_pop_gt_60min", "poverty_incidence_pct"])
    med_x = df["pct_pop_gt_60min"].median()
    med_y = df["poverty_incidence_pct"].median()

    fig, ax = plt.subplots(figsize=(11.5, 7.2))

    is_critical = (df["pct_pop_gt_60min"] >= med_x) & (df["poverty_incidence_pct"] >= med_y)
    is_batangas = df.get("is_batangas", pd.Series(False, index=df.index)).fillna(False).astype(bool)

    other = df[~is_critical & ~is_batangas]
    critical = df[is_critical & ~is_batangas]
    batangas = df[is_batangas]

    ax.scatter(
        other["pct_pop_gt_60min"],
        other["poverty_incidence_pct"],
        color=PALETTE["muted"],
        alpha=0.65,
        s=55,
        label=f"Other Provinces (n = {len(other)})",
        zorder=2,
    )
    ax.scatter(
        critical["pct_pop_gt_60min"],
        critical["poverty_incidence_pct"],
        color=PALETTE["coral"],
        alpha=0.88,
        s=80,
        edgecolors="white",
        linewidth=0.8,
        label=f"Critical Underserved Provinces (n = {len(critical)})",
        zorder=3,
    )
    if not batangas.empty:
        ax.scatter(
            batangas["pct_pop_gt_60min"],
            batangas["poverty_incidence_pct"],
            color=PALETTE["mustard"],
            edgecolors=PALETTE["phthalo"],
            linewidth=1.6,
            s=160,
            marker="D",
            label="Batangas (Pilot Province)",
            zorder=5,
        )

    # Median quadrant dividers
    ax.axvline(med_x, color=PALETTE["deep_space"], linestyle=":", linewidth=1.3, zorder=1)
    ax.axhline(med_y, color=PALETTE["deep_space"], linestyle=":", linewidth=1.3, zorder=1)

    ax.text(
        med_x + 0.5,
        0.5,
        f"Median Isolation ({med_x:.1f}%)",
        fontsize=8,
        color=PALETTE["deep_space"],
        rotation=90,
        va="bottom",
    )
    ax.text(
        61.5,
        med_y + 0.35,
        f"Median Poverty ({med_y:.1f}%)",
        fontsize=8,
        color=PALETTE["deep_space"],
        ha="right",
    )

    x_max = max(df["pct_pop_gt_60min"].max() * 1.10, 63.0)
    y_max = max(df["poverty_incidence_pct"].max() * 1.15, 26.5)

    ax.text(
        x_max * 0.98,
        y_max * 0.96,
        "CRITICAL UNDERSERVED QUADRANT\nAbove-Median Poverty & Hospital Isolation",
        ha="right",
        va="top",
        fontsize=9,
        fontweight="bold",
        color=PALETTE["coral"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FDF2F0", edgecolor=PALETTE["coral"], alpha=0.92),
    )

    # Label all Critical Underserved provinces + top high-poverty provinces with staggered offsets
    to_label = pd.concat(
        [
            critical,
            other.nlargest(4, "poverty_incidence_pct"),
        ]
    ).drop_duplicates(subset=["province_key"]).sort_values(
        ["poverty_incidence_pct", "pct_pop_gt_60min"], ascending=[False, False]
    )

    placed_coords: list[tuple[float, float]] = []
    for _, r in to_label.iterrows():
        x_val = float(r["pct_pop_gt_60min"])
        y_val = float(r["poverty_incidence_pct"])
        name = str(r["province_key"]).title()

        # Simple collision avoidance in data units
        dy_pts = 5
        dx_pts = 6
        for px, py in placed_coords:
            if abs(x_val - px) < 3.2 and abs(y_val - py) < 1.3:
                dy_pts = -11 if dy_pts > 0 else 6
                dx_pts = 7
        placed_coords.append((x_val, y_val))

        ax.annotate(
            name,
            (x_val, y_val),
            xytext=(dx_pts, dy_pts),
            textcoords="offset points",
            fontsize=8.0,
            color=PALETTE["text_dark"],
            fontweight="semibold" if (x_val >= med_x and y_val >= med_y) else "normal",
        )

    for _, r in batangas.iterrows():
        ax.annotate(
            f"Batangas ({r['poverty_incidence_pct']:.1f}% pov, {r['pct_pop_gt_60min']:.1f}% >60m)",
            (r["pct_pop_gt_60min"], r["poverty_incidence_pct"]),
            xytext=(12, 4),
            textcoords="offset points",
            fontsize=9.0,
            fontweight="bold",
            color=PALETTE["phthalo"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["phthalo"], lw=1.1),
        )

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_xlabel("Provincial Population > 60 Minutes Away from Nearest Hospital (%)")
    ax.set_ylabel("Provincial Family Poverty Incidence (%)")
    ax.set_title(
        f"The Double Burden: {len(critical)} High-Poverty Provinces Also Face Severe Hospital Isolation (n = {len(df)} Provinces)",
        loc="left",
        color=PALETTE["phthalo"],
        pad=14,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=PALETTE["light_gray"])

    _save_fig(fig, out_dir / "slide2_3_poverty_vs_isolation.png", dpi)


def plot_slide4_5_primary_vs_hospital(in_dir: Path, out_dir: Path, dpi: int) -> None:
    """Slide 4–5: Grouped Horizontal Bar Chart of Recorded 30-min Primary Clinic vs. Hospital Access."""
    csv_path = in_dir / "slide4_5_primary_vs_hospital_access.csv"
    if not csv_path.exists():
        print(f"[SKIP] Missing {csv_path.name}")
        return

    df = pd.read_csv(csv_path).sort_values("hospital_within_30min_pct", ascending=True)
    y = np.arange(len(df))
    height = 0.38

    fig, ax = plt.subplots(figsize=(10.8, 7.6))

    prim_colors = [
        PALETTE["mustard"] if cal else PALETTE["moonstone"]
        for cal in df.get("is_calabarzon", pd.Series(False, index=df.index))
    ]
    hosp_colors = [
        PALETTE["phthalo"] if cal else PALETTE["deep_space"]
        for cal in df.get("is_calabarzon", pd.Series(False, index=df.index))
    ]

    bars_prim = ax.barh(
        y + height / 2,
        df["primary_within_30min_pct"],
        height=height,
        color=prim_colors,
        label="Mapped Primary Care Clinic (≤ 30 min)",
    )
    bars_hosp = ax.barh(
        y - height / 2,
        df["hospital_within_30min_pct"],
        height=height,
        color=hosp_colors,
        label="Mapped Hospital (≤ 30 min)",
    )

    for bar in bars_prim:
        w = bar.get_width()
        ax.text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.0f}%", va="center", fontsize=8.5, color=PALETTE["text_muted"])
    for bar in bars_hosp:
        w = bar.get_width()
        ax.text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.0f}%", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["text_dark"])

    ax.set_yticks(y)
    ax.set_yticklabels(df["region_label"])
    for tick_label, is_cal in zip(ax.get_yticklabels(), df.get("is_calabarzon", [False] * len(df))):
        if is_cal:
            tick_label.set_fontweight("bold")
            tick_label.set_color(PALETTE["phthalo"])

    ax.set_xlim(0, 112)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_xlabel("Share of Regional Population Within 30 Minutes Travel Time (%)")
    ax.set_title(
        "Primary Care Visibility Gap: Mapped Clinics Lag Behind Hospitals Across Regions",
        loc="left",
        color=PALETTE["phthalo"],
        pad=28,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Place legend cleanly above the bars so it never overlaps MIMAROPA
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.0, 1.055),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["light_gray"],
    )

    _save_fig(fig, out_dir / "slide4_5_primary_vs_hospital_access.png", dpi)


def plot_slide6_che_paradox(in_dir: Path, out_dir: Path, dpi: int) -> None:
    """Slide 6: Current Health Expenditure (CHE) Breakdown vs. Nominal 100% UHC Coverage."""
    csv_path = in_dir / "slide6_che_financing.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path).sort_values("share_pct", ascending=True)
    else:
        df = pd.DataFrame(
            {
                "financing_source": [
                    "LGU Health Schemes",
                    "PhilHealth (NHIP)",
                    "Private Insurance / HMOs",
                    "National Government (DOH / DSWD / PCSO)",
                    "Household Out-of-Pocket (OOP)",
                ],
                "share_pct": [9.3, 10.2, 13.2, 23.0, 44.4],
            }
        )

    oop_val = float(df.loc[df["financing_source"].str.contains("Out-of-Pocket|OOP", case=False), "share_pct"].iloc[0])
    ph_val = float(df.loc[df["financing_source"].str.contains("PhilHealth", case=False), "share_pct"].iloc[0])

    fig, ax = plt.subplots(figsize=(10.2, 5.4))

    colors = []
    for src in df["financing_source"]:
        low = src.lower()
        if "out-of-pocket" in low or "oop" in low:
            colors.append(PALETTE["coral"])
        elif "philhealth" in low:
            colors.append(PALETTE["mustard"])
        else:
            colors.append(PALETTE["deep_space"])

    bars = ax.barh(df["financing_source"], df["share_pct"], color=colors, height=0.55)
    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + 0.9,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}%",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=PALETTE["text_dark"],
        )

    ax.text(
        0.98,
        0.16,
        f"UHC Paradox:\n• 100% nominal coverage (114.84M Filipinos)\n• Yet PhilHealth funds only {ph_val:.1f}% of CHE\n• Multi-agency stacking (PhilHealth + DOH +\n  DSWD AICS + PCSO) is essential",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5,
        color=PALETTE["phthalo"],
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F0F7F4", edgecolor=PALETTE["phthalo"], linewidth=1.1),
    )

    ax.set_xlim(0, 53)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_xlabel("Share of Current Health Expenditure (%)")
    ax.set_title(
        f"Universal Coverage vs. Out-of-Pocket Reality: Households Still Pay {oop_val:.1f}%",
        loc="left",
        color=PALETTE["phthalo"],
        pad=14,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save_fig(fig, out_dir / "slide6_che_financing.png", dpi)


def plot_slide7_regional_apr(in_dir: Path, out_dir: Path, dpi: int) -> None:
    """Slide 7: Regional Availment-to-Population Ratio (APR) Highlighting Under-Utilization."""
    csv_path = in_dir / "slide7_regional_apr.csv"
    if not csv_path.exists():
        print(f"[SKIP] Missing {csv_path.name}")
        return

    df = pd.read_csv(csv_path)
    apr_col = "aics_apr" if "aics_apr" in df.columns else "philhealth_apr"
    if apr_col not in df.columns:
        print(f"[SKIP] No *_apr column found in {csv_path.name}")
        return

    df = df.dropna(subset=[apr_col]).sort_values(apr_col, ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 7.0))

    colors = []
    for _, r in df.iterrows():
        if r.get("is_calabarzon", False):
            colors.append(PALETTE["mustard"])
        elif r[apr_col] < 1.0:
            colors.append(PALETTE["coral"])
        else:
            colors.append(PALETTE["phthalo"])

    bars = ax.barh(df["region_label"], df[apr_col], color=colors, height=0.6)
    ax.axvline(1.0, color=PALETTE["deep_space"], linestyle="--", linewidth=1.4, label="Population Parity (APR = 1.0)")

    for bar in bars:
        w = bar.get_width()
        # Keep labels clear of the vertical dashed line at x = 1.0
        x_pos = w + 0.035 if w >= 0.98 else w + 0.02
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}x",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=PALETTE["text_dark"],
            bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.8),
        )

    for tick_label, is_cal in zip(ax.get_yticklabels(), df.get("is_calabarzon", [False] * len(df))):
        if is_cal:
            tick_label.set_fontweight("bold")
            tick_label.set_color(PALETTE["phthalo"])

    ax.set_xlim(0, max(df[apr_col].max() * 1.18, 1.4))
    ax.set_xlabel("Availment-to-Population Ratio (Share of Program Avails ÷ Share of Population)")
    ax.set_title(
        "High-Population Regions Record Lower Aid Availment Than Population Predicts",
        loc="left",
        color=PALETTE["phthalo"],
        pad=14,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=PALETTE["light_gray"])

    _save_fig(fig, out_dir / "slide7_regional_apr.png", dpi)


def plot_slide8_9_accreditation_and_types(in_dir: Path, out_dir: Path, dpi: int) -> None:
    """Slide 8–9: Two-Panel Chart of PhilHealth 2026 LGU Accreditation & Facility Type Mix."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.4))

    lgu_df = pd.DataFrame(
        {
            "package": [
                "Specialized Packages\n(Z-Benefits / Dialysis / Cancer)",
                "Maternity Care\nPackage (MCP)",
                "TB-DOTS\nCenters",
                "Outpatient Clinics\n(YAKAP / Konsulta)",
            ],
            "pct_lgus": [52.2, 74.2, 74.6, 96.0],
            "lgu_count": [857, 1219, 1225, 1576],
        }
    )

    bar_colors = [PALETTE["coral"], PALETTE["deep_space"], PALETTE["deep_space"], PALETTE["phthalo"]]
    bars = ax1.barh(lgu_df["package"], lgu_df["pct_lgus"], color=bar_colors, height=0.52)
    for bar, cnt in zip(bars, lgu_df["lgu_count"]):
        w = bar.get_width()
        ax1.text(
            w + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.0f}% ({cnt:,}/1,642)",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=PALETTE["text_dark"],
        )

    ax1.set_xlim(0, 122)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_xlabel("Share of 1,642 Philippine LGUs (%)")
    ax1.set_title("A. PhilHealth 2026 LGU Accreditation Gaps", loc="left", color=PALETTE["phthalo"], fontsize=12.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    hs_path = in_dir / "slide10_national_healthsites_clean.csv"
    if hs_path.exists():
        hs = pd.read_csv(hs_path)
        counts = hs["facility_category"].value_counts().sort_values(ascending=True)
    else:
        counts = pd.Series(
            {"Hospital": 353, "Other": 604, "Dental": 1729, "Clinic / Health Center": 3008, "Pharmacy": 6465}
        )

    bars2 = ax2.barh(counts.index, counts.values, color=PALETTE["moonstone"], height=0.52)
    for bar in bars2:
        w = bar.get_width()
        ax2.text(
            w + max(counts.values) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{int(w):,}",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=PALETTE["text_dark"],
        )

    ax2.set_xlim(0, max(counts.values) * 1.22)
    ax2.set_xlabel("Mapped Health Facilities Count")
    ax2.set_title("B. National Facility Mix (Pharmacies & Clinics Dominate)", loc="left", color=PALETTE["phthalo"], fontsize=12.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Accreditation Fragmentation: Local Clinics & Pharmacies Outnumber Specialized Benefit Providers",
        x=0.02,
        ha="left",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["phthalo"],
        y=1.02,
    )
    _save_fig(fig, out_dir / "slide8_9_accreditation_and_facility_types.png", dpi)


def plot_slide10_spatial_distribution(in_dir: Path, out_dir: Path, dpi: int) -> None:
    """Slide 10: Nationwide Geospatial Density (Hexbin) + Hospital Overlay."""
    csv_path = in_dir / "slide10_national_healthsites_clean.csv"
    if not csv_path.exists():
        print(f"[SKIP] Missing {csv_path.name}")
        return

    df = pd.read_csv(csv_path).dropna(subset=["lat", "lon"])
    hospitals = df[df["facility_category"] == "Hospital"]

    fig, ax = plt.subplots(figsize=(8.2, 9.2))

    hb = ax.hexbin(
        df["lon"],
        df["lat"],
        gridsize=45,
        cmap="YlGnBu",
        bins="log",
        mincnt=1,
        alpha=0.85,
        zorder=2,
    )
    cbar = fig.colorbar(hb, ax=ax, shrink=0.65, pad=0.02)
    cbar.set_label("All Mapped Health Facilities (log10 density)")

    if not hospitals.empty:
        ax.scatter(
            hospitals["lon"],
            hospitals["lat"],
            s=12,
            color=PALETTE["coral"],
            alpha=0.75,
            label=f"Hospitals (n = {len(hospitals):,})",
            zorder=3,
        )

    ax.annotate(
        "NCR + CALABARZON Hub\n(Highest concentration;\nBatangas pilot corridor)",
        xy=(121.05, 14.15),
        xytext=(116.6, 16.5),
        fontsize=9.5,
        fontweight="bold",
        color=PALETTE["phthalo"],
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=PALETTE["phthalo"], alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=PALETTE["phthalo"], lw=1.3),
        zorder=5,
    )

    ax.set_xlim(116.2, 127.0)
    ax.set_ylim(4.5, 21.3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(
        "Urban Clustering vs. Rural Sparsity Across Philippine Health Facilities",
        loc="left",
        color=PALETTE["phthalo"],
        pad=14,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=PALETTE["light_gray"])

    _save_fig(fig, out_dir / "slide10_national_spatial_distribution.png", dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300-DPI EDA charts for GABAY slides.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/eda_clean"))
    parser.add_argument("--output-dir", type=Path, default=Path("charts_output"))
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    plot_slide2_3_poverty_vs_isolation(args.input_dir, args.output_dir, args.dpi)
    plot_slide4_5_primary_vs_hospital(args.input_dir, args.output_dir, args.dpi)
    plot_slide6_che_paradox(args.input_dir, args.output_dir, args.dpi)
    plot_slide7_regional_apr(args.input_dir, args.output_dir, args.dpi)
    plot_slide8_9_accreditation_and_types(args.input_dir, args.output_dir, args.dpi)
    plot_slide10_spatial_distribution(args.input_dir, args.output_dir, args.dpi)


if __name__ == "__main__":
    main()
