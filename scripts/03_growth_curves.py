"""Fit OD730 doubling times for UTEX646 and CCMP2560.

Uses the five replicate wells in AtanasGrowthCurve.pzfx. The fit is a
straight line through ln(OD) versus hours, from 22 h through 132 h, which is
the stretch where both strains are still rising and neither has flattened.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "prism_extracted" / "prism_values.csv"
OUT = ROOT / "results" / "growth_od730_doubling_times.csv"

FIT_START_H = 22
FIT_END_H = 132


def main() -> None:
    values = pd.read_csv(SOURCE)
    growth = values[
        (values["source_file"] == "AtanasGrowthCurve.pzfx")
        & (values["table"] == "OD730")
        & (values["column"].str.contains("#"))
    ].copy()
    growth["hours"] = pd.to_numeric(growth["x_value"])
    growth["od"] = pd.to_numeric(growth["value"])
    growth["strain"] = growth["column"].str.replace(r" #.*", "", regex=True).replace(
        {"646": "UTEX646", "2560": "CCMP2560"}
    )

    rows = []
    for (strain, well), group in growth.groupby(["strain", "column"]):
        window = group[(group["hours"] >= FIT_START_H) & (group["hours"] <= FIT_END_H)]
        window = window[window["od"] > 0]
        fit = stats.linregress(window["hours"], window["od"].map(math.log))
        doubling_h = math.log(2) / fit.slope if fit.slope > 0 else math.nan
        rows.append(
            {
                "strain": strain,
                "well": well,
                "n_points": int(len(window)),
                "fit_start_h": FIT_START_H,
                "fit_end_h": FIT_END_H,
                "specific_growth_per_h": fit.slope,
                "doubling_time_h": doubling_h,
                "r_squared": fit.rvalue ** 2,
            }
        )
    result = pd.DataFrame(rows).sort_values(["strain", "well"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT, index=False)
    summary = result.groupby("strain")["doubling_time_h"].agg(["mean", "std", "count"])
    print(result.to_string(index=False))
    print()
    print(summary.to_string())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
