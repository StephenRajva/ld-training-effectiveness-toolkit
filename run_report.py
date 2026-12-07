"""Build the quarterly training report: Excel workbook, charts and a markdown summary."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from ldanalytics import analysis as A  # noqa: E402


def load(data_dir: Path) -> dict[str, pd.DataFrame]:
    names = ["employees", "programmes", "competency_assessment", "training_calendar", "attendance",
             "assessments", "feedback", "manager_check_30d"]
    return {n: pd.read_csv(data_dir / f"{n}.csv") for n in names}


def main(data_dir: Path = ROOT / "data" / "sample", out: Path = ROOT / "reports") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    d = load(data_dir)
    res = {
        "training_needs": A.training_needs(d["competency_assessment"], d["employees"]),
        "calendar_clashes": A.calendar_clashes(d["training_calendar"]),
        "attendance": A.attendance_summary(d["attendance"], d["training_calendar"], d["employees"], d["programmes"]),
        "no_show_by_function": A.no_show_by_function(d["attendance"], d["employees"]),
        "effectiveness": A.effectiveness(d["training_calendar"], d["assessments"], d["feedback"],
                                         d["manager_check_30d"], d["programmes"]),
        "trainers": A.trainer_view(d["training_calendar"], d["feedback"]),
    }

    with pd.ExcelWriter(out / "Training_Report_Q2.xlsx", engine="openpyxl") as xw:
        for name, df in res.items():
            df.astype({c: str for c in df.select_dtypes("category").columns}).to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            ws.freeze_panes = "A2"
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(42, max(len(str(c.value or "")) for c in col) + 2)

    fig = out / "figures"
    fig.mkdir(exist_ok=True)
    e = res["effectiveness"].set_index("title")
    ax = e[["L2_pre_mean", "L2_post_mean"]].rename(columns={"L2_pre_mean": "Pre", "L2_post_mean": "Post"}) \
        .plot.barh(figsize=(7.5, 3.8), color=["#B0BEC5", "#1F4E78"])
    ax.set_title("Assessment score before vs after (synthetic data)"); ax.set_xlabel("mean score /100"); ax.set_ylabel("")
    plt.tight_layout(); plt.savefig(fig / "pre_post_scores.png", dpi=130); plt.close()

    tn = res["training_needs"].head(8)
    ax = tn.assign(label=tn.function + " - " + tn.competency).set_index("label")["priority_score"] \
        .sort_values().plot.barh(figsize=(7.5, 3.8), color="#C0504D")
    ax.set_title("Top training needs (share with gap x mean gap)"); ax.set_ylabel("")
    plt.tight_layout(); plt.savefig(fig / "training_needs.png", dpi=130); plt.close()

    ef, tn_all, att, ns, cl = res["effectiveness"], res["training_needs"], res["attendance"], res["no_show_by_function"], res["calendar_clashes"]
    top = tn_all.iloc[0]
    best = ef.sort_values("L2_norm_gain", ascending=False).iloc[0]
    worst = ef.sort_values("L2_norm_gain").iloc[0]
    lines = [
        "# Quarterly training report (synthetic data, Jul-Sep 2026)", "",
        f"- **Needs:** highest-priority gap is *{top.competency}* in {top.function} "
        f"({top.pct_with_gap}% of {top.people} people below the required level).",
        f"- **Delivery:** {int(att.nominated.sum())} nominations across {len(d['training_calendar'])} sessions; "
        f"overall attendance {100 * att.attended.sum() / att.nominated.sum():.1f}%. "
        f"Highest no-show rate: {ns.iloc[0].function} ({ns.iloc[0].no_show_pct}%).",
        f"- **Calendar check:** {len(cl)} clash(es) found" + (f" - e.g. {cl.iloc[0].type} on {cl.iloc[0].date} "
                                                               f"({cl.iloc[0].session_a} / {cl.iloc[0].session_b})." if len(cl) else "."),
        f"- **Learning (L2):** biggest normalised gain *{best.title}* ({best.L2_norm_gain}); "
        f"smallest *{worst.title}* ({worst.L2_norm_gain}, verdict: {worst.verdict}).",
        "", "## Programme effectiveness", "",
        ef[["title", "learners", "L1_avg_rating_5", "L1_nps", "L2_pre_mean", "L2_post_mean", "L2_norm_gain",
            "L2_p_value", "L3_applied_pct", "verdict"]].to_markdown(index=False),
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return res


if __name__ == "__main__":
    main()
