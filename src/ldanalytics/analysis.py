"""Training-needs analysis, calendar checks and Kirkpatrick-style effectiveness measures."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ---------- 1. Training needs analysis ---------------------------------------------------
def training_needs(assess: pd.DataFrame, employees: pd.DataFrame) -> pd.DataFrame:
    """Gap = required - current level (floored at 0). Priority = share of people with a gap x mean gap."""
    df = assess.merge(employees[["employee_id", "function"]], on="employee_id")
    df["gap"] = (df["required_level"] - df["current_level"]).clip(lower=0)
    out = df.groupby(["function", "competency"]).agg(
        people=("employee_id", "nunique"),
        pct_with_gap=("gap", lambda g: round(100 * (g > 0).mean(), 1)),
        mean_gap=("gap", lambda g: round(g.mean(), 2)),
    ).reset_index()
    out["priority_score"] = (out["pct_with_gap"] / 100 * out["mean_gap"]).round(2)
    out["priority"] = pd.cut(out["priority_score"], [-0.01, 0.3, 0.7, 10], labels=["Low", "Medium", "High"])
    return out.sort_values("priority_score", ascending=False).reset_index(drop=True)


# ---------- 2. Calendar coordination -----------------------------------------------------
def _interval(cal: pd.DataFrame) -> pd.DataFrame:
    c = cal.copy()
    c["start"] = pd.to_datetime(c["date"] + " " + c["start_time"])
    c["end"] = c["start"] + pd.to_timedelta(c["duration_h"].astype(float), unit="h")
    return c


def calendar_clashes(cal: pd.DataFrame) -> pd.DataFrame:
    """Sessions where the same trainer, or the same physical room, is booked twice at overlapping times."""
    c = _interval(cal)
    found = []
    for key in ("trainer", "venue"):
        for _, g in c.groupby(key):
            g = g.sort_values("start")
            rows = g.to_dict("records")
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    a, b = rows[i], rows[j]
                    if b["start"] >= a["end"]:
                        break
                    if key == "venue" and a["venue"] == "Virtual":
                        continue
                    found.append({"type": f"{key} double-booked", "resource": a[key], "date": a["date"],
                                  "session_a": a["session_id"], "session_b": b["session_id"]})
    return pd.DataFrame(found, columns=["type", "resource", "date", "session_a", "session_b"])


def attendance_summary(att: pd.DataFrame, cal: pd.DataFrame, employees: pd.DataFrame, programmes: pd.DataFrame) -> pd.DataFrame:
    df = att.merge(cal[["session_id", "programme_id", "mode"]], on="session_id") \
            .merge(employees[["employee_id", "function"]], on="employee_id")
    out = df.groupby(["programme_id", "mode"]).agg(
        nominated=("employee_id", "size"),
        attended=("status", lambda s: int((s == "Attended").sum())),
    ).reset_index()
    out["attendance_pct"] = (100 * out["attended"] / out["nominated"]).round(1)
    return programmes[["programme_id", "title", "domain"]].merge(out, on="programme_id")


def no_show_by_function(att: pd.DataFrame, employees: pd.DataFrame) -> pd.DataFrame:
    df = att.merge(employees[["employee_id", "function"]], on="employee_id")
    return df.groupby("function")["status"].apply(lambda s: round(100 * (s == "No-show").mean(), 1)) \
             .rename("no_show_pct").reset_index().sort_values("no_show_pct", ascending=False)


# ---------- 3. Effectiveness (Kirkpatrick levels 1-3) -------------------------------------
def normalised_gain(pre: pd.Series, post: pd.Series) -> pd.Series:
    """Hake's normalised gain: share of the possible improvement actually achieved."""
    room = (100 - pre).replace(0, np.nan)
    return (post - pre) / room


def effectiveness(cal, scores, feedback, l3, programmes) -> pd.DataFrame:
    s = scores.merge(cal[["session_id", "programme_id"]], on="session_id")
    rows = []
    for pid, g in s.groupby("programme_id"):
        t = stats.ttest_rel(g["post_score"], g["pre_score"])
        diff = g["post_score"] - g["pre_score"]
        f = feedback.merge(cal[["session_id", "programme_id"]], on="session_id").query("programme_id == @pid")
        rec = f["recommend_0_10"]
        nps = 100 * ((rec >= 9).mean() - (rec <= 6).mean())
        a = l3.merge(cal[["session_id", "programme_id"]], on="session_id").query("programme_id == @pid")
        rows.append({
            "programme_id": pid,
            "learners": len(g),
            "L1_avg_rating_5": round(f[["content", "trainer_rating", "relevance"]].mean(axis=1).mean(), 2),
            "L1_relevance_5": round(f["relevance"].mean(), 2),
            "L1_nps": round(nps, 0),
            "L2_pre_mean": round(g["pre_score"].mean(), 1),
            "L2_post_mean": round(g["post_score"].mean(), 1),
            "L2_norm_gain": round(normalised_gain(g["pre_score"], g["post_score"]).mean(), 2),
            "L2_effect_size_d": round(diff.mean() / diff.std(ddof=1), 2),
            "L2_p_value": float(f"{t.pvalue:.2g}"),
            "L3_applied_pct": round(100 * a["applied_on_job_30d"].mean(), 1),
        })
    out = programmes[["programme_id", "title", "domain"]].merge(pd.DataFrame(rows), on="programme_id")
    out["verdict"] = np.select(
        [(out.L2_p_value < 0.05) & (out.L2_norm_gain >= 0.2) & (out.L3_applied_pct >= 50),
         (out.L2_p_value < 0.05) & (out.L2_norm_gain >= 0.1)],
        ["Keep / scale", "Keep, strengthen on-job follow-up"], "Redesign")
    return out


def trainer_view(cal, feedback) -> pd.DataFrame:
    f = feedback.merge(cal[["session_id", "trainer"]], on="session_id")
    return f.groupby("trainer").agg(sessions=("session_id", "nunique"), responses=("employee_id", "size"),
                                    trainer_rating_5=("trainer_rating", lambda x: round(x.mean(), 2))).reset_index()
