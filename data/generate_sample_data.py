"""Generate SYNTHETIC L&D records for a fictional school-services company.

Covers one quarter (Jul-Sep 2026): a competency self/manager assessment used for
training-needs analysis, a training calendar, nominations and attendance,
pre/post assessment scores, end-of-session feedback and a 30-day manager check
on whether the skill is being applied on the job.

No real company or employee data. Run:  python data/generate_sample_data.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7
OUT = Path(__file__).resolve().parent / "sample"

FUNCTIONS = {"Sales": 60, "Operations": 45, "Academics": 70, "HR & Admin": 25}
BRANCHES = ["Bengaluru-South", "Bengaluru-North", "Pune", "Hyderabad", "Chennai"]
COMPETENCIES = ["Communication", "Consultative selling", "Team leadership", "Process & SOP adherence",
                "Classroom technology", "Time management"]
# which competencies matter for which function (required proficiency, 1-5)
REQUIRED = {
    "Sales": {"Communication": 4, "Consultative selling": 4, "Time management": 3},
    "Operations": {"Process & SOP adherence": 4, "Communication": 3, "Time management": 4, "Team leadership": 3},
    "Academics": {"Classroom technology": 4, "Communication": 4, "Time management": 3},
    "HR & Admin": {"Process & SOP adherence": 4, "Communication": 4, "Team leadership": 3},
}
PROGRAMMES = [
    # id, title, domain, competency, mode, hours, target functions, true effect on score (pts of 100)
    ("P01", "Handling parent conversations in admissions", "Sales", "Consultative selling", "Classroom", 3, ["Sales"], 14),
    ("P02", "Business communication essentials", "Behavioural", "Communication", "Blended", 4, ["Sales", "Operations", "HR & Admin", "Academics"], 9),
    ("P03", "First-time team leads", "Leadership", "Team leadership", "Classroom", 6, ["Operations", "HR & Admin"], 11),
    ("P04", "School operations SOPs", "Operations", "Process & SOP adherence", "Virtual", 2, ["Operations", "HR & Admin"], 6),
    ("P05", "Using the smart-class platform", "Academics", "Classroom technology", "Virtual", 2, ["Academics"], 16),
    ("P06", "Planning your week", "Behavioural", "Time management", "Virtual", 1.5, ["Sales", "Operations", "Academics"], 3),
]
TRAINERS = ["T-Anand", "T-Divya", "T-Farah", "T-Rohit"]


def main() -> None:
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    # employees
    emp = []
    i = 1
    for fn, n in FUNCTIONS.items():
        for _ in range(n):
            emp.append((f"E{i:04d}", fn, rng.choice(BRANCHES), int(rng.integers(0, 9))))
            i += 1
    employees = pd.DataFrame(emp, columns=["employee_id", "function", "branch", "tenure_years"])

    # competency assessment (manager rating 1-5) -> input to training-needs analysis
    rows = []
    for e in employees.itertuples():
        for comp, req in REQUIRED[e.function].items():
            base = {"Consultative selling": 2.7, "Classroom technology": 2.6, "Process & SOP adherence": 3.3,
                    "Communication": 3.2, "Team leadership": 2.9, "Time management": 3.4}[comp]
            rating = int(np.clip(np.round(rng.normal(base + 0.08 * e.tenure_years, 0.8)), 1, 5))
            rows.append((e.employee_id, comp, req, rating))
    pd.DataFrame(rows, columns=["employee_id", "competency", "required_level", "current_level"]) \
        .to_csv(OUT / "competency_assessment.csv", index=False)

    # training calendar: 2-4 batches per programme, plus one deliberate trainer clash
    sessions = []
    s = 1
    days = pd.bdate_range("2026-07-06", "2026-09-25")
    for pid, title, domain, comp, mode, hrs, fns, eff in PROGRAMMES:
        for _ in range(int(rng.integers(2, 5))):
            d = days[int(rng.integers(0, len(days)))]
            start = "10:00" if rng.random() < 0.6 else "14:30"
            cap = 25 if mode == "Classroom" else 40
            sessions.append((f"S{s:03d}", pid, d.date().isoformat(), start, hrs, mode, rng.choice(TRAINERS),
                             "Virtual" if mode == "Virtual" else rng.choice(["Room A", "Room B"]), cap))
            s += 1
    cal = pd.DataFrame(sessions, columns=["session_id", "programme_id", "date", "start_time", "duration_h",
                                          "mode", "trainer", "venue", "capacity"])
    clash = cal.iloc[0].copy()
    clash["session_id"], clash["programme_id"] = f"S{s:03d}", "P06"
    clash["mode"], clash["venue"], clash["duration_h"] = "Virtual", "Virtual", 1.5
    cal = pd.concat([cal, clash.to_frame().T], ignore_index=True)  # same trainer, same slot
    cal.to_csv(OUT / "training_calendar.csv", index=False)
    pd.DataFrame(PROGRAMMES, columns=["programme_id", "title", "domain", "competency", "mode", "hours",
                                      "target_functions", "_effect"]).drop(columns="_effect") \
        .assign(target_functions=lambda d: d.target_functions.str.join("; ")) \
        .to_csv(OUT / "programmes.csv", index=False)

    # nominations, attendance, assessments, feedback, 30-day application check
    prog = {p[0]: p for p in PROGRAMMES}
    nom, scores, fb, l3 = [], [], [], []
    for srow in cal.itertuples():
        pid = srow.programme_id
        _, _, _, comp, mode, _, fns, eff = prog[pid]
        pool = employees[employees.function.isin(fns)]
        k = min(len(pool), int(srow.capacity * rng.uniform(0.6, 1.0)))
        for e in pool.sample(k, random_state=int(rng.integers(0, 1e6))).itertuples():
            p_show = {"Classroom": 0.9, "Blended": 0.85, "Virtual": 0.78}[mode] - (0.08 if e.function == "Sales" else 0)
            attended = rng.random() < p_show
            nom.append((srow.session_id, e.employee_id, "Attended" if attended else "No-show"))
            if not attended:
                continue
            pre = float(np.clip(rng.normal(52, 12), 10, 95))
            post = float(np.clip(pre + rng.normal(eff, 8), 0, 100))
            scores.append((srow.session_id, e.employee_id, round(pre), round(post)))
            q = 0.25 * eff / 16
            fb.append((srow.session_id, e.employee_id,
                       int(np.clip(round(rng.normal(3.6 + q * 2, 0.7)), 1, 5)),   # content
                       int(np.clip(round(rng.normal(3.9 + q, 0.6)), 1, 5)),       # trainer
                       int(np.clip(round(rng.normal(3.5 + q * 3, 0.8)), 1, 5)),   # relevance to job
                       int(np.clip(round(rng.normal(7.2 + q * 4, 1.6)), 0, 10))))  # recommend 0-10
            l3.append((srow.session_id, e.employee_id, bool(rng.random() < 0.35 + eff / 40)))
    pd.DataFrame(nom, columns=["session_id", "employee_id", "status"]).to_csv(OUT / "attendance.csv", index=False)
    pd.DataFrame(scores, columns=["session_id", "employee_id", "pre_score", "post_score"]) \
        .to_csv(OUT / "assessments.csv", index=False)
    pd.DataFrame(fb, columns=["session_id", "employee_id", "content", "trainer_rating", "relevance", "recommend_0_10"]) \
        .to_csv(OUT / "feedback.csv", index=False)
    pd.DataFrame(l3, columns=["session_id", "employee_id", "applied_on_job_30d"]) \
        .to_csv(OUT / "manager_check_30d.csv", index=False)
    employees.to_csv(OUT / "employees.csv", index=False)
    print(f"Wrote synthetic L&D data to {OUT}")


if __name__ == "__main__":
    main()
