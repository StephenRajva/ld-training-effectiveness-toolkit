import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from ldanalytics import analysis as A  # noqa: E402


def test_normalised_gain():
    g = A.normalised_gain(pd.Series([50, 80, 100]), pd.Series([75, 90, 100]))
    assert g.iloc[0] == pytest.approx(0.5)
    assert g.iloc[1] == pytest.approx(0.5)
    assert pd.isna(g.iloc[2])  # no room to improve -> undefined, not 0


def test_training_needs_gap_floored_and_ranked():
    emp = pd.DataFrame({"employee_id": ["a", "b"], "function": ["Sales", "Sales"]})
    ass = pd.DataFrame({"employee_id": ["a", "b", "a", "b"],
                        "competency": ["X", "X", "Y", "Y"],
                        "required_level": [4, 4, 3, 3], "current_level": [2, 5, 3, 3]})
    tn = A.training_needs(ass, emp)
    x = tn.set_index("competency").loc["X"]
    assert x.pct_with_gap == 50.0 and x.mean_gap == 1.0  # b's surplus does not cancel a's gap
    assert tn.iloc[0].competency == "X"


def test_trainer_clash_detected_and_virtual_rooms_ignored():
    cal = pd.DataFrame([
        dict(session_id="S1", date="2026-07-01", start_time="10:00", duration_h=3, trainer="T1", venue="Room A"),
        dict(session_id="S2", date="2026-07-01", start_time="12:00", duration_h=1, trainer="T1", venue="Virtual"),
        dict(session_id="S3", date="2026-07-01", start_time="12:00", duration_h=1, trainer="T2", venue="Virtual"),
        dict(session_id="S4", date="2026-07-01", start_time="13:00", duration_h=1, trainer="T3", venue="Room A"),
    ])
    cl = A.calendar_clashes(cal)
    assert list(cl.type) == ["trainer double-booked"]
    assert set(cl.iloc[0][["session_a", "session_b"]]) == {"S1", "S2"}


def test_end_to_end_report(tmp_path):
    import run_report
    res = run_report.main(out=tmp_path)
    assert (tmp_path / "Training_Report_Q2.xlsx").exists()
    ef = res["effectiveness"]
    assert ef.L2_post_mean.gt(ef.L2_pre_mean).all()
    assert len(res["calendar_clashes"]) >= 1  # the generator plants one trainer clash
    assert ef.L1_avg_rating_5.between(1, 5).all()
