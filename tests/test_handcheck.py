import numpy as np
import pandas as pd
from src import handcheck as hc


def test_kappa_textbook():
    # classic 2x2 example: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> kappa 0.4
    a = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert abs(hc.cohen_kappa(a, b) - 0.4) < 1e-12


def test_perfect_and_binary():
    r = hc.agreement([0, 2, 3, 0], [0, 3, 2, 0])
    assert r["agree"] == 0.5 and r["agree_binary"] == 1.0 and r["kappa_binary"] == 1.0


def test_score_end_to_end(tmp_path):
    key = pd.DataFrame({"id": range(6), "fault": ["f"] * 6, "file": ["x"] * 6,
                        "status": ["normal"] * 3 + ["anomaly"] * 3, "auto_label": [0, 0, 0, 2, 2, 3]})
    sheet = pd.DataFrame({"id": range(6), "your_label": ["0", "0", "2", "2", "?", "3"]})
    sheet.to_csv(tmp_path / "handcheck_omar.csv", index=False)
    p = hc.read_labels(tmp_path / "handcheck_omar.csv")
    scores, dis = hc.score([p], key)
    row = scores.iloc[0]
    assert row["compared"] == "omar vs auto" and row["n"] == 5 and row["undecided"] == 1
    assert abs(row["agree"] - 0.8) < 1e-12
    assert list(dis["id"]) == [2]
