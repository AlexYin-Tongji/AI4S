import json

from rsi.m2.review_evidence import probe_evidence
from rsi.m2.schemas import PriorProbeDesign


def test_sparse_review_table_preserves_all_matched_conditions_and_alias_predictions():
    columns = [f"factor_{i}" for i in range(12)]
    rows = [[0.5] * 11 + [0.2 + i / 100000] for i in range(10)]
    labels = [f"核查 {i}" for i in range(len(rows))]
    probe = PriorProbeDesign(columns=columns, rows=rows, row_labels=labels, response_mode="conditional_binary")
    predictions = {"threshold": [1e-9 + i / 100 for i in range(10)], "base": [0.15] * 10}
    evidence = probe_evidence(probe, predictions, {"Candidate_B": "threshold", "Candidate_A": "base"})
    header, encoding, *entries = evidence.splitlines()
    assert '["Candidate_B","Candidate_A"]' in header
    ref = json.loads(encoding.split("参考向量 ")[1].split("。")[0])
    for i, entry in enumerate(entries):
        name, changes, values = json.loads(entry)
        coordinates = list(ref)
        for column, value in changes.items():
            coordinates[int(column) - 1] = value
        assert name == labels[i] and coordinates == rows[i]
        assert values == [predictions["threshold"][i], predictions["base"][i]]
    assert len(entries) == len(rows)
