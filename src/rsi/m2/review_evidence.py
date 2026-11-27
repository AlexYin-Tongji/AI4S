"""Serialize aligned probe conditions and forecasts for the independent reviewer."""

import json
import math
from collections import Counter

from rsi.m2.schemas import PriorProbeDesign


def _packed(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def probe_evidence(probe: PriorProbeDesign | None, predictions: dict[str, list[float]],
                   alias_map: dict[str, str]) -> str:
    if probe is None:
        return "尚无共用数值探针。"
    length = len(probe.rows)
    columns = list(zip(*probe.rows))
    reference = [Counter(column).most_common(1)[0][0] for column in columns]
    series = [predictions.get(hid, []) for hid in alias_map.values()]
    if any(values and len(values) != length for values in series):
        raise ValueError("候选预测与实验条件的行数不一致。")

    # Each row carries its own predictions. A sparse row overrides a common value
    # per column, so repeated controls compress without removing matched pairs.
    dense_rows, sparse_rows = [], []
    for i, (label, row) in enumerate(zip(probe.row_labels, probe.rows)):
        forecasts = [values[i] if values else None for values in series]
        changed = {j + 1: v for j, v in enumerate(row) if v != reference[j] or
                   (v == 0 and math.copysign(1, v) != math.copysign(1, reference[j]))}
        dense_rows.append(_packed([label, row, forecasts]))
        sparse_rows.append(_packed([label, changed, forecasts]))
    dense = "行格式=[情境,全部列值,各候选预测]。\n" + "\n".join(dense_rows)
    sparse = ("行格式=[情境,改变的列号与值,各候选预测]。列号从 1 起，未列出的值取共同参考向量 "
              + _packed(reference) + "。此向量仅用于还原输入。\n" + "\n".join(sparse_rows))
    interpretation = ("逐情境二元概率，事件=" + _packed(probe.binary_outcome_labels[1])
                      if probe.response_mode == "conditional_binary" else "互斥行的分类概率")
    return (f"{interpretation}；共 {length} 行。列={_packed(probe.columns)}；"
            f"预测顺序={_packed(list(alias_map))}。\n" + min((dense, sparse), key=len))
