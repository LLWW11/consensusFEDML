# -*- coding: utf-8 -*-
"""mhcr.metrics：设计文档 §6 的指标口径。

一律按"逐题先算、再平均"的口径（宏平均），避免大答案集题目主导。
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Sequence


def _macro(values):
    values = [float(v) for v in values]
    return (sum(values) / len(values)) if values else 0.0


def _pct(values, q):
    if not values:
        return None
    ordered = sorted(values)
    index = int(round((len(ordered) - 1) * float(q)))
    return ordered[max(0, min(len(ordered) - 1, index))]


def evaluate(queries, results, deadline=None, ledger=None):
    """queries: 查询表（含 gold 见证）; results: {qid: RunResult}。"""
    delivered_any = 0
    delivered_correct = 0
    complete_sets = 0
    empty_on_time = 0
    false_empty = 0
    recalls = []
    precisions = []
    firsts = []
    completes = []
    failures = Counter()
    answered = 0
    empty = 0
    witness_delivered = 0
    witness_gold = 0

    for query in queries:
        gold = set(tuple(w) for w in
                   [(item["r1"], item["B"], item["r2"]) for item in query["witnesses"]])
        result = results.get(str(query["qid"]))
        if not gold:
            empty += 1
        else:
            answered += 1
            witness_gold += len(gold)
        if result is None:
            failures["result_missing"] += 1
            continue
        got = set(tuple(w) for w in result.witnesses)
        witness_delivered += len(got)

        if result.failure:
            failures[str(result.failure)] += 1

        if gold:
            recall = (float(len(got & gold)) / len(gold)) if gold else 0.0
            recalls.append(recall)
            if got:
                delivered_any += 1
            if got & gold:
                delivered_correct += 1
                precisions.append(float(len(got & gold)) / len(got))
                if result.first_at is not None:
                    firsts.append(result.first_at)
            if got >= gold:
                complete_sets += 1
                if result.complete_at is not None:
                    completes.append(result.complete_at)
        else:
            if not got and result.failure is None:
                empty_on_time += 1
            elif got:
                false_empty += 1

    return {
        "queries": len(queries),
        "answered": answered,
        "empty": empty,
        "any_delivered_rate": (float(delivered_any) / answered) if answered else 0.0,
        "correct_delivery_rate": (float(delivered_correct) / answered) if answered else 0.0,
        "complete_set_rate": (float(complete_sets) / answered) if answered else 0.0,
        "witness_macro_recall": _macro(recalls),
        "witness_macro_precision": _macro(precisions),
        "witness_recall_global": (float(witness_delivered) / witness_gold) if witness_gold else 0.0,
        "on_time_empty_rate": (float(empty_on_time) / empty) if empty else 0.0,
        "false_empty_rate": (float(false_empty) / empty) if empty else 0.0,
        "first_at_p50": _pct(firsts, 0.5),
        "first_at_p90": _pct(firsts, 0.9),
        "complete_at_p50": _pct(completes, 0.5),
        "complete_at_p90": _pct(completes, 0.9),
        "failures": dict(sorted(failures.items())),
        "ledger": ledger if ledger is not None else None,
    }


def evaluate_per_query(rows, deadline=None):
    """按逐题记录算指标（与 evaluate 同口径，但输入是 run_isolated 的输出）。"""
    answered = [r for r in rows if int(r["gold"]) > 0]
    empty = [r for r in rows if int(r["gold"]) == 0]
    delivered_correct = 0
    complete = 0
    recalls = []
    precisions = []
    firsts = []
    completes = []
    bytes_list = []
    msgs = []
    failures = Counter()
    witness_got = 0
    witness_gold = 0
    for row in rows:
        gold_set = None
        got = set(tuple(w) for w in row["witnesses"])
        witness_got += len(got)
        witness_gold += int(row["gold"])
        bytes_list.append(float(row["bytes"]))
        msgs.append(float(row["messages"]))
        if row["failure"]:
            failures[str(row["failure"])] += 1
        if int(row["gold"]) <= 0:
            continue
        gold_set = set(tuple(w) for w in row.get("gold_witnesses") or [])
        hit = got & gold_set
        recall = (float(len(hit)) / float(len(gold_set))) if gold_set else 0.0
        recalls.append(recall)
        if hit:
            delivered_correct += 1
            precisions.append(float(len(hit)) / float(len(got)) if got else 0.0)
            if row["first_at"] is not None:
                firsts.append(row["first_at"])
        if hit >= gold_set:
            complete += 1
            if row["complete_at"] is not None:
                completes.append(row["complete_at"])
    return {
        "queries": len(rows),
        "answered": len(answered),
        "empty": len(empty),
        "any_delivered_rate": (float(delivered_correct) / len(answered)) if answered else 0.0,
        "complete_set_rate": (float(complete) / len(answered)) if answered else 0.0,
        "witness_macro_recall": _macro(recalls),
        "witness_macro_precision": _macro(precisions),
        "witness_recall_global": (float(witness_got) / witness_gold) if witness_gold else 0.0,
        "bytes_mean": _macro(bytes_list),
        "bytes_median": _pct(bytes_list, 0.5),
        "messages_mean": _macro(msgs),
        "first_at_p50": _pct(firsts, 0.5),
        "first_at_p90": _pct(firsts, 0.9),
        "complete_at_p50": _pct(completes, 0.5),
        "complete_at_p90": _pct(completes, 0.9),
        "failures": dict(sorted(failures.items())),
    }


def compare(baseline, variant, key):
    base = baseline.get(key) or 0.0
    other = variant.get(key) or 0.0
    return {"base": base, "variant": other, "delta": other - base}
