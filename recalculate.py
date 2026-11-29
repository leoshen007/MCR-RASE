"""Recalculate the reported aggregates and paired family from summary counts."""

import argparse
import json
from math import comb, fsum, isclose
from pathlib import Path


def macro_f1(rows, field):
    return fsum(float(r[field])*int(r["Test_N"]) for r in rows) / sum(int(r["Test_N"]) for r in rows)


def mcnemar(b, c):
    n = b + c
    return min(1.0, (2 * sum(comb(n, k) for k in range(min(b, c)+1))) / 2**n)


def verify(close, message):
    if not close:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "summary_json",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "summary_input.json",
        help="path to an authorized summary JSON file",
    )
    file = parser.parse_args().summary_json
    if not file.is_file():
        parser.error(
            "Provide a summary JSON file with the summary_json argument. "
            "The repository does not distribute the study input."
        )
    data = json.loads(file.read_text(encoding="utf-8"))
    for reported in data["expected_ALL"]:
        keys = ("Backbone", "Architecture")
        group = [r for r in data["units"] if all(r[k] == reported[k] for k in keys)]
        verify(len(group) == 8 and sum(int(r["Test_N"]) for r in group) == 2836,
               "Protocol group is incomplete")
        for arm in ("Native", "SRC", "B_SRC"):
            expected = reported[arm+"_ALL"]
            if expected == "NOT_APPLICABLE":
                verify(all(not r[arm+"_Macro_F1"] or r[arm+"_Macro_F1"] == "NOT_APPLICABLE" for r in group),
                       "An inapplicable arm contains a result")
                continue
            value = macro_f1(group, arm+"_Macro_F1")
            verify(isclose(value, float(expected), abs_tol=1e-11, rel_tol=0), "ALL mismatch")
            print(f"{reported['Backbone']:8s} {reported['Architecture']:15s} {arm:6s} {100*value:6.2f}%")

    statistics = data["paired"]
    verify(len(statistics) == 32, "Holm family size changed")
    tests = sorted([(mcnemar(int(r["b"]), int(r["c"])), r["Test_ID"], r) for r in statistics])
    last = 0.0
    significant = []
    for rank, (p, test_id, row) in enumerate(tests):
        adjusted = min(1.0, max(last, (len(tests)-rank)*p))
        verify(isclose(p, float(row["Raw_P"]), abs_tol=2e-13, rel_tol=0), f"McNemar mismatch in {test_id}")
        verify(isclose(adjusted, float(row["p_holm"]), abs_tol=2e-13, rel_tol=0), f"Holm mismatch in {test_id}")
        verify((adjusted < .05) == (row["significant"] == "YES"), f"Decision mismatch in {test_id}")
        if adjusted < .05:
            significant.append(test_id)
        last = adjusted
    print(f"\nHolm m={len(tests)}. Significant comparisons:")
    for test_id in significant:
        print(f"  {test_id}")


if __name__ == "__main__":
    main()
