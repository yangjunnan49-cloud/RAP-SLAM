"""Recompute the scan-phase comparisons from the published RMSEs."""

from pathlib import Path
import csv

root = Path(__file__).resolve().parent


def rows(name):
    with (root / name).open(newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def main():
    items = {}
    for r in rows("trajectories.csv"):
        key = tuple(r[k] for k in ("route", "system", "run", "epoch"))
        group = items.setdefault(key, {})
        if r["method"] in group:
            raise ValueError(key)
        group[r["method"]] = r
    print("Change in adjacent error relative to matched timing and smoothing")
    print("Positive values indicate lower errors after correction.\n")
    print("Route             System       Run  Epoch   Position    Angle")
    for key, group in sorted(items.items()):
        x = group["split"]
        y = group["raw_pos"]
        if x["adjacent"] != y["adjacent"]:
            raise ValueError("Different supports")
        p, r = (100 * (1 - float(x[m]) / float(y[m])) for m in ("rpe_m", "rpe_deg"))
        print("{:17} {:12} {:4} {:5} {:8.2f}% {:8.2f}%".format(*key, p, r))
    print("\nRMS vector prediction error relative to predicting zero")
    for r in rows("perturbations.csv"):
        ratio = float(r["error"]) / float(r["observed"])
        if abs(ratio - float(r["ratio"])) > 1e-9:
            raise ValueError("Inconsistent error ratio")
        if r["arm"] == "phase":
            print(f"{r['site']:17} {r['axis']:12} {int(r['n']):4d} probes  {ratio:.3f}")


if __name__ == "__main__":
    main()
