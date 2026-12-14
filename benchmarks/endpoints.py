"""Print paired reductions from the endpoint experiment. No third-party imports."""

import csv
from pathlib import Path


def main():
    groups = {}
    with Path(__file__).with_name("endpoints.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in ("drive", "system", "run"))
            entry = groups.setdefault(key, {})
            if r["method"] in entry:
                raise ValueError(key)
            entry[r["method"]] = r
    print("Reduction in adjacent RMSE at original sweep end (%)")
    print("                                Time to Phase     Motion to Extended")
    for key, items in groups.items():
        if len({x["adjacent"] for x in items.values()}) != 1:
            raise ValueError("Different supports")
        vals = []
        for left, right in [("time", "phase"), ("motion", "extended")]:
            for m in ("rpe_m", "rpe_deg"):
                vals.append(100 * (1 - float(items[right][m]) / float(items[left][m])))
        print("{:16} {:12} {}   {:7.2f} {:7.2f}    {:7.2f} {:7.2f}".format(*key, *vals))


if __name__ == "__main__":
    main()
