"""Verify the distributed score tables offline with the Python standard library."""

import csv
import hashlib
import io
import math
from pathlib import Path
from statistics import geometric_mean


def validate(files):
    """Check canonical LF text, row counts and reproducible summary statistics."""
    if not __debug__:
        raise RuntimeError("Run Python without optimization")

    def rows(key):
        return list(csv.DictReader(io.StringIO(files[key].decode("utf-8"))))

    def close(x, y):
        assert math.isclose(float(x), float(y), abs_tol=1e-9, rel_tol=1e-9), (x, y)

    manifest = rows("manifest.csv")
    expected = {r["path"] for r in manifest}
    missing = expected - set(files)
    assert not missing, f"Missing files: {sorted(missing)}"
    assert len(expected) == len(manifest), "Duplicate entries in manifest"
    assert sum(int(r["data_rows"] or 0) for r in manifest) == 15479
    for r in manifest:
        b = files[r["path"]]
        assert hashlib.sha256(b).hexdigest() == r["sha256"] and len(b) == int(
            r["bytes"]
        ), f"Content changed: {r['path']}"
        if r["data_rows"]:
            assert len(rows(r["path"])) == int(r["data_rows"]), r["path"]
    scores = rows("contest/metrics.csv")
    x = {(r["site"], r["system"], r["arm"]): r for r in scores}
    assert len(x) == 270
    metrics = ["rpe_m", "rpe_deg", "t10_m", "ate_m", "drift100_pct"]
    relative = [
        "translation_ratio",
        "rotation_ratio",
        "ten_step_ratio",
        "ate_ratio",
        "drift_ratio",
    ]
    # Full-drive comparisons normalize within each estimator before pooling.
    ratios = rows("contest/ratios.csv")
    time = {}
    for r in ratios:
        a, b = [x[r["site"], r["system"], r[which]] for which in ("arm", "base")]
        for m, t in zip(metrics, relative):
            close(r[t], float(a[m]) / float(b[m]))
        vals = [float(r[t]) for t in relative]
        wins = [v < 1 for v in vals[:2]]
        assert list(map(int, [r["win_t"], r["win_r"], r["both"]])) == wins + [all(wins)]
        assert int(r["passed"]) == int(
            all(wins)
            and min(vals[:2]) <= 0.95
            and max(vals) <= 1.02
            and int(r["new"]) == 0
        )
        if r["base"] == "time":
            time[r["site"], r["system"], r["arm"]] = r
    for r in rows("contest/vs_time.csv"):
        cohort = [
            k
            for k in x
            if k[2] == r["arm"]
            and r["site"] in ("all", k[0])
            and r["system"] in ("all", k[1])
        ]
        assert len(cohort) == int(r["n"])
        for metric, name in zip(
            metrics, ["translation", "rotation", "ten_step", "ate", "drift"]
        ):
            close(
                r[name + "_ratio"],
                geometric_mean(
                    float(x[k][metric]) / float(x[k[0], k[1], "time"][metric])
                    for k in cohort
                ),
            )
        for metric in ("win_t", "win_r", "both", "passed", "new", "bad10"):
            assert int(r[metric]) == sum(int(time[k][metric]) for k in cohort)
    # The placement statistic weights sweep pairs equally, regardless of return count.
    placement = {
        (r["site"], r["system"], r["method"]): r for r in rows("cloud/placement.csv")
    }
    for r in rows("cloud/comparisons.csv"):
        a, b = [
            placement[r["site"], r["system"], r[which]] for which in ("base", "method")
        ]
        close(r["gain_pct"], 100 * (1 - float(b["rms_mm"]) / float(a["rms_mm"])))
        assert int(r["below"]) - int(r["above"]) == int(a["over_100mm"]) - int(
            b["over_100mm"]
        )
    blocks = rows("routes/blocks.csv")
    for drive in rows("routes/drives.csv"):
        part = [r for r in blocks if r["site"] == drive["site"]]
        for name in ("n", "points"):
            assert sum(int(r[name]) for r in part) == int(drive[name])
        for name in ("phase_mm", "time_mm"):
            close(
                drive[name],
                math.sqrt(
                    sum(int(r["n"]) * float(r[name]) ** 2 for r in part)
                    / int(drive["n"])
                ),
            )
        assert int(drive["block_win"]) == sum(float(r["gain_pct"]) > 0 for r in part)
    assert sum(int(r["points"]) for r in blocks) == 4337076519
    assert sum(int(r["n"]) for r in blocks) == 26619
    # Pairwise surface and placement statistics have different denominators.
    surfaces = rows("surface/support.csv")
    assert len(surfaces) == 165 and sum(int(r["common"]) for r in surfaces) == 33098
    assert sum(int(r["eligible"]) for r in surfaces) == 35162
    pooled = {}
    for r in rows("surface/pooled.csv"):
        close(r["coverage"], int(r["common"]) / int(r["eligible"]))
        pooled[r["site"], r["clip"], r["engine"], r["arm"]] = r
    for r in rows("surface/gains.csv"):
        assert sum(int(r[k]) for k in ["wins", "ties", "losses"]) == (
            165 if r["site"] == "ALL" else 33 if r["clip"] == "all" else 11
        )
        p, b = [
            pooled[r["site"], r["clip"], r["engine"], a]
            for a in ("Phase", r["baseline"])
        ]
        for k in ("median", "p95"):
            v, w = float(p[k + "_mm"]), float(b[k + "_mm"])
            close(r[k + "_gain_mm"], w - v)
            close(r[k + "_gain_pct"], 100 * (1 - v / w))
    # Compare the primary and early windows with the independent startup grid.
    completed = rows("continuous/completion.csv")
    assert len(completed) == 15 and all(
        r["frames"] == "96" and r["complete"] == "1" for r in completed
    )
    fields = ["t_mm", "r_deg", "t10_mm", "r10_deg"]
    start_rows = rows("start/METRICS.csv")

    def key(r):
        return tuple(r[k] for k in ("start", "site", "clip", "engine", "arm"))

    by_id = {key(r): r for r in start_rows}
    assert len(by_id) == len(start_rows) == 3444
    assert {int(r["start"]) for r in start_rows} == set(range(41))
    assert [r for r in start_rows if r["site"] == "ALL"] == rows("start/PLOT.csv")
    matched = 0
    for r in rows("continuous/metrics.csv") + rows("registration/metrics.csv"):
        if r["engine"] not in ("CT-ICP", "KISS"):
            continue
        v = by_id[key(r)]
        assert all(v[k] == r[k] for k in fields + ["adjacent", "count10", "bad10"])
        matched += 1
    assert matched == 168
    for r in start_rows:
        n = int(r["clips"])
        s = int(r["start"])
        assert int(r["adjacent"]) == n * (95 - s) and int(r["count10"]) == n * (86 - s)
    wins = rows("start/WINS.csv")
    assert (
        len(wins)
        == len({(r["start"], r["scale"], r["engine"], r["arm"]) for r in wins})
        == 246
    )
    for r in wins:
        unit = [
            v
            for v in start_rows
            if v["start"] == r["start"]
            and v["site"] != "ALL"
            and (v["clip"] == "all") == (r["scale"] == "site")
            and v["engine"] == r["engine"]
            and v["arm"] == r["arm"]
        ]
        assert len(unit) == int(r["n"]) == (5 if r["scale"] == "site" else 15)
        flags = []
        for v in unit:
            phase = by_id[v["start"], v["site"], v["clip"], "KISS", "phase"]
            flags.append([float(phase[k]) < float(v[k]) for k in fields])
        assert [sum(c) for c in zip(*flags)] == [int(r[k]) for k in fields]
        assert sum(all(f[:2]) for f in flags) == int(r["both_adjacent"])
        assert sum(all(f) for f in flags) == int(r["all_four"])
    # Check pooling across reset clips by weighting each mean square by pair count.
    pools = 0
    for name in [
        "registration/metrics.csv",
        "continuous/metrics.csv",
        "start/METRICS.csv",
    ]:
        data = rows(name)
        for r in data:
            if r["clip"] != "all":
                continue
            sources = [
                q
                for q in data
                if q["clip"] != "all"
                and r["site"] in ("ALL", q["site"])
                and all(q[k] == r[k] for k in ("arm", "engine", "start"))
            ]
            for m, n in [
                ("t_mm", "adjacent"),
                ("r_deg", "adjacent"),
                ("t10_mm", "count10"),
                ("r10_deg", "count10"),
            ]:
                assert int(r[n]) == sum(int(q[n]) for q in sources)
                close(
                    r[m],
                    math.sqrt(
                        sum(int(q[n]) * float(q[m]) ** 2 for q in sources) / int(r[n])
                    ),
                )
            pools += 1
    return dict(
        file_digests=len(manifest),
        drive_rows=len(x),
        pairwise_ratios=len(ratios),
        route_blocks=len(blocks),
        pooled_rows=pools,
        complete_clips=len(completed),
        starts_matched=matched,
        start_wins=len(wins),
        start_rows=len(start_rows),
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    paths = [f for f in root.rglob("*") if f.suffix in (".csv", ".md", ".py")]
    files = {
        f.relative_to(root).as_posix(): f.read_bytes().replace(b"\r\n", b"\n")
        for f in paths
    }
    result = validate(files)
    print("All checks passed.")
    for name, value in result.items():
        print(f"{name.replace('_', ' '):<22} {value:>6,}")
