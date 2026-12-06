#!/usr/bin/env python3
"""Union the missing-key lists of discovery runs into one key directory for profile_on_pod.sh.

usage: union_keys.py <out-dir> <run-dir>...
Reads <run>/discovery/perfdb.missing/{compute.csv,memcpy.csv,gdn.missing.csv} of every run
that finished discovery (exit 0) and writes the three files with each key once (timing column
0, as discovery writes it) plus union.json: the runs used, the runs skipped and why, and the
key counts. <out-dir> must not exist.
"""
import csv, json, sys
from pathlib import Path

out = Path(sys.argv[1])
runs = [Path(p) for p in sys.argv[2:]]
if out.exists() or not runs:
    sys.exit("usage: union_keys.py <new-out-dir> <run-dir>...")
tables, used, skipped = {}, [], {}
for run in sorted(runs):
    missing = run / "discovery" / "perfdb.missing"
    code = (run / "discovery" / "exit").read_text().strip() if (run / "discovery" / "exit").exists() else None
    if code != "0" or not (missing / "compute.csv").exists():
        skipped[run.name] = f"discovery exit {code}" if code != "0" else "no perfdb.missing/compute.csv"
        continue
    counts = {}
    for name in ("compute.csv", "memcpy.csv", "gdn.missing.csv"):
        path = missing / name
        if not path.exists():
            continue
        with path.open(newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            table = tables.setdefault(name, dict(header=header, rows={}))
            if table["header"] != header:
                sys.exit(f"{path}: header {header} differs from {table['header']}")
            rows = list(reader)
        nkey = 2 if name == "memcpy.csv" else 1
        new = 0
        for row in rows:
            if tuple(row[:nkey]) not in table["rows"]:
                table["rows"][tuple(row[:nkey])] = row
                new += 1
        counts[name] = dict(keys=len(rows), new=new)
    used.append(dict(run=run.name, config=json.loads((run / "config.json").read_text()), keys=counts))
out.mkdir(parents=True)
for name, table in tables.items():
    with (out / name).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(table["header"])
        writer.writerows(table["rows"].values())
summary = dict(totals={name: len(table["rows"]) for name, table in tables.items()}, runs_used=len(used),
               runs_skipped=skipped, runs=used)
(out / "union.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(dict(totals=summary["totals"], runs_used=len(used), runs_skipped=skipped), indent=1))
