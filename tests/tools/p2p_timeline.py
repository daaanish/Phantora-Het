"""Per-rank compute/P2P timeline from a replay's events.jsonl.gz (--sim-log debug).

Usage: p2p_timeline.py REPLAY_DIR [--ranks 0,8,24] [--from-s T] [--to-s T] [--gap-ms 20] [--list]

For each chosen rank it prints, inside the time window (seconds from the first event):
  compute busy time (union of this rank's Torch/CUDA events), idle time, and the idle gaps
  longer than --gap-ms; and, with --list, every pipeline P2P flow the rank takes part in
  (source rank -> destination rank, start, duration) merged in time order with those gaps.
P2P flows are the comm:NcclSend rows; the signature carries the sender's rank and the peer.
"""
import argparse, gzip, json, re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("replay_dir", type=Path)
ap.add_argument("--ranks", default="")
ap.add_argument("--from-s", type=float, default=0.0)
ap.add_argument("--to-s", type=float, default=1e18)
ap.add_argument("--gap-ms", type=float, default=20.0)
ap.add_argument("--list", action="store_true")
args = ap.parse_args()

status = json.loads((args.replay_dir / "status.json").read_text())
pid_rank = {v["host"]["pid"]: int(k) for k, v in status["ranks"].items()}
pid_re = re.compile(r"pid: (\d+)")
send_re = re.compile(r"NcclSend \{ count: (\d+), dtype: \w+, peer: (\d+), comm: NcclComm \{ rank: (\d+)")

compute, sends, sigs = {}, [], {}
for line in gzip.open(args.replay_dir / "events.jsonl.gz", "rt"):
    e = json.loads(line)
    if isinstance(e, dict):
        sigs = e["sigs"]
        continue
    if e[3] == "N":
        if e[4] == "comm:NcclSend":
            sends.append(e)
        continue
    m = pid_re.search(e[2])
    if m:
        compute.setdefault(pid_rank[int(m.group(1))], []).append((e[0], e[1]))

t0 = min(min(v)[0] for v in compute.values())
lo, hi = t0 + args.from_s * 1e6, t0 + args.to_s * 1e6
flows = []
for e in sends:
    m = send_re.search(sigs[str(e[6])])
    if m and lo <= e[0] <= hi:
        flows.append((e[0], e[1], int(m.group(3)), int(m.group(2)), int(m.group(1))))
flows.sort()
print(f"ranks {len(compute)}, P2P flows in window {len(flows)}, "
      f"P2P bytes {sum(f[4] for f in flows) / 2**30:.1f} GiB, "
      f"flow time sum {sum(f[1] - f[0] for f in flows) / 1e6:.3f} s")

ranks = [int(r) for r in args.ranks.split(",") if r] or sorted(compute)
for r in ranks:
    iv = sorted(i for i in compute[r] if i[1] >= lo and i[0] <= hi)
    busy, gaps, end = 0, [], None
    for s, t in iv:
        if end is None:
            end = s
        if s > end:
            if (s - end) / 1e3 >= args.gap_ms:
                gaps.append((end, s))
            end = s
        if t > end:
            busy += t - end
            end = t
    span = iv[-1][1] - iv[0][0] if iv else 0
    print(f"rank {r}: span {span / 1e6:.3f} s, compute busy {busy / 1e6:.3f} s, idle {(span - busy) / 1e6:.3f} s, "
          f"gaps >= {args.gap_ms:g} ms: {len(gaps)} totalling {sum(b - a for a, b in gaps) / 1e6:.3f} s")
    if args.list:
        rows = [(a, f"  idle gap {(b - a) / 1e3:9.1f} ms") for a, b in gaps]
        rows += [(s, f"  P2P {src:>2} -> {dst:<2} {(t - s) / 1e3:9.1f} ms  ends {(t - t0) / 1e6:.4f}")
                 for s, t, src, dst, _ in flows if r in (src, dst)]
        for at, text in sorted(rows):
            print(f"{(at - t0) / 1e6:10.4f}{text}")
