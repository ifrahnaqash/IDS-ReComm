"""
Is the 3.3x runtime spread on identical CSE LSTM configurations caused by
epoch count, or by node contention?

This matters well beyond CSE-CIC-IDS2018. The efficiency goal G3 and the
ranking tie-break both consume train_time_s. If the node's throughput varies
by 3x for identical work, those timings are noise and every G3 ranking in the
study rests on them -- all eight datasets, not just this one.

The test: within one configuration, the three repeats differ only by seed.
  * If train_time_s varies but train_time_s / epochs_run does NOT, the spread
    is epoch count. Timings are reliable. Nothing to fix.
  * If train_time_s / epochs_run varies too, throughput itself moved. G3 is
    contaminated and needs either re-timing on a quiet node or replacement by
    a hardware-independent cost proxy.

Reads results/runs.jsonl. Trains nothing.

Usage:  python3 timing_reliability.py [path/to/runs.jsonl]
"""
import json, sys, collections, statistics as st

path = sys.argv[1] if len(sys.argv) > 1 else "results/runs.jsonl"
G = collections.defaultdict(list)
for line in open(path):
    try: r = json.loads(line)
    except json.JSONDecodeError: continue
    if r.get("status") != "ok" or r.get("model_type") != "DL": continue
    if not r.get("epochs_run") or not r.get("train_time_s"): continue
    G[(r["dataset"], r["model"], r["feature_set"], r["balancing"])].append(
        (r["repeat"], r["train_time_s"], r["epochs_run"], r.get("n_train"),
         r.get("hostname"), r.get("env_hash")))

def cv(x):
    return st.stdev(x) / st.mean(x) if len(x) > 1 and st.mean(x) else 0.0

rows = []
for k, v in G.items():
    if len(v) < 2: continue
    t   = [a[1] for a in v]
    per = [a[1] / a[2] for a in v]          # seconds per epoch
    rows.append((cv(t), cv(per), k, v))
if not rows:
    sys.exit("No configuration has 2+ completed repeats with epochs_run recorded.")

print(f"{'dataset':18s} {'model':10s} {'fs':7s} {'bal':6s} "
      f"{'n':>2s} {'CV(time)':>9s} {'CV(s/epoch)':>12s} {'ratio':>7s}")
print("-" * 86)
for ct, cp, k, v in sorted(rows, reverse=True)[:25]:
    print(f"{k[0]:18s} {k[1]:10s} {k[2]:7s} {k[3]:6s} {len(v):2d} "
          f"{ct:9.3f} {cp:12.3f} {ct/cp if cp else float('inf'):7.2f}")

allt  = [r[0] for r in rows]
allp  = [r[1] for r in rows]
print("-" * 86)
print(f"median CV across {len(rows)} configurations:   "
      f"wall time {st.median(allt):.3f}   seconds/epoch {st.median(allp):.3f}")

print("\nVERDICT")
mt, mp = st.median(allt), st.median(allp)
if mp < 0.10 and mt > 0.20:
    print("  Epoch count explains the spread. Seconds-per-epoch is stable, so the")
    print("  node delivered consistent throughput. train_time_s is a valid cost")
    print("  measure and G3 is sound. Report epoch counts alongside timings.")
elif mp >= 0.20:
    print("  Throughput itself moved. Identical work took different wall time per")
    print("  epoch, which means train_time_s measures node load as much as model")
    print("  cost. G3 and the ranking tie-break are contaminated STUDY-WIDE.")
    print("  Options: (a) re-time a sample on a reserved node, (b) replace the")
    print("  timing input to G3 with a hardware-independent proxy such as")
    print("  parameter count or seconds-per-epoch-per-row, (c) drop G3.")
else:
    print(f"  Inconclusive: CV(time)={mt:.3f}, CV(s/epoch)={mp:.3f}. Neither")
    print("  explanation dominates. Inspect the per-configuration table above.")

hosts = {a[4] for v in G.values() for a in v}
envs  = {a[5] for v in G.values() for a in v}
print(f"\nhostnames in file: {sorted(h for h in hosts if h)}")
print(f"env_hashes in file: {len(envs)}  "
      f"{'(single environment -- contention, not different hardware)' if len(envs)==1 else '(MIXED -- investigate before trusting any timing)'}")
