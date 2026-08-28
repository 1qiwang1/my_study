import csv
import statistics
from pathlib import Path


path = Path(__file__).resolve().parent / "analysis" / "measured_phase_records.csv"
with path.open(encoding="utf-8", newline="") as f:
    rows = [row for row in csv.DictReader(f) if row["size"] == "4KB"]

for mode in ("OOP", "IP"):
    mode_rows = [row for row in rows if row["mode"] == mode]
    iteration_maxima = []
    print(f"MODE={mode}")
    print("iteration,max_us,rank,warp,thread")
    for iteration in range(10):
        candidates = [row for row in mode_rows if int(row["measured_iteration"]) == iteration]
        maximum = max(candidates, key=lambda row: int(row["end_epoch_ns"]))
        value_us = int(maximum["end_epoch_ns"]) / 1000.0
        iteration_maxima.append(value_us)
        print(f"{iteration},{value_us:.3f},{maximum['rank']},{int(maximum['thread']) // 32},{maximum['thread']}")

    warp_p50 = []
    for rank in range(8):
        for warp in range(16):
            values = [
                int(row["end_epoch_ns"]) / 1000.0
                for row in mode_rows
                if int(row["rank"]) == rank and int(row["thread"]) // 32 == warp
            ]
            warp_p50.append((statistics.median(values), rank, warp))

    print(f"iteration_max_p50_us={statistics.median(iteration_maxima):.3f}")
    print(
        "fixed_warp_p50_min_median_max_us="
        f"{min(x[0] for x in warp_p50):.3f},"
        f"{statistics.median(x[0] for x in warp_p50):.3f},"
        f"{max(x[0] for x in warp_p50):.3f}"
    )
    print("top_fixed_warp_p50=" + ";".join(
        f"rank{rank}/warp{warp}:{value:.3f}us"
        for value, rank, warp in sorted(warp_p50, reverse=True)[:8]
    ))
    print()
