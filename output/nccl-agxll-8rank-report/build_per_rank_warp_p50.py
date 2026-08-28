#!/usr/bin/env python3
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "analysis" / "measured_phase_records.csv"
OUTPUT = ROOT / "analysis" / "PER_RANK_WARP_P50.md"

SIZES = ["8B", "16KB", "32KB", "64MB"]
MODES = ["OOP", "IP"]
PHASES = [
    ("pre", "pre_ns"),
    ("load", "load_ns"),
    ("bcast issue", "bcast_issue_ns"),
    ("bcast fence", "bcast_fence_ns"),
    ("bcast completed", "bcast_completed_ns"),
    ("recvReduce", "recv_reduce_ns"),
    ("cast", "cast_ns"),
    ("store issue", "store_issue_ns"),
    ("store fence", "store_fence_ns"),
    ("store completed", "store_completed_ns"),
    ("endEpoch", "end_epoch_ns"),
    ("kernel", "kernel_elapsed_ns"),
]


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return values[lo] * (1 - frac) + values[hi] * frac


groups = defaultdict(list)
with INPUT.open(encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        key = (int(row["rank"]), row["size"], row["mode"], int(row["thread"]) // 32)
        groups[key].append(row)

for key, rows in groups.items():
    if len(rows) != 10:
        raise RuntimeError(f"{key}: expected 10 measured iterations, got {len(rows)}")

lines = [
    "# AGxLL_R 每 rank / warp 的 10 次迭代 P50",
    "",
    "- 数据源：`measured_phase_records.csv`，严格筛选后的 10 次 measured iterations。",
    "- 单位：所有阶段均为 `us`。",
    "- 每个 warp 使用插桩线程 `thread = warp * 32`，即该 warp 的 lane 0。",
    "- 这是 warp-lane0 的累计阶段时间 P50，不是整个 warp 32 个 lane 的平均值或最大值。",
    "- `bcast completed = bcast issue + bcast fence`；`store completed = store issue + store fence`。",
    "- 8B 只有 thread 0 活跃，因此 warp 1..15 标为 `N/A`。",
    "",
]

headers = ["Size", "Mode", "Warp", "Thread"] + [name for name, _ in PHASES]
align = ["---", "---", "---:", "---:"] + ["---:"] * len(PHASES)

for rank in range(8):
    lines.extend([f"## Rank {rank}", "", "| " + " | ".join(headers) + " |", "|" + "|".join(align) + "|"])
    for size in SIZES:
        for mode in MODES:
            for warp in range(16):
                rows = groups.get((rank, size, mode, warp), [])
                if rows:
                    values = []
                    for _, field in PHASES:
                        p50_ns = percentile([int(row[field]) for row in rows], 0.5)
                        values.append(f"{p50_ns / 1000.0:.3f}")
                    thread = str(warp * 32)
                else:
                    values = ["N/A"] * len(PHASES)
                    thread = str(warp * 32)
                lines.append("| " + " | ".join([size, mode, str(warp), thread] + values) + " |")
    lines.append("")

OUTPUT.write_text("\n".join(lines), encoding="utf-8")
print(OUTPUT)
