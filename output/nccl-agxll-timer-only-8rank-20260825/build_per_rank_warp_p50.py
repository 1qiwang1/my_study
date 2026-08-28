from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "analysis" / "measured_phase_records.csv"
OUTPUT = ROOT / "analysis" / "PER_RANK_WARP_P50.md"

SIZES = ["8B", "4KB", "8KB", "16KB", "32KB", "64MB"]
MODES = ["OOP", "IP"]
PHASES = [
    ("pre", "pre_ns"),
    ("load", "load_ns"),
    ("bcast issue", "bcast_issue_ns"),
    ("recvReduce", "recv_reduce_ns"),
    ("cast", "cast_ns"),
    ("store issue", "store_issue_ns"),
    ("endEpoch", "end_epoch_ns"),
    ("kernel", "kernel_elapsed_ns"),
]


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


with INPUT.open(newline="", encoding="utf-8") as f:
    records = list(csv.DictReader(f))

groups: dict[tuple[str, str, int, int], list[dict[str, str]]] = defaultdict(list)
for row in records:
    rank = int(row["rank"])
    thread = int(row["thread"])
    if thread % 32 != 0:
        raise RuntimeError(f"unexpected non-warp-leader thread: {thread}")
    groups[(row["size"], row["mode"], rank, thread // 32)].append(row)

for key, rows in groups.items():
    if len(rows) != 10:
        raise RuntimeError(f"{key}: expected 10 measured iterations, got {len(rows)}")
    iterations = sorted(int(row["measured_iteration"]) for row in rows)
    if iterations != list(range(10)):
        raise RuntimeError(f"{key}: measured iterations are {iterations}")

header = ["Size", "Mode", "Warp", "Thread"] + [name for name, _ in PHASES]
lines = [
    "# AGxLL_R timer-only：每 Rank / Warp 的 10 次迭代 P50",
    "",
    "- 数据源：`measured_phase_records.csv`。",
    "- 单位：所有时间列均为 `us`。",
    "- 每个 Warp 使用插桩线程 `thread = warp * 32`，即该 Warp 的 lane 0。",
    "- 每个单元格是同一个 `(size, mode, rank, warp-lane0)` 在 10 次 measured iteration 中的 P50。",
    "- `bcast issue`、`store issue` 是 timer-only 函数/指令路径返回时间，不是远端观察完成时间。",
    "- 8B 只有 thread 0 活跃，因此 Warp 1–15 标为 `N/A`。",
    "",
]

numeric_rows = 0
na_rows = 0
for rank in range(8):
    lines += [f"## Rank {rank}", "", "| " + " | ".join(header) + " |",
              "|---|---|---:|---:|" + "---:|" * len(PHASES)]
    for size in SIZES:
        for mode in MODES:
            for warp in range(16):
                thread = warp * 32
                rows = groups.get((size, mode, rank, warp))
                if rows is None:
                    if size != "8B" or warp == 0:
                        raise RuntimeError(f"missing group: {(size, mode, rank, warp)}")
                    values = ["N/A"] * len(PHASES)
                    na_rows += 1
                else:
                    values = [f"{percentile([int(row[field]) / 1000.0 for row in rows], 0.50):.3f}"
                              for _, field in PHASES]
                    numeric_rows += 1
                lines.append(f"| {size} | {mode} | {warp} | {thread} | " + " | ".join(values) + " |")
    lines.append("")

OUTPUT.write_text("\n".join(lines), encoding="utf-8")
print(f"output={OUTPUT}")
print(f"rank_tables=8 data_rows={numeric_rows + na_rows} numeric_rows={numeric_rows} na_rows={na_rows}")
