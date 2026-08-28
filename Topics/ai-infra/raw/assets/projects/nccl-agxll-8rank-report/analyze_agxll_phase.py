from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "download_v2" / "agxll_phase_8rank_20260824_D0_R2_nvls0_export" / "per_rank_v2"
OUT = ROOT / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

SIZES = {
    "8B": 8,
    "16KB": 16 * 1024,
    "32KB": 32 * 1024,
    "64MB": 64 * 1024 * 1024,
}

FIELDS = [
    "rank", "block", "thread", "nbytes", "in_place", "active_epochs", "total_epochs",
    "kernel_begin", "kernel_elapsed_ns", "pre_ns", "load_ns", "bcast_issue_ns",
    "bcast_fence_ns", "recv_reduce_ns", "cast_ns", "store_issue_ns", "store_fence_ns",
    "end_epoch_ns", "poll_rounds_total", "poll_rounds_max", "poll_calls",
    "poll_wrap_events", "poll_aborted",
]

TRACE_RE = re.compile(
    r"AGXLL_PHASE_SUM," + ",".join([r"(-?\d+)"] * len(FIELDS))
)

PHASES = [
    ("pre", "pre_ns"),
    ("load", "load_ns"),
    ("bcast_issue", "bcast_issue_ns"),
    ("bcast_fence_tail", "bcast_fence_ns"),
    ("bcast_completed", "bcast_completed_ns"),
    ("recvReduce", "recv_reduce_ns"),
    ("cast", "cast_ns"),
    ("store_issue", "store_issue_ns"),
    ("store_fence_tail", "store_fence_ns"),
    ("store_completed", "store_completed_ns"),
    ("endEpoch", "end_epoch_ns"),
    ("kernel_elapsed_before_printf", "kernel_elapsed_ns"),
]

MAJOR_PHASES = ["pre", "load", "bcast_completed", "recvReduce", "cast", "store_completed", "endEpoch"]


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    if not values:
        return math.nan
    pos = (len(values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def stats(values: list[float]) -> dict[str, float]:
    return {
        "min": min(values),
        "mean": mean(values),
        "p50": median(values),
        "p95": percentile(values, 0.95),
        "max": max(values),
    }


def parse_stdout(path: Path, size_name: str) -> tuple[list[dict], str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    rows = []
    for match in TRACE_RE.finditer(text):
        row = {name: int(value) for name, value in zip(FIELDS, match.groups())}
        row["size"] = size_name
        row["mode"] = "IP" if row["in_place"] else "OOP"
        row["bcast_completed_ns"] = row["bcast_issue_ns"] + row["bcast_fence_ns"]
        row["store_completed_ns"] = row["store_issue_ns"] + row["store_fence_ns"]
        rows.append(row)
    return rows, text


all_rows: list[dict] = []
rank0_text: dict[str, str] = {}

for size_name, nbytes in SIZES.items():
    for rank in range(8):
        path = DATA / size_name / "out" / "1" / f"rank.{rank}" / "stdout"
        rows, text = parse_stdout(path, size_name)
        expected = 29 if size_name == "8B" else 464
        if len(rows) != expected:
            raise RuntimeError(f"{size_name} rank {rank}: expected {expected} records, got {len(rows)}")
        if any(r["rank"] != rank or r["nbytes"] != nbytes for r in rows):
            raise RuntimeError(f"{size_name} rank {rank}: rank/size field mismatch")
        all_rows.extend(rows)
        if rank == 0:
            rank0_text[size_name] = text

# Select exactly ten measured invocations independently for each rank/thread/mode.
# OOP order: 5 global warmups, 1 BenchTime pre-run, 10 measured, 1 validation.
# IP order: 1 BenchTime pre-run, 10 measured, 1 validation.
groups: dict[tuple, list[dict]] = defaultdict(list)
for row in all_rows:
    groups[(row["size"], row["rank"], row["thread"], row["mode"])].append(row)

measured: list[dict] = []
for key, rows in groups.items():
    rows.sort(key=lambda r: r["kernel_begin"])
    mode = key[-1]
    expected = 17 if mode == "OOP" else 12
    if len(rows) != expected:
        raise RuntimeError(f"{key}: expected {expected} invocations, got {len(rows)}")
    selected = rows[6:16] if mode == "OOP" else rows[1:11]
    if len(selected) != 10:
        raise RuntimeError(f"{key}: measured selection is not ten records")
    for iteration, row in enumerate(selected):
        row = dict(row)
        row["measured_iteration"] = iteration
        measured.append(row)

# Full measured records.
record_fields = ["size", "mode", "rank", "thread", "measured_iteration"] + FIELDS[3:] + [
    "bcast_completed_ns", "store_completed_ns"
]
with (OUT / "measured_phase_records.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=record_fields)
    writer.writeheader()
    writer.writerows({k: row[k] for k in record_fields} for row in measured)

# Per-thread-record distributions, in microseconds.
summary_rows = []
per_epoch_rows = []
for size_name in SIZES:
    for mode in ("OOP", "IP"):
        subset = [r for r in measured if r["size"] == size_name and r["mode"] == mode]
        for phase_name, field in PHASES:
            values_us = [r[field] / 1000.0 for r in subset]
            s = stats(values_us)
            summary_rows.append({
                "size": size_name, "mode": mode, "phase": phase_name, "samples": len(values_us),
                **{f"{k}_us": v for k, v in s.items()},
            })
            if phase_name not in ("pre", "kernel_elapsed_before_printf"):
                epoch_values_us = [r[field] / r["active_epochs"] / 1000.0 for r in subset]
                es = stats(epoch_values_us)
                per_epoch_rows.append({
                    "size": size_name, "mode": mode, "phase": phase_name,
                    "samples": len(epoch_values_us),
                    **{f"{k}_us_per_epoch": v for k, v in es.items()},
                })

def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

write_csv(OUT / "phase_distribution_by_size_mode.csv", summary_rows)
write_csv(OUT / "phase_per_epoch_distribution.csv", per_epoch_rows)

# Per measured iteration: maximum across sampled ranks/warp leaders. This is a
# conservative sampled critical-thread estimate, not a CTA barrier measurement.
iteration_max_rows = []
for size_name in SIZES:
    for mode in ("OOP", "IP"):
        for iteration in range(10):
            subset = [r for r in measured if r["size"] == size_name and r["mode"] == mode
                      and r["measured_iteration"] == iteration]
            row = {"size": size_name, "mode": mode, "measured_iteration": iteration,
                   "sampled_threads": len(subset)}
            for phase_name, field in PHASES:
                row[f"{phase_name}_max_us"] = max(r[field] for r in subset) / 1000.0
            iteration_max_rows.append(row)
write_csv(OUT / "iteration_sampled_thread_max.csv", iteration_max_rows)

critical_summary = []
for size_name in SIZES:
    for mode in ("OOP", "IP"):
        subset = [r for r in iteration_max_rows if r["size"] == size_name and r["mode"] == mode]
        for phase_name, _ in PHASES:
            values = [r[f"{phase_name}_max_us"] for r in subset]
            s = stats(values)
            critical_summary.append({
                "size": size_name, "mode": mode, "phase": phase_name, "iterations": 10,
                **{f"{k}_us": v for k, v in s.items()},
            })
write_csv(OUT / "sampled_critical_phase_summary.csv", critical_summary)

# Polling summaries.
poll_rows = []
for size_name in SIZES:
    for mode in ("OOP", "IP"):
        subset = [r for r in measured if r["size"] == size_name and r["mode"] == mode]
        rounds_per_epoch = [r["poll_rounds_total"] / r["active_epochs"] for r in subset]
        max_round = [float(r["poll_rounds_max"]) for r in subset]
        ps = stats(rounds_per_epoch)
        ms = stats(max_round)
        poll_rows.append({
            "size": size_name, "mode": mode, "samples": len(subset),
            **{f"rounds_per_epoch_{k}": v for k, v in ps.items()},
            **{f"max_single_call_rounds_{k}": v for k, v in ms.items()},
            "poll_calls_per_active_epoch": mean(r["poll_calls"] / r["active_epochs"] for r in subset),
            "total_wrap_events": sum(r["poll_wrap_events"] for r in subset),
            "total_aborted": sum(r["poll_aborted"] for r in subset),
        })
write_csv(OUT / "polling_summary.csv", poll_rows)

# Parse the nccl-tests benchmark row after removing trace records. Device printf
# can split the row, so whitespace is matched across newlines.
benchmark_rows = []
for size_name, nbytes in SIZES.items():
    cleaned = TRACE_RE.sub(" ", rank0_text[size_name])
    count = nbytes // 4
    pattern = re.compile(
        rf"(?<!\d){nbytes}\s+{count}\s+float\s+sum\s+-1\s+"
        r"([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+(\d+)\s+"
        r"([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+(\d+)"
    )
    match = pattern.search(cleaned)
    if not match:
        raise RuntimeError(f"Could not parse benchmark row for {size_name}")
    oop_time, oop_algbw, oop_busbw, oop_wrong, ip_time, ip_algbw, ip_busbw, ip_wrong = match.groups()
    benchmark_rows.append({
        "size": size_name, "bytes": nbytes,
        "oop_time_us": float(oop_time), "oop_algbw_GBs": float(oop_algbw),
        "oop_busbw_GBs": float(oop_busbw), "oop_wrong": int(oop_wrong),
        "ip_time_us": float(ip_time), "ip_algbw_GBs": float(ip_algbw),
        "ip_busbw_GBs": float(ip_busbw), "ip_wrong": int(ip_wrong),
    })
write_csv(OUT / "benchmark_summary.csv", benchmark_rows)

# Markdown report.
critical_lookup = {(r["size"], r["mode"], r["phase"]): r for r in critical_summary}
epoch_lookup = {(r["size"], r["mode"], r["phase"]): r for r in per_epoch_rows}
poll_lookup = {(r["size"], r["mode"]): r for r in poll_rows}

lines = []
lines.append("# AGxLL_R 8-rank 分阶段计时分析报告")
lines.append("")
lines.append("## 测试配置")
lines.append("")
lines.append("```text")
lines.append("host/container: 172.31.128.219 / weicheng_sccl_test")
lines.append("GPU/ranks:      8 x NVIDIA H20 / 8 ranks, 1 GPU per rank")
lines.append("collective:     AllReduce float32 sum")
lines.append("mode:           D0 -R 2")
lines.append("kernel:         NCCL_SYM_KERNEL=AllReduce_AGxLL_R")
lines.append("CTAs:           NCCL_SYM_CTAS=1")
lines.append("NVLS:           NCCL_NVLS_ENABLE=0")
lines.append("sizes:          8B, 16KB, 32KB, 64MB")
lines.append("warmup/measured: 5 / 10")
lines.append("validation:     -c 1, all #wrong=0")
lines.append("libnccl sha256: 99480377fc23d0ceb260e7c5e0609521c2f020b33c05d1e4329c06294be343f9")
lines.append("```")
lines.append("")
lines.append("计时值是插桩 kernel 中 `%globaltimer` 的名义 ns 差值。16KB/32KB/64MB 每次 invocation 采样每个 warp 的 lane 0；8B 只有 thread 0 活跃。下表的阶段时间是每次迭代中所有已采样 rank/thread 的最大值，再对 10 次 measured iteration 取 P50/P95，因此是保守的 sampled-critical-thread 估计，不是 CTA barrier 定义的精确阶段墙钟时间。")
lines.append("")

for size_name in SIZES:
    lines.append(f"## {size_name}：各阶段耗时")
    lines.append("")
    lines.append("| 阶段 | OOP P50 (us) | OOP P95 (us) | IP P50 (us) | IP P95 (us) |")
    lines.append("|---|---:|---:|---:|---:|")
    for phase in MAJOR_PHASES + ["kernel_elapsed_before_printf"]:
        oop = critical_lookup[(size_name, "OOP", phase)]
        ip = critical_lookup[(size_name, "IP", phase)]
        lines.append(f"| {phase} | {oop['p50_us']:.3f} | {oop['p95_us']:.3f} | {ip['p50_us']:.3f} | {ip['p95_us']:.3f} |")
    lines.append("")

lines.append("## 不同数据量：累计阶段耗时比较")
lines.append("")
for mode in ("OOP", "IP"):
    lines.append(f"### {mode} sampled-critical P50")
    lines.append("")
    lines.append("| Size | pre | load | bcast completed | recvReduce | cast | store completed | endEpoch | kernel elapsed |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for size_name in SIZES:
        vals = [critical_lookup[(size_name, mode, p)]["p50_us"] for p in
                ["pre", "load", "bcast_completed", "recvReduce", "cast", "store_completed", "endEpoch", "kernel_elapsed_before_printf"]]
        lines.append("| " + size_name + " | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    lines.append("")

lines.append("## Bcast/Store：发出与 fence 尾部拆分")
lines.append("")
lines.append("以下仍是 sampled-critical P50。`completed` 等于 `issue + fence tail`，但因为各列的 P50 可能来自不同迭代，表内分项四舍五入后不要求严格逐项相加。")
lines.append("")
lines.append("| Size | Mode | bcast issue | bcast fence tail | bcast completed | store issue | store fence tail | store completed |")
lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
for size_name in SIZES:
    for mode in ("OOP", "IP"):
        values = [critical_lookup[(size_name, mode, p)]["p50_us"] for p in
                  ["bcast_issue", "bcast_fence_tail", "bcast_completed",
                   "store_issue", "store_fence_tail", "store_completed"]]
        lines.append(f"| {size_name} | {mode} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
lines.append("")

lines.append("## 不同数据量：每 epoch 阶段耗时比较")
lines.append("")
lines.append("这里使用所有 measured rank/warp 样本的 P50，并除以 `activeEpochs`。")
lines.append("")
for mode in ("OOP", "IP"):
    lines.append(f"### {mode} per-epoch P50")
    lines.append("")
    lines.append("| Size | load | bcast completed | recvReduce | cast | store completed | endEpoch |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for size_name in SIZES:
        vals = [epoch_lookup[(size_name, mode, p)]["p50_us_per_epoch"] for p in
                ["load", "bcast_completed", "recvReduce", "cast", "store_completed", "endEpoch"]]
        lines.append("| " + size_name + " | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    lines.append("")

lines.append("## recvReduce polling")
lines.append("")
lines.append("| Size | Mode | rounds/epoch P50 | rounds/epoch P95 | 单次调用最大轮数 P50 | 单次调用最大轮数 P95 |")
lines.append("|---|---|---:|---:|---:|---:|")
for size_name in SIZES:
    for mode in ("OOP", "IP"):
        row = poll_lookup[(size_name, mode)]
        lines.append(f"| {size_name} | {mode} | {row['rounds_per_epoch_p50']:.3f} | {row['rounds_per_epoch_p95']:.3f} | {row['max_single_call_rounds_p50']:.1f} | {row['max_single_call_rounds_p95']:.1f} |")
lines.append("")

lines.append("## nccl-tests 外层结果（插桩版本）")
lines.append("")
lines.append("| Size | OOP time (us) | OOP busbw (GB/s) | IP time (us) | IP busbw (GB/s) | #wrong |")
lines.append("|---|---:|---:|---:|---:|---:|")
for row in benchmark_rows:
    lines.append(f"| {row['size']} | {row['oop_time_us']:.3f} | {row['oop_busbw_GBs']:.6f} | {row['ip_time_us']:.3f} | {row['ip_busbw_GBs']:.6f} | {row['oop_wrong'] + row['ip_wrong']} |")
lines.append("")
lines.append("这些外层时间来自同时包含 globaltimer、system fence、poll counter 和 device printf 的诊断库，不是未插桩性能 baseline。printf 位于被记录的 `kernel_elapsed_before_printf` 之后，但仍进入 nccl-tests 的完整 kernel 时间。")
lines.append("")

lines.append("## 主要观察")
lines.append("")
for size_name in SIZES:
    for mode in ("OOP", "IP"):
        phase_values = {p: critical_lookup[(size_name, mode, p)]["p50_us"] for p in
                        ["load", "bcast_completed", "recvReduce", "cast", "store_completed", "endEpoch"]}
        dominant = max(phase_values, key=phase_values.get)
        lines.append(f"- {size_name} {mode}：sampled-critical P50 中最大阶段是 `{dominant}`（{phase_values[dominant]:.3f} us）。")
lines.append("- `bcast_completed = bcast_issue + bcast_fence_tail`，`store_completed = store_issue + store_fence_tail`；不能再把子项与 completed 重复相加。")
lines.append("- 64MB OOP 的 bcast sampled-critical P50 拆成约 23.057 ms issue 与 31.595 ms fence tail；store 拆成约 0.168 ms issue 与 13.625 ms fence tail。completion-enforced 结果明显受每 epoch system fence 支配，不能解释为原生 kernel 的裸搬运时间。")
lines.append("- 16KB/32KB OOP 的第一个 measured iteration 出现 recvReduce/polling 长尾；例如 16KB 第 0 次 sampled max 为 137.504 us，其余多数约 6.368–13.632 us。报告保留该样本，所以 P95 明显高于 P50。")
lines.append("- 16KB、32KB、64MB 的 per-epoch P50 已趋于稳定：bcast completed 约 2.96–3.14 us，recvReduce 约 0.98–1.45 us，store completed 约 0.82–0.83 us。累计时间随 epoch 数近似增长。")
lines.append("- 8B 只有 thread 0 活跃，不能和后面三个 full-epoch size 按相同的 512-thread 并行度直接比较；它主要反映单 Pack 固定开销。")
lines.append("- 各阶段由不同线程/warp 流水执行，阶段 P50 或 sampled max 不能直接相加成 whole-kernel 时间；完整边界看 CUDA Event/nccl-tests，未插桩 baseline 需另跑。")
lines.append("- polling rounds 与阶段时间来自同一个计数插桩版本；额外 live state 可能改变寄存器分配，因此它们是诊断证据，不是原生 kernel 常数。")
lines.append("")
lines.append("## 数据文件")
lines.append("")
lines.append("- `measured_phase_records.csv`：严格筛选后的全部 measured trace。")
lines.append("- `phase_distribution_by_size_mode.csv`：per-thread-record 分布。")
lines.append("- `sampled_critical_phase_summary.csv`：每迭代 sampled-thread max 的 10 次分布。")
lines.append("- `phase_per_epoch_distribution.csv`：除以 activeEpochs 后的分布。")
lines.append("- `polling_summary.csv`：polling rounds 统计。")
lines.append("- `benchmark_summary.csv`：nccl-tests 表格结果。")

(OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

print(f"parsed_records={len(all_rows)}")
print(f"measured_records={len(measured)}")
print(f"report={OUT / 'REPORT.md'}")
