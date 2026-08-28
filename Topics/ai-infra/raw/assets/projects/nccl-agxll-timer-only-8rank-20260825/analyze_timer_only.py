from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "agxll_phase_timer_only_8rank_20260825_D0_R2_nvls0_export"
PER_RANK = DATA / "per_rank"
OUT = ROOT / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

SIZES = {
    "8B": 8,
    "4KB": 4 * 1024,
    "8KB": 8 * 1024,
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
TRACE_RE = re.compile(r"AGXLL_PHASE_SUM," + ",".join([r"(-?\d+)"] * len(FIELDS)))

PHASES = [
    ("pre", "pre_ns"),
    ("load", "load_ns"),
    ("bcast_issue", "bcast_issue_ns"),
    ("recvReduce", "recv_reduce_ns"),
    ("cast", "cast_ns"),
    ("store_issue", "store_issue_ns"),
    ("endEpoch", "end_epoch_ns"),
    ("kernel_elapsed_before_printf", "kernel_elapsed_ns"),
]
MAJOR = [name for name, _ in PHASES[:-1]]


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def stats(values: list[float]) -> dict[str, float]:
    return {
        "min": min(values), "mean": mean(values), "p50": median(values),
        "p95": percentile(values, 0.95), "max": max(values),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


all_rows: list[dict] = []
rank0_text: dict[str, str] = {}
kernel_evidence: dict[str, str] = {}

for size, nbytes in SIZES.items():
    active_sampled_threads = 1 if size == "8B" else 16
    expected_records = active_sampled_threads * 29
    for rank in range(8):
        path = PER_RANK / size / "out" / "1" / f"rank.{rank}" / "stdout"
        text = path.read_text(encoding="utf-8", errors="replace")
        rows = []
        for match in TRACE_RE.finditer(text):
            row = {name: int(value) for name, value in zip(FIELDS, match.groups())}
            row["size"] = size
            row["mode"] = "IP" if row["in_place"] else "OOP"
            rows.append(row)
        if len(rows) != expected_records:
            raise RuntimeError(f"{size} rank {rank}: expected {expected_records} trace records, got {len(rows)}")
        if any(r["rank"] != rank or r["block"] != 0 or r["nbytes"] != nbytes for r in rows):
            raise RuntimeError(f"{size} rank {rank}: rank/block/size mismatch")
        if any(r["bcast_fence_ns"] != 0 or r["store_fence_ns"] != 0 for r in rows):
            raise RuntimeError(f"{size} rank {rank}: fence columns must be zero in timer-only build")
        all_rows.extend(rows)
        if rank == 0:
            rank0_text[size] = text
            evidence = re.search(
                rf"AllReduce \[Symmetric\]:\s+{nbytes} Bytes -> Kernel AllReduce_AGxLL_R nchannels 1 nthreads 512",
                text,
            )
            if not evidence:
                raise RuntimeError(f"{size}: missing AGxLL_R / one-channel runtime evidence")
            kernel_evidence[size] = evidence.group(0)

# OOP = 5 warmups + 1 BenchTime pre-run + 10 measured + 1 validation.
# IP  = 1 BenchTime pre-run + 10 measured + 1 validation.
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
    for iteration, source in enumerate(selected):
        row = dict(source)
        row["measured_iteration"] = iteration
        measured.append(row)

record_fields = ["size", "mode", "rank", "thread", "measured_iteration"] + FIELDS[3:]
with (OUT / "measured_phase_records.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=record_fields)
    writer.writeheader()
    writer.writerows({name: row[name] for name in record_fields} for row in measured)

# Each iteration takes the maximum over sampled rank/warp leaders.
iteration_max = []
for size in SIZES:
    for mode in ("OOP", "IP"):
        for iteration in range(10):
            subset = [r for r in measured if r["size"] == size and r["mode"] == mode
                      and r["measured_iteration"] == iteration]
            row = {"size": size, "mode": mode, "iteration": iteration, "samples": len(subset)}
            for phase, field in PHASES:
                row[f"{phase}_max_us"] = max(r[field] for r in subset) / 1000.0
            iteration_max.append(row)
write_csv(OUT / "iteration_sampled_thread_max.csv", iteration_max)

critical = []
for size in SIZES:
    for mode in ("OOP", "IP"):
        subset = [r for r in iteration_max if r["size"] == size and r["mode"] == mode]
        for phase, _ in PHASES:
            s = stats([r[f"{phase}_max_us"] for r in subset])
            critical.append({"size": size, "mode": mode, "phase": phase, "iterations": 10,
                             **{f"{k}_us": v for k, v in s.items()}})
write_csv(OUT / "sampled_critical_phase_summary.csv", critical)
critical_at = {(r["size"], r["mode"], r["phase"]): r for r in critical}

per_epoch = []
for size in SIZES:
    for mode in ("OOP", "IP"):
        subset = [r for r in measured if r["size"] == size and r["mode"] == mode]
        for phase, field in PHASES:
            if phase in ("pre", "kernel_elapsed_before_printf"):
                continue
            s = stats([r[field] / r["active_epochs"] / 1000.0 for r in subset])
            per_epoch.append({"size": size, "mode": mode, "phase": phase, "samples": len(subset),
                              **{f"{k}_us": v for k, v in s.items()}})
write_csv(OUT / "phase_per_epoch_distribution.csv", per_epoch)
epoch_at = {(r["size"], r["mode"], r["phase"]): r for r in per_epoch}

polling = []
for size in SIZES:
    for mode in ("OOP", "IP"):
        subset = [r for r in measured if r["size"] == size and r["mode"] == mode]
        rounds = [r["poll_rounds_total"] / r["active_epochs"] for r in subset]
        s = stats(rounds)
        polling.append({"size": size, "mode": mode, "samples": len(subset),
                        **{f"rounds_per_epoch_{k}": v for k, v in s.items()},
                        "wrap_events": sum(r["poll_wrap_events"] for r in subset),
                        "aborted": sum(r["poll_aborted"] for r in subset)})
write_csv(OUT / "polling_summary.csv", polling)
poll_at = {(r["size"], r["mode"]): r for r in polling}

benchmarks = []
for size, nbytes in SIZES.items():
    cleaned = TRACE_RE.sub(" ", rank0_text[size])
    # NCCL INFO messages can be injected between the OOP and IP numeric fields
    # of the same nccl-tests table row. Remove whole INFO lines before matching.
    cleaned = re.sub(r"h20node11:[^\r\n]*NCCL INFO[^\r\n]*(?:\r?\n|$)", " ", cleaned)
    count = nbytes // 4
    pattern = re.compile(
        rf"(?<!\d){nbytes}\s+{count}\s+float\s+sum\s+-1\s+"
        r"([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+(\d+)\s+"
        r"([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+(\d+)"
    )
    match = pattern.search(cleaned)
    if not match:
        raise RuntimeError(f"{size}: benchmark row not found")
    v = match.groups()
    benchmarks.append({
        "size": size, "bytes": nbytes,
        "oop_time_us": float(v[0]), "oop_algbw_GBs": float(v[1]), "oop_busbw_GBs": float(v[2]), "oop_wrong": int(v[3]),
        "ip_time_us": float(v[4]), "ip_algbw_GBs": float(v[5]), "ip_busbw_GBs": float(v[6]), "ip_wrong": int(v[7]),
    })
write_csv(OUT / "benchmark_summary.csv", benchmarks)

lib_hash = (DATA / "libnccl.sha256").read_text(encoding="utf-8").split()[0]
lines = [
    "# AGxLL_R timer-only：8-rank 分阶段计时报告", "",
    "## 测试配置", "", "```text",
    "host/container: 172.31.128.219 / weicheng_sccl_test",
    "GPU/ranks:      8 x NVIDIA H20 / 8 ranks, 1 GPU per rank",
    "collective:     AllReduce float32 sum",
    "mode:           D0 -R 2",
    "kernel:         NCCL_SYM_KERNEL=AllReduce_AGxLL_R",
    "CTAs/rank:      NCCL_SYM_CTAS=1; runtime log nchannels=1",
    "NVLS:           NCCL_NVLS_ENABLE=0",
    "sizes:          8B, 4KB, 8KB, 16KB, 32KB, 64MB",
    "warmup/measured: 5 / 10; agg_iters=1; cycles=1",
    "validation:     -c 1, all OOP/IP #wrong=0",
    "instrumentation: timer-only, no __threadfence_system()",
    f"libnccl sha256: {lib_hash}", "```", "",
    "阶段计时来自 `%globaltimer`。`load`、`recvReduce` 使用结果依赖定义完成；`bcast_issue` 和 `store_issue` 只表示对应函数/指令路径返回，不表示远端已经观察数据。每次 measured iteration 先取所有采样 rank/warp-lane0 的最大值，再对严格选出的 10 次迭代取 P50/P95。它是 sampled-critical-thread 估计，不是人为插入 CTA barrier 后的阶段墙钟。", "",
]

for size in SIZES:
    lines += [f"## {size}：各阶段耗时", "",
              "| 阶段 | OOP P50 (us) | OOP P95 (us) | IP P50 (us) | IP P95 (us) |",
              "|---|---:|---:|---:|---:|"]
    for phase in MAJOR + ["kernel_elapsed_before_printf"]:
        oop, ip = critical_at[(size, "OOP", phase)], critical_at[(size, "IP", phase)]
        lines.append(f"| {phase} | {oop['p50_us']:.3f} | {oop['p95_us']:.3f} | {ip['p50_us']:.3f} | {ip['p95_us']:.3f} |")
    lines.append("")

lines += ["## 不同数据量下各阶段比较", ""]
for mode in ("OOP", "IP"):
    lines += [f"### {mode} sampled-critical P50", "",
              "| Size | epochs | pre | load | bcast issue | recvReduce | cast | store issue | endEpoch | kernel elapsed |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for size, nbytes in SIZES.items():
        epochs = math.ceil(nbytes / 4096)
        values = [critical_at[(size, mode, p)]["p50_us"] for p in MAJOR + ["kernel_elapsed_before_printf"]]
        lines.append(f"| {size} | {epochs} | " + " | ".join(f"{x:.3f}" for x in values) + " |")
    lines.append("")

lines += ["## 每 epoch P50 比较", "",
          "这里对每条 measured rank/warp-lane0 记录先除以 `activeEpochs`，再取总体 P50。单位为 us/epoch。", ""]
for mode in ("OOP", "IP"):
    lines += [f"### {mode}", "",
              "| Size | load | bcast issue | recvReduce | cast | store issue | endEpoch |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for size in SIZES:
        values = [epoch_at[(size, mode, p)]["p50_us"] for p in MAJOR if p != "pre"]
        lines.append(f"| {size} | " + " | ".join(f"{x:.4f}" for x in values) + " |")
    lines.append("")

lines += ["## recvReduce polling", "",
          "| Size | Mode | rounds/epoch P50 | rounds/epoch P95 | wrap | aborted |",
          "|---|---|---:|---:|---:|---:|"]
for size in SIZES:
    for mode in ("OOP", "IP"):
        r = poll_at[(size, mode)]
        lines.append(f"| {size} | {mode} | {r['rounds_per_epoch_p50']:.3f} | {r['rounds_per_epoch_p95']:.3f} | {r['wrap_events']} | {r['aborted']} |")
lines.append("")

lines += ["## nccl-tests 外层结果", "",
          "| Size | OOP time (us) | OOP busbw (GB/s) | IP time (us) | IP busbw (GB/s) | #wrong |",
          "|---|---:|---:|---:|---:|---:|"]
for r in benchmarks:
    lines.append(f"| {r['size']} | {r['oop_time_us']:.3f} | {r['oop_busbw_GBs']:.6f} | {r['ip_time_us']:.3f} | {r['ip_busbw_GBs']:.6f} | {r['oop_wrong'] + r['ip_wrong']} |")
lines.append("")

lines += ["## 运行路径证据", ""]
for size in SIZES:
    lines.append(f"- {size}: `{kernel_evidence[size]}`")
lines += ["", "## 主要结论", ""]
for size in SIZES:
    for mode in ("OOP", "IP"):
        values = {p: critical_at[(size, mode, p)]["p50_us"] for p in MAJOR if p != "pre"}
        dominant = max(values, key=values.get)
        lines.append(f"- {size} {mode}: sampled-critical P50 最大阶段为 `{dominant}`，{values[dominant]:.3f} us。")
lines += [
    "- 去掉 fence 后，`bcast_issue`/`store_issue` 不再包含 system-scope fence 等待；尚未就绪造成的等待会体现在后续 `recvReduce` polling 中。",
    "- 4KB 是一个完整 epoch；8KB/16KB/32KB 分别是 2/4/8 个 epoch，64MB 是 16384 个 epoch。累计阶段随 epoch 数增长，per-epoch 指标更适合比较稳态成本。",
    "- 8B 只有 warp 0 的 lane 0 活跃，不能按与 4KB 以上相同的 16-warp 采样覆盖直接比较。",
    "- `kernel_elapsed_before_printf` 的时间戳位于 device printf 之前；nccl-tests 外层时间仍包含 printf 开销，因此外层结果不是无插桩性能 baseline。",
    "", "## 数据文件", "",
    "- `measured_phase_records.csv`: 严格筛选的 10 次 measured trace。",
    "- `iteration_sampled_thread_max.csv`: 每次 measured iteration 的 sampled-thread 最大值。",
    "- `sampled_critical_phase_summary.csv`: 上述 10 个最大值的统计。",
    "- `phase_per_epoch_distribution.csv`: per-epoch 分布。",
    "- `polling_summary.csv`: recvReduce polling 统计。",
    "- `benchmark_summary.csv`: nccl-tests 外层结果。", "",
]

(OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
print(f"parsed_records={len(all_rows)}")
print(f"measured_records={len(measured)}")
print(f"report={OUT / 'REPORT.md'}")
