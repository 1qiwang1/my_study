from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "agxll_phase_timer_only_dynamic_cta_8rank_211_20260825_export"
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
    ("pre", "pre_ns"), ("load", "load_ns"), ("bcast_issue", "bcast_issue_ns"),
    ("recvReduce", "recv_reduce_ns"), ("cast", "cast_ns"),
    ("store_issue", "store_issue_ns"), ("endEpoch", "end_epoch_ns"),
    ("kernel_elapsed", "kernel_elapsed_ns"),
]
MAJOR = [x[0] for x in PHASES[:-1]]


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def stat(values: list[float]) -> dict[str, float]:
    return {"min": min(values), "mean": mean(values), "p50": median(values),
            "p95": pct(values, .95), "max": max(values)}


def write_csv(name: str, rows: list[dict]) -> None:
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def parse(text: str) -> list[dict]:
    return [{k: int(v) for k, v in zip(FIELDS, m.groups())} for m in TRACE_RE.finditer(text)]


def structurally_valid(row: dict, nbytes: int, rank: int) -> bool:
    """Reject byte-interleaved device-printf rows before using merged-log supplements."""
    return (row["rank"] == rank and row["block"] == 0 and row["nbytes"] == nbytes
            and row["in_place"] in (0, 1) and 0 <= row["thread"] < 512
            and row["thread"] % 32 == 0 and 0 < row["active_epochs"] <= row["total_epochs"]
            and row["poll_calls"] == row["active_epochs"]
            and row["bcast_fence_ns"] == 0 and row["store_fence_ns"] == 0
            and row["poll_aborted"] == 0)


all_rows: list[dict] = []
rank0_text: dict[str, str] = {}
cta_info: dict[str, dict] = {}
integrity: list[dict] = []

for size, nbytes in SIZES.items():
    combined_text = (PER_RANK / size / "mpirun.log").read_text(encoding="utf-8", errors="replace")
    combined = parse(combined_text)
    for rank in range(8):
        path = PER_RANK / size / "out" / "1" / f"rank.{rank}" / "stdout"
        text = path.read_text(encoding="utf-8", errors="replace")
        direct = parse(text)
        union = {}
        for row in direct:
            if not structurally_valid(row, nbytes, rank):
                raise RuntimeError(f"{size} rank {rank}: invalid row in per-rank stdout")
            union[tuple(row[x] for x in FIELDS)] = row
        group_counts = defaultdict(int)
        for row in union.values():
            group_counts[(row["thread"], row["in_place"])] += 1
        rejected_combined = 0
        for row in [r for r in combined if r["rank"] == rank]:
            if not structurally_valid(row, nbytes, rank):
                rejected_combined += 1
                continue
            key = (row["thread"], row["in_place"])
            expected = 12 if row["in_place"] else 17
            identity = tuple(row[x] for x in FIELDS)
            if identity not in union and group_counts[key] < expected:
                union[identity] = row
                group_counts[key] += 1
        rows = list(union.values())
        for row in rows:
            row["size"] = size
            row["mode"] = "IP" if row["in_place"] else "OOP"
        if any(r["bcast_fence_ns"] or r["store_fence_ns"] for r in rows):
            raise RuntimeError(f"{size} rank {rank}: fence column is nonzero")
        integrity.append({"size": size, "rank": rank, "direct_records": len(direct),
                          "union_records": len(rows), "supplemented": len(rows) - len(direct),
                          "rejected_combined": rejected_combined})
        all_rows.extend(rows)
        if rank == 0:
            rank0_text[size] = text

    evidence = re.findall(
        rf"AllReduce \[Symmetric\]:\s+{nbytes} Bytes -> Kernel (\S+) nchannels (\d+) nthreads (\d+) nWorks (\d+)",
        combined_text,
    )
    if not evidence or any(e != evidence[0] for e in evidence):
        raise RuntimeError(f"{size}: missing or inconsistent runtime kernel evidence")
    kernel, channels, nthreads, nworks = evidence[0]
    if kernel != "AllReduce_AGxLL_R":
        raise RuntimeError(f"{size}: wrong kernel {kernel}")
    cta_info[size] = {"size": size, "bytes": nbytes, "kernel": kernel,
                      "ctas": int(channels), "threads_per_cta": int(nthreads),
                      "nworks": int(nworks), "evidence_count": len(evidence)}

groups: dict[tuple, list[dict]] = defaultdict(list)
for row in all_rows:
    groups[(row["size"], row["rank"], row["thread"], row["mode"])].append(row)

measured: list[dict] = []
for key, rows in groups.items():
    rows.sort(key=lambda r: r["kernel_begin"])
    mode = key[-1]
    expected = 17 if mode == "OOP" else 12
    if len(rows) != expected:
        raise RuntimeError(f"{key}: expected {expected}, got {len(rows)}")
    selected = rows[6:16] if mode == "OOP" else rows[1:11]
    for iteration, source in enumerate(selected):
        row = dict(source)
        row["iteration"] = iteration
        measured.append(row)

write_csv("trace_integrity.csv", integrity)
write_csv("cta_runtime_evidence.csv", list(cta_info.values()))
record_fields = ["size", "mode", "rank", "thread", "iteration"] + FIELDS[3:]
write_csv("measured_phase_records.csv",
          [{k: r[k] for k in record_fields} for r in measured])

iteration_max: list[dict] = []
for size in SIZES:
    for mode in ("OOP", "IP"):
        for iteration in range(10):
            rows = [r for r in measured if r["size"] == size and r["mode"] == mode
                    and r["iteration"] == iteration]
            out = {"size": size, "mode": mode, "iteration": iteration, "samples": len(rows)}
            for phase, field in PHASES:
                out[phase + "_max_us"] = max(r[field] for r in rows) / 1000
            iteration_max.append(out)
write_csv("iteration_block0_sampled_max.csv", iteration_max)

summary: list[dict] = []
for size in SIZES:
    for mode in ("OOP", "IP"):
        rows = [r for r in iteration_max if r["size"] == size and r["mode"] == mode]
        for phase, _ in PHASES:
            s = stat([r[phase + "_max_us"] for r in rows])
            summary.append({"size": size, "mode": mode, "phase": phase, "iterations": 10,
                            **{k + "_us": v for k, v in s.items()}})
write_csv("block0_sampled_critical_phase_summary.csv", summary)
at = {(r["size"], r["mode"], r["phase"]): r for r in summary}

epoch_rows: list[dict] = []
poll_rows: list[dict] = []
for size in SIZES:
    for mode in ("OOP", "IP"):
        rows = [r for r in measured if r["size"] == size and r["mode"] == mode]
        active_epochs = sorted(set(r["active_epochs"] for r in rows))
        total_epochs = sorted(set(r["total_epochs"] for r in rows))
        threads = sorted(set(r["thread"] for r in rows))
        epoch_rows.append({"size": size, "mode": mode, "ctas": cta_info[size]["ctas"],
                           "sampled_warps_block0": len(threads),
                           "active_epochs_min": min(active_epochs), "active_epochs_max": max(active_epochs),
                           "total_epochs_min": min(total_epochs), "total_epochs_max": max(total_epochs)})
        rounds = [r["poll_rounds_total"] / r["active_epochs"] for r in rows]
        s = stat(rounds)
        poll_rows.append({"size": size, "mode": mode, "samples": len(rows),
                          **{"rounds_per_epoch_" + k: v for k, v in s.items()},
                          "wrap": sum(r["poll_wrap_events"] for r in rows),
                          "aborted": sum(r["poll_aborted"] for r in rows)})
write_csv("block0_epoch_summary.csv", epoch_rows)
write_csv("polling_summary.csv", poll_rows)
epoch_at = {(r["size"], r["mode"]): r for r in epoch_rows}
poll_at = {(r["size"], r["mode"]): r for r in poll_rows}

benchmarks: list[dict] = []
for size, nbytes in SIZES.items():
    text = TRACE_RE.sub(" ", rank0_text[size])
    text = re.sub(r"h20node3[^\r\n]*NCCL INFO[^\r\n]*(?:\r?\n|$)", " ", text)
    count = nbytes // 4
    m = re.search(rf"(?<!\d){nbytes}\s+{count}\s+float\s+sum\s+-1\s+"
                  r"([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+(\d+)\s+"
                  r"([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+(\d+)", text)
    if not m:
        raise RuntimeError(f"{size}: nccl-tests result row not found")
    v = m.groups()
    benchmarks.append({"size": size, "bytes": nbytes,
                       "oop_time_us": float(v[0]), "oop_busbw_GBs": float(v[2]), "oop_wrong": int(v[3]),
                       "ip_time_us": float(v[4]), "ip_busbw_GBs": float(v[6]), "ip_wrong": int(v[7])})
write_csv("benchmark_summary.csv", benchmarks)

config = (DATA / "run_config.txt").read_text(encoding="utf-8", errors="replace")
lib_hash = re.search(r"^([0-9a-f]{64})\s+.*libnccl", config, re.M).group(1)
lines = [
    "# 211 AGxLL_R 动态 CTA 分阶段计时报告", "",
    "## 配置与口径", "", "```text",
    "host/container: 172.31.128.211 / weicheng_sccl_test",
    "GPU/ranks: 8 x NVIDIA H20 / 8 ranks / 1 GPU per rank",
    "AllReduce: float32 sum; D0 -R 2; NVLS=0",
    "kernel: NCCL_SYM_KERNEL=AllReduce_AGxLL_R",
    "CTA: NCCL_SYM_CTAS unset; no -V; runtime nchannels is reported below",
    "warmup=5; measured=10; min=max per size; validation enabled",
    "instrumentation: %globaltimer timer-only; no __threadfence_system()",
    f"libnccl sha256: {lib_hash}", "```", "",
    "阶段统计口径：严格剔除 warmup、BenchTime pre-run 与 validation；每个 measured iteration 先在 8 rank 的 block0 采样 warp leader 中取最大值，再对 10 个最大值取 P50/P95。因此这是 `block0 sampled-critical`，不是所有 CTA 的全局阶段 barrier 时间。`bcast_issue`/`store_issue` 是函数或 store 发射路径返回时间，无 fence 时不代表远端可见或写入最终落地；未到达的数据等待主要转移到后续 `recvReduce` polling。", "",
    "## 实际 CTA 与 block0 工作量", "",
    "| Size | Runtime CTA/rank (`nchannels`) | Threads/CTA | block0 sampled warps | block0 active epochs | total epochs field |",
    "|---|---:|---:|---:|---:|---:|",
]
for size in SIZES:
    e = epoch_at[(size, "OOP")]
    ae = str(e["active_epochs_min"]) if e["active_epochs_min"] == e["active_epochs_max"] else f"{e['active_epochs_min']}–{e['active_epochs_max']}"
    te = str(e["total_epochs_min"]) if e["total_epochs_min"] == e["total_epochs_max"] else f"{e['total_epochs_min']}–{e['total_epochs_max']}"
    lines.append(f"| {size} | {cta_info[size]['ctas']} | {cta_info[size]['threads_per_cta']} | {e['sampled_warps_block0']} | {ae} | {te} |")

for size in SIZES:
    lines += ["", f"## {size} 各阶段耗时", "",
              "| Stage | OOP P50 us | OOP P95 us | IP P50 us | IP P95 us |",
              "|---|---:|---:|---:|---:|"]
    for phase in MAJOR + ["kernel_elapsed"]:
        a, b = at[(size, "OOP", phase)], at[(size, "IP", phase)]
        lines.append(f"| {phase} | {a['p50_us']:.3f} | {a['p95_us']:.3f} | {b['p50_us']:.3f} | {b['p95_us']:.3f} |")

lines += ["", "## 跨数据量 P50 比较", ""]
for mode in ("OOP", "IP"):
    lines += [f"### {mode}", "",
              "| Size | CTA | block0 epochs | pre | load | bcast issue | recvReduce | cast | store issue | endEpoch | kernel elapsed |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for size in SIZES:
        e = epoch_at[(size, mode)]
        ep = str(e["active_epochs_max"])
        vals = [at[(size, mode, p)]["p50_us"] for p in MAJOR + ["kernel_elapsed"]]
        lines.append(f"| {size} | {cta_info[size]['ctas']} | {ep} | " + " | ".join(f"{x:.3f}" for x in vals) + " |")
    lines.append("")

lines += ["## 趋势结论（结合动态 CTA 与 GPU 执行）", "",
          "- 基本不随消息量增长的是 `pre`：OOP P50 始终在 0.800–0.864 us。原因是它在 epoch 循环外，每次 kernel/block0 只做一次初始化。",
          "- 4KB、8KB、16KB 的 block0 都只有 1 个 epoch，但活跃线程约从 128、256 增到约 342（采样 warp 数 4、8、12）。因此 `bcast_issue` 的 0.384→0.640→1.024 us、`endEpoch` 的 0.576→0.688→0.912 us 不是 epoch 数增加导致，而更符合更多并发线程对 peer store 路径、LSU/store queue、互连注入及 CTA 协作收尾造成的压力。",
          "- 32KB 使用 7 CTA，block0 跨 1–2 个 epoch；`load/cast/store_issue` 相比 16KB 约翻倍，符合部分线程执行第二个 epoch。`endEpoch` 增到 3.360 us，说明第二轮协议推进与 CTA 内收尾的累计成本明显。",
          "- `recvReduce` 不严格单调：OOP P50 从 8B/4KB/8KB/16KB 的 1.824/3.472/4.432/7.728 us 到 32KB 回落为 6.512 us，但 32KB P95 高达 60.931 us。它由对端 store 到达顺序、NVLink/NVSwitch 路径、L2 一致性可见性和 warp 调度共同决定，polling 使尾部抖动远大于纯算术阶段。",
          "- 64MB 时 CTA 数不再增加（仍为 7），block0 变成约 2341 个 epoch，所以循环内阶段按累计工作显著增长：OOP `load` 57.968 us、`bcast_issue` 3095.952 us、`recvReduce` 4036.272 us、`endEpoch` 1163.968 us；`pre` 仍约 0.864 us。按数量级看，稳态主要花在 peer store 发射/背压、接收轮询等待和 epoch 协议推进，而非 load/cast/store 最终写。",
          "- 各阶段 P50 是分别对阶段最大值统计的，最大值可能来自不同 rank/warp；不能把表内 P50 简单相加当 kernel 时间。`kernel_elapsed` 是同一条 trace 自 kernel 起点到 printf 前的整体区间。", ""]

lines += ["## recvReduce polling", "",
          "| Size | Mode | rounds/epoch P50 | rounds/epoch P95 | wrap | aborted |",
          "|---|---|---:|---:|---:|---:|"]
for size in SIZES:
    for mode in ("OOP", "IP"):
        r = poll_at[(size, mode)]
        lines.append(f"| {size} | {mode} | {r['rounds_per_epoch_p50']:.3f} | {r['rounds_per_epoch_p95']:.3f} | {r['wrap']} | {r['aborted']} |")

lines += ["", "## nccl-tests 外层结果（含 device printf 干扰）", "",
          "| Size | OOP time us | OOP busbw GB/s | IP time us | IP busbw GB/s | wrong |",
          "|---|---:|---:|---:|---:|---:|"]
for r in benchmarks:
    lines.append(f"| {r['size']} | {r['oop_time_us']:.3f} | {r['oop_busbw_GBs']:.6f} | {r['ip_time_us']:.3f} | {r['ip_busbw_GBs']:.6f} | {r['oop_wrong'] + r['ip_wrong']} |")

lines += ["", "## 数据解释", "",
          "- `pre` 每次 kernel 只执行一次，理论上不随 epoch 线性增长；它主要反映参数、rank/peer 指针、epoch 初值等前置准备。",
          "- `load`、`bcast_issue`、`recvReduce`、`cast`、`store_issue`、`endEpoch` 都在 epoch 循环内累计，增长首先取决于 block0 实际承担的 epoch 数，而不是消息总字节单独决定。动态 CTA 把消息切给多个 CTA，所以不能再用 `ceil(bytes/4096)` 当作 block0 epoch 数。",
          "- `load` 从全局地址空间读取；请求若命中 L2 就由 L2 返回，否则由 HBM/GMEM 补入 L2 后返回。本实验有 warmup，倾向热缓存，但没有 L2 hit counter，不能把计时直接断言为纯 L2 或纯 HBM。",
          "- `bcast_issue` 是向 peers 对应对称地址发出 store 的路径；无 system fence 后很短且不证明对端已经可见。对端到达差异会体现为本地 `recvReduce` 对本地对称接收槽的轮询等待，因此它通常是最敏感、最易抖动的阶段。",
          "- `endEpoch` 维护 LL epoch/flag 与槽位复用协议；它随 epoch 累计，但单 epoch 工作量较固定，通常比数据等待型 `recvReduce` 更稳定。",
          "- 只打印 block0 是为了控制插桩扰动。其他 CTA 的时间没有被采样，所以这些阶段值不能声称是整个 grid 的 CTA 最大值；外层 nccl-tests 时间覆盖整个 kernel，但被 device printf 显著扰动，不能当无插桩 baseline。",
          "- 完整性检查以每个 rank 的 stdout 为主：六个尺寸均达到预期调用数，无需从合并日志补样。64MB 合并日志因多 rank device printf 字节交错产生 20 条结构非法候选，已按 fence 字段、字段范围和 `poll_calls==active_epochs` 不变量拒绝；详情见 `trace_integrity.csv`。",
          "", "## 证据文件", "",
          "- `cta_runtime_evidence.csv`: 每个尺寸实际 kernel、nchannels/CTA。",
          "- `trace_integrity.csv`: per-rank 原始记录与合并日志补齐审计。",
          "- `measured_phase_records.csv`: 严格选出的 10 次 measured 原始记录。",
          "- `block0_sampled_critical_phase_summary.csv`: 阶段 P50/P95。",
          "- `block0_epoch_summary.csv`: block0 active/total epoch。",
          "- `polling_summary.csv`: polling rounds/epoch。",
          "- `benchmark_summary.csv`: nccl-tests 外层结果。", ""]

(OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
print(f"all_unique_records={len(all_rows)} measured={len(measured)}")
print("ctas=" + ",".join(f"{k}:{v['ctas']}" for k, v in cta_info.items()))
print(OUT / "REPORT.md")
