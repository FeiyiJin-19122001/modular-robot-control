#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TTS 性能基准评估脚本
====================
对比两种 TTS 方案：
  - 在线: text_to_speech_module.OnlineTTSModule (基于 edge-tts，微软云端)
  - 离线: en_ch_TTS.TextToSpeech             (基于 Coqui TTS，本地 Tacotron2)

评估维度（全部可客观测量）：
  1. 合成延迟  synth_time  —— 从请求到返回音频的墙钟时间
  2. 实时率    RTF         —— synth_time / audio_duration，<1 即快于实时
  3. 吞吐量    cps         —— 字符/秒
  4. 资源占用               —— 进程 CPU%、RSS 内存增量、(可选) GPU 显存峰值
  5. 稳定性                 —— 多次重复的耗时标准差 + 成功率
  6. 输出属性               —— 采样率、文件大小、格式
  7. 启动成本  setup_time  —— 初始化/模型加载耗时 (一次性)

音质自然度 (MOS 等) 无法自动评测，需人工打分或训练好的 MOS 预测模型，本脚本不覆盖，
但所有生成的音频都保留在输出目录，便于人工抽查。

用法：
    python tts_benchmark.py                    # 默认 3 次重复
    python tts_benchmark.py --trials 5
    python tts_benchmark.py --quick            # 仅短文本，快速验证
    python tts_benchmark.py --skip-offline     # 只测在线
"""

import argparse
import gc
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

# ---------- 可选依赖：有缺少会给出友好提示，而不是直接崩 ----------
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    print("[警告] psutil 未安装，CPU/内存指标将为 0。pip install psutil")

try:
    import numpy as np
    import pandas as pd
    HAS_PD = True
except ImportError:
    HAS_PD = False
    print("[错误] 需要 numpy/pandas 用于统计。pip install numpy pandas"); sys.exit(1)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # 中文字体兜底：按顺序尝试
    matplotlib.rcParams["font.sans-serif"] = [
        "SimHei", "Microsoft YaHei", "PingFang SC",
        "Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[警告] matplotlib 未安装，不会出图。pip install matplotlib")

try:
    import soundfile as sf
    HAS_SF = True
except ImportError:
    HAS_SF = False

try:
    from pydub import AudioSegment
    HAS_PYDUB = True
except ImportError:
    HAS_PYDUB = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ---------- 工具函数 ----------
def audio_info(path: str) -> Tuple[float, int]:
    """返回 (时长秒, 采样率)。优先 soundfile（快），其次 pydub。"""
    if HAS_SF:
        try:
            info = sf.info(path)
            return float(info.duration), int(info.samplerate)
        except Exception:
            pass
    if HAS_PYDUB:
        try:
            a = AudioSegment.from_file(path)
            return len(a) / 1000.0, a.frame_rate
        except Exception:
            pass
    # 最简兜底：估算 wav 文件头
    try:
        import wave
        with wave.open(path, "rb") as w:
            return w.getnframes() / w.getframerate(), w.getframerate()
    except Exception:
        return 0.0, 0


def rss_mb() -> float:
    if not HAS_PSUTIL:
        return 0.0
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)


def df_to_md(df) -> str:
    """不强依赖 tabulate 的 markdown 输出"""
    try:
        return df.to_markdown()
    except Exception:
        return "```\n" + df.to_string() + "\n```"


# ---------- 资源采样（CPU） ----------
class CPUMonitor:
    """上下文管理器：后台线程按 interval 秒采样进程 CPU 使用率。"""
    def __init__(self, interval=0.1):
        self.interval = interval
        self.samples: List[float] = []
        self._stop = threading.Event()
        self._thr: Optional[threading.Thread] = None
        self._proc = psutil.Process(os.getpid()) if HAS_PSUTIL else None

    def __enter__(self):
        if not HAS_PSUTIL:
            return self
        self._proc.cpu_percent(interval=None)  # 丢弃首个不可靠读数
        self.samples.clear()
        self._stop.clear()

        def loop():
            while not self._stop.is_set():
                try:
                    self.samples.append(self._proc.cpu_percent(interval=self.interval))
                except Exception:
                    break
        self._thr = threading.Thread(target=loop, daemon=True)
        self._thr.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=1.0)

    @property
    def avg(self) -> float:
        return float(np.mean(self.samples)) if self.samples else 0.0


# ---------- 数据结构 ----------
@dataclass
class Case:
    name: str
    text: str
    language: str    # 'zh' | 'en'
    category: str    # 'short' | 'medium' | 'long'


@dataclass
class Trial:
    case: str
    method: str       # 'online' | 'offline'
    language: str
    category: str
    text_len: int
    trial: int
    success: bool = False
    error: str = ""
    synth_time: float = 0.0   # 秒
    audio_dur: float = 0.0    # 秒
    rtf: float = 0.0
    cps: float = 0.0          # chars/sec
    sample_rate: int = 0
    file_size: int = 0        # bytes
    cpu_avg: float = 0.0      # %
    mem_mb: float = 0.0       # RSS delta
    gpu_mb: float = 0.0       # 显存峰值增量
    output: str = ""


def default_cases() -> List[Case]:
    """涵盖 中/英 × 短/中/长 六类典型用例"""
    return [
        Case("zh_short", "你好，今天的天气很不错。", "zh", "short"),
        Case("zh_medium",
             "语音合成技术近年来发展迅速，在车载导航、智能音箱和辅助阅读等场景得到广泛应用。"
             "不同的技术方案在响应速度、音质自然度和资源占用之间存在明显的取舍。",
             "zh", "medium"),
        Case("zh_long",
             "在线语音合成通常依托云端的大规模神经网络模型，能够输出接近真人的自然语音，"
             "但对网络质量非常敏感，任何丢包或抖动都可能造成明显延迟。"
             "离线方案把整个模型部署在本地，无需联网即可运行，响应时间稳定，隐私性更高，"
             "但通常受限于本机算力，首次加载和合成速度都可能较慢。"
             "因此在实际产品中，往往需要根据具体的使用场景、网络条件和硬件条件，"
             "在二者之间做出权衡，甚至设计混合回退策略。",
             "zh", "long"),
        Case("en_short", "Hello, the weather is really nice today.", "en", "short"),
        Case("en_medium",
             "Speech synthesis technology has advanced rapidly in recent years, "
             "and is now widely used in in-car navigation, smart speakers and accessibility tools. "
             "Different approaches strike different trade-offs among latency, naturalness and cost.",
             "en", "medium"),
        Case("en_long",
             "Online text to speech services typically rely on large neural models hosted in the cloud, "
             "which are capable of producing highly natural voices but are sensitive to network conditions. "
             "Any packet loss or jitter can introduce noticeable latency. "
             "Offline systems, in contrast, deploy the entire model locally. "
             "They can run without any network connectivity, offer stable response times, and preserve user privacy. "
             "However, they are usually constrained by the host hardware, "
             "and the initial model loading as well as per-sentence synthesis can be noticeably slower. "
             "In production, developers often choose between or combine the two strategies "
             "based on the target scenario, the expected network quality and the available computing resources.",
             "en", "long"),
    ]


# ---------- 主评估类 ----------
class TTSBenchmark:
    def __init__(self, cases, trials=3, output_dir="./tts_bench_out",
                 skip_online=False, skip_offline=False, warmup=True):
        self.cases = cases
        self.trials = trials
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "audio_online").mkdir(exist_ok=True)
        (self.output_dir / "audio_offline").mkdir(exist_ok=True)

        self.skip_online = skip_online
        self.skip_offline = skip_offline
        self.do_warmup = warmup

        self.online_tts = None
        self.offline_tts = None
        self.online_setup_time = 0.0
        self.offline_setup_time = 0.0
        self.results: List[Trial] = []

    # ----- 初始化 -----
    def _setup_online(self):
        print("\n[Online] 初始化 edge-tts ...")
        from text_to_speech_module import (
            OnlineTTSModule, create_default_params, PlaybackMode
        )
        t0 = time.perf_counter()
        params = create_default_params()
        params.playback_mode = PlaybackMode.SAVE_ONLY.value    # 基准测试不播放
        params.save_directory = str(self.output_dir / "audio_online")
        params.auto_cleanup = False
        self.online_tts = OnlineTTSModule(params)
        self.online_setup_time = time.perf_counter() - t0
        print(f"[Online] 就绪（{self.online_setup_time:.2f}s）")

    def _setup_offline(self):
        print("\n[Offline] 初始化 Coqui TTS（首次运行需下载模型，可能较慢）...")
        from en_ch_TTS import TextToSpeech
        t0 = time.perf_counter()
        self.offline_tts = TextToSpeech()
        self.offline_setup_time = time.perf_counter() - t0
        print(f"[Offline] 模型加载完毕（{self.offline_setup_time:.2f}s），device={self.offline_tts.device}")

    # ----- 单次试验 -----
    def _run_online(self, case: Case, ti: int) -> Trial:
        r = Trial(case=case.name, method="online", language=case.language,
                  category=case.category, text_len=len(case.text), trial=ti)
        mem0 = rss_mb()
        lang_code = "zh-CN" if case.language == "zh" else "en-US"

        t0 = time.perf_counter()
        try:
            with CPUMonitor() as mon:
                out = self.online_tts.synthesize_and_play(case.text, lang_code)
            r.synth_time = time.perf_counter() - t0
            r.cpu_avg = mon.avg
            if out and os.path.exists(out):
                r.success = True
                r.output = out
                r.file_size = os.path.getsize(out)
                r.audio_dur, r.sample_rate = audio_info(out)
                if r.audio_dur > 0: r.rtf = r.synth_time / r.audio_dur
                if r.synth_time > 0: r.cps = r.text_len / r.synth_time
            else:
                r.error = "synthesize_and_play 未返回文件"
        except Exception as e:
            r.error = f"{type(e).__name__}: {e}"
            r.synth_time = time.perf_counter() - t0
        r.mem_mb = rss_mb() - mem0
        return r

    def _run_offline(self, case: Case, ti: int) -> Trial:
        r = Trial(case=case.name, method="offline", language=case.language,
                  category=case.category, text_len=len(case.text), trial=ti)
        mem0 = rss_mb()
        gpu0 = 0
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            gpu0 = torch.cuda.memory_allocated()

        out_path = self.output_dir / "audio_offline" / f"{case.name}_t{ti}.wav"
        t0 = time.perf_counter()
        try:
            with CPUMonitor() as mon:
                _, ok = self.offline_tts.save_to_file(
                    case.text, str(out_path), language=case.language
                )
            r.synth_time = time.perf_counter() - t0
            r.cpu_avg = mon.avg
            if ok and out_path.exists():
                r.success = True
                r.output = str(out_path)
                r.file_size = out_path.stat().st_size
                r.audio_dur, r.sample_rate = audio_info(str(out_path))
                if r.audio_dur > 0: r.rtf = r.synth_time / r.audio_dur
                if r.synth_time > 0: r.cps = r.text_len / r.synth_time
            else:
                r.error = "save_to_file 返回失败"
        except Exception as e:
            r.error = f"{type(e).__name__}: {e}"
            r.synth_time = time.perf_counter() - t0
        r.mem_mb = rss_mb() - mem0
        if HAS_TORCH and torch.cuda.is_available():
            r.gpu_mb = (torch.cuda.max_memory_allocated() - gpu0) / (1024 ** 2)
        return r

    # ----- 预热：排除首次调用开销 -----
    def _warmup(self):
        if self.online_tts is not None:
            print("[Warmup] online ...")
            try:
                self.online_tts.synthesize_and_play("warmup.", "en-US")
            except Exception as e:
                print(f"  online warmup 异常: {e}")
        if self.offline_tts is not None:
            print("[Warmup] offline ...")
            try:
                wu = self.output_dir / "audio_offline" / "_warmup.wav"
                self.offline_tts.save_to_file("warmup.", str(wu), language="en")
            except Exception as e:
                print(f"  offline warmup 异常: {e}")

    # ----- 主流程 -----
    def run(self):
        print("=" * 70)
        print("TTS 性能评估")
        print("=" * 70)
        print(f"用例: {len(self.cases)} | 每例重复: {self.trials}")

        if not self.skip_online:
            try: self._setup_online()
            except Exception as e:
                print(f"[Online] 初始化失败，跳过: {e}")
                self.online_tts = None
        if not self.skip_offline:
            try: self._setup_offline()
            except Exception as e:
                print(f"[Offline] 初始化失败，跳过: {e}")
                self.offline_tts = None

        if self.online_tts is None and self.offline_tts is None:
            print("[错误] 两个引擎都无法初始化，退出。")
            return

        if self.do_warmup:
            self._warmup()

        methods = [m for m in [self.online_tts, self.offline_tts] if m is not None]
        total = len(self.cases) * self.trials * len(methods)
        done = 0

        print("\n--- 开始测试 ---")
        for case in self.cases:
            for ti in range(self.trials):
                if self.online_tts is not None:
                    r = self._run_online(case, ti)
                    self.results.append(r); done += 1; self._log(done, total, r)
                if self.offline_tts is not None:
                    r = self._run_offline(case, ti)
                    self.results.append(r); done += 1; self._log(done, total, r)
                    gc.collect()

    def _log(self, done, total, r: Trial):
        flag = "OK  " if r.success else "FAIL"
        tail = f" err={r.error[:50]}" if not r.success else ""
        print(f"  [{done:3d}/{total:3d}] {r.method:<7} {r.case:<10} t{r.trial}: "
              f"{flag}  {r.synth_time:6.2f}s  audio={r.audio_dur:5.2f}s  "
              f"RTF={r.rtf:5.3f}  cps={r.cps:6.1f}{tail}")

    # ----- 报告 -----
    def to_df(self):
        return pd.DataFrame([asdict(r) for r in self.results])

    def save_all(self):
        df = self.to_df()
        df.to_csv(self.output_dir / "results.csv", index=False, encoding="utf-8-sig")

        ok = df[df.success].copy()
        if len(ok) == 0:
            print("[报表] 没有成功记录，跳过汇总")
            return df, None, None

        summary = (ok.groupby(["method", "language", "category"])
                     .agg(n=("trial", "count"),
                          synth_mean=("synth_time", "mean"),
                          synth_std =("synth_time", "std"),
                          synth_p95 =("synth_time", lambda x: float(np.percentile(x, 95)) if len(x) else np.nan),
                          audio_mean=("audio_dur", "mean"),
                          rtf_mean  =("rtf", "mean"),
                          rtf_std   =("rtf", "std"),
                          cps_mean  =("cps", "mean"),
                          cpu_mean  =("cpu_avg", "mean"),
                          mem_mb    =("mem_mb", "mean"),
                          gpu_mb    =("gpu_mb", "mean"),
                          file_kb   =("file_size", lambda x: x.mean() / 1024))
                     .round(3))
        summary.to_csv(self.output_dir / "summary_by_case.csv", encoding="utf-8-sig")

        overall_all = (df.groupby("method")
                         .agg(trials=("success", "count"),
                              success=("success", "sum")))
        overall_all["success_rate"] = (overall_all["success"] / overall_all["trials"]).round(3)

        overall_ok = (ok.groupby("method")
                        .agg(synth_mean=("synth_time", "mean"),
                             synth_std =("synth_time", "std"),
                             rtf_mean  =("rtf", "mean"),
                             cps_mean  =("cps", "mean"),
                             cpu_mean  =("cpu_avg", "mean"),
                             mem_mb    =("mem_mb", "mean"),
                             gpu_mb    =("gpu_mb", "mean"))
                        .round(3))
        overall = overall_all.join(overall_ok)
        overall.to_csv(self.output_dir / "summary_overall.csv", encoding="utf-8-sig")

        self._write_md(df, summary, overall)
        return df, summary, overall

    def _write_md(self, df, summary, overall):
        lines = []
        lines.append("# TTS 性能评估报告")
        lines.append("")
        lines.append(f"- 用例数: **{len(self.cases)}**   每例重复: **{self.trials}**")
        if self.online_tts is not None:
            lines.append(f"- Online 初始化耗时: **{self.online_setup_time:.2f} s**")
        if self.offline_tts is not None:
            lines.append(f"- Offline 初始化（含模型加载）耗时: **{self.offline_setup_time:.2f} s**")
        lines.append(f"- 结果目录: `{self.output_dir}`")
        lines.append("")
        lines.append("## 1. 总体对比")
        lines.append(df_to_md(overall))
        lines.append("")
        lines.append("## 2. 按 语言 × 长度 分组")
        lines.append(df_to_md(summary))
        lines.append("")
        lines.append("## 3. 指标说明")
        lines.append("- **synth_mean / synth_std**：平均合成耗时及标准差（秒）。越小越快；std 越小越稳定。")
        lines.append("- **synth_p95**：95 分位合成耗时，反映尾延迟。")
        lines.append("- **rtf_mean**：Real-Time Factor = 合成耗时 / 音频时长；< 1 即快于实时。")
        lines.append("- **cps_mean**：Characters Per Second，文本处理吞吐率。")
        lines.append("- **cpu_mean / mem_mb / gpu_mb**：进程 CPU%、RSS 内存增量（MB）、GPU 显存峰值增量（MB）。")
        lines.append("- **success_rate**：稳定性指标，越接近 1 越好。")
        lines.append("")
        lines.append("## 4. 局限")
        lines.append("- 音质自然度、韵律、可懂度等主观指标未涵盖，需人工评测或 MOS 预测模型。")
        lines.append("- 在线方案严重依赖网络，结果受当前网络条件影响；必要时可多时段重复测试。")
        lines.append("- 离线方案首次运行会下载模型，已通过 warmup 剔除；模型量化/加速未对齐。")
        (self.output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"[报表] 已生成：{self.output_dir / 'report.md'}")

    # ----- 图表 -----
    def plot(self):
        if not HAS_MPL:
            return
        df = self.to_df()
        ok = df[df.success].copy()
        if len(ok) == 0:
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # (1) 合成耗时 by 长度
        ax = axes[0, 0]
        order = ["short", "medium", "long"]
        piv = (ok.groupby(["category", "method"]).synth_time.mean()
                 .unstack().reindex([c for c in order if c in ok.category.unique()]))
        piv.plot(kind="bar", ax=ax, rot=0)
        ax.set_title("Avg synthesis time by text length")
        ax.set_ylabel("seconds")
        ax.set_xlabel("")
        ax.grid(True, axis="y", linestyle=":")

        # (2) RTF 箱线图
        ax = axes[0, 1]
        methods = list(ok.method.unique())
        data = [ok[ok.method == m].rtf.values for m in methods]
        ax.boxplot(data, labels=methods)
        ax.axhline(1.0, color="red", linestyle="--", linewidth=1, alpha=0.6, label="RTF=1 (real-time)")
        ax.set_title("RTF distribution (lower is faster)")
        ax.set_ylabel("RTF = synth_time / audio_dur")
        ax.legend()
        ax.grid(True, axis="y", linestyle=":")

        # (3) 吞吐 by 语言
        ax = axes[1, 0]
        piv = ok.groupby(["language", "method"]).cps.mean().unstack()
        piv.plot(kind="bar", ax=ax, rot=0)
        ax.set_title("Throughput (chars/sec) by language")
        ax.set_ylabel("chars/sec")
        ax.set_xlabel("")
        ax.grid(True, axis="y", linestyle=":")

        # (4) 文本长度 vs 合成耗时
        ax = axes[1, 1]
        for m in methods:
            sub = ok[ok.method == m]
            ax.scatter(sub.text_len, sub.synth_time, label=m, alpha=0.7, s=40)
        ax.set_xlabel("text length (chars)")
        ax.set_ylabel("synth time (s)")
        ax.set_title("Synth time vs text length")
        ax.legend()
        ax.grid(True, linestyle=":")

        plt.tight_layout()
        out = self.output_dir / "benchmark_plots.png"
        plt.savefig(out, dpi=120)
        plt.close()
        print(f"[Plot] 保存至：{out}")


# ---------- CLI ----------
def main():
    p = argparse.ArgumentParser(description="Online vs Offline TTS 性能评估")
    p.add_argument("--trials", type=int, default=3, help="每个用例重复次数（默认 3）")
    p.add_argument("--output", type=str, default="./tts_bench_out", help="输出目录")
    p.add_argument("--skip-online", action="store_true", help="跳过在线 TTS")
    p.add_argument("--skip-offline", action="store_true", help="跳过离线 TTS")
    p.add_argument("--no-warmup", action="store_true", help="不做预热（首次调用开销会计入结果）")
    p.add_argument("--quick", action="store_true", help="仅短文本 + 2 次重复，用于快速 smoke test")
    args = p.parse_args()

    cases = default_cases()
    if args.quick:
        cases = [c for c in cases if c.category == "short"]
        args.trials = max(args.trials, 2)

    bench = TTSBenchmark(
        cases=cases, trials=args.trials, output_dir=args.output,
        skip_online=args.skip_online, skip_offline=args.skip_offline,
        warmup=not args.no_warmup,
    )
    bench.run()
    bench.save_all()
    bench.plot()

    print("\n" + "=" * 70)
    print("完成，查看：")
    print(f"  原始数据   : {args.output}/results.csv")
    print(f"  分组汇总   : {args.output}/summary_by_case.csv")
    print(f"  总体对比   : {args.output}/summary_overall.csv")
    print(f"  MD 报告    : {args.output}/report.md")
    print(f"  对比图     : {args.output}/benchmark_plots.png")
    print(f"  合成音频   : {args.output}/audio_online/, {args.output}/audio_offline/")
    print("=" * 70)


if __name__ == "__main__":
    main()