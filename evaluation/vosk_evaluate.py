"""
STT Performance Evaluation Script
=================================
Evaluates Vosk STT model (via speech_recognition_module.py) on:
  - English: LibriSpeech test-clean (uses WER - Word Error Rate)
  - Chinese: AIShell-1 (uses CER - Character Error Rate)

Metrics:
  - WER / CER (based on Levenshtein edit distance)
  - Accuracy (= 1 - error_rate)
  - Total / average processing time
  - Real-Time Factor (RTF = processing_time / audio_duration)

Usage:
    Place this script in the same directory as speech_recognition_module.py
    and paths.py, then run:
        python evaluate_stt.py

Note: Adjust NUM_SAMPLES / dataset paths / RANDOM_SEED below as needed.
"""

import os
import sys
import re
import json
import time
import random
import csv
from pathlib import Path
from datetime import datetime

# ---- Import the user's STT module ----
try:
    from speech_recognition_module import create_speech_recognition_module
    from paths import VOSK_CN_MODEL_PATH, VOSK_EN_MODEL_PATH
except ImportError as e:
    print(f"[Error] Cannot import STT module: {e}")
    print("Please place this script in the same directory as "
          "speech_recognition_module.py and paths.py")
    sys.exit(1)


# ==================== Configuration ====================
ENGLISH_DATASET_PATH   = r"E:/Robotarm/audio_data/english-LibriSpeech/LibriSpeech-test/test-clean"
CHINESE_AUDIO_PATH     = r"E:/Robotarm/audio_data/chinese-AIShell-1/audio"
CHINESE_TRANSCRIPT_FILE = r"E:/Robotarm/audio_data/chinese-AIShell-1/audio/transcript/aishell_transcript_v0.8.txt"

NUM_SAMPLES = 1000          # Number of samples per language
RANDOM_SEED = 42            # For reproducibility
OUTPUT_DIR = "stt_evaluation_results"   # Where reports/CSVs are written
PROGRESS_EVERY = 50         # Print progress every N samples


# ==================== Edit Distance (Levenshtein) ====================
def levenshtein(ref, hyp):
    """Edit distance. `ref` and `hyp` can be lists (for WER) or strings (for CER)."""
    m, n = len(ref), len(hyp)
    if m == 0:
        return n
    if n == 0:
        return m
    # Memory-efficient two-row DP
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        ri = ref[i - 1]
        for j in range(1, n + 1):
            if ri == hyp[j - 1]:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j - 1], prev[j], curr[j - 1])
        prev = curr
    return prev[n]


# ==================== Text Normalization ====================
def normalize_english(text):
    """
    English normalization:
      - Uppercase (LibriSpeech ref is all-caps)
      - Keep letters, digits, apostrophes, spaces; drop everything else
      - Collapse whitespace
    """
    if not text:
        return ""
    text = text.upper()
    text = re.sub(r"[^A-Z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_chinese(text):
    """
    Chinese normalization:
      - Remove ALL whitespace (AIShell ref has word-segmentation spaces;
        Vosk output may or may not)
      - Keep Chinese chars + English letters + digits (drop punctuation)
    """
    if not text:
        return ""
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[^\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9]", "", text)
    return text


# ==================== Metric Functions ====================
def compute_wer(ref_text, hyp_text):
    """Returns (wer, edit_distance, ref_word_count)."""
    ref = ref_text.split()
    hyp = hyp_text.split()
    if not ref:
        return (1.0 if hyp else 0.0), 0, 0
    d = levenshtein(ref, hyp)
    return d / len(ref), d, len(ref)


def compute_cer(ref_text, hyp_text):
    """Returns (cer, edit_distance, ref_char_count)."""
    if not ref_text:
        return (1.0 if hyp_text else 0.0), 0, 0
    d = levenshtein(ref_text, hyp_text)
    return d / len(ref_text), d, len(ref_text)


# ==================== Dataset Loading ====================
def load_english_pairs(root_path, num_samples, seed):
    """Load (audio_path, reference_text) pairs from LibriSpeech."""
    root = Path(root_path)
    if not root.exists():
        print(f"[Warn] English dataset path not found: {root_path}")
        return []

    print(f"Scanning LibriSpeech under: {root_path}")
    trans_files = list(root.rglob("*.trans.txt"))
    print(f"  Found {len(trans_files)} transcript files")

    pairs = []
    for tf in trans_files:
        folder = tf.parent
        try:
            with open(tf, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split(" ", 1)
                    if len(parts) != 2:
                        continue
                    file_id, ref_text = parts
                    audio_path = folder / f"{file_id}.flac"
                    if audio_path.exists():
                        pairs.append((str(audio_path), ref_text))
        except Exception as e:
            print(f"  [Warn] Failed reading {tf}: {e}")

    print(f"  Total audio-transcript pairs: {len(pairs)}")

    if len(pairs) > num_samples:
        random.seed(seed)
        pairs = random.sample(pairs, num_samples)
        print(f"  Randomly sampled {num_samples} pairs (seed={seed})")
    return pairs


def load_chinese_pairs(audio_path, transcript_file, num_samples, seed):
    """Load (audio_path, reference_text) pairs from AIShell-1 (dev + test)."""
    # Parse transcript file
    if not Path(transcript_file).exists():
        print(f"[Warn] Chinese transcript file not found: {transcript_file}")
        return []

    print(f"Parsing AIShell transcript: {transcript_file}")
    transcripts = {}
    with open(transcript_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)   # split on any whitespace
            if len(parts) != 2:
                continue
            transcripts[parts[0]] = parts[1]
    print(f"  Parsed {len(transcripts)} transcripts")

    # Walk dev/ and test/
    audio_root = Path(audio_path)
    wav_files = []
    for subset in ("dev", "test"):
        subpath = audio_root / subset
        if subpath.exists():
            wav_files.extend(subpath.rglob("*.wav"))
    print(f"  Found {len(wav_files)} WAV files in dev/+test/")

    pairs = []
    for wav in wav_files:
        fid = wav.stem
        if fid in transcripts:
            pairs.append((str(wav), transcripts[fid]))
    print(f"  Total audio-transcript pairs: {len(pairs)}")

    if len(pairs) > num_samples:
        random.seed(seed)
        pairs = random.sample(pairs, num_samples)
        print(f"  Randomly sampled {num_samples} pairs (seed={seed})")
    return pairs


# ==================== Evaluation Loop ====================
def evaluate(module, pairs, language):
    """
    Evaluate `pairs` for the given language.
    Returns (summary_dict, per_sample_list).
    """
    metric_name = "WER" if language == "english" else "CER"
    unit_name = "words" if language == "english" else "chars"
    compute_metric = compute_wer if language == "english" else compute_cer
    normalize = normalize_english if language == "english" else normalize_chinese

    print(f"\n{'=' * 70}")
    print(f"  Evaluating {language.upper()} STT on {len(pairs)} samples  [metric: {metric_name}]")
    print(f"{'=' * 70}")

    total_distance = 0
    total_ref_units = 0
    processing_times = []
    audio_durations = []
    successful = 0
    failed = 0
    per_sample = []

    eval_start = time.time()

    for i, (audio_path, ref_raw) in enumerate(pairs, 1):
        try:
            result = module.recognize_single(audio_path, language=language)

            if result.status == "success":
                hyp_raw = result.text
                ref_norm = normalize(ref_raw)
                hyp_norm = normalize(hyp_raw)

                err_rate, dist, ref_count = compute_metric(ref_norm, hyp_norm)
                total_distance += dist
                total_ref_units += ref_count
                processing_times.append(result.processing_time)

                # Audio duration from metadata if present
                dur = 0.0
                if result.metadata and "audio_info" in result.metadata:
                    dur = result.metadata["audio_info"].get("duration", 0.0) or 0.0
                if dur > 0:
                    audio_durations.append(dur)

                successful += 1
                per_sample.append({
                    "audio_file": audio_path,
                    "reference_raw": ref_raw,
                    "hypothesis_raw": hyp_raw,
                    "reference_norm": ref_norm,
                    "hypothesis_norm": hyp_norm,
                    "error_rate": err_rate,
                    "edit_distance": dist,
                    "ref_units": ref_count,
                    "processing_time": result.processing_time,
                    "audio_duration": dur,
                })
            else:
                failed += 1
                per_sample.append({
                    "audio_file": audio_path,
                    "reference_raw": ref_raw,
                    "hypothesis_raw": "",
                    "reference_norm": normalize(ref_raw),
                    "hypothesis_norm": "",
                    "error_rate": 1.0,
                    "edit_distance": 0,
                    "ref_units": 0,
                    "processing_time": result.processing_time,
                    "audio_duration": 0.0,
                    "error_message": result.error_message,
                })

            if i % PROGRESS_EVERY == 0:
                running = total_distance / max(total_ref_units, 1)
                avg_t = sum(processing_times) / max(len(processing_times), 1)
                print(f"  [{i:4d}/{len(pairs)}]  running {metric_name}: {running*100:6.2f}%   "
                      f"avg time: {avg_t:.3f}s   (ok={successful}, fail={failed})")

        except Exception as e:
            failed += 1
            print(f"  [{i}/{len(pairs)}] EXCEPTION on {Path(audio_path).name}: {e}")

    eval_elapsed = time.time() - eval_start

    overall_err = total_distance / max(total_ref_units, 1)
    total_proc = sum(processing_times)
    avg_proc = total_proc / max(len(processing_times), 1)
    total_audio = sum(audio_durations)
    rtf = total_proc / total_audio if total_audio > 0 else 0.0

    # Per-sample time stats
    if processing_times:
        sorted_t = sorted(processing_times)
        median_t = sorted_t[len(sorted_t) // 2]
        min_t = sorted_t[0]
        max_t = sorted_t[-1]
    else:
        median_t = min_t = max_t = 0.0

    summary = {
        "language": language,
        "metric_name": metric_name,
        "unit_name": unit_name,
        "total_samples": len(pairs),
        "successful": successful,
        "failed": failed,
        "error_rate": overall_err,
        "accuracy": 1 - overall_err,
        "total_edit_distance": total_distance,
        f"total_ref_{unit_name}": total_ref_units,
        "total_processing_time": total_proc,
        "avg_processing_time": avg_proc,
        "median_processing_time": median_t,
        "min_processing_time": min_t,
        "max_processing_time": max_t,
        "total_audio_duration": total_audio,
        "real_time_factor": rtf,
        "total_evaluation_time": eval_elapsed,
    }
    return summary, per_sample


# ==================== Reporting ====================
# ==================== Reporting ====================
def print_summary(s):
    print(f"\n{'=' * 70}")
    print(f"  {s['language'].upper()} Evaluation Summary")
    print(f"{'=' * 70}")
    print(f"Samples:              {s['total_samples']}  "
          f"(success: {s['successful']}, fail: {s['failed']})")
    print(f"")
    print(f"[Accuracy -- {s['metric_name']}]")
    print(f"  {s['metric_name']}:                 {s['error_rate']*100:.2f}%")
    print(f"  Accuracy (1-{s['metric_name']}):     {s['accuracy']*100:.2f}%")
    print(f"  Total edit distance:  {s['total_edit_distance']}")
    # 修复Python 3.9 f-string嵌套引号问题：先构造键名，再取值
    ref_units_key = f"total_ref_{s['unit_name']}"
    print(f"  Total ref {s['unit_name']}:      {s[ref_units_key]}")
    print(f"")
    print(f"[Time Stats]")
    print(f"  Total processing:     {s['total_processing_time']:.2f} s")
    print(f"  Average per sample:   {s['avg_processing_time']:.3f} s")
    print(f"  Median per sample:    {s['median_processing_time']:.3f} s")
    print(f"  Min  / Max per sample: {s['min_processing_time']:.3f} / {s['max_processing_time']:.3f} s")
    print(f"  Total audio duration: {s['total_audio_duration']:.2f} s")
    print(f"  Real-Time Factor:     {s['real_time_factor']:.3f}  "
          f"({'faster' if s['real_time_factor'] < 1 else 'slower'} than real-time)")
    print(f"  Total wall time:      {s['total_evaluation_time']:.2f} s")


def show_examples(per_sample, n=5, label=""):
    """Print a few best / worst examples for sanity check."""
    valid = [s for s in per_sample if s.get("ref_units", 0) > 0]
    if not valid:
        return
    valid.sort(key=lambda x: x["error_rate"])

    print(f"\n--- {label} -- Best {n} ---")
    for s in valid[:n]:
        print(f"  err={s['error_rate']*100:5.1f}%  time={s['processing_time']:.2f}s")
        print(f"    REF: {s['reference_norm'][:100]}")
        print(f"    HYP: {s['hypothesis_norm'][:100]}")

    print(f"\n--- {label} -- Worst {n} ---")
    for s in valid[-n:]:
        print(f"  err={s['error_rate']*100:5.1f}%  time={s['processing_time']:.2f}s")
        print(f"    REF: {s['reference_norm'][:100]}")
        print(f"    HYP: {s['hypothesis_norm'][:100]}")


def save_reports(summary, per_sample, tag, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # JSON summary
    json_path = os.path.join(out_dir, f"{tag}_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # CSV of per-sample details (for any deeper inspection)
    csv_path = os.path.join(out_dir, f"{tag}_per_sample.csv")
    if per_sample:
        fieldnames = list(per_sample[0].keys())
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in per_sample:
                writer.writerow(row)

    print(f"  Saved: {json_path}")
    print(f"  Saved: {csv_path}")


# ==================== Main ====================
def main():
    print("=" * 70)
    print("  Vosk STT Model -- Performance Evaluation")
    print(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # --- 1. Initialise module (this preloads both models) ---
    print("\n[1] Loading Vosk models (this may take 10-60s)...")
    t0 = time.time()
    module = create_speech_recognition_module({
        "chinese_model_path": str(VOSK_CN_MODEL_PATH),
        "english_model_path": str(VOSK_EN_MODEL_PATH),
        "preload_models": True,
        "max_workers": 2,
    })
    print(f"    Models loaded in {time.time() - t0:.2f}s")

    try:
        # --- 2. English evaluation ---
        print("\n[2] Preparing English dataset (LibriSpeech test-clean)...")
        eng_pairs = load_english_pairs(ENGLISH_DATASET_PATH, NUM_SAMPLES, RANDOM_SEED)

        eng_summary = eng_details = None
        if eng_pairs:
            eng_summary, eng_details = evaluate(module, eng_pairs, "english")
            print_summary(eng_summary)
            show_examples(eng_details, n=3, label="English")
            save_reports(eng_summary, eng_details, "english", OUTPUT_DIR)
        else:
            print("  [Skipped] No English pairs loaded.")

        # --- 3. Chinese evaluation ---
        print("\n[3] Preparing Chinese dataset (AIShell-1)...")
        cn_pairs = load_chinese_pairs(CHINESE_AUDIO_PATH,
                                      CHINESE_TRANSCRIPT_FILE,
                                      NUM_SAMPLES, RANDOM_SEED)

        cn_summary = cn_details = None
        if cn_pairs:
            cn_summary, cn_details = evaluate(module, cn_pairs, "chinese")
            print_summary(cn_summary)
            show_examples(cn_details, n=3, label="Chinese")
            save_reports(cn_summary, cn_details, "chinese", OUTPUT_DIR)
        else:
            print("  [Skipped] No Chinese pairs loaded.")

        # --- 4. Side-by-side comparison ---
        if eng_summary and cn_summary:
            print(f"\n{'=' * 70}")
            print("  Side-by-side Comparison")
            print(f"{'=' * 70}")
            print(f"  {'Item':<28}{'English (WER)':<22}{'Chinese (CER)':<22}")
            print(f"  {'-' * 66}")
            print(f"  {'Samples':<28}{eng_summary['total_samples']:<22}{cn_summary['total_samples']:<22}")
            print(f"  {'Success / Fail':<28}"
                  f"{str(eng_summary['successful']) + ' / ' + str(eng_summary['failed']):<22}"
                  f"{str(cn_summary['successful']) + ' / ' + str(cn_summary['failed']):<22}")
            print(f"  {'Error Rate':<28}"
                  f"{eng_summary['error_rate']*100:<21.2f}%"
                  f"{cn_summary['error_rate']*100:<21.2f}%")
            print(f"  {'Accuracy':<28}"
                  f"{eng_summary['accuracy']*100:<21.2f}%"
                  f"{cn_summary['accuracy']*100:<21.2f}%")
            print(f"  {'Avg processing time':<28}"
                  f"{str(round(eng_summary['avg_processing_time'],3)) + ' s':<22}"
                  f"{str(round(cn_summary['avg_processing_time'],3)) + ' s':<22}")
            print(f"  {'Total audio duration':<28}"
                  f"{str(round(eng_summary['total_audio_duration'],1)) + ' s':<22}"
                  f"{str(round(cn_summary['total_audio_duration'],1)) + ' s':<22}")
            print(f"  {'Real-Time Factor':<28}"
                  f"{eng_summary['real_time_factor']:<22.3f}"
                  f"{cn_summary['real_time_factor']:<22.3f}")
            print(f"  {'Total wall time':<28}"
                  f"{str(round(eng_summary['total_evaluation_time'],1)) + ' s':<22}"
                  f"{str(round(cn_summary['total_evaluation_time'],1)) + ' s':<22}")

            # Save combined report
            combined = {
                "evaluation_time": datetime.now().isoformat(),
                "num_samples_per_language": NUM_SAMPLES,
                "random_seed": RANDOM_SEED,
                "english": eng_summary,
                "chinese": cn_summary,
            }
            combined_path = os.path.join(OUTPUT_DIR, "combined_report.json")
            with open(combined_path, "w", encoding="utf-8") as f:
                json.dump(combined, f, ensure_ascii=False, indent=2)
            print(f"\n  Combined report: {combined_path}")

    finally:
        module.cleanup()
        print("\nEvaluation finished. Resources cleaned up.")


if __name__ == "__main__":
    main()