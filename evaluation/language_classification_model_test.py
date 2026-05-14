import numpy as np
import os
import pickle
import logging
import json
import random
from pathlib import Path
import librosa
import noisereduce as nr
import matplotlib.pyplot as plt
import matplotlib

from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support, roc_curve, auc, roc_auc_score,
    average_precision_score, matthews_corrcoef, cohen_kappa_score, log_loss,
    balanced_accuracy_score
)

# 中文显示
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class LanguageModelTester:
    def __init__(self,
                 model_dir=r"E:/Robotarm/models/language_detector",
                 data_dir=r"E:/Robotarm/audio_data/myself",
                 use_saved_split=True,
                 test_data_dir=None,
                 threshold_en=0.8):           # 新增参数：英文类别的决策阈值
        """
        参数:
            model_dir: 模型文件所在目录（包含 classifier.pkl, scaler.pkl 等）
            data_dir: 原始数据目录（当未指定 test_data_dir 且不使用保存划分时使用）
            use_saved_split: 是否使用训练时保存的 data_split.json 中的测试集
            test_data_dir: 若指定，则直接扫描该目录下的 zh/ 和 en/ 子文件夹，
                          忽略 data_dir 和 use_saved_split 的设置
            threshold_en: 判定为英文的概率阈值，概率 >= threshold_en 时预测为英文，
                          否则预测为中文。默认0.5。
        """
        self.model_dir = Path(model_dir)
        self.data_dir = Path(data_dir)
        self.use_saved_split = use_saved_split
        self.test_data_dir = Path(test_data_dir) if test_data_dir else None
        self.threshold_en = threshold_en

        # 音频参数（必须与训练完全一致！）
        self.rate = 16000
        self.target_duration = 3.0
        self.target_samples = int(self.rate * self.target_duration)
        self.feature_dim = 300

        # 模型文件路径
        self.classifier_path = self.model_dir / "language_classifier.pkl"
        self.scaler_path = self.model_dir / "feature_scaler.pkl"
        self.feature_selector_path = self.model_dir / "feature_selector.pkl"
        self.split_info_path = self.model_dir / "data_split.json"

        # 加载模型
        self.classifier = None
        self.scaler = None
        self.feature_selector = None
        self.load_models()

        # 如果有保存的划分信息，用其中的参数覆盖（保证一致）
        self._load_split_info_if_exists()

        self.test_results = {}

        logging.info("语言模型测试器初始化完成！")
        logging.info(f"决策阈值：英文概率 >= {self.threshold_en:.2f} 时判为英文")

    def _load_split_info_if_exists(self):
        """加载训练时保存的划分信息"""
        self.split_info = None
        if self.split_info_path.exists():
            try:
                with open(self.split_info_path, 'r', encoding='utf-8') as f:
                    self.split_info = json.load(f)
                # 用保存的参数覆盖本地默认值，保证一致性
                self.target_duration = self.split_info.get("target_duration", self.target_duration)
                self.target_samples = int(self.rate * self.target_duration)
                self.feature_dim = self.split_info.get("feature_dim", self.feature_dim)
                logging.info(f"已加载训练时的数据划分信息: {self.split_info_path}")
                logging.info(f"  目标时长: {self.target_duration} 秒, 特征维度: {self.feature_dim}")
            except Exception as e:
                logging.warning(f"加载划分信息失败: {e}")
                self.split_info = None

    def load_models(self):
        """加载训练好的模型、标准化器和特征选择器"""
        try:
            with open(self.classifier_path, 'rb') as f:
                self.classifier = pickle.load(f)
            logging.info(f"分类器加载成功: {self.classifier_path}")

            with open(self.scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            logging.info(f"标准化器加载成功: {self.scaler_path}")

            if self.feature_selector_path.exists():
                with open(self.feature_selector_path, 'rb') as f:
                    self.feature_selector = pickle.load(f)
                logging.info(f"特征选择器加载成功: {self.feature_selector_path}")
            else:
                logging.warning("特征选择器不存在，将使用全部特征")
        except Exception as e:
            logging.error(f"加载模型失败: {e}")
            raise

    # ---------------- 音频预处理（与训练完全一致） ----------------
    def normalize_audio_length(self, audio_np):
        if len(audio_np) < self.target_samples:
            padding = self.target_samples - len(audio_np)
            pad_before = padding // 2
            pad_after = padding - pad_before
            audio_np = np.pad(audio_np, (pad_before, pad_after), mode='reflect')
        elif len(audio_np) > self.target_samples:
            excess_samples = len(audio_np) - self.target_samples
            num_segments = min(3, excess_samples // 1000)
            segments = []
            for i in range(num_segments):
                start = (i * excess_samples) // (num_segments + 1)
                end = start + self.target_samples
                segments.append(audio_np[start:end])

            if len(segments) == 0:
                audio_np = audio_np[:self.target_samples]
            elif len(segments) == 1:
                audio_np = segments[0]
            else:
                weights = np.linspace(0.5, 1.0, len(segments))
                weights = weights / np.sum(weights)
                audio_np = np.zeros(self.target_samples)
                for i, segment in enumerate(segments):
                    audio_np += segment * weights[i]
        return audio_np

    def normalize_volume(self, audio_np, target_rms=0.1):
        current_rms = np.sqrt(np.mean(audio_np ** 2))
        if current_rms > 0:
            gain = min(target_rms / current_rms, 8.0)
            return audio_np * gain
        return audio_np

    def remove_silence(self, audio_np, threshold=0.02):
        frame_length = 512
        hop_length = 256
        energy = []
        for i in range(0, len(audio_np) - frame_length, hop_length):
            frame = audio_np[i:i + frame_length]
            energy.append(np.mean(frame ** 2))

        if not energy:
            return audio_np

        energy = np.array(energy)
        energy_threshold = np.percentile(energy, 75) * threshold
        valid_frames = energy > energy_threshold

        if not np.any(valid_frames):
            return audio_np

        valid_indices = np.where(valid_frames)[0]
        start_frame = max(0, valid_indices[0] - 2)
        end_frame = min(len(energy) - 1, valid_indices[-1] + 2)

        start_sample = max(0, start_frame * hop_length)
        end_sample = min(len(audio_np), (end_frame + 1) * hop_length + frame_length)

        return audio_np[start_sample:end_sample]

    def reduce_noise(self, audio_np):
        try:
            audio_denoised = nr.reduce_noise(y=audio_np, sr=self.rate, prop_decrease=0.7)
            return audio_denoised
        except Exception as e:
            logging.warning(f"降噪处理失败: {e}")
            return audio_np

    def load_audio_file(self, file_path):
        try:
            file_path = Path(file_path)
            if file_path.suffix.lower() == '.wav':
                audio_np, rate = librosa.load(str(file_path), sr=None)
                if audio_np.ndim > 1:
                    audio_np = np.mean(audio_np, axis=1)
                if rate != self.rate:
                    audio_np = librosa.resample(audio_np, orig_sr=rate, target_sr=self.rate)

                audio_np = self.reduce_noise(audio_np)
                audio_np = self.remove_silence(audio_np)
                audio_np = self.normalize_volume(audio_np)
                audio_np = self.normalize_audio_length(audio_np)
                return audio_np
            else:
                logging.warning(f"不支持的文件格式: {file_path.suffix}")
                return None
        except Exception as e:
            logging.warning(f"加载文件 {file_path} 失败: {e}")
            return None

    # ---------------- 特征提取（与训练完全一致：3段） ----------------
    def extract_features(self, audio_np):
        try:
            if audio_np is None or len(audio_np) < 2048:
                return np.zeros(self.feature_dim)
            return self._extract_comprehensive_features(audio_np)
        except Exception as e:
            logging.error(f"特征提取错误: {e}")
            return np.zeros(self.feature_dim)

    def _extract_comprehensive_features(self, audio_np):
        features = []

        # 1. 分段特征（3段）
        segment_length = len(audio_np) // 3
        segment_features = []
        for i in range(3):
            start = i * segment_length
            end = start + segment_length if i < 2 else len(audio_np)
            segment = audio_np[start:end]
            if len(segment) > 512:
                segment_rms = np.mean(librosa.feature.rms(y=segment))
                segment_zcr = np.mean(librosa.feature.zero_crossing_rate(segment))
                segment_features.extend([segment_rms, segment_zcr])
        features.extend(segment_features)

        # 2. 多尺度能量
        rms = librosa.feature.rms(y=audio_np, frame_length=512, hop_length=256)
        rms_long = librosa.feature.rms(y=audio_np, frame_length=1024, hop_length=512)
        features.append(np.mean(rms))
        features.append(np.std(rms))
        features.append(np.max(rms))
        features.append(np.min(rms))
        features.append(np.mean(rms_long))
        features.append(np.std(rms_long))

        # 3. MFCC
        mfcc = librosa.feature.mfcc(y=audio_np, sr=self.rate, n_mfcc=20, n_fft=2048, hop_length=512)
        for i in range(20):
            features.append(np.mean(mfcc[i]))
            features.append(np.std(mfcc[i]))
            features.append(np.max(mfcc[i]) - np.min(mfcc[i]))
            features.append(np.median(mfcc[i]))

        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        for i in range(min(8, 20)):
            features.append(np.mean(mfcc_delta[i]))
            features.append(np.std(mfcc_delta[i]))
            features.append(np.mean(mfcc_delta2[i]))
            features.append(np.std(mfcc_delta2[i]))

        # 4. 频谱特征
        spectral_centroid = librosa.feature.spectral_centroid(y=audio_np, sr=self.rate)
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio_np, sr=self.rate)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio_np, sr=self.rate)
        spectral_contrast = librosa.feature.spectral_contrast(y=audio_np, sr=self.rate)
        spectral_flatness = librosa.feature.spectral_flatness(y=audio_np)

        spectral_features = [
            np.mean(spectral_centroid), np.std(spectral_centroid),
            np.mean(spectral_bandwidth), np.std(spectral_bandwidth),
            np.mean(spectral_rolloff), np.std(spectral_rolloff),
            np.mean(spectral_flatness), np.std(spectral_flatness)
        ]
        for i in range(spectral_contrast.shape[0]):
            spectral_features.append(np.mean(spectral_contrast[i]))
            spectral_features.append(np.std(spectral_contrast[i]))
        features.extend(spectral_features)

        # 5. 色度
        chroma = librosa.feature.chroma_stft(y=audio_np, sr=self.rate)
        chroma_cens = librosa.feature.chroma_cens(y=audio_np, sr=self.rate)
        features.extend(np.mean(chroma, axis=1))
        features.extend(np.std(chroma, axis=1))
        features.extend(np.mean(chroma_cens, axis=1))

        # 6. 基频
        try:
            f0, voiced_flag, voiced_probs = librosa.pyin(
                audio_np, fmin=50, fmax=400, sr=self.rate, frame_length=2048, hop_length=512
            )
            f0_valid = f0[~np.isnan(f0)]
            if len(f0_valid) > 0:
                features.append(np.mean(f0_valid))
                features.append(np.std(f0_valid))
                features.append(np.median(f0_valid))
                features.append(len(f0_valid) / len(f0))
            else:
                features.extend([0, 0, 0, 0])
        except:
            features.extend([0, 0, 0, 0])

        # 7. 谐波/冲击
        try:
            harmonic = librosa.effects.harmonic(audio_np)
            percussive = librosa.effects.percussive(audio_np)
            harmonic_energy = np.mean(harmonic ** 2)
            percussive_energy = np.mean(percussive ** 2)
            total_energy = harmonic_energy + percussive_energy + 1e-8
            features.append(harmonic_energy / total_energy)
            features.append(percussive_energy / total_energy)
            features.append(harmonic_energy)
            features.append(percussive_energy)
        except:
            features.extend([0, 0, 0, 0])

        # 8. 频谱变异
        centroid_var = np.std(spectral_centroid) / (np.mean(spectral_centroid) + 1e-8)
        bandwidth_var = np.std(spectral_bandwidth) / (np.mean(spectral_bandwidth) + 1e-8)
        features.extend([centroid_var, bandwidth_var])

        if len(features) < self.feature_dim:
            features.extend([0] * (self.feature_dim - len(features)))
        elif len(features) > self.feature_dim:
            features = features[:self.feature_dim]

        return np.array(features)

    # ---------------- 测试数据加载（支持独立测试目录） ----------------
    def load_test_data(self):
        """
        加载测试数据，优先级：
        1. 若指定了 self.test_data_dir，则扫描该目录下 zh/ 和 en/ 中的所有 .wav 文件，并打乱顺序
        2. 否则，若 use_saved_split=True 且存在 data_split.json，则使用保存的测试集
        3. 否则，扫描 self.data_dir 下的 zh/ 和 en/
        """
        X_test, y_true, file_names = [], [], []

        # --- 新模式：使用独立测试目录 ---
        if self.test_data_dir is not None:
            logging.info(f"使用独立测试目录: {self.test_data_dir}")
            zh_dir = self.test_data_dir / "zh"
            en_dir = self.test_data_dir / "en"

            file_list = []
            if zh_dir.exists():
                for f in zh_dir.rglob("*.wav"):
                    file_list.append((f, 0))
                logging.info(f"扫描到中文文件 {len([x for x in file_list if x[1]==0])} 个")
            else:
                logging.warning(f"中文目录不存在: {zh_dir}")

            if en_dir.exists():
                for f in en_dir.rglob("*.wav"):
                    file_list.append((f, 1))
                logging.info(f"扫描到英文文件 {len([x for x in file_list if x[1]==1])} 个")
            else:
                logging.warning(f"英文目录不存在: {en_dir}")

            # 打乱顺序（保证随机性）
            random.shuffle(file_list)
            logging.info(f"共找到 {len(file_list)} 个测试文件，已打乱顺序")

            for file_path, true_label in file_list:
                audio_np = self.load_audio_file(file_path)
                if audio_np is not None:
                    features = self.extract_features(audio_np)
                    X_test.append(features)
                    y_true.append(true_label)
                    file_names.append(file_path.name)

            if not X_test:
                logging.error("没有找到有效的测试数据")
                return None, None, None

            chinese_count = sum(1 for l in y_true if l == 0)
            english_count = sum(1 for l in y_true if l == 1)
            logging.info(f"有效测试样本: {len(X_test)} (中文 {chinese_count}, 英文 {english_count})")
            return np.array(X_test), np.array(y_true), file_names

        # --- 原有逻辑：使用训练时保存的测试集或扫描原数据目录 ---
        if self.use_saved_split and self.split_info is not None and "test_files" in self.split_info:
            logging.info("使用训练时保存的测试集文件列表")
            test_files = self.split_info["test_files"]
            for item in test_files:
                file_path, true_label = item[0], item[1]
                audio_np = self.load_audio_file(file_path)
                if audio_np is not None:
                    features = self.extract_features(audio_np)
                    X_test.append(features)
                    y_true.append(true_label)
                    file_names.append(Path(file_path).name)
        else:
            logging.info("扫描 zh/ 和 en/ 子目录作为测试集")
            zh_dir = self.data_dir / "zh"
            en_dir = self.data_dir / "en"

            file_list = []
            if zh_dir.exists():
                for f in zh_dir.rglob("*.wav"):
                    file_list.append((f, 0))
            else:
                logging.warning(f"中文目录不存在: {zh_dir}")

            if en_dir.exists():
                for f in en_dir.rglob("*.wav"):
                    file_list.append((f, 1))
            else:
                logging.warning(f"英文目录不存在: {en_dir}")

            for file_path, true_label in file_list:
                audio_np = self.load_audio_file(file_path)
                if audio_np is not None:
                    features = self.extract_features(audio_np)
                    X_test.append(features)
                    y_true.append(true_label)
                    file_names.append(file_path.name)

        if not X_test:
            logging.error("没有找到有效的测试数据")
            return None, None, None

        chinese_count = sum(1 for l in y_true if l == 0)
        english_count = sum(1 for l in y_true if l == 1)
        logging.info(f"共加载 {len(X_test)} 个测试样本 (中文 {chinese_count}, 英文 {english_count})")

        return np.array(X_test), np.array(y_true), file_names

    # ---------------- LID 专用评估指标 ----------------
    @staticmethod
    def compute_eer(y_true_binary, scores):
        fpr, tpr, thresholds = roc_curve(y_true_binary, scores)
        fnr = 1 - tpr
        idx = np.nanargmin(np.abs(fnr - fpr))
        eer = (fpr[idx] + fnr[idx]) / 2.0
        eer_threshold = thresholds[idx]
        return eer, eer_threshold

    @staticmethod
    def compute_cavg(y_true, y_pred_proba, n_classes=2,
                     p_target=0.5, c_miss=1.0, c_fa=1.0):
        y_true = np.asarray(y_true)
        y_pred_proba = np.asarray(y_pred_proba)
        languages = list(range(n_classes))

        cavg_per_lang = []
        for target in languages:
            y_pred = np.argmax(y_pred_proba, axis=1)
            target_mask = (y_true == target)

            n_target = np.sum(target_mask)
            if n_target > 0:
                miss = np.sum((y_pred != target) & target_mask) / n_target
            else:
                miss = 0.0

            fa_list = []
            for non_target in languages:
                if non_target == target:
                    continue
                non_target_mask = (y_true == non_target)
                n_non_target = np.sum(non_target_mask)
                if n_non_target > 0:
                    fa = np.sum((y_pred == target) & non_target_mask) / n_non_target
                    fa_list.append(fa)
            p_fa = np.mean(fa_list) if fa_list else 0.0

            cost = c_miss * p_target * miss + c_fa * (1 - p_target) * p_fa
            cavg_per_lang.append(cost)

        return float(np.mean(cavg_per_lang)), cavg_per_lang

    @staticmethod
    def compute_min_dcf(y_true_binary, scores, p_target=0.5, c_miss=1.0, c_fa=1.0):
        fpr, tpr, thresholds = roc_curve(y_true_binary, scores)
        fnr = 1 - tpr
        dcf = c_miss * p_target * fnr + c_fa * (1 - p_target) * fpr
        c_default = min(c_miss * p_target, c_fa * (1 - p_target))
        min_dcf = np.min(dcf) / c_default if c_default > 0 else np.min(dcf)
        return float(min_dcf)

    def evaluate_lid_metrics(self, y_true, y_pred, y_pred_proba):
        metrics = {}

        metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
        metrics['balanced_accuracy'] = float(balanced_accuracy_score(y_true, y_pred))
        metrics['error_rate'] = 1.0 - metrics['accuracy']

        for avg in ['macro', 'micro', 'weighted']:
            p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
            metrics[f'precision_{avg}'] = float(p)
            metrics[f'recall_{avg}'] = float(r)
            metrics[f'f1_{avg}'] = float(f)

        p, r, f, s = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0,
                                                      labels=[0, 1])
        metrics['per_class'] = {
            '中文': {'precision': float(p[0]), 'recall': float(r[0]), 'f1': float(f[0]), 'support': int(s[0])},
            '英文': {'precision': float(p[1]), 'recall': float(r[1]), 'f1': float(f[1]), 'support': int(s[1])},
        }

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        metrics['confusion_matrix'] = cm.tolist()

        try:
            metrics['mcc'] = float(matthews_corrcoef(y_true, y_pred))
        except Exception:
            metrics['mcc'] = None
        try:
            metrics['cohen_kappa'] = float(cohen_kappa_score(y_true, y_pred))
        except Exception:
            metrics['cohen_kappa'] = None

        try:
            metrics['log_loss'] = float(log_loss(y_true, y_pred_proba, labels=[0, 1]))
        except Exception:
            metrics['log_loss'] = None

        y_true_np = np.asarray(y_true)
        y_proba_np = np.asarray(y_pred_proba)

        scores_en = y_proba_np[:, 1]
        try:
            eer_en, thr_en = self.compute_eer((y_true_np == 1).astype(int), scores_en)
            auc_en = roc_auc_score((y_true_np == 1).astype(int), scores_en)
            ap_en = average_precision_score((y_true_np == 1).astype(int), scores_en)
            min_dcf_en = self.compute_min_dcf((y_true_np == 1).astype(int), scores_en)
        except Exception as e:
            eer_en, thr_en, auc_en, ap_en, min_dcf_en = None, None, None, None, None
            logging.warning(f"英文目标 LID 指标计算失败: {e}")

        scores_zh = y_proba_np[:, 0]
        try:
            eer_zh, thr_zh = self.compute_eer((y_true_np == 0).astype(int), scores_zh)
            auc_zh = roc_auc_score((y_true_np == 0).astype(int), scores_zh)
            ap_zh = average_precision_score((y_true_np == 0).astype(int), scores_zh)
            min_dcf_zh = self.compute_min_dcf((y_true_np == 0).astype(int), scores_zh)
        except Exception as e:
            eer_zh, thr_zh, auc_zh, ap_zh, min_dcf_zh = None, None, None, None, None
            logging.warning(f"中文目标 LID 指标计算失败: {e}")

        eer_list = [x for x in [eer_en, eer_zh] if x is not None]
        avg_eer = float(np.mean(eer_list)) if eer_list else None

        try:
            cavg, cavg_per_lang = self.compute_cavg(y_true_np, y_proba_np, n_classes=2)
        except Exception as e:
            cavg, cavg_per_lang = None, None
            logging.warning(f"Cavg 计算失败: {e}")

        metrics['lid_metrics'] = {
            'EER_中文': float(eer_zh) if eer_zh is not None else None,
            'EER_英文': float(eer_en) if eer_en is not None else None,
            'EER_avg': avg_eer,
            'AUC_中文': float(auc_zh) if auc_zh is not None else None,
            'AUC_英文': float(auc_en) if auc_en is not None else None,
            'AP_中文': float(ap_zh) if ap_zh is not None else None,
            'AP_英文': float(ap_en) if ap_en is not None else None,
            'minDCF_中文': min_dcf_zh,
            'minDCF_英文': min_dcf_en,
            'Cavg': cavg,
            'Cavg_per_language': cavg_per_lang,
            'EER_threshold_中文': float(thr_zh) if thr_zh is not None else None,
            'EER_threshold_英文': float(thr_en) if thr_en is not None else None,
        }

        if cm.sum(axis=1).min() > 0:
            per_class_acc = cm.diagonal() / cm.sum(axis=1)
            metrics['per_class_accuracy'] = {
                '中文': float(per_class_acc[0]),
                '英文': float(per_class_acc[1]),
            }

        return metrics

    # ---------------- 可视化 ----------------
    def plot_curves(self, y_true, y_pred_proba, save_dir):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        y_true_np = np.asarray(y_true)
        y_proba_np = np.asarray(y_pred_proba)

        try:
            fig, ax = plt.subplots(1, 2, figsize=(14, 5))

            for cls_idx, cls_name in [(0, '中文'), (1, '英文')]:
                y_bin = (y_true_np == cls_idx).astype(int)
                scores = y_proba_np[:, cls_idx]
                fpr, tpr, _ = roc_curve(y_bin, scores)
                roc_auc = auc(fpr, tpr)
                ax[0].plot(fpr, tpr, label=f'{cls_name} (AUC={roc_auc:.4f})')

            ax[0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
            ax[0].set_xlabel('False Positive Rate')
            ax[0].set_ylabel('True Positive Rate')
            ax[0].set_title('ROC 曲线')
            ax[0].legend(loc='lower right')
            ax[0].grid(alpha=0.3)

            from scipy.stats import norm
            for cls_idx, cls_name in [(0, '中文'), (1, '英文')]:
                y_bin = (y_true_np == cls_idx).astype(int)
                scores = y_proba_np[:, cls_idx]
                fpr, tpr, _ = roc_curve(y_bin, scores)
                fnr = 1 - tpr
                mask = (fpr > 1e-6) & (fpr < 1 - 1e-6) & (fnr > 1e-6) & (fnr < 1 - 1e-6)
                if mask.sum() > 0:
                    ax[1].plot(norm.ppf(fpr[mask]), norm.ppf(fnr[mask]), label=f'{cls_name}')
            ax[1].set_xlabel('错误接受率 (FAR)')
            ax[1].set_ylabel('错误拒绝率 (FRR)')
            ax[1].set_title('DET 曲线')
            ax[1].legend()
            ax[1].grid(alpha=0.3)

            plt.tight_layout()
            curve_path = save_dir / "roc_det_curves.png"
            plt.savefig(curve_path, dpi=120, bbox_inches='tight')
            plt.close()
            logging.info(f"ROC/DET 曲线已保存: {curve_path}")
        except Exception as e:
            logging.warning(f"绘制 ROC/DET 曲线失败: {e}")

        try:
            y_pred = np.argmax(y_proba_np, axis=1)
            cm = confusion_matrix(y_true_np, y_pred, labels=[0, 1])
            cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

            fig, ax = plt.subplots(1, 2, figsize=(12, 5))

            im1 = ax[0].imshow(cm, cmap='Blues')
            ax[0].set_title('混淆矩阵 (计数)')
            ax[0].set_xticks([0, 1]); ax[0].set_yticks([0, 1])
            ax[0].set_xticklabels(['中文', '英文']); ax[0].set_yticklabels(['中文', '英文'])
            ax[0].set_xlabel('预测'); ax[0].set_ylabel('真实')
            for i in range(2):
                for j in range(2):
                    ax[0].text(j, i, str(cm[i, j]), ha='center', va='center',
                              color='white' if cm[i, j] > cm.max()/2 else 'black', fontsize=14)
            plt.colorbar(im1, ax=ax[0])

            im2 = ax[1].imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
            ax[1].set_title('混淆矩阵 (归一化)')
            ax[1].set_xticks([0, 1]); ax[1].set_yticks([0, 1])
            ax[1].set_xticklabels(['中文', '英文']); ax[1].set_yticklabels(['中文', '英文'])
            ax[1].set_xlabel('预测'); ax[1].set_ylabel('真实')
            for i in range(2):
                for j in range(2):
                    ax[1].text(j, i, f"{cm_norm[i, j]:.3f}", ha='center', va='center',
                              color='white' if cm_norm[i, j] > 0.5 else 'black', fontsize=14)
            plt.colorbar(im2, ax=ax[1])

            plt.tight_layout()
            cm_path = save_dir / "confusion_matrix.png"
            plt.savefig(cm_path, dpi=120, bbox_inches='tight')
            plt.close()
            logging.info(f"混淆矩阵图已保存: {cm_path}")
        except Exception as e:
            logging.warning(f"绘制混淆矩阵失败: {e}")

    # ---------------- 主测试流程 ----------------
    def run_comprehensive_test(self):
        print("=" * 70)
        print("中英文语音 LID 模型综合测试")
        print("=" * 70)

        logging.info("加载测试数据...")
        X_test, y_true, file_names = self.load_test_data()
        if X_test is None:
            return False

        X_test_scaled = self.scaler.transform(X_test)
        if self.feature_selector is not None:
            X_test_scaled = self.feature_selector.transform(X_test_scaled)
            logging.info(f"应用特征选择，特征维度: {X_test_scaled.shape[1]}")

        logging.info("正在预测...")
        y_pred_proba = self.classifier.predict_proba(X_test_scaled)
        # 应用自定义阈值生成预测标签
        y_pred = (y_pred_proba[:, 1] >= self.threshold_en).astype(int)

        logging.info("计算评估指标...")
        metrics = self.evaluate_lid_metrics(y_true, y_pred, y_pred_proba)

        self.test_results = {
            'threshold_en': self.threshold_en,  # 记录使用的阈值
            'metrics': metrics,
            'predictions': [
                {
                    'filename': fn,
                    'true_label': int(t),
                    'pred_label': int(p),
                    'confidence': float(np.max(proba)),
                    'proba_zh': float(proba[0]),
                    'proba_en': float(proba[1]),
                }
                for fn, t, p, proba in zip(file_names, y_true, y_pred, y_pred_proba)
            ],
            'total_samples': int(len(y_true)),
            'chinese_samples': int(np.sum(np.asarray(y_true) == 0)),
            'english_samples': int(np.sum(np.asarray(y_true) == 1)),
        }

        self._print_test_results()
        self.plot_curves(y_true, y_pred_proba, self.model_dir)
        self._save_error_analysis(file_names, y_true, y_pred, y_pred_proba)

        return True

    def _print_test_results(self):
        m = self.test_results['metrics']
        total = self.test_results['total_samples']
        zh_n = self.test_results['chinese_samples']
        en_n = self.test_results['english_samples']

        print(f"\n【决策阈值】")
        print(f"  判定为英文的概率下限: {self.threshold_en:.2f}")

        print(f"\n【测试样本统计】")
        print(f"  总样本数: {total}")
        print(f"  中文样本: {zh_n}")
        print(f"  英文样本: {en_n}")

        print(f"\n【基础分类指标】")
        print(f"  Accuracy (准确率):          {m['accuracy']:.4f} ({m['accuracy']*100:.2f}%)")
        print(f"  Balanced Accuracy (平衡准确率): {m['balanced_accuracy']:.4f}")
        print(f"  Error Rate (错误率):        {m['error_rate']:.4f} ({m['error_rate']*100:.2f}%)")

        print(f"\n【Precision / Recall / F1 - 不同平均方式】")
        print(f"  Macro    P/R/F1:   {m['precision_macro']:.4f} / {m['recall_macro']:.4f} / {m['f1_macro']:.4f}")
        print(f"  Micro    P/R/F1:   {m['precision_micro']:.4f} / {m['recall_micro']:.4f} / {m['f1_micro']:.4f}")
        print(f"  Weighted P/R/F1:   {m['precision_weighted']:.4f} / {m['recall_weighted']:.4f} / {m['f1_weighted']:.4f}")

        print(f"\n【每类指标】")
        for lang, d in m['per_class'].items():
            print(f"  {lang}: Precision={d['precision']:.4f}, Recall={d['recall']:.4f}, "
                  f"F1={d['f1']:.4f}, Support={d['support']}")

        if 'per_class_accuracy' in m:
            print(f"\n【每类识别率 (Recall)】")
            for lang, acc in m['per_class_accuracy'].items():
                print(f"  {lang}: {acc:.4f} ({acc*100:.2f}%)")

        print(f"\n【一致性指标】")
        if m['mcc'] is not None:
            print(f"  Matthews 相关系数 (MCC): {m['mcc']:.4f}")
        if m['cohen_kappa'] is not None:
            print(f"  Cohen's Kappa:           {m['cohen_kappa']:.4f}")
        if m['log_loss'] is not None:
            print(f"  Log Loss:                {m['log_loss']:.4f}")

        print(f"\n【LID 专用指标】")
        lid = m['lid_metrics']
        print(f"  EER (等错误率):")
        print(f"    中文为目标:  {self._fmt(lid['EER_中文'])}")
        print(f"    英文为目标:  {self._fmt(lid['EER_英文'])}")
        print(f"    平均 EER:    {self._fmt(lid['EER_avg'])}")
        print(f"  AUC (ROC曲线下面积):")
        print(f"    中文为目标:  {self._fmt(lid['AUC_中文'])}")
        print(f"    英文为目标:  {self._fmt(lid['AUC_英文'])}")
        print(f"  AP (PR曲线下面积):")
        print(f"    中文为目标:  {self._fmt(lid['AP_中文'])}")
        print(f"    英文为目标:  {self._fmt(lid['AP_英文'])}")
        print(f"  minDCF (最小检测代价, p_target=0.5):")
        print(f"    中文为目标:  {self._fmt(lid['minDCF_中文'])}")
        print(f"    英文为目标:  {self._fmt(lid['minDCF_英文'])}")
        print(f"  Cavg (平均检测代价): {self._fmt(lid['Cavg'])}")

        print(f"\n【混淆矩阵】")
        cm = np.asarray(m['confusion_matrix'])
        print(f"              预测中文    预测英文")
        print(f"  真实中文    {cm[0][0]:^10}  {cm[0][1]:^10}")
        print(f"  真实英文    {cm[1][0]:^10}  {cm[1][1]:^10}")

    @staticmethod
    def _fmt(v):
        return f"{v:.4f}" if isinstance(v, (int, float)) else "N/A"

    def _save_error_analysis(self, file_names, y_true, y_pred, y_pred_proba):
        error_samples = []
        for filename, true_label, pred_label, proba in zip(
                file_names, y_true, y_pred, y_pred_proba):
            if true_label != pred_label:
                error_samples.append({
                    'filename': filename,
                    'true_language': '中文' if true_label == 0 else '英文',
                    'predicted_language': '中文' if pred_label == 0 else '英文',
                    'confidence': float(np.max(proba)),
                    'proba_zh': float(proba[0]),
                    'proba_en': float(proba[1]),
                })

        error_report_path = self.model_dir / "error_analysis.txt"
        with open(error_report_path, 'w', encoding='utf-8') as f:
            f.write("错误分类样本分析报告\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"决策阈值：英文概率 >= {self.threshold_en:.2f} 判为英文\n\n")
            f.write(f"总样本数: {len(y_true)}\n")
            f.write(f"总错误数: {len(error_samples)}\n")
            if len(y_true) > 0:
                f.write(f"错误率: {len(error_samples) / len(y_true):.4f}\n\n")
            f.write("错误样本详情:\n")
            f.write("-" * 40 + "\n")
            for i, error in enumerate(error_samples, 1):
                f.write(f"{i}. 文件: {error['filename']}\n")
                f.write(f"   真实语种: {error['true_language']}\n")
                f.write(f"   预测语种: {error['predicted_language']}\n")
                f.write(f"   置信度: {error['confidence']:.4f}\n")
                f.write(f"   概率分布: 中文={error['proba_zh']:.4f}, 英文={error['proba_en']:.4f}\n\n")

        if error_samples:
            logging.info(f"错误分析报告已保存: {error_report_path}")
            print(f"\n【错误样本（前5个）】")
            for i, error in enumerate(error_samples[:5], 1):
                print(f"  {i}. {error['filename']} | 真实:{error['true_language']} -> "
                      f"预测:{error['predicted_language']} (置信度:{error['confidence']:.4f})")
        else:
            print("\n🎉 所有测试样本均分类正确！")

    def save_test_report(self):
        json_path = self.model_dir / "test_report.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.test_results, f, ensure_ascii=False, indent=2)
        logging.info(f"JSON 测试报告已保存: {json_path}")

        txt_path = self.model_dir / "test_report.txt"
        m = self.test_results['metrics']
        lid = m['lid_metrics']

        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("中英文语音 LID 模型测试报告\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"测试数据目录: {self.test_data_dir if self.test_data_dir else self.data_dir}\n")
            f.write(f"模型目录:     {self.model_dir}\n")
            f.write(f"音频时长:     {self.target_duration} 秒\n")
            f.write(f"特征维度:     {self.feature_dim}\n")
            f.write(f"决策阈值:     英文概率 >= {self.threshold_en:.2f} 判为英文\n\n")

            f.write("样本统计:\n")
            f.write(f"  总样本数: {self.test_results['total_samples']}\n")
            f.write(f"  中文:     {self.test_results['chinese_samples']}\n")
            f.write(f"  英文:     {self.test_results['english_samples']}\n\n")

            f.write("基础分类指标:\n")
            f.write(f"  Accuracy:          {m['accuracy']:.4f}\n")
            f.write(f"  Balanced Accuracy: {m['balanced_accuracy']:.4f}\n")
            f.write(f"  Error Rate:        {m['error_rate']:.4f}\n\n")

            f.write("Precision / Recall / F1:\n")
            for avg in ['macro', 'micro', 'weighted']:
                f.write(f"  {avg:>8} -> P={m[f'precision_{avg}']:.4f}, "
                        f"R={m[f'recall_{avg}']:.4f}, F1={m[f'f1_{avg}']:.4f}\n")
            f.write("\n")

            f.write("每类指标:\n")
            for lang, d in m['per_class'].items():
                f.write(f"  {lang}: P={d['precision']:.4f}, R={d['recall']:.4f}, "
                        f"F1={d['f1']:.4f}, Support={d['support']}\n")
            f.write("\n")

            f.write("一致性指标:\n")
            f.write(f"  MCC:          {self._fmt(m['mcc'])}\n")
            f.write(f"  Cohen Kappa:  {self._fmt(m['cohen_kappa'])}\n")
            f.write(f"  Log Loss:     {self._fmt(m['log_loss'])}\n\n")

            f.write("LID 专用指标:\n")
            f.write(f"  EER(中文):    {self._fmt(lid['EER_中文'])}\n")
            f.write(f"  EER(英文):    {self._fmt(lid['EER_英文'])}\n")
            f.write(f"  EER(avg):     {self._fmt(lid['EER_avg'])}\n")
            f.write(f"  AUC(中文):    {self._fmt(lid['AUC_中文'])}\n")
            f.write(f"  AUC(英文):    {self._fmt(lid['AUC_英文'])}\n")
            f.write(f"  AP(中文):     {self._fmt(lid['AP_中文'])}\n")
            f.write(f"  AP(英文):     {self._fmt(lid['AP_英文'])}\n")
            f.write(f"  minDCF(中文): {self._fmt(lid['minDCF_中文'])}\n")
            f.write(f"  minDCF(英文): {self._fmt(lid['minDCF_英文'])}\n")
            f.write(f"  Cavg:         {self._fmt(lid['Cavg'])}\n\n")

            cm = np.asarray(m['confusion_matrix'])
            f.write("混淆矩阵:\n")
            f.write(f"              预测中文    预测英文\n")
            f.write(f"  真实中文    {cm[0][0]:^10}  {cm[0][1]:^10}\n")
            f.write(f"  真实英文    {cm[1][0]:^10}  {cm[1][1]:^10}\n")

        logging.info(f"TXT 测试报告已保存: {txt_path}")

    def predict_single_file(self, file_path):
        try:
            audio_np = self.load_audio_file(Path(file_path))
            if audio_np is None:
                return None
            features = self.extract_features(audio_np)
            features_scaled = self.scaler.transform([features])
            if self.feature_selector is not None:
                features_scaled = self.feature_selector.transform(features_scaled)
            prediction = self.classifier.predict(features_scaled)[0]
            probability = self.classifier.predict_proba(features_scaled)[0]
            return {
                'prediction': int(prediction),
                'probability': probability.tolist(),
                'language': '中文' if prediction == 0 else '英文',
                'confidence': float(np.max(probability))
            }
        except Exception as e:
            logging.error(f"预测文件 {file_path} 失败: {e}")
            return None


def main():
    # ===== 请根据您的实际路径修改以下两个变量 =====
    model_dir = r"E:/Robotarm/models/language_detector"
    # 新的独立测试集目录，包含 zh/ 和 en/ 子文件夹
    test_data_dir = r"E:\Robotarm\audio_data\myself\test"
    # ===========================================

    print("=" * 70)
    print("中英文语音 LID 模型测试系统")
    print("=" * 70)
    print(f"模型目录: {model_dir}")
    print(f"测试数据目录: {test_data_dir}")
    print("测试模式: 使用独立测试目录（自动扫描 zh/ 和 en/ 文件夹并打乱顺序）")

    try:
        # 使用 test_data_dir 参数，将忽略 use_saved_split
        # 可通过 threshold_en 调整决策阈值（例如 0.6 则英文收紧，中文相对放宽）
        tester = LanguageModelTester(
            model_dir=model_dir,
            test_data_dir=test_data_dir,      # 关键：传入独立测试目录
            use_saved_split=False,             # 该参数将被忽略
            threshold_en=0.6                   # 示例：英文阈值设为0.6，中文相对放宽
        )

        success = tester.run_comprehensive_test()

        if success:
            tester.save_test_report()
            print("\n" + "=" * 70)
            print("测试完成！输出文件:")
            print(f"  - {model_dir}/test_report.txt  (文本报告)")
            print(f"  - {model_dir}/test_report.json (JSON报告)")
            print(f"  - {model_dir}/error_analysis.txt (错误分析)")
            print(f"  - {model_dir}/roc_det_curves.png (ROC/DET曲线)")
            print(f"  - {model_dir}/confusion_matrix.png (混淆矩阵)")
            print("=" * 70)

            if tester.classifier is not None:
                print(f"使用模型: {type(tester.classifier).__name__}")
        else:
            print("\n测试失败！请检查日志。")

    except Exception as e:
        logging.error(f"测试发生错误: {e}")
        import traceback
        logging.error(traceback.format_exc())


if __name__ == "__main__":
    main()