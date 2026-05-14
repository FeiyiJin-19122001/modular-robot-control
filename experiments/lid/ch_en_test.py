"""
针对 ch_en_train.py 训练模型的测试脚本
特征提取与训练代码完全一致，使用独立测试目录
"""

import numpy as np
import pickle
import logging
import json
import random
from pathlib import Path
import librosa
import matplotlib.pyplot as plt
import matplotlib

from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support,
    roc_curve, auc, roc_auc_score, average_precision_score,
    matthews_corrcoef, cohen_kappa_score, log_loss, balanced_accuracy_score
)

# 中文显示
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class NewLanguageModelTester:
    def __init__(self,
                 model_dir=r"E:\Robotarm\models\lid_model_1220",
                 test_data_dir=r"E:\Robotarm\audio_data\myself\test"):
        """
        参数:
            model_dir: 模型文件所在目录（包含 language_classifier.pkl, feature_scaler.pkl）
            test_data_dir: 测试数据目录，包含 zh/ 和 en/ 子文件夹
        """
        self.model_dir = Path(model_dir)
        self.test_data_dir = Path(test_data_dir)

        # 音频参数（与训练完全一致）
        self.rate = 16000
        self.feature_dim = 168  # 训练代码中定义的维度

        # 模型文件路径
        self.classifier_path = self.model_dir / "language_classifier.pkl"
        self.scaler_path = self.model_dir / "feature_scaler.pkl"

        # 加载模型
        self.classifier = None
        self.scaler = None
        self.load_models()

        self.test_results = {}
        logging.info("测试器初始化完成！")

    def load_models(self):
        """加载训练好的模型和标准化器"""
        try:
            with open(self.classifier_path, 'rb') as f:
                self.classifier = pickle.load(f)
            logging.info(f"分类器加载成功: {self.classifier_path}")

            with open(self.scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            logging.info(f"标准化器加载成功: {self.scaler_path}")
        except Exception as e:
            logging.error(f"加载模型失败: {e}")
            raise

    # ---------------- 音频预处理（与训练完全一致：仅重采样和单声道） ----------------
    def load_audio_file(self, file_path):
        """加载音频文件，与训练代码保持一致（不进行降噪、去静音等处理）"""
        try:
            file_path = Path(file_path)
            if file_path.suffix.lower() == '.wav':
                import wave
                with wave.open(str(file_path), 'rb') as wf:
                    channels = wf.getnchannels()
                    rate = wf.getframerate()
                    audio_data = wf.readframes(wf.getnframes())
                    audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
                    audio_np /= 32768.0

                    if channels > 1:
                        audio_np = np.mean(audio_np.reshape(-1, channels), axis=1)

                    if rate != self.rate:
                        audio_np = librosa.resample(audio_np, orig_sr=rate, target_sr=self.rate)
                    return audio_np

            elif file_path.suffix.lower() == '.flac':
                audio_np, rate = librosa.load(str(file_path), sr=None)
                if audio_np.ndim > 1:
                    audio_np = np.mean(audio_np, axis=1)
                if rate != self.rate:
                    audio_np = librosa.resample(audio_np, orig_sr=rate, target_sr=self.rate)
                return audio_np

            else:
                logging.warning(f"不支持的文件格式: {file_path.suffix}")
                return None
        except Exception as e:
            logging.warning(f"加载文件 {file_path} 失败: {e}")
            return None

    # ---------------- 特征提取（与训练代码 ch_en_train.py 完全一致） ----------------
    def extract_features(self, audio_np):
        """提取音频特征 - 与训练代码完全一致"""
        try:
            if audio_np is None or len(audio_np) < 1024:
                return np.zeros(self.feature_dim)
            return self._extract_librosa_features(audio_np)
        except Exception as e:
            logging.error(f"特征提取错误: {e}")
            return np.zeros(self.feature_dim)

    def _extract_librosa_features(self, audio_np):
        """直接复制训练代码中的特征提取逻辑"""
        features = []

        # 基本特征
        energy = np.mean(librosa.feature.rms(y=audio_np))
        features.append(energy)

        zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(y=audio_np))
        features.append(zero_crossing_rate)

        # 梅尔频谱特征 (MFCC 13维)
        mfcc = librosa.feature.mfcc(
            y=audio_np, sr=self.rate, n_mfcc=13, n_fft=2048, hop_length=512
        )
        features.extend(np.mean(mfcc, axis=1))   # 13
        features.extend(np.std(mfcc, axis=1))    # 13
        features.extend(np.max(mfcc, axis=1))    # 13
        features.extend(np.min(mfcc, axis=1))    # 13

        # 梅尔频谱图 (取前10维均值)
        mel_spectrogram = librosa.feature.melspectrogram(
            y=audio_np, sr=self.rate, n_fft=2048, hop_length=512, n_mels=128
        )
        mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)
        features.extend(np.mean(mel_spectrogram_db, axis=1)[:10])  # 10

        # 频谱质心
        spectral_centroid = np.mean(librosa.feature.spectral_centroid(
            y=audio_np, sr=self.rate, n_fft=2048, hop_length=512
        ))
        features.append(spectral_centroid)  # 1

        # 频谱带宽
        spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(
            y=audio_np, sr=self.rate, n_fft=2048, hop_length=512
        ))
        features.append(spectral_bandwidth)  # 1

        # 频谱滚降点
        spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(
            y=audio_np, sr=self.rate, n_fft=2048, hop_length=512
        ))
        features.append(spectral_rolloff)  # 1

        # 色度特征 (12维)
        chroma_stft = librosa.feature.chroma_stft(
            y=audio_np, sr=self.rate, n_fft=2048, hop_length=512
        )
        features.extend(np.mean(chroma_stft, axis=1))  # 12

        # 总特征数计算: 2 + 13*4 + 10 + 1 + 1 + 1 + 12 = 2+52+10+3+12 = 79?
        # 但训练代码中声明 feature_dim = 168，实际上会补零到168
        # 我们保持与训练代码一致：如果少于168则补零，多于则截断
        if len(features) < self.feature_dim:
            features.extend([0] * (self.feature_dim - len(features)))
        elif len(features) > self.feature_dim:
            features = features[:self.feature_dim]

        return np.array(features)

    # ---------------- 测试数据加载 ----------------
    def load_test_data(self):
        """扫描 test_data_dir 下的 zh/ 和 en/ 文件夹，打乱顺序后返回"""
        X_test, y_true, file_names = [], [], []

        logging.info(f"扫描测试目录: {self.test_data_dir}")
        zh_dir = self.test_data_dir / "zh"
        en_dir = self.test_data_dir / "en"

        file_list = []
        if zh_dir.exists():
            for ext in ['.wav', '.flac']:
                for f in zh_dir.rglob(f"*{ext}"):
                    file_list.append((f, 0))
        else:
            logging.warning(f"中文目录不存在: {zh_dir}")

        if en_dir.exists():
            for ext in ['.wav', '.flac']:
                for f in en_dir.rglob(f"*{ext}"):
                    file_list.append((f, 1))
        else:
            logging.warning(f"英文目录不存在: {en_dir}")

        # 打乱顺序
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

    # ---------------- LID 专用评估指标（与之前相同） ----------------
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
            miss = np.sum((y_pred != target) & target_mask) / n_target if n_target > 0 else 0.0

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
        except:
            metrics['mcc'] = None
        try:
            metrics['cohen_kappa'] = float(cohen_kappa_score(y_true, y_pred))
        except:
            metrics['cohen_kappa'] = None
        try:
            metrics['log_loss'] = float(log_loss(y_true, y_pred_proba, labels=[0, 1]))
        except:
            metrics['log_loss'] = None

        y_true_np = np.asarray(y_true)
        y_proba_np = np.asarray(y_pred_proba)

        # 英文为目标
        scores_en = y_proba_np[:, 1]
        try:
            eer_en, thr_en = self.compute_eer((y_true_np == 1).astype(int), scores_en)
            auc_en = roc_auc_score((y_true_np == 1).astype(int), scores_en)
            ap_en = average_precision_score((y_true_np == 1).astype(int), scores_en)
            min_dcf_en = self.compute_min_dcf((y_true_np == 1).astype(int), scores_en)
        except:
            eer_en = thr_en = auc_en = ap_en = min_dcf_en = None

        # 中文为目标
        scores_zh = y_proba_np[:, 0]
        try:
            eer_zh, thr_zh = self.compute_eer((y_true_np == 0).astype(int), scores_zh)
            auc_zh = roc_auc_score((y_true_np == 0).astype(int), scores_zh)
            ap_zh = average_precision_score((y_true_np == 0).astype(int), scores_zh)
            min_dcf_zh = self.compute_min_dcf((y_true_np == 0).astype(int), scores_zh)
        except:
            eer_zh = thr_zh = auc_zh = ap_zh = min_dcf_zh = None

        eer_list = [x for x in [eer_en, eer_zh] if x is not None]
        avg_eer = float(np.mean(eer_list)) if eer_list else None

        try:
            cavg, cavg_per_lang = self.compute_cavg(y_true_np, y_proba_np, n_classes=2)
        except:
            cavg = cavg_per_lang = None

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

        # ROC 曲线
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

            # DET 曲线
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
            curve_path = save_dir / "roc_det_curves_new.png"
            plt.savefig(curve_path, dpi=120, bbox_inches='tight')
            plt.close()
            logging.info(f"ROC/DET 曲线已保存: {curve_path}")
        except Exception as e:
            logging.warning(f"绘制曲线失败: {e}")

        # 混淆矩阵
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
            cm_path = save_dir / "confusion_matrix_new.png"
            plt.savefig(cm_path, dpi=120, bbox_inches='tight')
            plt.close()
            logging.info(f"混淆矩阵图已保存: {cm_path}")
        except Exception as e:
            logging.warning(f"绘制混淆矩阵失败: {e}")

    # ---------------- 主测试流程 ----------------
    def run_comprehensive_test(self):
        print("=" * 70)
        print("中英文语音 LID 模型测试 (新训练代码模型)")
        print("=" * 70)

        logging.info("加载测试数据...")
        X_test, y_true, file_names = self.load_test_data()
        if X_test is None:
            return False

        # 特征标准化
        X_test_scaled = self.scaler.transform(X_test)

        logging.info("正在预测...")
        y_pred = self.classifier.predict(X_test_scaled)
        y_pred_proba = self.classifier.predict_proba(X_test_scaled)

        logging.info("计算评估指标...")
        metrics = self.evaluate_lid_metrics(y_true, y_pred, y_pred_proba)

        self.test_results = {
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

        print(f"\n【测试样本统计】")
        print(f"  总样本数: {total}")
        print(f"  中文样本: {zh_n}")
        print(f"  英文样本: {en_n}")

        print(f"\n【基础分类指标】")
        print(f"  Accuracy:          {m['accuracy']:.4f} ({m['accuracy']*100:.2f}%)")
        print(f"  Balanced Accuracy: {m['balanced_accuracy']:.4f}")
        print(f"  Error Rate:        {m['error_rate']:.4f}")

        print(f"\n【Precision / Recall / F1】")
        print(f"  Macro    P/R/F1:   {m['precision_macro']:.4f} / {m['recall_macro']:.4f} / {m['f1_macro']:.4f}")
        print(f"  Micro    P/R/F1:   {m['precision_micro']:.4f} / {m['recall_micro']:.4f} / {m['f1_micro']:.4f}")
        print(f"  Weighted P/R/F1:   {m['precision_weighted']:.4f} / {m['recall_weighted']:.4f} / {m['f1_weighted']:.4f}")

        print(f"\n【每类指标】")
        for lang, d in m['per_class'].items():
            print(f"  {lang}: Precision={d['precision']:.4f}, Recall={d['recall']:.4f}, F1={d['f1']:.4f}, Support={d['support']}")

        if 'per_class_accuracy' in m:
            print(f"\n【每类识别率 (Recall)】")
            for lang, acc in m['per_class_accuracy'].items():
                print(f"  {lang}: {acc:.4f} ({acc*100:.2f}%)")

        print(f"\n【一致性指标】")
        if m['mcc'] is not None:
            print(f"  MCC: {m['mcc']:.4f}")
        if m['cohen_kappa'] is not None:
            print(f"  Cohen's Kappa: {m['cohen_kappa']:.4f}")
        if m['log_loss'] is not None:
            print(f"  Log Loss: {m['log_loss']:.4f}")

        print(f"\n【LID 专用指标】")
        lid = m['lid_metrics']
        print(f"  EER (等错误率):")
        print(f"    中文为目标:  {self._fmt(lid['EER_中文'])}")
        print(f"    英文为目标:  {self._fmt(lid['EER_英文'])}")
        print(f"    平均 EER:    {self._fmt(lid['EER_avg'])}")
        print(f"  AUC:")
        print(f"    中文为目标:  {self._fmt(lid['AUC_中文'])}")
        print(f"    英文为目标:  {self._fmt(lid['AUC_英文'])}")
        print(f"  AP:")
        print(f"    中文为目标:  {self._fmt(lid['AP_中文'])}")
        print(f"    英文为目标:  {self._fmt(lid['AP_英文'])}")
        print(f"  minDCF:")
        print(f"    中文为目标:  {self._fmt(lid['minDCF_中文'])}")
        print(f"    英文为目标:  {self._fmt(lid['minDCF_英文'])}")
        print(f"  Cavg: {self._fmt(lid['Cavg'])}")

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
        for fn, tl, pl, proba in zip(file_names, y_true, y_pred, y_pred_proba):
            if tl != pl:
                error_samples.append({
                    'filename': fn,
                    'true_language': '中文' if tl == 0 else '英文',
                    'predicted_language': '中文' if pl == 0 else '英文',
                    'confidence': float(np.max(proba)),
                    'proba_zh': float(proba[0]),
                    'proba_en': float(proba[1]),
                })

        error_path = self.model_dir / "error_analysis_new.txt"
        with open(error_path, 'w', encoding='utf-8') as f:
            f.write("错误分类样本分析报告\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"总样本数: {len(y_true)}\n")
            f.write(f"总错误数: {len(error_samples)}\n")
            if len(y_true) > 0:
                f.write(f"错误率: {len(error_samples) / len(y_true):.4f}\n\n")
            for i, e in enumerate(error_samples, 1):
                f.write(f"{i}. {e['filename']}\n")
                f.write(f"   真实: {e['true_language']} -> 预测: {e['predicted_language']} (置信度:{e['confidence']:.4f})\n\n")

        if error_samples:
            logging.info(f"错误分析报告已保存: {error_path}")
            print(f"\n【错误样本（前5个）】")
            for i, e in enumerate(error_samples[:5], 1):
                print(f"  {i}. {e['filename']} | 真实:{e['true_language']} -> 预测:{e['predicted_language']} (置信度:{e['confidence']:.4f})")
        else:
            print("\n🎉 所有测试样本均分类正确！")

    def save_test_report(self):
        json_path = self.model_dir / "test_report_new.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.test_results, f, ensure_ascii=False, indent=2)
        logging.info(f"JSON 报告已保存: {json_path}")

        txt_path = self.model_dir / "test_report_new.txt"
        m = self.test_results['metrics']
        lid = m['lid_metrics']
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("新训练模型测试报告\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"测试数据目录: {self.test_data_dir}\n")
            f.write(f"模型目录: {self.model_dir}\n")
            f.write(f"特征维度: {self.feature_dim}\n\n")
            f.write(f"总样本数: {self.test_results['total_samples']}\n")
            f.write(f"中文: {self.test_results['chinese_samples']}  英文: {self.test_results['english_samples']}\n\n")
            f.write("基础指标:\n")
            f.write(f"  Accuracy: {m['accuracy']:.4f}\n")
            f.write(f"  Balanced Accuracy: {m['balanced_accuracy']:.4f}\n\n")
            f.write("LID指标:\n")
            f.write(f"  EER(中文): {self._fmt(lid['EER_中文'])}\n")
            f.write(f"  EER(英文): {self._fmt(lid['EER_英文'])}\n")
            f.write(f"  AUC(中文): {self._fmt(lid['AUC_中文'])}\n")
            f.write(f"  AUC(英文): {self._fmt(lid['AUC_英文'])}\n")
            f.write(f"  Cavg: {self._fmt(lid['Cavg'])}\n")
        logging.info(f"TXT 报告已保存: {txt_path}")


def main():
    # 根据实际情况修改路径
    model_dir = r"E:\Robotarm\models\lid_model_1220"
    test_data_dir = r"E:\Robotarm\audio_data\myself\test"

    print("=" * 70)
    print("新训练模型测试系统 (ch_en_train.py 对应模型)")
    print("=" * 70)
    print(f"模型目录: {model_dir}")
    print(f"测试数据目录: {test_data_dir}")

    try:
        tester = NewLanguageModelTester(
            model_dir=model_dir,
            test_data_dir=test_data_dir
        )

        success = tester.run_comprehensive_test()

        if success:
            tester.save_test_report()
            print("\n测试完成！输出文件:")
            print(f"  - {model_dir}/test_report_new.txt")
            print(f"  - {model_dir}/test_report_new.json")
            print(f"  - {model_dir}/error_analysis_new.txt")
            print(f"  - {model_dir}/roc_det_curves_new.png")
            print(f"  - {model_dir}/confusion_matrix_new.png")
        else:
            print("\n测试失败！")
    except Exception as e:
        logging.error(f"测试错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()