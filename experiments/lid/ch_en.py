import pyaudio
import wave
import numpy as np
import os
import pickle
import warnings
import logging
from pathlib import Path
import librosa
import collections
import subprocess
import sys

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
warnings.filterwarnings('ignore')

# 尝试导入其他库
try:
    from sklearn.preprocessing import StandardScaler

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logging.warning("scikit-learn 不可用，将使用规则方法")

try:
    import speech_recognition as sr

    SPEECHREC_AVAILABLE = True
except ImportError:
    SPEECHREC_AVAILABLE = False
    logging.warning("speech_recognition 不可用，将跳过语音识别方法")


# 检查ffmpeg（加载mp3/m4a需要）
def check_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        logging.warning("未检测到ffmpeg，mp3/m4a格式可能无法加载！请安装ffmpeg：\n"
                        "Windows: 下载ffmpeg并添加到环境变量\n"
                        "Linux: sudo apt install ffmpeg\n"
                        "Mac: brew install ffmpeg")
        return False


FFMPEG_AVAILABLE = check_ffmpeg()


class LanguageDetector:
    def __init__(self, model_dir="E:/Robotarm/models/lid_model_plus", use_online=False):
        # 音频参数
        self.channels = 1
        self.rate = 16000  # 常用语音采样率
        self.max_duration = 3  # 最大处理时长(秒)
        self.max_samples = self.rate * self.max_duration  # 3秒对应的样本数

        # 是否使用在线方法
        self.use_online = use_online

        # 模型目录
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)

        # 特征维度
        self.feature_dim = 168

        # 投票系统
        self.vote_history = collections.deque(maxlen=5)

        # 初始化分类器和标准化器路径
        self.classifier_path = self.model_dir / "language_classifier.pkl"
        self.scaler_path = self.model_dir / "feature_scaler.pkl"

        # 初始化分类器和标准化器
        self.classifier = None
        self.scaler = None

        # 加载分类器
        self.load_classifier()

        logging.info(f"语言检测器初始化完成！模式: {'在线' if use_online else '离线'}")

    def load_classifier(self):
        """加载训练好的分类器"""
        if not SKLEARN_AVAILABLE:
            self.classifier = None
            self.scaler = None
            logging.info("scikit-learn 不可用，无法加载分类器")
            return

        try:
            # 尝试加载已有的分类器
            if self.classifier_path.exists() and self.scaler_path.exists():
                with open(self.classifier_path, 'rb') as f:
                    self.classifier = pickle.load(f)
                with open(self.scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                logging.info("已加载已有的分类器")
                return
        except Exception as e:
            logging.warning(f"加载分类器失败: {e}")

        logging.error("没有找到可用的分类器，请先训练模型")
        self.classifier = None
        self.scaler = None

    def load_audio_file(self, file_path):
        """加载音频文件，支持wav/flac/mp3/m4a，超过3秒只取前3秒"""
        file_path = Path(file_path)
        if not file_path.exists():
            logging.error(f"文件不存在: {file_path}")
            return None, None

        try:
            # 统一使用librosa加载所有格式（兼容mp3/m4a）
            audio_np, rate = librosa.load(
                str(file_path),
                sr=None,
                duration=self.max_duration,  # 只加载前3秒
                mono=False  # 先保留原声道，后续转单声道
            )

            # 转换为单声道
            if audio_np.ndim > 1:
                audio_np = np.mean(audio_np, axis=1)

            # 重采样到目标采样率
            if rate != self.rate:
                audio_np = librosa.resample(audio_np, orig_sr=rate, target_sr=self.rate)

            # 确保不超过最大样本数
            if len(audio_np) > self.max_samples:
                audio_np = audio_np[:self.max_samples]

            # 归一化到[-1, 1]
            audio_np = audio_np.astype(np.float32)
            max_val = np.max(np.abs(audio_np))
            if max_val > 0:
                audio_np /= max_val

            # 转换为PCM格式（用于语音识别）
            audio_data = (audio_np * 32768).astype(np.int16).tobytes()

            return audio_np, audio_data

        except Exception as e:
            logging.warning(f"加载文件 {file_path} 失败: {e}")
            return None, None

    def extract_features(self, audio_np):
        """提取音频特征"""
        try:
            if audio_np is None or len(audio_np) < 1024:
                return np.zeros(self.feature_dim)

            return self._extract_librosa_features(audio_np)

        except Exception as e:
            logging.error(f"特征提取错误: {e}")
            return np.zeros(self.feature_dim)

    def _extract_librosa_features(self, audio_np):
        """使用librosa提取完整特征集"""
        features = []

        # 基本特征
        energy = np.mean(librosa.feature.rms(y=audio_np))
        features.append(energy)

        zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(y=audio_np))
        features.append(zero_crossing_rate)

        # 梅尔频谱特征
        mfcc = librosa.feature.mfcc(
            y=audio_np, sr=self.rate, n_mfcc=13, n_fft=2048, hop_length=512
        )
        features.extend(np.mean(mfcc, axis=1))
        features.extend(np.std(mfcc, axis=1))
        features.extend(np.max(mfcc, axis=1))
        features.extend(np.min(mfcc, axis=1))

        # 梅尔频谱图
        mel_spectrogram = librosa.feature.melspectrogram(
            y=audio_np, sr=self.rate, n_fft=2048, hop_length=512, n_mels=128
        )
        mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)
        features.extend(np.mean(mel_spectrogram_db, axis=1)[:10])

        # 频谱质心
        spectral_centroid = np.mean(librosa.feature.spectral_centroid(
            y=audio_np, sr=self.rate, n_fft=2048, hop_length=512
        ))
        features.append(spectral_centroid)

        # 频谱带宽
        spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(
            y=audio_np, sr=self.rate, n_fft=2048, hop_length=512
        ))
        features.append(spectral_bandwidth)

        # 频谱滚降点
        spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(
            y=audio_np, sr=self.rate, n_fft=2048, hop_length=512
        ))
        features.append(spectral_rolloff)

        # 色度特征
        chroma_stft = librosa.feature.chroma_stft(
            y=audio_np, sr=self.rate, n_fft=2048, hop_length=512
        )
        features.extend(np.mean(chroma_stft, axis=1))

        # 确保特征维度一致
        if len(features) < self.feature_dim:
            features.extend([0] * (self.feature_dim - len(features)))
        elif len(features) > self.feature_dim:
            features = features[:self.feature_dim]

        return np.array(features)

    def method1_acoustic_classifier(self, features):
        """方法1: 基于声学特征的分类器"""
        try:
            if not SKLEARN_AVAILABLE or self.classifier is None or self.scaler is None:
                return "unknown", 0.5

            # 检查特征维度
            if len(features) != self.feature_dim:
                return "unknown", 0.5

            # 标准化特征
            features_scaled = self.scaler.transform(features.reshape(1, -1))

            # 使用分类器
            prediction = self.classifier.predict(features_scaled)[0]
            confidence = np.max(self.classifier.predict_proba(features_scaled))

            language = "chinese" if prediction == 0 else "english"
            return language, confidence

        except Exception as e:
            logging.error(f"声学分类器错误: {e}")
            return "unknown", 0.5

    def method2_rhythm_analysis(self, audio_np):
        """方法2: 基于节奏和韵律的分析"""
        try:
            if audio_np is None or len(audio_np) < 1024:
                return "unknown", 0.5

            # 计算过零率（音节速率近似）
            zcr = librosa.feature.zero_crossing_rate(y=audio_np)
            syllable_rate = np.mean(zcr)

            # 计算短时能量
            frame_size = 512
            hop_length = 256
            energy = []
            for i in range(0, len(audio_np) - frame_size, hop_length):
                frame = audio_np[i:i + frame_size]
                energy.append(np.sum(frame ** 2))

            if not energy:
                return "unknown", 0.5

            energy = np.array(energy)
            rms_variation = np.std(energy) / (np.mean(energy) + 1e-8)

            # 使用 librosa 计算节拍特征
            onset_env = librosa.onset.onset_strength(y=audio_np, sr=self.rate)
            tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=self.rate)

            # 评分系统
            chinese_score = 0
            english_score = 0

            # 音节速率特征（中文通常音节密度更高）
            if syllable_rate > 0.18:
                chinese_score += 0.35
            else:
                english_score += 0.35

            # 能量变化特征（英文通常有更大的能量变化）
            if rms_variation < 0.7:
                chinese_score += 0.3
            else:
                english_score += 0.3

            # 节奏特征（中文通常节奏更稳定）
            if 80 < tempo < 140:
                chinese_score += 0.2
            else:
                english_score += 0.2

            # 音频动态范围
            dynamic_range = np.max(energy) / (np.min(energy) + 1e-8) if np.min(energy) > 0 else 0
            if dynamic_range < 10:
                chinese_score += 0.15
            else:
                english_score += 0.15

            total = chinese_score + english_score
            if total == 0:
                return "unknown", 0.5

            if chinese_score > english_score:
                confidence = min(0.9, chinese_score / total)
                return "chinese", confidence
            else:
                confidence = min(0.9, english_score / total)
                return "english", confidence

        except Exception as e:
            logging.error(f"节奏分析错误: {e}")
            return "unknown", 0.5

    def method3_speech_recognition_based(self, audio_data):
        """方法3: 基于语音识别的置信度分析（在线方法）"""
        if not SPEECHREC_AVAILABLE:
            return "unknown", 0.5

        try:
            # 将音频数据保存为临时文件
            temp_file = self.model_dir / "temp_audio.wav"
            with wave.open(str(temp_file), 'wb') as wf:
                wf.setnchannels(self.channels)
                wf.setsampwidth(2)
                wf.setframerate(self.rate)
                wf.writeframes(audio_data)

            recognizer = sr.Recognizer()
            with sr.AudioFile(str(temp_file)) as source:
                # 调整识别器以适应环境噪音
                recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = recognizer.record(source)

            chinese_result = None
            english_result = None

            # 尝试中文识别
            try:
                chinese_result = recognizer.recognize_google(audio, language='zh-CN', show_all=True)
            except sr.UnknownValueError:
                pass
            except sr.RequestError as e:
                logging.error(f"中文识别请求失败: {e}")

            # 尝试英文识别
            try:
                english_result = recognizer.recognize_google(audio, language='en-US', show_all=True)
            except sr.UnknownValueError:
                pass
            except sr.RequestError as e:
                logging.error(f"英文识别请求失败: {e}")

            # 清理临时文件
            if temp_file.exists():
                temp_file.unlink()

            # 解析识别结果
            chinese_confidence = 0
            if chinese_result and isinstance(chinese_result, dict) and 'alternative' in chinese_result:
                chinese_confidence = chinese_result['alternative'][0].get('confidence', 0.5)

            english_confidence = 0
            if english_result and isinstance(english_result, dict) and 'alternative' in english_result:
                english_confidence = english_result['alternative'][0].get('confidence', 0.5)

            # 基于识别结果判断
            if chinese_confidence > 0 and english_confidence == 0:
                return "chinese", min(0.95, chinese_confidence + 0.1)
            elif english_confidence > 0 and chinese_confidence == 0:
                return "english", min(0.95, english_confidence + 0.1)
            elif chinese_confidence > 0 and english_confidence > 0:
                # 两种语言都识别到，比较置信度
                if chinese_confidence > english_confidence + 0.1:
                    return "chinese", chinese_confidence
                elif english_confidence > chinese_confidence + 0.1:
                    return "english", english_confidence
                else:
                    # 置信度接近，检查文本内容
                    chinese_char_count = 0
                    if chinese_result:
                        chinese_text = chinese_result['alternative'][0]['transcript']
                        chinese_char_count = sum(1 for c in chinese_text if '\u4e00' <= c <= '\u9fff')

                    english_word_count = 0
                    if english_result:
                        english_text = english_result['alternative'][0]['transcript']
                        english_word_count = len(english_text.split())

                    if chinese_char_count > english_word_count:
                        return "chinese", max(chinese_confidence, 0.6)
                    else:
                        return "english", max(english_confidence, 0.6)
            else:
                return "unknown", 0.5

        except Exception as e:
            logging.error(f"语音识别方法错误: {e}")
            return "unknown", 0.5

    def method4_energy_analysis(self, audio_np):
        """方法4: 基于能量分布的分析"""
        try:
            if audio_np is None or len(audio_np) < 1024:
                return "unknown", 0.5

            # 分帧计算能量
            frame_size = 512
            hop_length = 256
            frame_energies = []

            for i in range(0, len(audio_np) - frame_size, hop_length):
                frame = audio_np[i:i + frame_size]
                frame_energy = np.mean(frame ** 2)
                frame_energies.append(frame_energy)

            if not frame_energies:
                return "unknown", 0.5

            # 计算能量变化的统计特性
            energy_mean = np.mean(frame_energies)
            energy_std = np.std(frame_energies)
            energy_variation = energy_std / (energy_mean + 1e-8)

            # 计算能量峰值分布
            peak_threshold = energy_mean + 1.5 * energy_std
            peak_count = sum(1 for e in frame_energies if e > peak_threshold)
            peak_ratio = peak_count / len(frame_energies)

            # 计算静音比例
            silence_threshold = energy_mean * 0.2
            silence_count = sum(1 for e in frame_energies if e < silence_threshold)
            silence_ratio = silence_count / len(frame_energies)

            # 中文通常能量分布更均匀，峰值较少，静音段比例较低
            # 英文通常能量变化较大，有明显峰值，静音段比例较高

            chinese_score = 0
            english_score = 0

            # 能量变化
            if energy_variation < 0.8:
                chinese_score += 0.35
            else:
                english_score += 0.35

            # 峰值比例
            if peak_ratio < 0.15:
                chinese_score += 0.3
            else:
                english_score += 0.3

            # 静音比例
            if silence_ratio < 0.2:
                chinese_score += 0.35
            else:
                english_score += 0.35

            total = chinese_score + english_score
            if total == 0:
                return "unknown", 0.5

            if chinese_score > english_score:
                confidence = min(0.85, chinese_score / total)
                return "chinese", confidence
            else:
                confidence = min(0.85, english_score / total)
                return "english", confidence

        except Exception as e:
            logging.error(f"能量分析错误: {e}")
            return "unknown", 0.5

    def method5_spectral_analysis(self, audio_np):
        """方法5: 基于频谱特征的分析"""
        try:
            if audio_np is None or len(audio_np) < 1024:
                return "unknown", 0.5

            # 计算频谱特征
            n_fft = 2048
            fft = np.abs(np.fft.fft(audio_np, n=n_fft))
            freqs = np.fft.fftfreq(n_fft, 1 / self.rate)
            positive_freq_idx = freqs > 0
            fft_positive = fft[positive_freq_idx]
            freqs_positive = freqs[positive_freq_idx]

            if np.sum(fft_positive) == 0:
                return "unknown", 0.5

            # 频谱质心
            spectral_centroid = np.sum(freqs_positive * fft_positive) / np.sum(fft_positive)

            # 频谱通量（频谱变化率）
            spectral_flux = 0
            frame_size = 1024
            hop_length = 512
            prev_fft_frame = None

            for i in range(0, len(audio_np) - frame_size, hop_length):
                frame = audio_np[i:i + frame_size]
                fft_frame = np.abs(np.fft.fft(frame, n=n_fft))[:n_fft // 2]
                if prev_fft_frame is not None:
                    spectral_flux += np.sum(np.square(fft_frame - prev_fft_frame))
                prev_fft_frame = fft_frame

            spectral_flux /= (len(audio_np) // hop_length) if (len(audio_np) // hop_length) > 0 else 1

            # 高低频能量比
            high_freq_idx = freqs_positive > 3000
            low_freq_energy = np.sum(fft_positive[~high_freq_idx])
            high_freq_energy = np.sum(fft_positive[high_freq_idx])
            freq_ratio = high_freq_energy / (low_freq_energy + 1e-8)

            # 中文通常频谱重心较低，频谱变化较平缓，高频能量较少
            # 英文通常频谱重心较高，频谱变化较明显，高频能量较多

            chinese_score = 0
            english_score = 0

            # 频谱重心
            if spectral_centroid < 1500:
                chinese_score += 0.35
            else:
                english_score += 0.35

            # 频谱通量
            if spectral_flux < 0.1:
                chinese_score += 0.3
            else:
                english_score += 0.3

            # 高低频能量比
            if freq_ratio < 0.3:
                chinese_score += 0.35
            else:
                english_score += 0.35

            total = chinese_score + english_score
            if total == 0:
                return "unknown", 0.5

            if chinese_score > english_score:
                confidence = min(0.85, chinese_score / total)
                return "chinese", confidence
            else:
                confidence = min(0.85, english_score / total)
                return "english", confidence

        except Exception as e:
            logging.error(f"频谱分析错误: {e}")
            return "unknown", 0.5

    def weighted_voting(self, results):
        """加权投票系统"""
        votes = {"chinese": 0, "english": 0, "unknown": 0}

        # 根据是否使用在线方法分配权重
        if self.use_online and SPEECHREC_AVAILABLE:
            # 在线模式权重分配
            weights = {
                'method1': 0.35 if SKLEARN_AVAILABLE and self.classifier is not None else 0,
                'method2': 0.05,
                'method3': 0.40,
                'method4': 0.15,
                'method5': 0.05
            }
        else:
            # 离线模式权重分配
            weights = {
                'method1': 0.50 if SKLEARN_AVAILABLE and self.classifier is not None else 0,
                'method2': 0.10,
                'method3': 0,
                'method4': 0.35,
                'method5': 0.05
            }

        # 调整权重，确保总和为1
        total_weight = sum(weights.values())
        if total_weight == 0:
            return "unknown", 0.5
        else:
            # 归一化权重
            for method in weights:
                weights[method] /= total_weight

        # 计算各方法的加权投票
        for method, (language, confidence) in results.items():
            if language != "unknown" and weights[method] > 0:
                votes[language] += weights[method] * confidence

        # 添加历史投票的影响（平滑结果）
        if self.vote_history:
            history_weight = 0.15
            for prev_lang, prev_conf in self.vote_history:
                if prev_lang != "unknown":
                    votes[prev_lang] += history_weight * prev_conf * (1 / len(self.vote_history))

        # 计算总投票数
        total_votes = sum(votes.values())
        if total_votes == 0:
            return "unknown", 0.5

        # 特别处理高置信度的语音识别结果（仅在在线模式下）
        if self.use_online and results.get('method3', ('unknown', 0))[1] > 0.85:
            speech_lang, speech_conf = results['method3']
            votes[speech_lang] *= 1.2  # 增强高置信度结果的权重

        # 决定最终结果
        if votes["chinese"] > votes["english"] and votes["chinese"] > 0.3:
            final_confidence = votes["chinese"] / total_votes
            return "chinese", min(final_confidence, 0.95)
        elif votes["english"] > votes["chinese"] and votes["english"] > 0.3:
            final_confidence = votes["english"] / total_votes
            return "english", min(final_confidence, 0.95)
        else:
            return "unknown", max(votes.values()) / total_votes

    def detect_language(self, audio_np, audio_data):
        """综合检测语言"""
        # 提取特征（供方法1使用）
        features = self.extract_features(audio_np)

        # 应用所有方法
        results = {}
        results['method1'] = self.method1_acoustic_classifier(features)
        results['method2'] = self.method2_rhythm_analysis(audio_np)

        # 仅在在线模式下使用方法3
        if self.use_online:
            results['method3'] = self.method3_speech_recognition_based(audio_data)
        else:
            results['method3'] = ("unknown", 0)

        results['method4'] = self.method4_energy_analysis(audio_np)
        results['method5'] = self.method5_spectral_analysis(audio_np)

        # 加权投票
        final_language, final_confidence = self.weighted_voting(results)

        # 记录投票历史
        self.vote_history.append((final_language, final_confidence))

        return final_language, final_confidence

    def detect_from_file(self, audio_file_path):
        """从单个音频文件检测语言"""
        file_path = Path(audio_file_path)

        if not file_path.exists():
            logging.error(f"文件不存在: {audio_file_path}")
            return "error", 0

        # 检查文件格式
        supported_formats = ['.wav', '.flac', '.mp3', '.m4a']
        if file_path.suffix.lower() not in supported_formats:
            logging.error(f"不支持的文件格式: {file_path.suffix}，支持格式: {supported_formats}")
            return "error", 0

        logging.info(f"正在处理文件: {file_path.name}")

        # 加载音频文件
        audio_np, audio_data = self.load_audio_file(file_path)
        if audio_np is None:
            logging.error("无法加载音频文件")
            return "error", 0

        # 检测语言
        language, confidence = self.detect_language(audio_np, audio_data)

        return language, confidence


def main():
    # ====================== 配置参数（用户只需修改这里）======================
    AUDIO_FILE_PATH = "E:/Robotarm/system/speech/recording_20260105_175716_4416ms.wav"  # 替换为你的音频文件路径（wav/flac/mp3/m4a）
    USE_ONLINE = True  # 是否使用在线模式（需要联网，基于谷歌语音识别）
    MODEL_DIR = "E:/Robotarm/models/lid_model_1220"  # 模型文件目录
    # ======================================================================

    print("=" * 60)
    print("            中英文语音语言检测系统")
    print("=" * 60)
    print(f"检测文件: {AUDIO_FILE_PATH}")
    print(f"检测模式: {'在线（含语音识别）' if USE_ONLINE else '离线（仅声学特征）'}")
    print("-" * 60)

    # 初始化检测器
    try:
        detector = LanguageDetector(model_dir=MODEL_DIR, use_online=USE_ONLINE)
    except Exception as e:
        print(f"检测器初始化失败: {e}")
        return

    # 检测语言
    try:
        language, confidence = detector.detect_from_file(AUDIO_FILE_PATH)

        if language == "error":
            print("❌ 检测失败：文件加载错误或格式不支持")
        elif language == "unknown":
            print(f"❓ 检测结果：无法识别 (置信度: {confidence:.2%})")
            print("建议：检查音频质量，或切换在线/离线模式重试")
        else:
            language_name = "中文" if language == "chinese" else "英文"
            print(f"✅ 检测结果：{language_name} (置信度: {confidence:.2%})")
    except Exception as e:
        logging.error(f"检测过程中出错: {e}")
        print(f"❌ 检测失败：{str(e)}")

    print("=" * 60)


if __name__ == "__main__":
    # 安装依赖提示
    print("【依赖提示】如需运行代码，请先安装以下依赖：")
    print("pip install pyaudio numpy librosa scikit-learn SpeechRecognition")
    print("并确保安装ffmpeg（用于加载mp3/m4a）\n")

    main()