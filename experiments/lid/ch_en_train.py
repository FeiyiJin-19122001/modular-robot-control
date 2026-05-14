import pyaudio
import wave
import numpy as np
import os
import pickle
import warnings
import logging
from pathlib import Path
import librosa  # 用于处理flac格式

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
warnings.filterwarnings('ignore')

# 尝试导入sklearn库
try:
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split, GridSearchCV
    from sklearn.metrics import accuracy_score, classification_report

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logging.warning("scikit-learn 不可用，无法进行训练")


class LanguageModelTrainer:
    def __init__(self, data_dir="E:/Robotarm/audio_data/train", model_dir="E:\Robotarm\models\lid_model_myself"):
        # 音频参数
        self.channels = 1
        self.rate = 16000  # 常用语音采样率

        # 创建数据和模型目录
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)

        # 特征维度
        self.feature_dim = 168  # 使用完整的librosa特征集

        # 初始化分类器和标准化器路径
        self.classifier_path = self.model_dir / "language_classifier.pkl"
        self.scaler_path = self.model_dir / "feature_scaler.pkl"

        # 初始化分类器和标准化器
        self.classifier = None
        self.scaler = None

        logging.info("语言模型训练器初始化完成！")

    def load_audio_file(self, file_path):
        """加载音频文件，支持wav和flac格式"""
        try:
            if file_path.suffix.lower() == '.wav':
                with wave.open(str(file_path), 'rb') as wf:
                    channels = wf.getnchannels()
                    rate = wf.getframerate()
                    audio_data = wf.readframes(wf.getnframes())
                    # 转换为numpy数组
                    audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
                    audio_np /= 32768.0  # 归一化到[-1, 1]范围

                    # 如果是立体声，转换为单声道
                    if channels > 1:
                        audio_np = np.mean(audio_np.reshape(-1, channels), axis=1)

                    # 重采样到目标采样率
                    if rate != self.rate:
                        audio_np = librosa.resample(audio_np, orig_sr=rate, target_sr=self.rate)

                    return audio_np

            elif file_path.suffix.lower() == '.flac':
                # 使用librosa加载flac文件
                audio_np, rate = librosa.load(str(file_path), sr=None)

                # 如果是立体声，转换为单声道
                if audio_np.ndim > 1:
                    audio_np = np.mean(audio_np, axis=1)

                # 重采样到目标采样率
                if rate != self.rate:
                    audio_np = librosa.resample(audio_np, orig_sr=rate, target_sr=self.rate)

                return audio_np

            else:
                logging.warning(f"不支持的文件格式: {file_path.suffix}")
                return None

        except Exception as e:
            logging.warning(f"加载文件 {file_path} 失败: {e}")
            return None

    def extract_features(self, audio_np):
        """提取音频特征 - 使用完整特征集"""
        try:
            if audio_np is None or len(audio_np) < 1024:
                return np.zeros(self.feature_dim)

            # 使用librosa提取完整特征集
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

    def load_training_data(self):
        """加载训练数据，包括所有子文件夹中的wav和flac文件"""
        X = []
        y = []

        # 支持的音频格式
        audio_extensions = ['.wav', '.flac']

        # 加载中文数据
        chinese_dir = self.data_dir / "chinese"
        if chinese_dir.exists() and chinese_dir.is_dir():
            # 递归查找所有音频文件
            for ext in audio_extensions:
                for file in chinese_dir.rglob(f"*{ext}"):  # rglob递归查找
                    audio_np = self.load_audio_file(file)
                    if audio_np is not None:
                        features = self.extract_features(audio_np)
                        X.append(features)
                        y.append(0)  # 中文标签为0
                        if len(X) % 100 == 0:
                            logging.info(f"已加载 {len(X)} 个训练样本")

        # 加载英文数据
        english_dir = self.data_dir / "english"
        if english_dir.exists() and english_dir.is_dir():
            # 递归查找所有音频文件
            for ext in audio_extensions:
                for file in english_dir.rglob(f"*{ext}"):  # rglob递归查找
                    audio_np = self.load_audio_file(file)
                    if audio_np is not None:
                        features = self.extract_features(audio_np)
                        X.append(features)
                        y.append(1)  # 英文标签为1
                        if len(X) % 100 == 0:
                            logging.info(f"已加载 {len(X)} 个训练样本")

        if not X or len(X) < 20:
            logging.error("没有足够的训练数据")
            return None, None

        logging.info(
            f"共加载 {len(X)} 个训练样本，其中中文 {sum(1 for label in y if label == 0)} 个，英文 {sum(1 for label in y if label == 1)} 个")
        return np.array(X), np.array(y)

    def train_classifier(self):
        """训练分类器"""
        if not SKLEARN_AVAILABLE:
            logging.error("scikit-learn 不可用，无法训练分类器")
            return

        try:
            # 加载训练数据
            X, y = self.load_training_data()

            if X is None or y is None:
                logging.error("无法加载足够的训练数据，训练中止")
                return

            # 划分训练集和测试集
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

            # 特征标准化
            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)

            # 使用网格搜索优化随机森林参数
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10]
            }

            grid_search = GridSearchCV(
                RandomForestClassifier(random_state=42),
                param_grid,
                cv=3,
                scoring='accuracy',
                n_jobs=-1
            )

            logging.info("开始训练分类器...")
            grid_search.fit(X_train_scaled, y_train)
            self.classifier = grid_search.best_estimator_

            # 评估模型
            y_pred = self.classifier.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            logging.info(f"分类器准确率: {accuracy:.4f}")
            logging.info("分类报告:\n" + classification_report(y_test, y_pred, target_names=['中文', '英文']))

            # 保存模型
            with open(self.classifier_path, 'wb') as f:
                pickle.dump(self.classifier, f)

            with open(self.scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)

            logging.info(f"分类器已保存至 {self.model_dir}")

        except Exception as e:
            logging.error(f"训练分类器失败: {e}")
            self.classifier = None
            self.scaler = None


def main():
    trainer = LanguageModelTrainer()

    print("=" * 50)
    print("中英文语音模型训练系统")
    print("=" * 50)

    try:
        trainer.train_classifier()
        print("训练完成！")
    except Exception as e:
        logging.error(f"程序错误: {e}")


if __name__ == "__main__":
    main()