import os
import torch
import numpy as np
from TTS.api import TTS
import sounddevice as sd
import re
import logging
import threading
from queue import Queue

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TextToSpeech:
    """
    文字转语音类 - 优化英文分割策略：优先以句号结尾的完整句子为单位
    """

    def __init__(self, model_dir="E:/Robotarm/models", device=None):
        self.model_dir = model_dir
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

        os.makedirs(self.model_dir, exist_ok=True)
        os.environ["TTS_HOME"] = self.model_dir

        logger.info(f"初始化TTS引擎 - 设备: {self.device}, 模型目录: {self.model_dir}")
        self._load_models()

        # 音频参数
        self.sample_rate = 22050

        # 分割配置（可动态调整）
        self.cn_max_segment_len = 200  # 中文单段最大长度
        self.en_max_segment_len = 300  # 英文单段最大长度（放长，默认300字符）
        self.en_min_sentence_len = 20  # 英文单段最小长度（避免过短）

    def _load_models(self):
        """加载TTS模型"""
        try:
            logger.info("正在加载中文模型...")
            self.tts_cn = TTS(
                model_name="tts_models/zh-CN/baker/tacotron2-DDC-GST",
                progress_bar=False
            ).to(self.device)

            logger.info("正在加载英文模型...")
            self.tts_en = TTS(
                model_name="tts_models/en/ljspeech/tacotron2-DDC",
                progress_bar=False
            ).to(self.device)

            logger.info("所有模型加载完成!")

        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise

    def _detect_language(self, text):
        """
        自动检测文本语言
        返回: 'zh' - 中文, 'en' - 英文
        """
        # 统计中文字符数量
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        # 统计英文字母数量
        english_chars = len(re.findall(r'[a-zA-Z]', text))

        # 如果中文字符多于英文字符，认为是中文，否则是英文
        if chinese_chars > english_chars:
            return 'zh'
        else:
            return 'en'

    def _preprocess_text(self, text, language='zh'):
        """预处理文本，统一标点格式"""
        text = re.sub(r'\s+', ' ', text).strip()  # 移除多余空格

        if language == 'zh':
            # 中文标点规范化（英文标点转中文）
            punctuation_map = {',': '，', '.': '。', '!': '！', '?': '？', ';': '；', ':': '：'}
            for eng, chn in punctuation_map.items():
                text = text.replace(eng, chn)
            text = re.sub(r'([。！？；：，、])\s+', r'\1', text)  # 移除标点后空格
        else:
            # 英文标点规范化（中文标点转英文）
            punctuation_map = {'，': ',', '。': '.', '！': '!', '？': '?', '；': ';', '：': ':'}
            for chn, eng in punctuation_map.items():
                text = text.replace(chn, eng)
            # 确保句号后有空格（英文标准格式），方便分割
            text = re.sub(r'\.([^\s])', r'. \1', text)  # 句号后加空格（如".abc"→". abc"）
            text = re.sub(r'([.,!?;:])(?=[^\s])', r'\1 ', text)  # 其他标点后加空格

        return text

    def _split_chinese_text(self, text):
        """中文文本分割：保持原逻辑（按完整语义分割）"""
        sentence_end = ['。', '！', '？', '；']
        clause_end = ['，', '、', '：']

        segments = []
        current_pos = 0
        text_len = len(text)

        while current_pos < text_len:
            end_pos = -1
            for punc in sentence_end:
                pos = text.find(punc, current_pos)
                if pos != -1 and (end_pos == -1 or pos < end_pos):
                    end_pos = pos

            if end_pos != -1 and (end_pos - current_pos + 1) <= self.cn_max_segment_len:
                segment = text[current_pos:end_pos + 1].strip()
                if segment:
                    segments.append(segment)
                current_pos = end_pos + 1
                continue

            clause_pos = -1
            for punc in clause_end:
                pos = text.find(punc, current_pos)
                if pos != -1 and (pos - current_pos + 1) >= 10 and (pos - current_pos + 1) <= self.cn_max_segment_len:
                    if clause_pos == -1 or pos > clause_pos:
                        clause_pos = pos

            if clause_pos != -1:
                segment = text[current_pos:clause_pos + 1].strip()
                if segment:
                    segments.append(segment)
                current_pos = clause_pos + 1
                continue

            remaining_len = text_len - current_pos
            split_len = min(remaining_len, self.cn_max_segment_len)
            segment = text[current_pos:current_pos + split_len].strip()
            if segment:
                segments.append(segment)
            current_pos += split_len

        return segments

    def _split_english_text(self, text):
        """英文文本分割：优先以句号（.）结尾的完整句子为单位，允许更长段落"""
        # 核心分割逻辑：优先找带空格的句号". "（英文句子结束标志）
        # 仅在超过最大长度时，才考虑其他分割点
        segments = []
        current_pos = 0
        text_len = len(text)

        while current_pos < text_len:
            # 1. 查找当前位置后所有带空格的句号". "（确保是句子结束）
            dot_positions = []
            pos = text.find(". ", current_pos)  # 只找带空格的句号（避免缩写如Mr.中的.）
            while pos != -1:
                dot_positions.append(pos)
                pos = text.find(". ", pos + 2)  # 跳过当前句号继续找

            # 2. 从找到的句号中，选一个不超过最大长度的最远位置（优先长段落）
            best_dot_pos = -1
            for pos in dot_positions:
                segment_len = pos + 2 - current_pos  # +2是包含". "
                if segment_len <= self.en_max_segment_len and segment_len >= self.en_min_sentence_len:
                    best_dot_pos = pos  # 保留最后一个符合条件的句号（最长段落）

            # 3. 如果找到合适的句号，以此分割（确保以句号结尾）
            if best_dot_pos != -1:
                segment_end = best_dot_pos + 2  # 包含". "
                segment = text[current_pos:segment_end].strip()
                if segment:
                    segments.append(segment)
                current_pos = segment_end
                continue

            # 4. 未找到合适的句号：检查是否超过最大长度（避免段落过长）
            remaining_len = text_len - current_pos
            if remaining_len <= self.en_max_segment_len:
                # 未超最大长度，直接取剩余文本（可能不含句号，如结尾）
                segment = text[current_pos:].strip()
                if segment:
                    segments.append(segment)
                current_pos = text_len
            else:
                # 超过最大长度，从最大长度位置向前找最近的空格（避免拆分单词）
                max_possible_end = current_pos + self.en_max_segment_len
                # 从max_possible_end向前找空格（确保单词完整）
                space_pos = text.rfind(' ', current_pos, max_possible_end)
                if space_pos != -1 and (space_pos - current_pos) >= self.en_min_sentence_len:
                    segment = text[current_pos:space_pos + 1].strip()  # 包含空格
                    if segment:
                        segments.append(segment)
                    current_pos = space_pos + 1
                else:
                    # 极端情况：无空格（如长单词），按最大长度分割（尽量避免）
                    segment = text[current_pos:max_possible_end].strip()
                    if segment:
                        segments.append(segment)
                    current_pos = max_possible_end

        return segments

    def _split_text_for_parallel(self, text, language='zh'):
        """按语言类型调用对应的分割方法"""
        processed_text = self._preprocess_text(text, language)
        if not processed_text:
            return []

        if language == 'zh':
            return self._split_chinese_text(processed_text)
        else:
            return self._split_english_text(processed_text)

    def _postprocess_audio(self, audio_data):
        """后处理音频数据"""
        if isinstance(audio_data, list):
            audio_data = np.array(audio_data)
        audio_data = audio_data.astype(np.float32)
        max_val = np.max(np.abs(audio_data))
        if max_val > 0:
            audio_data = audio_data / max_val
        return audio_data

    def _generate_audio_segment(self, segment, model, speed):
        """生成单个音频片段（并行处理单元）"""
        try:
            logger.debug(f"生成音频片段: {segment[:50]}...")
            audio_data = model.tts(text=segment, speed=speed)
            return self._postprocess_audio(audio_data)
        except Exception as e:
            logger.error(f"生成音频片段失败: {e} (片段内容: {segment[:30]}...)")
            return None

    def text_to_speech(self, text, language='zh', speed=1.0, play_audio=True, save_path=None):
        """文字转语音主函数（并行处理核心逻辑）"""
        if not text or not text.strip():
            logger.warning("输入文本为空")
            return None, False

        try:
            model = self.tts_cn if language == 'zh' else self.tts_en
            text_segments = self._split_text_for_parallel(text, language)
            total_segments = len(text_segments)

            logger.info(f"开始生成语音 (语言: {language}, 分段数: {total_segments})")
            for i, seg in enumerate(text_segments):
                logger.debug(f"片段 {i + 1}/{total_segments}: {seg}")

            if not play_audio:
                all_audio = []
                for seg in text_segments:
                    audio = self._generate_audio_segment(seg, model, speed)
                    if audio is not None:
                        all_audio.append(audio)
            else:
                all_audio = []
                audio_queue = Queue(maxsize=2)
                done_event = threading.Event()
                error_occurred = False

                def generate_worker():
                    nonlocal error_occurred
                    try:
                        for i, seg in enumerate(text_segments):
                            if error_occurred:
                                break
                            audio = self._generate_audio_segment(seg, model, speed)
                            if audio is None:
                                error_occurred = True
                                break
                            audio_queue.put((i, audio), block=True)
                        logger.debug("所有音频片段生成完成")
                    except Exception as e:
                        logger.error(f"生成线程出错: {e}")
                        error_occurred = True
                    finally:
                        done_event.set()

                threading.Thread(target=generate_worker, daemon=True).start()

                segment_idx = 0
                while segment_idx < total_segments and not error_occurred:
                    try:
                        if not audio_queue.empty():
                            i, audio = audio_queue.get()
                            if i == segment_idx:
                                all_audio.append(audio)
                                sd.play(audio, samplerate=self.sample_rate)
                                sd.wait()

                                if segment_idx < total_segments - 1:
                                    sd.sleep(80)

                                segment_idx += 1
                                audio_queue.task_done()
                            else:
                                audio_queue.put((i, audio))
                                sd.sleep(50)
                        else:
                            if done_event.is_set():
                                break
                            sd.sleep(50)
                    except Exception as e:
                        logger.warning(f"播放片段 {segment_idx} 出错: {e}")
                        break

                if error_occurred:
                    logger.error("音频生成过程中发生错误")
                    return None, False

            combined_audio = np.concatenate(all_audio) if all_audio else np.array([])

            if save_path:
                try:
                    import scipy.io.wavfile as wavfile
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    wavfile.write(save_path, self.sample_rate, (combined_audio * 32767).astype(np.int16))
                    logger.info(f"音频已保存到: {save_path}")
                except ImportError:
                    logger.warning("需安装scipy以保存音频: pip install scipy")
                except Exception as e:
                    logger.error(f"保存音频失败: {e}")

            logger.info("语音生成完成!")
            return combined_audio, True

        except Exception as e:
            logger.error(f"语音生成失败: {e}")
            return None, False

    def speak(self, text, language='zh', speed=1.0):
        """简化接口：直接播放语音"""
        return self.text_to_speech(text, language, speed, play_audio=True)

    def speak_auto(self, text, speed=1.0):
        """
        自动识别语言并播放语音
        参数:
            text: 输入文本
            speed: 语速 (默认1.0)
        """
        language = self._detect_language(text)
        logger.info(f"自动检测语言: {language}")
        return self.speak(text, language, speed)

    def save_to_file(self, text, file_path, language='zh', speed=1.0):
        """保存语音到文件"""
        return self.text_to_speech(text, language, speed, play_audio=False, save_path=file_path)

    def save_to_file_auto(self, text, file_path, speed=1.0):
        """
        自动识别语言并保存语音到文件
        参数:
            text: 输入文本
            file_path: 保存路径
            speed: 语速 (默认1.0)
        """
        language = self._detect_language(text)
        logger.info(f"自动检测语言: {language}")
        return self.save_to_file(text, file_path, language, speed)

    # 动态配置方法
    def set_cn_max_segment_len(self, length):
        if 50 <= length <= 500:
            self.cn_max_segment_len = length
            logger.info(f"中文单段最大长度设置为: {length}")
        else:
            logger.warning("中文单段长度应在50-500之间")

    def set_en_max_segment_len(self, length):
        """设置英文单段最大长度（建议100-500）"""
        if 100 <= length <= 500:
            self.en_max_segment_len = length
            logger.info(f"英文单段最大长度设置为: {length}")
        else:
            logger.warning("英文单段长度应在100-500之间")


# 使用示例
if __name__ == "__main__":
    tts = TextToSpeech()

    # 确保保存目录存在
    save_dir = r"E:\Robotarm\ME5400"
    os.makedirs(save_dir, exist_ok=True)

    # 示例1：中文文本
    chinese_text = """
    在 IT 技术场景中，离线 TTS 与在线 TTS 语音合成系统，可从响应速度、音质还原、延迟稳定性及资源占用等维度，完成全面性能对比测试。
    """
    print("示例1：中文文本")
    # 播放语音（保留原有播放逻辑）
    tts.speak_auto(chinese_text.strip())
    # 保存中文语音到指定路径
    chinese_save_path = os.path.join(save_dir, "chinese_tts.wav")
    tts.save_to_file_auto(chinese_text.strip(), chinese_save_path)

    # 示例2：英文文本
    english_text = """
    In IT scenarios, offline TTS and online TTS speech synthesis systems can complete a comprehensive performance comparison test in terms of response speed, sound quality restoration, latency stability and resource occupancy.
    """
    print("\n示例2：英文文本")
    # 播放语音（保留原有播放逻辑）
    tts.speak_auto(english_text.strip())
    # 保存英文语音到指定路径
    english_save_path = os.path.join(save_dir, "english_tts.wav")
    tts.save_to_file_auto(english_text.strip(), english_save_path)

    # 示例3：交互式测试
    print("\n进入交互式模式（输入'quit'退出）")
    while True:
        user_input = input("\n输入文本: ").strip()
        if user_input.lower() == 'quit':
            break
        tts.speak_auto(user_input)