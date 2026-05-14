"""
Speech Recognition Module - Optimized Version
Function: Load Chinese and English Vosk models once, automatically select model based on language parameter for recognition
Supports: Chinese and English offline speech recognition
Optimizations: Model reuse, memory management, error handling, Chinese text formatting
"""

import os
import sys
import json
import tempfile
import time
import wave
import contextlib
import re
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List, Union
from dataclasses import dataclass, asdict
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, Future
import threading
from paths import VOSK_CN_MODEL_PATH, VOSK_EN_MODEL_PATH, TEMP_DIR

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Try to import dependencies
try:
    from pydub import AudioSegment
    HAS_PYDUB = True
except ImportError:
    HAS_PYDUB = False
    logger.warning("pydub not installed, audio format conversion functionality limited")

try:
    from vosk import Model, KaldiRecognizer
    HAS_VOSK = True
except ImportError:
    HAS_VOSK = False
    logger.error("vosk not installed, speech recognition functionality unavailable")


@dataclass
class RecognitionConfig:
    """Speech recognition configuration class"""
    # Model path configuration
    chinese_model_path: str = str(VOSK_CN_MODEL_PATH)
    english_model_path: str = str(VOSK_EN_MODEL_PATH)

    # Audio processing configuration
    sample_rate: int = 16000
    channels: int = 1
    sample_width: int = 2  # 16-bit

    # Recognition parameters
    max_audio_duration: float = 300.0  # Maximum audio duration (seconds)
    word_timestamps: bool = True  # Whether to output word timestamps (Chinese only)

    # File handling
    temp_dir: str = str(TEMP_DIR)
    keep_temp_files: bool = False  # Whether to keep temporary files

    # Performance configuration
    preload_models: bool = True  # Whether to preload models
    max_workers: int = 2  # Maximum concurrent threads


@dataclass
class RecognitionResult:
    """Speech recognition result"""
    status: str  # 'success', 'error', 'warning'
    text: str  # Recognized text
    language: str  # Recognized language
    audio_file: str  # Audio file path
    processing_time: float  # Processing time (seconds)
    word_count: int  # Word count
    confidence: float = 1.0  # Confidence (0.0-1.0)
    error_message: str = ""  # Error message
    metadata: Dict[str, Any] = None  # Additional metadata

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        result = asdict(self)
        if self.metadata is None:
            result['metadata'] = {}
        return result


class VoskModelManager:
    """Vosk model manager - Singleton pattern, manages model loading and caching"""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._init_manager()
            return cls._instance

    def _init_manager(self):
        """Initialize manager"""
        self.models = {}  # Store loaded models {model_path: Model}
        self.loading_status = {}  # Loading status {model_path: 'loading'|'loaded'|'error'}
        self.model_lock = threading.RLock()  # Model access lock
        logger.debug("Vosk model manager initialized")

    def get_model(self, model_path: str) -> Optional[Model]:
        """
        Get model, load if not loaded

        Args:
            model_path: Model path

        Returns:
            Model object or None
        """
        model_path = str(Path(model_path).resolve())

        with self.model_lock:
            # Check if already loaded
            if model_path in self.models:
                logger.debug(f"Reusing already loaded model: {Path(model_path).name}")
                return self.models[model_path]

            # Check if currently loading
            if model_path in self.loading_status and self.loading_status[model_path] == 'loading':
                logger.debug(f"Waiting for model to load: {Path(model_path).name}")
                # Wait for other thread to finish loading
                start_wait = time.time()
                while model_path in self.loading_status and self.loading_status[model_path] == 'loading':
                    if time.time() - start_wait > 30:  # Timeout 30 seconds
                        logger.error(f"Timeout waiting for model load: {model_path}")
                        break
                    time.sleep(0.1)

                if model_path in self.models:
                    logger.debug(f"Model loading completed: {Path(model_path).name}")
                    return self.models[model_path]

            # Start loading model
            try:
                logger.info(f"Starting to load Vosk model: {Path(model_path).name}")
                self.loading_status[model_path] = 'loading'

                # Validate model path
                if not Path(model_path).exists():
                    logger.error(f"Model path does not exist: {model_path}")
                    self.loading_status[model_path] = 'error'
                    return None

                # Load model
                start_time = time.time()
                model = Model(model_path)
                load_time = time.time() - start_time

                self.models[model_path] = model
                self.loading_status[model_path] = 'loaded'

                logger.info(f"Vosk model loading completed: {Path(model_path).name} (time: {load_time:.2f}s)")
                return model

            except Exception as e:
                logger.error(f"Failed to load model {model_path}: {e}")
                self.loading_status[model_path] = 'error'
                return None

    def preload_models(self, model_paths: List[str]) -> Dict[str, bool]:
        """
        Preload multiple models

        Args:
            model_paths: List of model paths

        Returns:
            Loading result dictionary {model_path: success}
        """
        results = {}

        def load_single_model(path):
            try:
                model = self.get_model(path)
                return path, model is not None
            except Exception as e:
                logger.error(f"Failed to preload model {path}: {e}")
                return path, False

        # Use thread pool for parallel loading
        with ThreadPoolExecutor(max_workers=min(len(model_paths), 4)) as executor:
            futures = [executor.submit(load_single_model, path) for path in model_paths]
            for future in futures:
                try:
                    path, success = future.result(timeout=60)  # Max 60 seconds per model
                    results[path] = success
                except Exception as e:
                    logger.error(f"Preload task failed: {e}")
                    results[path] = False

        return results

    def clear_cache(self):
        """Clear model cache"""
        with self.model_lock:
            loaded_count = len(self.models)
            if loaded_count > 0:
                logger.info(f"Clearing model cache, total {loaded_count} models")
                self.models.clear()
                self.loading_status.clear()
                logger.info("Model cache cleared")
            else:
                logger.debug("No model cache to clear")

    def get_loaded_models(self) -> List[str]:
        """Get list of loaded models"""
        with self.model_lock:
            return list(self.models.keys())

    def get_model_status(self, model_path: str) -> Tuple[bool, str]:
        """Get model status"""
        model_path = str(Path(model_path).resolve())
        with self.model_lock:
            if model_path in self.models:
                return True, 'loaded'
            elif model_path in self.loading_status:
                return False, self.loading_status[model_path]
            else:
                return False, 'not_loaded'


class AudioProcessor:
    """Audio processor - handles audio file preprocessing"""

    def __init__(self, config: RecognitionConfig):
        self.config = config
        self.temp_dir = Path(config.temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def validate_audio_file(self, audio_path: str) -> Tuple[bool, str]:
        """
        Validate audio file

        Args:
            audio_path: Audio file path

        Returns:
            (is_valid, error_message)
        """
        path = Path(audio_path)

        # Check if file exists
        if not path.exists():
            return False, f"File does not exist: {audio_path}"

        # Check file size
        file_size = path.stat().st_size
        if file_size == 0:
            return False, "File size is 0"

        # Check file extension
        supported_extensions = {'.wav', '.mp3', '.flac', '.m4a', '.aac', '.ogg'}
        if path.suffix.lower() not in supported_extensions:
            logger.warning(f"Unsupported audio format: {path.suffix}")

        return True, ""

    def get_audio_info(self, audio_path: str) -> Dict[str, Any]:
        """
        Get audio file information

        Args:
            audio_path: Audio file path

        Returns:
            Audio info dictionary
        """
        info = {
            'file_path': audio_path,
            'file_size': Path(audio_path).stat().st_size,
            'duration': 0.0,
            'channels': 0,
            'sample_rate': 0,
            'format': Path(audio_path).suffix.lower()
        }

        try:
            if audio_path.lower().endswith('.wav'):
                with contextlib.closing(wave.open(audio_path, 'rb')) as wf:
                    info['duration'] = wf.getnframes() / wf.getframerate()
                    info['channels'] = wf.getnchannels()
                    info['sample_rate'] = wf.getframerate()
            elif HAS_PYDUB:
                audio = AudioSegment.from_file(audio_path)
                info['duration'] = len(audio) / 1000.0
                info['channels'] = audio.channels
                info['sample_rate'] = audio.frame_rate
        except Exception as e:
            logger.warning(f"Failed to get audio info {audio_path}: {e}")

        return info

    def convert_to_wav(self, audio_path: str, target_sample_rate: int = 16000) -> str:
        """
        Convert audio file to standard WAV format

        Args:
            audio_path: Original audio file path
            target_sample_rate: Target sample rate

        Returns:
            Converted WAV file path
        """
        if not HAS_PYDUB:
            raise ImportError("pydub not installed, unable to convert audio format")

        try:
            # Generate temporary filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            temp_file = self.temp_dir / f"temp_{timestamp}.wav"

            logger.debug(f"Converting audio: {Path(audio_path).name} -> {temp_file.name}")

            # Load audio
            audio = AudioSegment.from_file(audio_path)

            # Normalize processing
            audio = audio.set_channels(1)  # Mono
            audio = audio.set_frame_rate(target_sample_rate)  # Target sample rate
            audio = audio.set_sample_width(2)  # 16-bit

            # Export as WAV
            audio.export(str(temp_file), format="wav")

            return str(temp_file)

        except Exception as e:
            logger.error(f"Audio conversion failed {audio_path}: {e}")
            raise

    def cleanup_temp_files(self, keep_recent_minutes: int = 5):
        """
        Clean up temporary files

        Args:
            keep_recent_minutes: Keep files from last few minutes
        """
        try:
            cutoff_time = time.time() - keep_recent_minutes * 60

            temp_files = list(self.temp_dir.glob("temp_*.wav"))
            if not temp_files:
                return

            deleted_count = 0
            for file in temp_files:
                if file.stat().st_mtime < cutoff_time:
                    try:
                        file.unlink()
                        deleted_count += 1
                    except Exception as e:
                        logger.warning(f"Failed to clean up temporary file {file}: {e}")

            if deleted_count > 0:
                logger.debug(f"Cleaned up {deleted_count} temporary files")

        except Exception as e:
            logger.warning(f"Failed to clean up temporary files: {e}")


class VoskRecognizer:
    """Vosk recognizer wrapper - supports Chinese and English recognition"""

    def __init__(self, model_path: str, language: str):
        """
        Initialize recognizer

        Args:
            model_path: Model path
            language: Language ('chinese' or 'english')
        """
        self.model_path = model_path
        self.language = language
        self.model = None
        self.recognizer = None
        self.model_manager = VoskModelManager()
        self.is_loaded = False

    def load_model(self) -> bool:
        """
        Load model

        Returns:
            Whether loading succeeded
        """
        if self.is_loaded:
            return True

        try:
            # Get model
            self.model = self.model_manager.get_model(self.model_path)
            if not self.model:
                logger.error(f"Unable to load model: {self.model_path}")
                return False

            # Create recognizer
            self.recognizer = KaldiRecognizer(self.model, 16000)

            # Chinese model needs to return word time information
            if self.language == "chinese":
                self.recognizer.SetWords(True)

            self.is_loaded = True
            logger.debug(f"{self.language} recognizer loading completed")
            return True

        except Exception as e:
            logger.error(f"Failed to load recognizer: {e}")
            return False

    def recognize_audio(self, audio_file: str) -> str:
        """
        Recognize audio file

        Args:
            audio_file: WAV audio file path

        Returns:
            Recognized text
        """
        if not self.is_loaded and not self.load_model():
            raise RuntimeError(f"{self.language} recognizer not loaded")

        try:
            with wave.open(audio_file, "rb") as wf:
                # Validate audio format
                if wf.getnchannels() != 1:
                    raise ValueError("Mono audio required")
                if wf.getframerate() != 16000:
                    raise ValueError("16000Hz sample rate required")

                results = []
                last_update_time = time.time()
                total_frames = wf.getnframes()

                while True:
                    data = wf.readframes(4000)
                    if len(data) == 0:
                        break

                    if self.recognizer.AcceptWaveform(data):
                        result = json.loads(self.recognizer.Result())
                        text = result.get('text', '')
                        if text:
                            results.append(text)

                    # Periodic progress logging
                    current_time = time.time()
                    if current_time - last_update_time > 2.0 and total_frames > 0:
                        position = wf.tell()
                        progress = position / total_frames
                        logger.debug(f"Recognition progress: {progress:.1%}")
                        last_update_time = current_time

                # Get final result
                final_result = json.loads(self.recognizer.FinalResult())
                final_text = final_result.get('text', '')
                if final_text:
                    results.append(final_text)

                # Combine results
                combined_text = ' '.join(results).strip()

                # Format text according to language
                if self.language == "chinese":
                    combined_text = self._format_chinese_text(combined_text)
                else:
                    # English text normalization
                    combined_text = self._format_english_text(combined_text)

                return combined_text

        except Exception as e:
            raise RuntimeError(f"Recognition failed: {e}")

    @staticmethod
    def _format_chinese_text(text: str) -> str:
        """Format Chinese text"""
        if not text:
            return text

        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text)

        # Chinese punctuation usually no space after, can have space before
        chinese_punctuation = '，。！？；："「」『』（）《》【】、'

        # Add space before Chinese punctuation if not already present
        for punc in chinese_punctuation:
            text = text.replace(punc, f' {punc}')

        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text)

        # Handle spaces between Chinese and English/digits
        # No space needed between Chinese and English/digits
        text = re.sub(r'([\u4e00-\u9fff])\s+([a-zA-Z0-9])', r'\1\2', text)
        text = re.sub(r'([a-zA-Z0-9])\s+([\u4e00-\u9fff])', r'\1\2', text)

        # Special handling: no space after Chinese punctuation
        for punc in chinese_punctuation:
            text = text.replace(f'{punc} ', punc)

        # Remove spaces between consecutive Chinese characters
        # Match space between two Chinese characters
        text = re.sub(r'([\u4e00-\u9fff])\s+([\u4e00-\u9fff])', r'\1\2', text)

        # Capitalize first letter (if at sentence start)
        if text and text[0].isalpha():
            text = text[0].upper() + text[1:]

        return text.strip()

    @staticmethod
    def _format_english_text(text: str) -> str:
        """Format English text"""
        if not text:
            return text

        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text)

        # Ensure proper punctuation formatting
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)  # Remove space before punctuation
        text = re.sub(r'([.,!?;:])(?!\s|$)', r'\1 ', text)  # Add space after punctuation

        # Fix common contractions
        text = re.sub(r"i ' m", "I'm", text, flags=re.IGNORECASE)
        text = re.sub(r"you ' re", "you're", text, flags=re.IGNORECASE)
        text = re.sub(r"he ' s", "he's", text, flags=re.IGNORECASE)
        text = re.sub(r"she ' s", "she's", text, flags=re.IGNORECASE)
        text = re.sub(r"it ' s", "it's", text, flags=re.IGNORECASE)
        text = re.sub(r"we ' re", "we're", text, flags=re.IGNORECASE)
        text = re.sub(r"they ' re", "they're", text, flags=re.IGNORECASE)
        text = re.sub(r"don ' t", "don't", text, flags=re.IGNORECASE)
        text = re.sub(r"doesn ' t", "doesn't", text, flags=re.IGNORECASE)
        text = re.sub(r"can ' t", "can't", text, flags=re.IGNORECASE)
        text = re.sub(r"won ' t", "won't", text, flags=re.IGNORECASE)
        text = re.sub(r"isn ' t", "isn't", text, flags=re.IGNORECASE)
        text = re.sub(r"aren ' t", "aren't", text, flags=re.IGNORECASE)

        # Capitalize first letter of sentences
        sentences = re.split(r'([.!?] )', text)
        text = ''
        for i in range(0, len(sentences), 2):
            sentence = sentences[i]
            if i+1 < len(sentences):
                punctuation = sentences[i+1]
            else:
                punctuation = ''

            if sentence:
                sentence = sentence.strip()
                if sentence:
                    sentence = sentence[0].upper() + sentence[1:]
                text += sentence + punctuation

        return text.strip()

    def recognize(self, audio_file: str) -> RecognitionResult:
        """
        Recognize audio file (full process)

        Args:
            audio_file: Audio file path

        Returns:
            Recognition result object
        """
        start_time = time.time()
        temp_file = None
        audio_info = {}

        try:
            # Validate file
            if not Path(audio_file).exists():
                return RecognitionResult(
                    status='error',
                    text='',
                    language=self.language,
                    audio_file=audio_file,
                    processing_time=0.0,
                    word_count=0,
                    confidence=0.0,
                    error_message=f"File does not exist: {audio_file}"
                )

            # Get audio info
            audio_processor = AudioProcessor(RecognitionConfig())
            audio_info = audio_processor.get_audio_info(audio_file)
            duration = audio_info.get('duration', 0)

            if duration > 0:
                logger.info(f"Audio duration: {duration:.2f}s")

            # Check if format conversion needed
            wav_file = audio_file
            need_conversion = False

            if not audio_file.lower().endswith('.wav'):
                need_conversion = True
                logger.debug(f"Format conversion needed: {Path(audio_file).suffix}")
            else:
                try:
                    with wave.open(audio_file, 'rb') as wf:
                        if wf.getnchannels() != 1 or wf.getframerate() != 16000:
                            need_conversion = True
                            logger.debug("Audio parameters need normalization")
                except:
                    need_conversion = True
                    logger.debug("WAV file format may be problematic, conversion needed")

            # Convert audio format (if needed)
            if need_conversion:
                logger.info("Converting audio format...")
                wav_file = audio_processor.convert_to_wav(audio_file)
                temp_file = wav_file
                logger.debug(f"Conversion complete: {wav_file}")

            # Perform recognition
            logger.info(f"Starting {self.language} speech recognition...")
            text = self.recognize_audio(wav_file)

            # Calculate processing time
            processing_time = time.time() - start_time

            # Count words
            if self.language == "chinese":
                # Chinese: estimate by character count (each Chinese character roughly one word)
                word_count = len(re.findall(r'[\u4e00-\u9fff]', text))
            else:
                # English: word count
                word_count = len(text.split())

            # Estimate confidence (simple)
            if word_count > 0:
                confidence = min(0.95, 0.6 + min(word_count / 50, 0.4))
            else:
                confidence = 0.5

            logger.info(f"{self.language} recognition completed, duration: {duration:.2f}s, processing time: {processing_time:.2f}s, word count: {word_count}")

            return RecognitionResult(
                status='success',
                text=text,
                language=self.language,
                audio_file=audio_file,
                processing_time=processing_time,
                word_count=word_count,
                confidence=confidence,
                metadata={
                    'audio_info': audio_info,
                    'original_file': audio_file,
                    'processed_file': wav_file if need_conversion else None,
                    'temp_file': temp_file is not None
                }
            )

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Recognition failed {audio_file}: {e}")

            return RecognitionResult(
                status='error',
                text='',
                language=self.language,
                audio_file=audio_file,
                processing_time=processing_time,
                word_count=0,
                confidence=0.0,
                error_message=str(e),
                metadata={'audio_info': audio_info}
            )

        finally:
            # Clean up temporary file
            if temp_file and not RecognitionConfig().keep_temp_files and Path(temp_file).exists():
                try:
                    Path(temp_file).unlink()
                    logger.debug(f"Cleaned up temporary file: {temp_file}")
                except Exception as e:
                    logger.warning(f"Failed to clean up temporary file {temp_file}: {e}")


class SpeechRecognitionModule:
    """
    Speech Recognition Module - Main Module
    Loads Chinese and English models once, automatically selects model based on language parameter
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize speech recognition module

        Args:
            config: Configuration dictionary, optional
        """
        self.config = self._load_config(config)
        self.model_manager = VoskModelManager()
        self.audio_processor = AudioProcessor(self.config)

        # Initialize recognizers
        self.chinese_recognizer = None
        self.english_recognizer = None

        # Thread pool for concurrent processing
        self.thread_pool = ThreadPoolExecutor(max_workers=self.config.max_workers)

        # Initialize recognizers
        self._initialize_recognizers()

        # Module metadata
        self.metadata = {
            "module_name": "speech_recognition_v3",
            "version": "3.0.0",
            "author": "Robotarm System",
            "description": "Chinese and English offline speech recognition module (Vosk, supports concurrency)",
            "input_format": {
                "audio_file_path": "string (audio file path)",
                "language": "string ('chinese' or 'english')"
            },
            "output_format": {
                "status": "string ('success' or 'error')",
                "text": "string (recognized text)",
                "language": "string (recognized language)",
                "processing_time": "float (processing time in seconds)",
                "word_count": "int (word count)",
                "confidence": "float (confidence 0.0-1.0)",
                "error_message": "string (error message)",
                "metadata": "dict (additional information)"
            },
            "supported_languages": ["chinese", "english"],
            "supported_formats": [".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg"]
        }

        # Preload models if configured
        if self.config.preload_models:
            self.preload_models()

        logger.info(f"Speech recognition module initialized, supported languages: {', '.join(self.metadata['supported_languages'])}")

    def _load_config(self, config_dict: Optional[Dict[str, Any]]) -> RecognitionConfig:
        """Load configuration"""
        default_config = RecognitionConfig()

        if config_dict:
            for key, value in config_dict.items():
                if hasattr(default_config, key):
                    setattr(default_config, key, value)

        return default_config

    def _initialize_recognizers(self):
        """Initialize speech recognizers"""
        try:
            # Initialize Chinese recognizer
            if Path(self.config.chinese_model_path).exists():
                self.chinese_recognizer = VoskRecognizer(
                    self.config.chinese_model_path,
                    language="chinese"
                )
                logger.info("Chinese recognizer initialized successfully")
            else:
                logger.warning(f"Chinese model path does not exist: {self.config.chinese_model_path}")

            # Initialize English recognizer
            if Path(self.config.english_model_path).exists():
                self.english_recognizer = VoskRecognizer(
                    self.config.english_model_path,
                    language="english"
                )
                logger.info("English recognizer initialized successfully")
            else:
                logger.warning(f"English model path does not exist: {self.config.english_model_path}")

        except Exception as e:
            logger.error(f"Failed to initialize recognizers: {e}")

    def preload_models(self):
        """Preload all models"""
        logger.info("Starting to preload models...")

        model_paths = []
        if Path(self.config.chinese_model_path).exists():
            model_paths.append(self.config.chinese_model_path)
        if Path(self.config.english_model_path).exists():
            model_paths.append(self.config.english_model_path)

        if model_paths:
            results = self.model_manager.preload_models(model_paths)
            success_count = sum(1 for success in results.values() if success)
            logger.info(f"Model preloading completed: {success_count}/{len(model_paths)} successful")
        else:
            logger.warning("No valid model paths for preloading")

    def _get_recognizer(self, language: str) -> Optional[VoskRecognizer]:
        """
        Get corresponding recognizer based on language

        Args:
            language: Language ('chinese' or 'english')

        Returns:
            Recognizer object or None
        """
        if language == "chinese":
            return self.chinese_recognizer
        elif language == "english":
            return self.english_recognizer
        else:
            logger.error(f"Unsupported language: {language}")
            return None

    def recognize_single(self, audio_file_path: str, language: str = "chinese") -> RecognitionResult:
        """
        Recognize single audio file

        Args:
            audio_file_path: Audio file path
            language: Language ('chinese' or 'english')

        Returns:
            Recognition result object
        """
        start_time = time.time()

        # Validate language
        if language not in self.metadata['supported_languages']:
            return RecognitionResult(
                status='error',
                text='',
                language=language,
                audio_file=audio_file_path,
                processing_time=0.0,
                word_count=0,
                confidence=0.0,
                error_message=f"Unsupported language: {language}"
            )

        # Get recognizer
        recognizer = self._get_recognizer(language)
        if not recognizer:
            return RecognitionResult(
                status='error',
                text='',
                language=language,
                audio_file=audio_file_path,
                processing_time=0.0,
                word_count=0,
                confidence=0.0,
                error_message=f"{language} recognizer not initialized"
            )

        # Validate file
        is_valid, error_msg = self.audio_processor.validate_audio_file(audio_file_path)
        if not is_valid:
            return RecognitionResult(
                status='error',
                text='',
                language=language,
                audio_file=audio_file_path,
                processing_time=0.0,
                word_count=0,
                confidence=0.0,
                error_message=error_msg
            )

        # Perform recognition
        try:
            result = recognizer.recognize(audio_file_path)
            result.processing_time = time.time() - start_time
            return result

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Recognition failed {audio_file_path}: {e}")

            return RecognitionResult(
                status='error',
                text='',
                language=language,
                audio_file=audio_file_path,
                processing_time=processing_time,
                word_count=0,
                confidence=0.0,
                error_message=str(e)
            )

    def recognize_batch(self, audio_files: List[Tuple[str, str]]) -> List[RecognitionResult]:
        """
        Batch recognize audio files

        Args:
            audio_files: List of audio files, each element is (file path, language)

        Returns:
            List of recognition results
        """
        logger.info(f"Starting batch recognition, total {len(audio_files)} files")
        start_time = time.time()

        # Use thread pool for concurrent processing
        futures = []
        for audio_file, language in audio_files:
            future = self.thread_pool.submit(self.recognize_single, audio_file, language)
            futures.append(future)

        # Collect results
        results = []
        success_count = 0
        for i, future in enumerate(futures, 1):
            try:
                result = future.result(timeout=120)  # Max 120 seconds per file
                results.append(result)

                if result.status == 'success':
                    success_count += 1
                    logger.info(f"Completed {i}/{len(futures)}: {Path(result.audio_file).name} - ✓ Success")
                else:
                    logger.warning(f"Completed {i}/{len(futures)}: {Path(result.audio_file).name} - ✗ Failed: {result.error_message}")

            except Exception as e:
                logger.error(f"Failed to process file: {e}")
                results.append(RecognitionResult(
                    status='error',
                    text='',
                    language='unknown',
                    audio_file='unknown',
                    processing_time=0.0,
                    word_count=0,
                    confidence=0.0,
                    error_message=str(e)
                ))

        total_time = time.time() - start_time
        logger.info(f"Batch recognition completed: {success_count}/{len(audio_files)} successful, total time: {total_time:.2f}s")

        return results

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process input data (modular interface)

        Args:
            input_data: Input data dictionary, must contain audio_file_path and language

        Returns:
            Processing result dictionary
        """
        # Validate input
        if 'audio_file_path' not in input_data:
            return {
                "status": "error",
                "message": "Input must contain 'audio_file_path'",
                "result": None,
                "processing_time": 0.0
            }

        audio_file_path = input_data['audio_file_path']
        language = input_data.get('language', 'chinese')  # Default Chinese

        # Perform recognition
        result = self.recognize_single(audio_file_path, language)

        # Convert to dictionary format for return
        return {
            "status": result.status,
            "message": "Speech recognition successful" if result.status == 'success' else result.error_message,
            "result": result.to_dict(),
            "processing_time": result.processing_time
        }

    def get_module_info(self) -> Dict[str, Any]:
        """Get module information"""
        info = self.metadata.copy()

        # Add configuration information
        info["config"] = {
            "chinese_model_path": self.config.chinese_model_path,
            "english_model_path": self.config.english_model_path,
            "sample_rate": self.config.sample_rate,
            "max_audio_duration": self.config.max_audio_duration,
            "preload_models": self.config.preload_models
        }

        # Add model status (improved check method)
        chinese_loaded = False
        english_loaded = False

        if self.chinese_recognizer:
            chinese_loaded = self.chinese_recognizer.is_loaded

        if self.english_recognizer:
            english_loaded = self.english_recognizer.is_loaded

        # If recognizer shows not loaded, but model manager has loaded, update status
        if not chinese_loaded:
            loaded, status = self.model_manager.get_model_status(self.config.chinese_model_path)
            if loaded:
                chinese_loaded = True

        if not english_loaded:
            loaded, status = self.model_manager.get_model_status(self.config.english_model_path)
            if loaded:
                english_loaded = True

        info["model_status"] = {
            "chinese": {
                "loaded": chinese_loaded,
                "model_path": self.config.chinese_model_path,
                "exists": Path(self.config.chinese_model_path).exists()
            },
            "english": {
                "loaded": english_loaded,
                "model_path": self.config.english_model_path,
                "exists": Path(self.config.english_model_path).exists()
            }
        }

        # Add statistics
        info["statistics"] = {
            "supported_languages": len(self.metadata['supported_languages']),
            "supported_formats": len(self.metadata['supported_formats']),
            "max_workers": self.config.max_workers
        }

        return info

    def update_config(self, new_config: Dict[str, Any]):
        """
        Update configuration

        Args:
            new_config: New configuration dictionary
        """
        for key, value in new_config.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)

        logger.info("Module configuration updated")

        # Reinitialize recognizers if needed
        if 'chinese_model_path' in new_config or 'english_model_path' in new_config:
            self._initialize_recognizers()

    def cleanup(self):
        """Clean up resources"""
        if hasattr(self, '_cleaned') and self._cleaned:
            return

        logger.info("Cleaning up resources...")

        # Shut down thread pool
        try:
            self.thread_pool.shutdown(wait=True, cancel_futures=True)
            logger.debug("Thread pool shut down")
        except Exception as e:
            logger.warning(f"Failed to shut down thread pool: {e}")

        # Clean up temporary files
        try:
            self.audio_processor.cleanup_temp_files()
            logger.debug("Temporary files cleaned up")
        except Exception as e:
            logger.warning(f"Failed to clean up temporary files: {e}")

        self._cleaned = True
        logger.info("Resource cleanup completed")

    def __enter__(self):
        """Context manager entry"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.cleanup()


# Factory function
def create_speech_recognition_module(config: Optional[Dict[str, Any]] = None) -> SpeechRecognitionModule:
    """
    Create speech recognition module

    Args:
        config: Configuration dictionary

    Returns:
        Speech recognition module instance
    """
    return SpeechRecognitionModule(config)


# Simplified usage function
def recognize_audio_file(audio_file: str, language: str = "chinese", config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Quick function to recognize audio file

    Args:
        audio_file: Audio file path
        language: Language ('chinese' or 'english')
        config: Optional configuration

    Returns:
        Recognition result dictionary
    """
    module = None
    try:
        module = create_speech_recognition_module(config)
        result = module.recognize_single(audio_file, language)
        return result.to_dict()
    finally:
        if module:
            module.cleanup()


# Test main function
def main():
    """Test speech recognition module"""
    print("=" * 70)
    print("Speech Recognition Module Test (Vosk, supports Chinese and English)")
    print("=" * 70)

    # Check dependencies
    print("\nDependency check:")
    print("-" * 30)

    dependencies = [
        ("vosk", "✓ Installed" if HAS_VOSK else "✗ Not installed (required)"),
        ("pydub", "✓ Installed" if HAS_PYDUB else "○ Optional"),
    ]

    for dep, status in dependencies:
        print(f"{dep:20} {status}")

    if not HAS_VOSK:
        print("\nPlease install vosk: pip install vosk")
        print("And download model files:")
        print("  Chinese model: https://alphacephei.com/vosk/models/vosk-model-cn-0.22.zip")
        print("  English model: https://alphacephei.com/vosk/models/vosk-model-en-us-0.22.zip")
        return

    # Test files (replace with actual file paths)
    test_files = [
        ("E:/Robotarm/system/speech/recording_20260114_180314_67385336.wav", "chinese"),
        ("E:/Robotarm/system/speech/recording_20260114_180306_09f5e934.wav", "english")
    ]

    # Use context manager to ensure resource cleanup
    print("\n1. Creating speech recognition module...")
    try:
        with create_speech_recognition_module({
            "chinese_model_path": str(VOSK_CN_MODEL_PATH),
            "english_model_path": str(VOSK_EN_MODEL_PATH),
            "preload_models": True,
            "max_workers": 2
        }) as module:

            # Display module information
            info = module.get_module_info()
            print(f"Module name: {info['module_name']}")
            print(f"Version: {info['version']}")
            print(f"Description: {info['description']}")
            print(f"Supported languages: {', '.join(info['supported_languages'])}")

            print("\nModel status:")
            for lang, status in info["model_status"].items():
                loaded = "✓ Loaded" if status["loaded"] else "✗ Not loaded"
                exists = "✓ Exists" if status["exists"] else "✗ Does not exist"
                print(f"  {lang:10} {loaded}, Path: {Path(status['model_path']).name} ({exists})")

            # Test recognition
            for i, (audio_file, language) in enumerate(test_files, 1):
                if Path(audio_file).exists():
                    print(f"\n{i}. Testing {language} recognition:")
                    print(f"   File: {Path(audio_file).name}")

                    # Use modular interface
                    result = module.process({
                        "audio_file_path": audio_file,
                        "language": language
                    })

                    print(f"   Status: {result['status']}")
                    print(f"   Message: {result['message']}")

                    if result['status'] == 'success':
                        recognition_result = result['result']
                        print(f"   Language: {recognition_result['language']}")
                        print(f"   Text: {recognition_result['text'][:100]}...")
                        print(f"   Word count: {recognition_result['word_count']}")
                        print(f"   Confidence: {recognition_result['confidence']:.2f}")
                        print(f"   Processing time: {recognition_result['processing_time']:.2f}s")
                    else:
                        print(f"   Error: {result.get('error_message', 'Unknown error')}")
                else:
                    print(f"\n{i}. Test file does not exist: {audio_file}")
                    print("   Usage instructions:")
                    print("     1. Ensure audio file exists")
                    print("     2. Supported formats: .wav, .mp3, .flac, .m4a, .aac, .ogg")
                    print("     3. Recommended to use WAV format, 16000Hz sample rate, mono")

            # Test batch recognition
            print("\n3. Testing batch recognition...")
            existing_files = [(f, lang) for f, lang in test_files if Path(f).exists()]
            if len(existing_files) >= 2:
                batch_results = module.recognize_batch(existing_files)
                print(f"Batch recognition completed, total {len(batch_results)} results:")
                for result in batch_results:
                    status = "✓" if result.status == 'success' else "✗"
                    print(f"  {status} {Path(result.audio_file).name}: {result.language}, duration: {result.processing_time:.2f}s")

            # Test quick function
            print("\n4. Testing quick recognition function...")
            for audio_file, language in existing_files[:1]:  # Only test first
                try:
                    quick_result = recognize_audio_file(audio_file, language)
                    print(f"Quick recognition: {Path(audio_file).name} -> {quick_result['text'][:50]}...")
                except Exception as e:
                    print(f"Quick recognition failed: {e}")

    except Exception as e:
        print(f"Module test failed: {e}")
        import traceback
        traceback.print_exc()

    print("\nTest completed!")
    print("=" * 70)


if __name__ == "__main__":
    # Run test
    main()