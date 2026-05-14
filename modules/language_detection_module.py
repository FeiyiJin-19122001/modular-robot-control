"""
Language Detection Module - Modular Version
Function: Input audio file, output detected language (Chinese or English)
Supports online detection (Google API), provides modular interface and event-driven architecture
"""

import os
import time
import wave
import json
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Union, Any, Callable
from dataclasses import dataclass
import logging
import numpy as np
import threading
import queue
import uuid
from datetime import datetime, timedelta
import hashlib
import sys
from paths import SPEECH_DIR, LOGS_DIR

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Try to import dependencies
try:
    import speech_recognition as sr
    HAS_SPEECHRECOGNITION = True
except ImportError:
    HAS_SPEECHRECOGNITION = False
    logger.error("speech_recognition not installed, language detection functionality unavailable")


@dataclass
class DetectionResult:
    """Detection result data class"""
    file_path: str
    predicted_language: str  # 'chinese', 'english', 'unknown'
    language_code: str  # 'zh-CN', 'en-US', 'unknown'
    confidence: float  # confidence 0.0-1.0
    processing_time: float  # processing time (seconds)
    session_id: Optional[str] = None  # session ID
    additional_info: Optional[Dict] = None  # additional information


@dataclass
class BatchStatistics:
    """Batch processing statistics"""
    total_files: int
    chinese_files: int
    english_files: int
    unknown_files: int
    total_accuracy: float
    chinese_accuracy: float
    english_accuracy: float
    avg_processing_time: float
    min_processing_time: float
    max_processing_time: float


@dataclass
class LanguageDetectionEvent:
    """Language detection event"""
    event_type: str  # detection_started, detection_completed, detection_error
    session_id: str
    timestamp: float
    data: Dict[str, Any]
    metadata: Dict[str, Any] = None


class EventBus:
    """Simple event bus system"""

    def __init__(self):
        self.subscribers = {}
        self.lock = threading.Lock()

    def subscribe(self, event_type: str, callback: Callable):
        """Subscribe to a specific event type"""
        with self.lock:
            if event_type not in self.subscribers:
                self.subscribers[event_type] = []
            self.subscribers[event_type].append(callback)
            logger.debug(f"Subscribed to event: {event_type}, current subscribers: {len(self.subscribers[event_type])}")

    def unsubscribe(self, event_type: str, callback: Callable):
        """Unsubscribe"""
        with self.lock:
            if event_type in self.subscribers:
                try:
                    self.subscribers[event_type].remove(callback)
                except ValueError:
                    pass

    def publish(self, event: LanguageDetectionEvent):
        """Publish event"""
        event_type = event.event_type
        with self.lock:
            if event_type in self.subscribers:
                for callback in self.subscribers[event_type]:
                    try:
                        callback(event)
                    except Exception as e:
                        logger.error(f"Event callback execution failed: {e}")

    def clear(self):
        """Clear all subscribers"""
        with self.lock:
            self.subscribers.clear()


class LanguageDetectionEngine:
    """Language detection engine core class"""

    def __init__(self,
                 detection_duration: float = 3.0,
                 confidence_threshold: float = 0.5,
                 enable_logging: bool = True):
        """
        Initialize language detection engine

        Args:
            detection_duration: Process only the first N seconds of audio
            confidence_threshold: Confidence threshold, below this returns 'unknown'
            enable_logging: Whether to enable logging
        """
        if not HAS_SPEECHRECOGNITION:
            raise ImportError("speech_recognition module not installed, cannot initialize language detection engine")

        self.recognizer = sr.Recognizer()
        self.detection_duration = detection_duration
        self.confidence_threshold = confidence_threshold
        self.results_history = []  # history results

        # Configure logging
        self.logger = logging.getLogger(__name__ + ".Engine")
        if enable_logging:
            self.logger.setLevel(logging.INFO)

        # Supported audio formats
        self.supported_formats = {'.wav', '.flac', '.mp3', '.m4a', '.ogg', '.aac'}

        # Language code mapping
        self.language_code_map = {
            'chinese': 'zh-CN',
            'english': 'en-US',
            'unknown': 'unknown'
        }

        self.logger.info(f"Language detection engine initialized, detection duration: {detection_duration} seconds")

    def detect_language(self, audio_path: str, session_id: Optional[str] = None) -> DetectionResult:
        """
        Detect language of audio file

        Args:
            audio_path: Audio file path
            session_id: Optional session ID

        Returns:
            DetectionResult object containing detection results
        """
        start_time = time.time()

        if not session_id:
            session_id = str(uuid.uuid4())

        # Check if file exists
        if not os.path.exists(audio_path):
            self.logger.error(f"File not found: {audio_path}")
            return DetectionResult(
                file_path=audio_path,
                predicted_language="unknown",
                language_code="unknown",
                confidence=0.0,
                processing_time=0.0,
                session_id=session_id,
                additional_info={"error": "File not found"}
            )

        # Check file format
        file_ext = Path(audio_path).suffix.lower()
        if file_ext not in self.supported_formats:
            self.logger.warning(f"Unsupported audio format: {file_ext}")

        try:
            # Read audio file
            with sr.AudioFile(audio_path) as source:
                # Read only first detection_duration seconds
                audio = self.recognizer.record(source, duration=self.detection_duration)

            # Try Chinese recognition
            chinese_result = self._recognize_google(audio, 'zh-CN')
            # Try English recognition
            english_result = self._recognize_google(audio, 'en-US')

            # Parse recognition results
            chinese_confidence, chinese_text = self._parse_recognition_result(chinese_result)
            english_confidence, english_text = self._parse_recognition_result(english_result)

            # Determine language
            predicted_lang, confidence = self._determine_language(
                chinese_confidence, chinese_text,
                english_confidence, english_text
            )

            # Apply confidence threshold
            if confidence < self.confidence_threshold:
                predicted_lang = "unknown"

            processing_time = time.time() - start_time
            language_code = self.language_code_map.get(predicted_lang, "unknown")

            # Create result object
            result = DetectionResult(
                file_path=audio_path,
                predicted_language=predicted_lang,
                language_code=language_code,
                confidence=confidence,
                processing_time=processing_time,
                session_id=session_id,
                additional_info={
                    "chinese_confidence": chinese_confidence,
                    "english_confidence": english_confidence,
                    "chinese_text_preview": chinese_text[:50] if chinese_text else "",
                    "english_text_preview": english_text[:50] if english_text else "",
                    "detection_duration": self.detection_duration,
                    "filename": Path(audio_path).name,
                    "file_size": os.path.getsize(audio_path) if os.path.exists(audio_path) else 0
                }
            )

            # Save to history
            self.results_history.append(result)

            self.logger.info(f"Detection completed: {Path(audio_path).name} -> {predicted_lang} (confidence: {confidence:.3f})")

            return result

        except Exception as e:
            self.logger.error(f"Error processing file {audio_path}: {e}")
            processing_time = time.time() - start_time

            return DetectionResult(
                file_path=audio_path,
                predicted_language="unknown",
                language_code="unknown",
                confidence=0.0,
                processing_time=processing_time,
                session_id=session_id,
                additional_info={"error": str(e)}
            )

    def _recognize_google(self, audio, language: str) -> Optional[Dict]:
        """Call Google speech recognition API"""
        try:
            return self.recognizer.recognize_google(
                audio,
                language=language,
                show_all=True
            )
        except sr.UnknownValueError:
            return None
        except sr.RequestError as e:
            self.logger.warning(f"{language} recognition request failed: {e}")
            return None

    def _parse_recognition_result(self, result: Optional[Dict]) -> Tuple[float, str]:
        """Parse recognition result"""
        confidence = 0.0
        text = ""

        if result and isinstance(result, dict) and 'alternative' in result:
            if result['alternative']:
                confidence = result['alternative'][0].get('confidence', 0.0)
                text = result['alternative'][0].get('transcript', "")

        return confidence, text

    def _determine_language(self,
                            chinese_confidence: float,
                            chinese_text: str,
                            english_confidence: float,
                            english_text: str) -> Tuple[str, float]:
        """Determine language"""
        predicted_lang = "unknown"
        confidence = 0.0

        # Case 1: Only Chinese recognition succeeded
        if chinese_confidence > 0 and english_confidence == 0:
            predicted_lang = "chinese"
            confidence = min(0.95, chinese_confidence + 0.1)

        # Case 2: Only English recognition succeeded
        elif english_confidence > 0 and chinese_confidence == 0:
            predicted_lang = "english"
            confidence = min(0.95, english_confidence + 0.1)

        # Case 3: Both languages recognized
        elif chinese_confidence > 0 and english_confidence > 0:
            # Compare confidence
            if chinese_confidence > english_confidence + 0.1:
                predicted_lang = "chinese"
                confidence = chinese_confidence
            elif english_confidence > chinese_confidence + 0.1:
                predicted_lang = "english"
                confidence = english_confidence
            else:
                # Confidence close, check text content
                chinese_char_count = sum(1 for c in chinese_text if '\u4e00' <= c <= '\u9fff')
                english_word_count = len(english_text.split())

                if chinese_char_count > english_word_count:
                    predicted_lang = "chinese"
                    confidence = max(chinese_confidence, 0.6)
                else:
                    predicted_lang = "english"
                    confidence = max(english_confidence, 0.6)

        # Case 4: Neither recognized
        else:
            predicted_lang = "unknown"
            confidence = 0.5

        return predicted_lang, confidence

    def detect_batch(self,
                     audio_paths: List[str],
                     true_labels: Optional[List[str]] = None,
                     session_id_prefix: str = "batch") -> List[DetectionResult]:
        """
        Batch detect audio files

        Args:
            audio_paths: List of audio file paths
            true_labels: List of true labels (optional), used to calculate accuracy
            session_id_prefix: Session ID prefix

        Returns:
            List of detection results
        """
        results = []
        batch_id = f"{session_id_prefix}_{str(uuid.uuid4())[:8]}"

        for i, audio_path in enumerate(audio_paths):
            self.logger.info(f"Processing file {i + 1}/{len(audio_paths)}: {Path(audio_path).name}")

            # Create unique session ID for each file
            file_session_id = f"{batch_id}_{i:04d}"
            result = self.detect_language(audio_path, file_session_id)

            # If true labels provided, add to result
            if true_labels and i < len(true_labels):
                result.additional_info["true_language"] = true_labels[i]
                result.additional_info["correct"] = (
                        result.predicted_language == true_labels[i]
                )

            results.append(result)

        return results

    def detect_directory(self,
                         directory_path: str,
                         recursive: bool = True) -> List[DetectionResult]:
        """
        Detect all audio files in a directory

        Args:
            directory_path: Directory path
            recursive: Whether to search subdirectories recursively

        Returns:
            List of detection results
        """
        directory = Path(directory_path)

        if not directory.exists():
            self.logger.error(f"Directory does not exist: {directory_path}")
            return []

        audio_paths = []

        # Search for audio files
        if recursive:
            for ext in self.supported_formats:
                audio_paths.extend(directory.rglob(f"*{ext}"))
                audio_paths.extend(directory.rglob(f"*{ext.upper()}"))
        else:
            for ext in self.supported_formats:
                audio_paths.extend(directory.glob(f"*{ext}"))
                audio_paths.extend(directory.glob(f"*{ext.upper()}"))

        audio_paths = [str(path) for path in audio_paths]

        self.logger.info(f"Found {len(audio_paths)} audio files in directory {directory_path}")

        return self.detect_batch(audio_paths, session_id_prefix="dir_scan")

    def calculate_statistics(self, results: Optional[List[DetectionResult]] = None) -> BatchStatistics:
        """
        Calculate statistics for batch processing

        Args:
            results: List of detection results, if None uses all history results

        Returns:
            Statistics object
        """
        if results is None:
            results = self.results_history

        if not results:
            return BatchStatistics(
                total_files=0,
                chinese_files=0,
                english_files=0,
                unknown_files=0,
                total_accuracy=0.0,
                chinese_accuracy=0.0,
                english_accuracy=0.0,
                avg_processing_time=0.0,
                min_processing_time=0.0,
                max_processing_time=0.0
            )

        total_files = len(results)

        # Count per language
        chinese_files = sum(1 for r in results if r.predicted_language == "chinese")
        english_files = sum(1 for r in results if r.predicted_language == "english")
        unknown_files = sum(1 for r in results if r.predicted_language == "unknown")

        # Calculate accuracy (requires true labels)
        chinese_correct = 0
        chinese_total = 0
        english_correct = 0
        english_total = 0
        total_correct = 0

        for result in results:
            true_lang = result.additional_info.get("true_language")
            correct = result.additional_info.get("correct", False)

            if true_lang is not None:
                if true_lang == "chinese":
                    chinese_total += 1
                    if correct:
                        chinese_correct += 1
                        total_correct += 1
                elif true_lang == "english":
                    english_total += 1
                    if correct:
                        english_correct += 1
                        total_correct += 1

        total_accuracy = total_correct / (chinese_total + english_total) if (chinese_total + english_total) > 0 else 0.0
        chinese_accuracy = chinese_correct / chinese_total if chinese_total > 0 else 0.0
        english_accuracy = english_correct / english_total if english_total > 0 else 0.0

        # Processing time statistics
        processing_times = [r.processing_time for r in results]
        avg_processing_time = np.mean(processing_times) if processing_times else 0.0
        min_processing_time = np.min(processing_times) if processing_times else 0.0
        max_processing_time = np.max(processing_times) if processing_times else 0.0

        return BatchStatistics(
            total_files=total_files,
            chinese_files=chinese_files,
            english_files=english_files,
            unknown_files=unknown_files,
            total_accuracy=total_accuracy,
            chinese_accuracy=chinese_accuracy,
            english_accuracy=english_accuracy,
            avg_processing_time=avg_processing_time,
            min_processing_time=min_processing_time,
            max_processing_time=max_processing_time
        )

    def print_statistics(self, results: Optional[List[DetectionResult]] = None):
        """Print statistics"""
        stats = self.calculate_statistics(results)

        if results is None:
            results = self.results_history

        print("\n" + "=" * 60)
        print("Language Detection Statistics")
        print("=" * 60)
        print(f"Total files: {stats.total_files}")
        print(f"Chinese detected: {stats.chinese_files}")
        print(f"English detected: {stats.english_files}")
        print(f"Unknown detected: {stats.unknown_files}")

        if stats.total_files > 0:
            print(f"\nProcessing time statistics:")
            print(f"  Average time: {stats.avg_processing_time:.3f}s")
            print(f"  Min time: {stats.min_processing_time:.3f}s")
            print(f"  Max time: {stats.max_processing_time:.3f}s")

        if stats.total_accuracy > 0:
            print(f"\nAccuracy statistics (based on provided ground truth labels):")
            print(f"  Overall accuracy: {stats.total_accuracy:.2%}")
            print(f"  Chinese accuracy: {stats.chinese_accuracy:.2%}")
            print(f"  English accuracy: {stats.english_accuracy:.2%}")

    def save_results(self,
                     results: List[DetectionResult],
                     output_file: str = "language_detection_results.json"):
        """
        Save detection results to JSON file

        Args:
            results: List of detection results
            output_file: Output file path
        """
        if not results:
            self.logger.warning("No results to save")
            return False

        try:
            # Convert to dictionary format
            results_dict = []
            for result in results:
                result_dict = {
                    "session_id": result.session_id,
                    "file_path": result.file_path,
                    "predicted_language": result.predicted_language,
                    "language_code": result.language_code,
                    "confidence": result.confidence,
                    "processing_time": result.processing_time,
                    "additional_info": result.additional_info
                }
                results_dict.append(result_dict)

            # Add statistics
            stats = self.calculate_statistics(results)
            output_data = {
                "timestamp": datetime.now().isoformat(),
                "statistics": {
                    "total_files": stats.total_files,
                    "chinese_files": stats.chinese_files,
                    "english_files": stats.english_files,
                    "unknown_files": stats.unknown_files,
                    "total_accuracy": stats.total_accuracy,
                    "chinese_accuracy": stats.chinese_accuracy,
                    "english_accuracy": stats.english_accuracy,
                    "avg_processing_time": stats.avg_processing_time,
                    "min_processing_time": stats.min_processing_time,
                    "max_processing_time": stats.max_processing_time
                },
                "results": results_dict
            }

            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)

            self.logger.info(f"Results saved to: {output_file}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to save results: {e}")
            return False

    def clear_history(self):
        """Clear history records"""
        self.results_history.clear()
        self.logger.info("History cleared")

    def get_latest_result(self) -> Optional[DetectionResult]:
        """Get latest detection result"""
        if self.results_history:
            return self.results_history[-1]
        return None

    def get_all_results(self) -> List[DetectionResult]:
        """Get all history results"""
        return self.results_history.copy()

    def get_config(self) -> Dict:
        """Get current configuration"""
        return {
            "detection_duration": self.detection_duration,
            "confidence_threshold": self.confidence_threshold,
            "supported_formats": list(self.supported_formats)
        }


class FileWatcher:
    """File watcher, monitors directory for new files"""

    def __init__(self, watch_dir: str, event_bus: Optional[EventBus] = None):
        """
        Initialize file watcher

        Args:
            watch_dir: Directory to watch
            event_bus: Event bus
        """
        self.watch_dir = Path(watch_dir)
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self.event_bus = event_bus or EventBus()
        self.watched_files = set()
        self.is_watching = False
        self.watch_thread = None
        self.stop_event = threading.Event()

        # Initialize existing files
        self._init_existing_files()

        logger.info(f"File watcher initialized, watching directory: {watch_dir}")

    def _init_existing_files(self):
        """Initialize existing files"""
        if self.watch_dir.exists():
            for file in self.watch_dir.glob("*"):
                if file.is_file():
                    self.watched_files.add(str(file))

    def start_watching(self, interval: float = 1.0):
        """Start watching directory"""
        if self.is_watching:
            logger.warning("File watcher already running")
            return

        self.is_watching = True
        self.stop_event.clear()

        self.watch_thread = threading.Thread(
            target=self._watch_loop,
            args=(interval,),
            daemon=True
        )
        self.watch_thread.start()

        logger.info(f"Started watching directory: {self.watch_dir}, check interval: {interval}s")

    def _watch_loop(self, interval: float):
        """Watch loop"""
        while self.is_watching and not self.stop_event.is_set():
            try:
                self._check_new_files()
            except Exception as e:
                logger.error(f"Error checking new files: {e}")

            time.sleep(interval)

    def _check_new_files(self):
        """Check for new files"""
        current_files = set()

        # Get all files in current directory
        for file in self.watch_dir.glob("*"):
            if file.is_file():
                file_str = str(file)
                current_files.add(file_str)

                # If new file, publish event
                if file_str not in self.watched_files:
                    self._on_new_file(file_str)

        # Update watched files set
        self.watched_files = current_files

    def _on_new_file(self, filepath: str):
        """Handle new file event"""
        logger.info(f"New file detected: {Path(filepath).name}")

        # Publish new file event
        event = LanguageDetectionEvent(
            event_type="new_file_detected",
            session_id=str(uuid.uuid4()),
            timestamp=time.time(),
            data={
                "filepath": filepath,
                "filename": Path(filepath).name,
                "file_size": os.path.getsize(filepath) if os.path.exists(filepath) else 0
            }
        )
        self.event_bus.publish(event)

    def stop_watching(self):
        """Stop watching"""
        self.is_watching = False
        self.stop_event.set()

        if self.watch_thread and self.watch_thread.is_alive():
            self.watch_thread.join(timeout=2)

        logger.info("File watcher stopped")

    def subscribe(self, event_type: str, callback: Callable[[LanguageDetectionEvent], None]):
        """Subscribe to event"""
        self.event_bus.subscribe(event_type, callback)

    def unsubscribe(self, event_type: str, callback: Callable):
        """Unsubscribe from event"""
        self.event_bus.unsubscribe(event_type, callback)


class LanguageDetectionModule:
    """
    Language Detection Module - Modular Version
    Provides standardized module interface for easy system integration
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize language detection module

        Args:
            config: Configuration dictionary
        """
        # Load configuration
        self.config = self._load_config(config)

        # Check dependencies
        if not HAS_SPEECHRECOGNITION:
            raise ImportError("speech_recognition module not installed, please run: pip install SpeechRecognition")

        # Initialize detection engine
        self.engine = LanguageDetectionEngine(
            detection_duration=self.config["detection_duration"],
            confidence_threshold=self.config["confidence_threshold"],
            enable_logging=self.config["enable_logging"]
        )

        # Initialize event bus
        self.event_bus = EventBus()

        # Initialize file watcher
        self.file_watcher = None
        if self.config["auto_watch_directory"]:
            self.file_watcher = FileWatcher(
                watch_dir=self.config["watch_directory"],
                event_bus=self.event_bus
            )

        # Module metadata
        self.metadata = {
            "module_name": "language_detection_v2",
            "version": "2.0.0",
            "author": "System",
            "description": "Language detection module, supports Chinese and English online detection (Google API)",
            "input_format": {
                "audio_file_path": "string (audio file path)",
                "session_id": "string (optional, session ID)"
            },
            "output_format": {
                "status": "string (success, error)",
                "message": "string (detailed message)",
                "language": "string (detected language)",
                "language_code": "string (language code)",
                "confidence": "float (confidence)",
                "session_id": "string (session ID)",
                "filepath": "string (audio file path)",
                "processing_time": "float (processing time in seconds)"
            },
            "events": [
                "detection_started",
                "detection_completed",
                "detection_error"
            ],
            "features": [
                "Online language detection (Google API)",
                "Chinese and English recognition",
                "Confidence evaluation",
                "Automatic file watching",
                "Event publish/subscribe",
                "Batch processing support",
                "Modular interface"
            ]
        }

        # Callback mapping
        self.callbacks = {}

        # Set up event handlers
        self._setup_event_handlers()

        logger.info(f"Language detection module initialized, detection duration: {self.config['detection_duration']}s")

    def _load_config(self, config_dict: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Load configuration"""
        default_config = {
            "detection_duration": 3.0,
            "confidence_threshold": 0.5,
            "enable_logging": True,
            "auto_watch_directory": False,  # Whether to automatically watch directory
            "watch_directory": str(SPEECH_DIR),  # Directory to watch
            "results_dir": str(LOGS_DIR),  # Results save directory
            "save_results": True,  # Whether to save results
        }

        if config_dict:
            default_config.update(config_dict)

        # Ensure directories exist
        results_dir = Path(default_config["results_dir"])
        results_dir.mkdir(parents=True, exist_ok=True)

        watch_dir = Path(default_config["watch_directory"])
        watch_dir.mkdir(parents=True, exist_ok=True)

        return default_config

    def _setup_event_handlers(self):
        """Set up event handlers"""
        if self.file_watcher:
            self.file_watcher.subscribe("new_file_detected", self._on_new_file_detected)

    def _on_new_file_detected(self, event: LanguageDetectionEvent):
        """New file detected event handler"""
        filepath = event.data.get("filepath")
        if filepath:
            # Automatically process new file
            logger.info(f"Automatically processing new file: {Path(filepath).name}")
            result = self._detect_file(filepath, event.session_id)

            # Publish detection completed event
            if result:
                completion_event = LanguageDetectionEvent(
                    event_type="detection_completed",
                    session_id=event.session_id,
                    timestamp=time.time(),
                    data=result,
                    metadata={"source": "auto_detection"}
                )
                self.event_bus.publish(completion_event)

    def _detect_file(self, audio_file_path: str, session_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Detect single file (internal method)"""
        if not session_id:
            session_id = str(uuid.uuid4())

        # Publish detection started event
        start_event = LanguageDetectionEvent(
            event_type="detection_started",
            session_id=session_id,
            timestamp=time.time(),
            data={
                "filepath": audio_file_path,
                "filename": Path(audio_file_path).name
            }
        )
        self.event_bus.publish(start_event)

        # Perform detection
        try:
            result = self.engine.detect_language(audio_file_path, session_id)

            # Convert to dictionary format
            result_dict = {
                "session_id": result.session_id,
                "filepath": result.file_path,
                "language": result.predicted_language,
                "language_code": result.language_code,
                "confidence": result.confidence,
                "processing_time": result.processing_time,
                "additional_info": result.additional_info
            }

            return result_dict

        except Exception as e:
            logger.error(f"Failed to detect file: {e}")

            # Publish error event
            error_event = LanguageDetectionEvent(
                event_type="detection_error",
                session_id=session_id,
                timestamp=time.time(),
                data={
                    "filepath": audio_file_path,
                    "error": str(e)
                }
            )
            self.event_bus.publish(error_event)

            return None

    def start(self) -> bool:
        """Start language detection module"""
        try:
            # Start file watcher
            if self.file_watcher and self.config["auto_watch_directory"]:
                self.file_watcher.start_watching(interval=2.0)
                logger.info("File watcher started")

            logger.info("Language detection module started successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to start language detection module: {e}")
            return False

    def stop(self):
        """Stop language detection module"""
        try:
            # Stop file watcher
            if self.file_watcher:
                self.file_watcher.stop_watching()

            # Clear event bus
            self.event_bus.clear()

            logger.info("Language detection module stopped")

        except Exception as e:
            logger.error(f"Failed to stop language detection module: {e}")

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process input data - standardized module interface

        Args:
            input_data: Input data dictionary

        Returns:
            Processing result dictionary
        """
        # Validate input
        if 'audio_file_path' not in input_data:
            return {
                "status": "error",
                "message": "Input must contain 'audio_file_path'",
                "language": "unknown",
                "language_code": "unknown",
                "confidence": 0.0,
                "session_id": "",
                "filepath": "",
                "processing_time": 0.0
            }

        audio_file_path = input_data['audio_file_path']
        session_id = input_data.get('session_id', str(uuid.uuid4()))

        # Validate file
        if not Path(audio_file_path).exists():
            return {
                "status": "error",
                "message": f"Audio file does not exist: {audio_file_path}",
                "language": "unknown",
                "language_code": "unknown",
                "confidence": 0.0,
                "session_id": session_id,
                "filepath": audio_file_path,
                "processing_time": 0.0
            }

        try:
            logger.info(f"Starting language detection: {Path(audio_file_path).name}, session: {session_id[:8]}")

            # Perform detection
            result_dict = self._detect_file(audio_file_path, session_id)

            if result_dict:
                # Save result (if configured)
                if self.config["save_results"]:
                    self._save_detection_result(result_dict)

                return {
                    "status": "success",
                    "message": "Language detection successful",
                    "language": result_dict["language"],
                    "language_code": result_dict["language_code"],
                    "confidence": result_dict["confidence"],
                    "session_id": result_dict["session_id"],
                    "filepath": result_dict["filepath"],
                    "processing_time": result_dict["processing_time"],
                    "additional_info": result_dict.get("additional_info", {})
                }
            else:
                return {
                    "status": "error",
                    "message": "Language detection failed",
                    "language": "unknown",
                    "language_code": "unknown",
                    "confidence": 0.0,
                    "session_id": session_id,
                    "filepath": audio_file_path,
                    "processing_time": 0.0
                }

        except Exception as e:
            logger.error(f"Failed to process language detection request: {e}")
            return {
                "status": "error",
                "message": f"Processing failed: {str(e)}",
                "language": "unknown",
                "language_code": "unknown",
                "confidence": 0.0,
                "session_id": session_id,
                "filepath": audio_file_path,
                "processing_time": 0.0
            }

    def _save_detection_result(self, result_dict: Dict[str, Any]):
        """Save detection result"""
        try:
            results_dir = Path(self.config["results_dir"])
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            session_id_short = result_dict["session_id"][:8]

            filename = f"detection_{timestamp}_{session_id_short}.json"
            filepath = results_dir / filename

            # Create result data
            result_data = {
                "timestamp": datetime.now().isoformat(),
                "result": result_dict
            }

            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(result_data, f, ensure_ascii=False, indent=2)

            logger.debug(f"Detection result saved: {filepath}")

        except Exception as e:
            logger.error(f"Failed to save detection result: {e}")

    def detect_batch(self, audio_paths: List[str]) -> Dict[str, Any]:
        """
        Batch detect audio files

        Args:
            audio_paths: List of audio file paths

        Returns:
            Batch processing result
        """
        if not audio_paths:
            return {
                "status": "error",
                "message": "No audio files provided",
                "results": [],
                "total": 0,
                "successful": 0,
                "failed": 0
            }

        batch_id = f"batch_{str(uuid.uuid4())[:8]}"
        results = []
        successful = 0
        failed = 0

        logger.info(f"Starting batch detection, files: {len(audio_paths)}, batch ID: {batch_id}")

        for i, audio_path in enumerate(audio_paths):
            try:
                # Create session ID for each file
                session_id = f"{batch_id}_{i:04d}"

                # Perform detection
                result = self.process({
                    "audio_file_path": audio_path,
                    "session_id": session_id
                })

                if result["status"] == "success":
                    successful += 1
                else:
                    failed += 1

                results.append(result)

                logger.debug(f"Progress: {i+1}/{len(audio_paths)}")

            except Exception as e:
                logger.error(f"Error processing file {audio_path}: {e}")
                failed += 1
                results.append({
                    "status": "error",
                    "message": str(e),
                    "filepath": audio_path
                })

        # Save batch results
        if self.config["save_results"] and results:
            self._save_batch_results(batch_id, results)

        logger.info(f"Batch detection completed, successful: {successful}, failed: {failed}")

        return {
            "status": "success",
            "message": f"Batch detection completed, successful: {successful}, failed: {failed}",
            "results": results,
            "total": len(audio_paths),
            "successful": successful,
            "failed": failed,
            "batch_id": batch_id
        }

    def _save_batch_results(self, batch_id: str, results: List[Dict[str, Any]]):
        """Save batch results"""
        try:
            results_dir = Path(self.config["results_dir"])
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            filename = f"batch_{timestamp}_{batch_id}.json"
            filepath = results_dir / filename

            # Statistics
            stats = {
                "total": len(results),
                "successful": sum(1 for r in results if r.get("status") == "success"),
                "failed": sum(1 for r in results if r.get("status") == "error"),
                "languages": {}
            }

            # Language distribution statistics
            for result in results:
                if result.get("status") == "success":
                    lang = result.get("language", "unknown")
                    stats["languages"][lang] = stats["languages"].get(lang, 0) + 1

            # Create batch result data
            batch_data = {
                "batch_id": batch_id,
                "timestamp": datetime.now().isoformat(),
                "statistics": stats,
                "results": results
            }

            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(batch_data, f, ensure_ascii=False, indent=2)

            logger.info(f"Batch results saved: {filepath}")

        except Exception as e:
            logger.error(f"Failed to save batch results: {e}")

    def subscribe(self, event_type: str, callback: Callable[[Dict[str, Any]], None]):
        """
        Subscribe to module events

        Args:
            event_type: Event type
            callback: Callback function, receives event data dictionary
        """
        def wrapped_callback(event: LanguageDetectionEvent):
            # Convert LanguageDetectionEvent to standard dictionary format
            event_data = {
                "event_type": event.event_type,
                "session_id": event.session_id,
                "timestamp": event.timestamp,
                "data": event.data,
                "metadata": event.metadata or {}
            }
            callback(event_data)

        self.event_bus.subscribe(event_type, wrapped_callback)
        self.callbacks[(event_type, callback)] = wrapped_callback

    def unsubscribe(self, event_type: str, callback: Callable):
        """Unsubscribe from event"""
        wrapped_callback = self.callbacks.get((event_type, callback))
        if wrapped_callback:
            self.event_bus.unsubscribe(event_type, wrapped_callback)
            del self.callbacks[(event_type, callback)]

    def get_info(self) -> Dict[str, Any]:
        """Get module information"""
        info = self.metadata.copy()
        info["config"] = self.config

        # Add engine status information
        info["engine_status"] = {
            "detection_duration": self.engine.detection_duration,
            "confidence_threshold": self.engine.confidence_threshold,
            "history_count": len(self.engine.results_history),
            "file_watcher_active": self.file_watcher.is_watching if self.file_watcher else False
        }

        return info

    def update_config(self, new_config: Dict[str, Any]):
        """Update configuration"""
        for key, value in new_config.items():
            if key in self.config:
                self.config[key] = value

        # Reinitialize engine if needed
        if "detection_duration" in new_config or "confidence_threshold" in new_config:
            self.engine = LanguageDetectionEngine(
                detection_duration=self.config["detection_duration"],
                confidence_threshold=self.config["confidence_threshold"],
                enable_logging=self.config["enable_logging"]
            )

        # Update file watcher if needed
        if "auto_watch_directory" in new_config or "watch_directory" in new_config:
            if self.file_watcher:
                self.file_watcher.stop_watching()

            if self.config["auto_watch_directory"]:
                self.file_watcher = FileWatcher(
                    watch_dir=self.config["watch_directory"],
                    event_bus=self.event_bus
                )
                self.file_watcher.start_watching()

        logger.info("Module configuration updated")

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics"""
        stats = self.engine.calculate_statistics()

        return {
            "total_files": stats.total_files,
            "chinese_files": stats.chinese_files,
            "english_files": stats.english_files,
            "unknown_files": stats.unknown_files,
            "avg_processing_time": stats.avg_processing_time,
            "accuracy_stats": {
                "total_accuracy": stats.total_accuracy,
                "chinese_accuracy": stats.chinese_accuracy,
                "english_accuracy": stats.english_accuracy
            } if stats.total_accuracy > 0 else {}
        }

    def clear_history(self):
        """Clear history records"""
        self.engine.clear_history()
        logger.info("History cleared")


# Factory function
def create_language_detection_module(config: Optional[Dict[str, Any]] = None) -> LanguageDetectionModule:
    """Create language detection module instance"""
    return LanguageDetectionModule(config)


# Simplified API interface function (backward compatible)
def detect_audio_language(audio_path: str,
                          detection_duration: float = 3.0,
                          confidence_threshold: float = 0.5) -> Dict:
    """
    Quick function to detect audio language

    Args:
        audio_path: Audio file path
        detection_duration: Detection duration (seconds)
        confidence_threshold: Confidence threshold

    Returns:
        Dictionary containing detection results
    """
    if not HAS_SPEECHRECOGNITION:
        return {
            "error": "speech_recognition module not installed",
            "predicted_language": "unknown",
            "confidence": 0.0
        }

    detector = LanguageDetectionEngine(
        detection_duration=detection_duration,
        confidence_threshold=confidence_threshold,
        enable_logging=False
    )

    result = detector.detect_language(audio_path)

    return {
        "file_path": result.file_path,
        "predicted_language": result.predicted_language,
        "language_code": result.language_code,
        "confidence": result.confidence,
        "processing_time": result.processing_time,
        "is_chinese": result.predicted_language == "chinese",
        "is_english": result.predicted_language == "english",
        "is_unknown": result.predicted_language == "unknown",
        "filename": Path(audio_path).name,
        "session_id": result.session_id
    }


# Test function - directly test existing files
def test_existing_files():
    """Test language detection on existing recorded files"""

    print("=" * 70)
    print("Testing Language Detection on Existing Recorded Files")
    print("=" * 70)

    # Check directory
    speech_dir = Path("E:/Robotarm/system/speech")
    if not speech_dir.exists():
        print(f"Directory does not exist: {speech_dir}")
        return

    # Find audio files
    supported_formats = {'.wav', '.flac', '.mp3', '.m4a', '.ogg', '.aac'}
    audio_files = []

    for fmt in supported_formats:
        audio_files.extend(speech_dir.glob(f"*{fmt}"))
        audio_files.extend(speech_dir.glob(f"*{fmt.upper()}"))

    audio_files = [str(f) for f in audio_files]

    if not audio_files:
        print("No audio files found in directory")
        return

    print(f"Found {len(audio_files)} audio files")

    # Create module
    try:
        module = create_language_detection_module({
            "detection_duration": 3.0,
            "confidence_threshold": 0.5,
            "auto_watch_directory": False,
            "save_results": False
        })
    except ImportError as e:
        print(f"Failed to create module: {e}")
        return

    # Test each file
    for i, audio_file in enumerate(audio_files[:5]):  # Only test first 5 files
        print(f"\nTest file {i+1}/{len(audio_files[:5])}: {Path(audio_file).name}")

        # Use module interface to detect
        result = module.process({"audio_file_path": audio_file})

        if result["status"] == "success":
            print(f"  Detection result: {result['language']} ({result['language_code']})")
            print(f"  Confidence: {result['confidence']:.3f}")
            print(f"  Processing time: {result['processing_time']:.3f}s")

            # Display text preview
            if "additional_info" in result:
                info = result["additional_info"]
                if info.get("chinese_text_preview"):
                    print(f"  Chinese recognition preview: {info['chinese_text_preview']}")
                if info.get("english_text_preview"):
                    print(f"  English recognition preview: {info['english_text_preview']}")
        else:
            print(f"  Detection failed: {result['message']}")

    print(f"\n{'=' * 70}")
    print("Test completed")
    print("Hint: To test full functionality, run example_usage()")


def check_dependencies():
    """Check dependencies"""
    dependencies = {
        "speech_recognition": ("Speech recognition (required)", True),
        "numpy": ("Numerical computation (required)", True),
    }

    print("\nChecking dependencies...")
    all_ok = True
    for lib, (desc, required) in dependencies.items():
        try:
            __import__(lib)
            print(f"✓ {lib:20} - {desc}")
        except ImportError:
            if required:
                print(f"✗ {lib:20} - {desc} (required)")
                all_ok = False
            else:
                print(f"○ {lib:20} - {desc} (optional)")

    print()
    return all_ok


# Example usage function
def example_usage():
    """Module usage example"""

    def event_callback(event_data: Dict[str, Any]):
        """Event callback example"""
        event_type = event_data["event_type"]
        if event_type == "detection_completed":
            data = event_data["data"]
            print(f"\n[Event] Language detection completed: {data.get('language')} (confidence: {data.get('confidence'):.3f})")
            print(f"      File: {Path(data.get('filepath')).name}")
            print(f"      Session ID: {data.get('session_id')[:8]}")

    print("=" * 70)
    print("Language Detection Module Test - Modular Version")
    print("=" * 70)
    print("Instructions:")
    print("1. Automatically monitor recording directory, detect language of new recording files")
    print("2. Supports manual detection of single file")
    print("3. Supports batch detection")
    print("=" * 70)

    # Create module
    try:
        module = create_language_detection_module({
            "detection_duration": 3.0,
            "confidence_threshold": 0.5,
            "auto_watch_directory": True,
            "watch_directory": str(SPEECH_DIR),
            "results_dir": str(LOGS_DIR),
            "save_results": True
        })
    except ImportError as e:
        print(f"Failed to create module: {e}")
        return

    # Subscribe to detection completed event
    module.subscribe("detection_completed", event_callback)

    # Display module information
    info = module.get_info()
    print(f"\nModule information:")
    print(f"  Name: {info['module_name']}")
    print(f"  Version: {info['version']}")
    print(f"  Description: {info['description']}")
    print(f"  Detection duration: {info['config']['detection_duration']}s")
    print(f"  Confidence threshold: {info['config']['confidence_threshold']}")

    # Start module
    if not module.start():
        print("Module start failed")
        return

    try:
        print("\nLanguage detection module started, monitoring directory...")

        # Test existing files
        print("\nScanning existing files...")
        test_existing_files()

        # Wait for user input to exit
        print("\nModule is running, press Enter to exit...")
        input()

    except KeyboardInterrupt:
        print("\n\nInterrupt received, stopping module...")
    finally:
        module.stop()
        print("Program exited")


if __name__ == "__main__":
    # Check dependencies
    if not check_dependencies():
        print("Environment check failed, please install required dependencies:")
        print("pip install SpeechRecognition numpy")
        choice = input("\nContinue anyway? (y/n): ")
        if choice.lower() != 'y':
            sys.exit(1)

    # Check directories
    required_dirs = [
        "E:/Robotarm/system",
        "E:/Robotarm/system/speech",
        "E:/Robotarm/system/language_detection_results"
    ]

    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"✓ Directory exists: {dir_path}")
        else:
            try:
                path.mkdir(parents=True, exist_ok=True)
                print(f"✓ Directory created: {dir_path}")
            except Exception as e:
                print(f"✗ Cannot create directory {dir_path}: {e}")

    print()

    # Let user choose test mode
    print("Please choose test mode:")
    print("1. Test existing files (quick test)")
    print("2. Run full example (includes event monitoring)")
    choice = input("Enter choice (1 or 2): ")

    if choice == "1":
        test_existing_files()
    else:
        example_usage()