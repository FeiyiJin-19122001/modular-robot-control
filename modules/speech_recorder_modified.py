"""
Recording Module - Modular Version
Supports spacebar-controlled recording system, provides modular interface and event-driven architecture
"""

import pyaudio
import wave
import numpy as np
import threading
import queue
import time
import os
import sys
from pathlib import Path
from collections import deque
import audioop
import logging
from dataclasses import dataclass
from typing import Optional, Callable, List, Union, Tuple, Dict, Any
import io
import simpleaudio as sa  # Used to play "beep" sound
import json
import uuid
from datetime import datetime, timedelta
import hashlib
from paths import SPEECH_DIR

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Try to import keyboard listening library
try:
    from pynput import keyboard
    HAS_PYNPUT = True
except ImportError:
    HAS_PYNPUT = False
    logger.warning("pynput not installed, keyboard control functionality unavailable")

# Audio processing libraries
try:
    from pydub import AudioSegment
    HAS_PYDUB = True
except ImportError:
    HAS_PYDUB = False
    logger.warning("pydub not installed, audio format conversion functionality limited")

try:
    import soundfile as sf
    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False
    logger.warning("soundfile not installed, FLAC format support limited")


@dataclass
class AudioConfig:
    """Audio configuration parameters"""
    sample_rate: int = 16000
    channels: int = 1
    chunk_size: int = 1024
    format: int = pyaudio.paInt16
    beep_frequency: int = 800  # Beep frequency (Hz)
    beep_duration: float = 0.3  # Beep duration (seconds)
    output_dir: str = str(SPEECH_DIR)
    max_files: int = 100  # Maximum number of saved files, delete old files when exceeded
    file_format: str = "wav"  # Save format: wav, mp3, flac
    auto_clean: bool = True  # Whether to automatically clean old files
    clean_days: int = 7  # Clean files older than this many days


@dataclass
class RecordingSession:
    """Recording session information"""
    session_id: str
    start_time: float
    end_time: Optional[float] = None
    file_path: Optional[str] = None
    duration: Optional[float] = None
    file_size: Optional[int] = None
    language: Optional[str] = None
    status: str = "created"  # created, recording, paused, completed, error


@dataclass
class RecordingEvent:
    """Recording event"""
    event_type: str  # recording_started, recording_stopped, file_saved, error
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

    def publish(self, event: RecordingEvent):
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


class BeepPlayer:
    """Play beep sound"""

    @staticmethod
    def play_start_beep(frequency=800, duration=0.3):
        """Play start recording beep"""
        try:
            # Generate beep
            sample_rate = 44100
            t = np.linspace(0, duration, int(sample_rate * duration), False)
            tone = np.sin(frequency * t * 2 * np.pi)

            # Convert to 16-bit PCM format
            audio = (tone * 32767).astype(np.int16)

            # Play
            play_obj = sa.play_buffer(audio, 1, 2, sample_rate)
            return play_obj
        except Exception as e:
            logger.warning(f"Cannot play start beep: {e}")
            return None

    @staticmethod
    def play_stop_beep(frequency=600, duration=0.5):
        """Play stop recording beep"""
        try:
            # Generate stop beep (lower frequency)
            sample_rate = 44100
            t = np.linspace(0, duration, int(sample_rate * duration), False)
            tone = np.sin(frequency * t * 2 * np.pi)

            # Convert to 16-bit PCM format
            audio = (tone * 32767).astype(np.int16)

            # Play
            play_obj = sa.play_buffer(audio, 1, 2, sample_rate)
            return play_obj
        except Exception as e:
            logger.warning(f"Cannot play stop beep: {e}")
            return None


class KeyboardController:
    """Keyboard controller (supports click/hold two modes)"""

    def __init__(self, event_bus: Optional[EventBus] = None):
        self.space_pressed = False  # Whether space is held down
        self.space_clicked = False  # Whether space was clicked (press+release)
        self.click_count = 0  # Click counter
        self.space_callback = None
        self.listener = None
        self.is_listening = False
        self.last_press_time = 0  # Last press time (to distinguish click/hold)
        self.click_threshold = 0.3  # Click threshold (seconds): release within this time is considered a click
        self.event_bus = event_bus

    def start_listening(self, callback: Callable[[bool, bool], None] = None):
        """Start listening to keyboard events"""
        if not HAS_PYNPUT:
            logger.error("pynput not installed, cannot use keyboard control")
            return False

        self.space_callback = callback

        def on_press(key):
            try:
                if key == keyboard.Key.space:
                    if not self.space_pressed:
                        self.space_pressed = True
                        self.last_press_time = time.time()
                        self.click_count += 1

                        # Publish key press event
                        if self.event_bus:
                            event = RecordingEvent(
                                event_type="key_pressed",
                                session_id="keyboard",
                                timestamp=time.time(),
                                data={"key": "space", "action": "press"}
                            )
                            self.event_bus.publish(event)

                        if self.space_callback:
                            self.space_callback(True, False)  # Hold event
            except AttributeError:
                pass

        def on_release(key):
            try:
                if key == keyboard.Key.space:
                    press_duration = time.time() - self.last_press_time
                    self.space_pressed = False

                    # Determine if it was a click (short press) or hold (long press)
                    is_click = press_duration < self.click_threshold
                    if is_click:
                        self.space_clicked = True

                    # Publish key release event
                    if self.event_bus:
                        event = RecordingEvent(
                            event_type="key_released",
                            session_id="keyboard",
                            timestamp=time.time(),
                            data={
                                "key": "space",
                                "action": "release",
                                "duration": press_duration,
                                "is_click": is_click
                            }
                        )
                        self.event_bus.publish(event)

                    if self.space_callback:
                        self.space_callback(False, is_click)  # Release event + whether it was a click

            except AttributeError:
                pass

        self.listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self.listener.start()
        self.is_listening = True
        logger.info("Keyboard listening started (supports two recording modes)")
        return True

    def stop_listening(self):
        """Stop listening to keyboard events"""
        if self.listener:
            self.listener.stop()
            self.is_listening = False
            logger.info("Keyboard listening stopped")

    def reset_click_count(self):
        """Reset click counter"""
        self.click_count = 0
        self.space_clicked = False


class FileManager:
    """File manager, responsible for saving and managing recording files"""

    def __init__(self, config: AudioConfig):
        self.config = config
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Ensure directory exists
        self.ensure_directory()

        # File history
        self.file_history = deque(maxlen=self.config.max_files)
        self.load_file_history()

    def ensure_directory(self):
        """Ensure output directory exists"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Recording file save directory: {self.output_dir}")

    def generate_filename(self, session_id: str = None, format: str = None) -> str:
        """Generate a unique filename"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if session_id:
            # Use first 8 characters of session ID
            short_id = session_id[:8]
            filename = f"recording_{timestamp}_{short_id}"
        else:
            filename = f"recording_{timestamp}"

        # Add format suffix
        fmt = format or self.config.file_format
        return f"{filename}.{fmt}"

    def save_audio(self, audio_frames: List[bytes], session: RecordingSession,
                   format: str = None) -> Optional[str]:
        """Save audio data to file"""
        if not audio_frames:
            logger.warning("No audio data to save")
            return None

        # Calculate recording duration
        total_bytes = sum(len(frame) for frame in audio_frames)
        bytes_per_second = self.config.sample_rate * self.config.channels * 2  # 16-bit = 2 bytes
        duration = total_bytes / bytes_per_second if bytes_per_second > 0 else 0

        # Generate filename
        fmt = format or self.config.file_format
        filename = self.generate_filename(session.session_id, fmt)
        filepath = self.output_dir / filename

        try:
            # Save as WAV format (base format)
            if fmt.lower() == "wav":
                self._save_wav(audio_frames, str(filepath))
            elif fmt.lower() == "mp3" and HAS_PYDUB:
                self._save_mp3(audio_frames, str(filepath))
            elif fmt.lower() == "flac" and HAS_SOUNDFILE:
                self._save_flac(audio_frames, str(filepath))
            else:
                # Default save as WAV, can be converted later
                temp_wav = str(filepath.with_suffix(".wav"))
                self._save_wav(audio_frames, temp_wav)

                # If other format needed, convert
                if fmt.lower() != "wav" and HAS_PYDUB:
                    try:
                        self._convert_to_format(temp_wav, str(filepath), fmt)
                        os.remove(temp_wav)  # Delete temporary WAV file
                    except Exception as e:
                        logger.error(f"Format conversion failed, keeping WAV format: {e}")
                        filepath = Path(temp_wav)
                else:
                    filepath = Path(temp_wav)

            # Update session information
            session.file_path = str(filepath)
            session.duration = duration
            session.file_size = filepath.stat().st_size
            session.end_time = time.time()
            session.status = "completed"

            # Add to history
            self.file_history.append({
                "session_id": session.session_id,
                "filepath": str(filepath),
                "timestamp": datetime.now().isoformat(),
                "duration": duration,
                "size": session.file_size
            })

            # Save history
            self.save_file_history()

            logger.info(f"Recording saved: {filename} (duration: {duration:.2f}s, size: {session.file_size/1024:.1f}KB)")

            # Automatically clean old files
            if self.config.auto_clean:
                self.clean_old_files()

            return str(filepath)

        except Exception as e:
            logger.error(f"Failed to save recording file: {e}")
            session.status = "error"
            return None

    def _save_wav(self, audio_frames: List[bytes], filepath: str):
        """Save as WAV format"""
        with wave.open(filepath, 'wb') as wf:
            wf.setnchannels(self.config.channels)
            wf.setsampwidth(2)  # 16-bit = 2 bytes
            wf.setframerate(self.config.sample_rate)
            wf.writeframes(b''.join(audio_frames))

    def _save_mp3(self, audio_frames: List[bytes], filepath: str):
        """Save as MP3 format"""
        audio_segment = AudioSegment(
            data=b''.join(audio_frames),
            sample_width=2,
            frame_rate=self.config.sample_rate,
            channels=self.config.channels
        )
        audio_segment.export(filepath, format='mp3', bitrate='128k')

    def _save_flac(self, audio_frames: List[bytes], filepath: str):
        """Save as FLAC format"""
        audio_array = np.frombuffer(b''.join(audio_frames), dtype=np.int16)
        sf.write(filepath, audio_array, self.config.sample_rate, format='FLAC')

    def _convert_to_format(self, input_file: str, output_file: str, format: str):
        """Convert audio format"""
        audio = AudioSegment.from_file(input_file)
        audio.export(output_file, format=format)

    def get_latest_file(self) -> Optional[str]:
        """Get the latest recording file"""
        # Sort by modification time
        files = sorted(self.output_dir.glob(f"*.{self.config.file_format}"),
                      key=lambda x: x.stat().st_mtime, reverse=True)
        return str(files[0]) if files else None

    def get_all_files(self, limit: int = None) -> List[str]:
        """Get all recording files"""
        files = sorted(self.output_dir.glob(f"*.{self.config.file_format}"),
                      key=lambda x: x.stat().st_mtime, reverse=True)
        if limit:
            files = files[:limit]
        return [str(f) for f in files]

    def clean_old_files(self, days: int = None):
        """Clean old files"""
        days_to_keep = days or self.config.clean_days
        cutoff_time = datetime.now() - timedelta(days=days_to_keep)

        deleted_count = 0
        for file_path in self.output_dir.glob("*"):
            if file_path.is_file():
                file_time = datetime.fromtimestamp(file_path.stat().st_mtime)
                if file_time < cutoff_time:
                    try:
                        file_path.unlink()
                        deleted_count += 1
                        logger.debug(f"Deleted old file: {file_path.name}")
                    except Exception as e:
                        logger.error(f"Failed to delete file {file_path}: {e}")

        if deleted_count > 0:
            logger.info(f"Cleaned up {deleted_count} old recording files")

    def load_file_history(self):
        """Load file history"""
        history_file = self.output_dir / ".recording_history.json"
        if history_file.exists():
            try:
                with open(history_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.file_history = deque(data, maxlen=self.config.max_files)
                logger.debug(f"Loaded {len(self.file_history)} history records")
            except Exception as e:
                logger.error(f"Failed to load history: {e}")

    def save_file_history(self):
        """Save file history"""
        history_file = self.output_dir / ".recording_history.json"
        try:
            with open(history_file, 'w', encoding='utf-8') as f:
                json.dump(list(self.file_history), f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save history: {e}")

    def get_file_info(self, filepath: str) -> Optional[Dict[str, Any]]:
        """Get file information"""
        path = Path(filepath)
        if path.exists():
            stat = path.stat()
            return {
                "filepath": str(path),
                "filename": path.name,
                "size": stat.st_size,
                "created": datetime.fromtimestamp(stat.st_ctime).isoformat(),
                "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "duration": self.get_audio_duration(str(path))
            }
        return None

    def get_audio_duration(self, filepath: str) -> float:
        """Get audio file duration"""
        try:
            if filepath.lower().endswith('.wav'):
                with wave.open(filepath, 'rb') as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate()
                    return frames / float(rate)
            elif HAS_PYDUB:
                audio = AudioSegment.from_file(filepath)
                return len(audio) / 1000.0
            return 0
        except Exception as e:
            logger.error(f"Failed to get audio duration: {e}")
            return 0


class SpaceControlledRecorder:
    """Spacebar-controlled recorder (supports click/hold two modes)"""

    def __init__(self, config: AudioConfig = None):
        """
        Initialize recorder

        Args:
            config: Audio configuration
        """
        self.config = config or AudioConfig()

        # Initialize event bus
        self.event_bus = EventBus()

        # Initialize file manager
        self.file_manager = FileManager(self.config)

        # Initialize state
        self.is_recording = False
        self.is_paused = False
        self.audio_frames = []
        self.start_time = None
        self.is_hold_mode = False  # Whether in hold mode (distinguish click/hold)

        # Current session
        self.current_session: Optional[RecordingSession] = None

        # Session history
        self.session_history = []

        # Initialize audio device
        self.audio_interface = None
        self.audio_stream = None

        # Initialize keyboard controller
        self.keyboard_controller = KeyboardController(self.event_bus)

        # Initialize beep player
        self.beep_player = BeepPlayer()

        # Audio processing thread
        self.processing_thread = None
        self.stop_event = threading.Event()

        # Lock for thread safety
        self.lock = threading.Lock()

        # Subscribe to own events
        self._setup_event_handlers()

        logger.info(f"Recorder initialized, output directory: {self.config.output_dir}")
        logger.info("Supports two recording modes: 1. Hold space to record continuously (release to stop) 2. Press space once to start / press again to stop")

    def start_external_recording(self, session_id: str = None) -> Dict[str, Any]:
        """External control: start real-time recording"""
        with self.lock:
            if self.is_recording:
                return {
                    "status": "warning",
                    "message": "Already recording",
                    "session_id": session_id or str(uuid.uuid4()),
                    "recording": True
                }

            # Play start beep
            self.beep_player.play_start_beep(
                frequency=self.config.beep_frequency,
                duration=self.config.beep_duration
            )

            # Create new session
            if not session_id:
                session_id = str(uuid.uuid4())

            self.current_session = RecordingSession(
                session_id=session_id,
                start_time=time.time(),
                status="recording"
            )

            # Reset recording data
            self.audio_frames = []
            self.start_time = time.time()
            self.is_recording = True
            self.is_hold_mode = False  # External control mode

            # Open audio stream
            try:
                self.audio_stream = self.audio_interface.open(
                    format=self.config.format,
                    channels=self.config.channels,
                    rate=self.config.sample_rate,
                    input=True,
                    frames_per_buffer=self.config.chunk_size,
                    stream_callback=self._audio_callback
                )
                self.audio_stream.start_stream()

                # Start processing thread
                self.processing_thread = threading.Thread(
                    target=self._monitor_recording,
                    daemon=True
                )
                self.processing_thread.start()

                logger.info(f"External recording started, session: {session_id[:8]}")

                return {
                    "status": "success",
                    "message": "Recording started",
                    "session_id": session_id,
                    "recording": True,
                    "start_time": self.start_time
                }

            except Exception as e:
                logger.error(f"Failed to start external recording: {e}")
                self.is_recording = False
                self.current_session.status = "error"

                return {
                    "status": "error",
                    "message": f"Failed to start recording: {str(e)}",
                    "session_id": session_id,
                    "recording": False
                }

    def stop_external_recording(self) -> Dict[str, Any]:
        """External control: stop real-time recording and save file"""
        with self.lock:
            if not self.is_recording:
                return {
                    "status": "warning",
                    "message": "Not currently recording",
                    "recording": False
                }

            # Play stop beep
            self.beep_player.play_stop_beep(
                frequency=self.config.beep_frequency - 200,
                duration=self.config.beep_duration
            )

            # Stop audio stream
            if self.audio_stream:
                self.audio_stream.stop_stream()
                self.audio_stream.close()
                self.audio_stream = None

            self.is_recording = False
            session = self.current_session

            # Save recording
            if self.audio_frames and session:
                filepath = self.file_manager.save_audio(
                    self.audio_frames,
                    session
                )

                if filepath:
                    # Get file info
                    file_info = self.file_manager.get_file_info(filepath)

                    logger.info(f"External recording completed, file: {filepath}")

                    return {
                        "status": "success",
                        "message": "Recording completed",
                        "session_id": session.session_id,
                        "recording": False,
                        "filepath": filepath,
                        "audio_file": filepath,  # Compatible with old interface
                        "duration": session.duration,
                        "file_size": session.file_size
                    }
                else:
                    logger.warning("Recording completed but save failed")
                    return {
                        "status": "error",
                        "message": "Recording save failed",
                        "session_id": session.session_id,
                        "recording": False,
                        "filepath": "",
                        "audio_file": ""
                    }
            else:
                logger.warning("No recording data to save")
                return {
                    "status": "warning",
                    "message": "No recording data",
                    "session_id": session.session_id if session else "",
                    "recording": False,
                    "filepath": "",
                    "audio_file": ""
                }

    def get_recording_status(self) -> Dict[str, Any]:
        """Get recording status"""
        status = {
            "is_recording": self.is_recording,
            "is_paused": self.is_paused,
            "recording_duration": 0,
            "frames_count": len(self.audio_frames)
        }

        if self.is_recording and self.start_time:
            status["recording_duration"] = time.time() - self.start_time

        if self.current_session:
            status["current_session"] = {
                "session_id": self.current_session.session_id,
                "status": self.current_session.status,
                "start_time": self.current_session.start_time
            }

        return status

    def _setup_event_handlers(self):
        """Set up event handlers"""
        self.event_bus.subscribe("recording_started", self._on_recording_started)
        self.event_bus.subscribe("recording_stopped", self._on_recording_stopped)
        self.event_bus.subscribe("file_saved", self._on_file_saved)
        self.event_bus.subscribe("error", self._on_error)

    def _on_recording_started(self, event: RecordingEvent):
        """Recording started event handler"""
        logger.debug(f"Recording started: {event.data.get('session_id')}")

    def _on_recording_stopped(self, event: RecordingEvent):
        """Recording stopped event handler"""
        logger.debug(f"Recording stopped: {event.data.get('session_id')}")

    def _on_file_saved(self, event: RecordingEvent):
        """File saved event handler"""
        data = event.data
        logger.info(f"File saved: {data.get('filepath')} (session: {data.get('session_id')})")

    def _on_error(self, event: RecordingEvent):
        """Error event handler"""
        logger.error(f"Recording error: {event.data.get('error')}")

    def start(self) -> bool:
        """Start recording system"""
        # Start keyboard listening
        if not self.keyboard_controller.start_listening(self._on_space_event):
            logger.error("Cannot start keyboard listening, recording system startup failed")
            return False

        # Initialize audio interface
        try:
            self.audio_interface = pyaudio.PyAudio()
            logger.info("Audio interface initialized successfully")
            return True
        except Exception as e:
            logger.error(f"Audio interface initialization failed: {e}")
            return False

    def stop(self):
        """Stop recording system"""
        # Stop recording if in progress
        if self.is_recording:
            self._stop_recording()

        # Stop keyboard listening
        self.keyboard_controller.stop_listening()

        # Close audio interface
        if self.audio_stream:
            self.audio_stream.stop_stream()
            self.audio_stream.close()

        if self.audio_interface:
            self.audio_interface.terminate()

        # Stop processing thread
        self.stop_event.set()
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=2)

        # Clear event bus
        self.event_bus.clear()

        logger.info("Recording system stopped")

    def _on_space_event(self, is_pressed: bool, is_click: bool):
        """Space key event callback function"""
        # Mode 1: Hold space to record (start on press, stop on release)
        if is_pressed and not self.is_recording:
            self.is_hold_mode = True
            self._start_recording()
        elif not is_pressed and self.is_recording and self.is_hold_mode:
            self._stop_recording()
            self.is_hold_mode = False

        # Mode 2: Click space to record (start on click, stop on next click)
        if is_click:
            if not self.is_recording:
                self.is_hold_mode = False
                self._start_recording()
            elif self.is_recording and not self.is_hold_mode:
                self._stop_recording()

    def _start_recording(self):
        """Start recording"""
        with self.lock:
            if self.is_recording:
                logger.warning("Already recording")
                return

            # Play start beep
            self.beep_player.play_start_beep(
                frequency=self.config.beep_frequency,
                duration=self.config.beep_duration
            )

            # Create new session
            session_id = str(uuid.uuid4())
            self.current_session = RecordingSession(
                session_id=session_id,
                start_time=time.time(),
                status="recording"
            )

            # Reset recording data
            self.audio_frames = []
            self.start_time = time.time()
            self.is_recording = True

            # Open audio stream
            try:
                self.audio_stream = self.audio_interface.open(
                    format=self.config.format,
                    channels=self.config.channels,
                    rate=self.config.sample_rate,
                    input=True,
                    frames_per_buffer=self.config.chunk_size,
                    stream_callback=self._audio_callback
                )
                self.audio_stream.start_stream()

                # Start processing thread
                self.processing_thread = threading.Thread(
                    target=self._monitor_recording,
                    daemon=True
                )
                self.processing_thread.start()

                # Publish recording started event
                event = RecordingEvent(
                    event_type="recording_started",
                    session_id=session_id,
                    timestamp=time.time(),
                    data={
                        "session_id": session_id,
                        "start_time": self.start_time,
                        "mode": "hold" if self.is_hold_mode else "click"
                    }
                )
                self.event_bus.publish(event)

                logger.info(f"Recording started ({'hold mode' if self.is_hold_mode else 'click mode'}, session: {session_id[:8]})...")

            except Exception as e:
                logger.error(f"Cannot start recording: {e}")
                self.is_recording = False
                self.current_session.status = "error"

    def _stop_recording(self):
        """Stop recording"""
        with self.lock:
            if not self.is_recording:
                return

            # Play stop beep
            self.beep_player.play_stop_beep(
                frequency=self.config.beep_frequency - 200,
                duration=self.config.beep_duration
            )

            # Stop audio stream
            if self.audio_stream:
                self.audio_stream.stop_stream()
                self.audio_stream.close()
                self.audio_stream = None

            self.is_recording = False
            self.keyboard_controller.reset_click_count()

            # Save recording
            if self.audio_frames and self.current_session:
                filepath = self.file_manager.save_audio(
                    self.audio_frames,
                    self.current_session
                )

                # Publish recording stopped event
                event = RecordingEvent(
                    event_type="recording_stopped",
                    session_id=self.current_session.session_id,
                    timestamp=time.time(),
                    data={
                        "session_id": self.current_session.session_id,
                        "duration": self.current_session.duration,
                        "file_size": self.current_session.file_size
                    }
                )
                self.event_bus.publish(event)

                # Publish file saved event
                if filepath:
                    file_event = RecordingEvent(
                        event_type="file_saved",
                        session_id=self.current_session.session_id,
                        timestamp=time.time(),
                        data={
                            "session_id": self.current_session.session_id,
                            "filepath": filepath,
                            "duration": self.current_session.duration,
                            "file_size": self.current_session.file_size,
                            "format": self.config.file_format
                        }
                    )
                    self.event_bus.publish(file_event)

                # Add to session history
                self.session_history.append(self.current_session)
            else:
                logger.warning("No recording data to save")
                if self.current_session:
                    self.current_session.status = "empty"

            logger.info("Recording ended")

    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Audio callback function"""
        if self.is_recording and not self.is_paused:
            self.audio_frames.append(in_data)
        return (in_data, pyaudio.paContinue)

    def _monitor_recording(self):
        """Monitor recording process"""
        while self.is_recording and not self.stop_event.is_set():
            time.sleep(0.1)  # Just keep thread alive

    def pause_recording(self):
        """Pause recording"""
        if self.is_recording and not self.is_paused:
            self.is_paused = True
            logger.info("Recording paused")

    def resume_recording(self):
        """Resume recording"""
        if self.is_recording and self.is_paused:
            self.is_paused = False
            logger.info("Recording resumed")

    def get_status(self) -> Dict[str, Any]:
        """Get current status"""
        status = {
            "is_recording": self.is_recording,
            "is_paused": self.is_paused,
            "is_hold_mode": self.is_hold_mode,
            "recording_duration": 0,
            "frames_count": len(self.audio_frames)
        }

        if self.is_recording and self.start_time:
            status["recording_duration"] = time.time() - self.start_time

        if self.current_session:
            status["current_session"] = {
                "session_id": self.current_session.session_id,
                "status": self.current_session.status,
                "start_time": self.current_session.start_time
            }

        return status

    def get_latest_file(self) -> Optional[str]:
        """Get the latest recording file"""
        return self.file_manager.get_latest_file()

    def get_all_files(self, limit: int = None) -> List[str]:
        """Get all recording files"""
        return self.file_manager.get_all_files(limit)

    def subscribe(self, event_type: str, callback: Callable[[RecordingEvent], None]):
        """Subscribe to recording events"""
        self.event_bus.subscribe(event_type, callback)

    def unsubscribe(self, event_type: str, callback: Callable):
        """Unsubscribe from recording events"""
        self.event_bus.unsubscribe(event_type, callback)

    def start_recording(self):
        """Start recording via command"""
        self._start_recording()

    def stop_recording(self):
        """Stop recording via command"""
        self._stop_recording()

    def is_recording_active(self):
        """Check if recording is active"""
        return self.is_recording

    def record_and_save(self, duration: float = 5.0) -> Optional[str]:
        """
        Actively record for a specified duration

        Args:
            duration: Recording duration (seconds)

        Returns:
            Recording file path, None on failure
        """
        # Create new session
        session_id = str(uuid.uuid4())
        session = RecordingSession(
            session_id=session_id,
            start_time=time.time(),
            status="recording"
        )

        # Play start beep
        self.beep_player.play_start_beep(
            frequency=self.config.beep_frequency,
            duration=self.config.beep_duration
        )

        # Start recording
        self.audio_frames = []
        try:
            # Open audio stream
            stream = self.audio_interface.open(
                format=self.config.format,
                channels=self.config.channels,
                rate=self.config.sample_rate,
                input=True,
                frames_per_buffer=self.config.chunk_size
            )

            logger.info(f"Starting active recording, duration: {duration}s")

            # Record for specified duration
            start_time = time.time()
            while time.time() - start_time < duration:
                data = stream.read(self.config.chunk_size)
                self.audio_frames.append(data)

            # Stop recording
            stream.stop_stream()
            stream.close()

            # Play stop beep
            self.beep_player.play_stop_beep(
                frequency=self.config.beep_frequency - 200,
                duration=self.config.beep_duration
            )

            # Save file
            filepath = self.file_manager.save_audio(self.audio_frames, session)

            logger.info(f"Active recording completed, file: {filepath}")

            # Publish event
            if filepath:
                event = RecordingEvent(
                    event_type="file_saved",
                    session_id=session_id,
                    timestamp=time.time(),
                    data={
                        "session_id": session_id,
                        "filepath": filepath,
                        "duration": session.duration,
                        "file_size": session.file_size,
                        "type": "manual"
                    }
                )
                self.event_bus.publish(event)

            return filepath

        except Exception as e:
            logger.error(f"Active recording failed: {e}")
            return None


class SpeechRecorderModule:
    """
    Recording Module - Modular Version
    Provides standardized module interface for easy system integration
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize recording module

        Args:
            config: Configuration dictionary
        """
        # Load configuration
        self.config = self._load_config(config)

        # Initialize recorder
        self.recorder = SpaceControlledRecorder(self.config)

        # Module metadata
        self.metadata = {
            "module_name": "speech_recorder_v2",
            "version": "2.0.0",
            "author": "System",
            "description": "Recording module, supports spacebar control and modular interface",
            "input_format": {
                "command": "string (start, stop, pause, resume, record)",
                "duration": "float (recording duration, only needed for record command)"
            },
            "output_format": {
                "status": "string (success, error)",
                "message": "string (detailed message)",
                "filepath": "string (recording file path)",
                "session_id": "string (session ID)",
                "duration": "float (recording duration)",
                "file_size": "int (file size)"
            },
            "events": [
                "recording_started",
                "recording_stopped",
                "file_saved",
                "error"
            ],
            "features": [
                "Spacebar controlled recording",
                "Click/hold two modes",
                "Automatic save management",
                "Event publish/subscribe",
                "Modular interface"
            ]
        }

        # Callback mapping
        self.callbacks = {}

        logger.info(f"Recording module initialized, output directory: {self.config.output_dir}")

    def start_realtime_recording(self, session_id: str = None) -> Dict[str, Any]:
        """Start real-time recording"""
        try:
            # Ensure recorder is started
            if not self.recorder.audio_interface:
                self.recorder.start()

            result = self.recorder.start_external_recording(session_id)
            return {
                "status": result.get("status", "error"),
                "message": result.get("message", ""),
                "session_id": result.get("session_id", ""),
                "recording": result.get("recording", False)
            }
        except Exception as e:
            logger.error(f"Failed to start real-time recording: {e}")
            return {
                "status": "error",
                "message": f"Failed to start real-time recording: {str(e)}",
                "session_id": session_id or str(uuid.uuid4()),
                "recording": False
            }

    def stop_realtime_recording(self) -> Dict[str, Any]:
        """Stop real-time recording and save"""
        try:
            result = self.recorder.stop_external_recording()
            return {
                "status": result.get("status", "error"),
                "message": result.get("message", ""),
                "session_id": result.get("session_id", ""),
                "filepath": result.get("filepath", ""),
                "audio_file": result.get("audio_file", ""),
                "duration": result.get("duration", 0),
                "file_size": result.get("file_size", 0),
                "recording": False
            }
        except Exception as e:
            logger.error(f"Failed to stop real-time recording: {e}")
            return {
                "status": "error",
                "message": f"Failed to stop real-time recording: {str(e)}",
                "session_id": "",
                "filepath": "",
                "audio_file": "",
                "duration": 0,
                "file_size": 0,
                "recording": False
            }

    def get_realtime_status(self) -> Dict[str, Any]:
        """Get real-time recording status"""
        try:
            status = self.recorder.get_recording_status()
            return {
                "status": "success",
                "message": "Status retrieved successfully",
                "data": status
            }
        except Exception as e:
            logger.error(f"Failed to get recording status: {e}")
            return {
                "status": "error",
                "message": f"Failed to get status: {str(e)}",
                "data": {}
            }

    def _load_config(self, config_dict: Optional[Dict[str, Any]]) -> AudioConfig:
        """Load configuration"""
        default_config = AudioConfig()

        if config_dict:
            # Convert dictionary to AudioConfig
            for key, value in config_dict.items():
                if hasattr(default_config, key):
                    setattr(default_config, key, value)

        return default_config

    def start(self) -> bool:
        """Start recording module"""
        try:
            success = self.recorder.start()
            if success:
                logger.info("Recording module started successfully")
            return success
        except Exception as e:
            logger.error(f"Failed to start recording module: {e}")
            return False

    def stop(self):
        """Stop recording module"""
        try:
            self.recorder.stop()
            logger.info("Recording module stopped")
        except Exception as e:
            logger.error(f"Failed to stop recording module: {e}")

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process input command - standardized module interface"""
        # Validate input
        if 'command' not in input_data:
            return {
                "status": "error",
                "message": "Input must contain 'command'",
                "filepath": "",
                "session_id": "",
                "duration": 0,
                "file_size": 0
            }

        command = input_data['command'].lower()
        session_id = input_data.get('session_id', str(uuid.uuid4()))

        try:
            if command == "start" or command == "start_recording":
                # Manual start recording (not recommended, usually controlled by spacebar)
                return self._start_recording(session_id)

            elif command == "stop" or command == "stop_recording":
                # Manual stop recording
                return self._stop_recording(session_id)  # Pass session_id here

            elif command == "pause":
                # Pause recording
                self.recorder.pause_recording()
                return {
                    "status": "success",
                    "message": "Recording paused",
                    "filepath": "",
                    "session_id": session_id,
                    "duration": 0,
                    "file_size": 0
                }

            elif command == "resume":
                # Resume recording
                self.recorder.resume_recording()
                return {
                    "status": "success",
                    "message": "Recording resumed",
                    "filepath": "",
                    "session_id": session_id,
                    "duration": 0,
                    "file_size": 0
                }

            elif command == "record":
                # Actively record for specified duration
                duration = input_data.get('duration', 5.0)
                filepath = self.recorder.record_and_save(duration)

                if filepath:
                    # Get file info
                    file_info = self.recorder.file_manager.get_file_info(filepath)
                    return {
                        "status": "success",
                        "message": f"Recording completed, duration: {duration}s",
                        "filepath": filepath,
                        "session_id": session_id,
                        "duration": file_info.get('duration', 0) if file_info else duration,
                        "file_size": file_info.get('size', 0) if file_info else 0
                    }
                else:
                    return {
                        "status": "error",
                        "message": "Recording failed",
                        "filepath": "",
                        "session_id": session_id,
                        "duration": 0,
                        "file_size": 0
                    }

            elif command == "status":
                # Get status
                status = self.recorder.get_status()
                return {
                    "status": "success",
                    "message": "Status query successful",
                    "data": status,
                    "session_id": session_id
                }

            elif command == "start_realtime":
                # Start real-time recording
                session_id = input_data.get('session_id', str(uuid.uuid4()))
                return self.start_realtime_recording(session_id)

            elif command == "stop_realtime":
                # Stop real-time recording
                return self.stop_realtime_recording()

            elif command == "realtime_status":
                # Get real-time recording status
                return self.get_realtime_status()

            elif command == "latest_file":
                # Get latest file
                filepath = self.recorder.get_latest_file()
                if filepath:
                    file_info = self.recorder.file_manager.get_file_info(filepath)
                    return {
                        "status": "success",
                        "message": "Latest file retrieved successfully",
                        "filepath": filepath,
                        "session_id": session_id,
                        "duration": file_info.get('duration', 0) if file_info else 0,
                        "file_size": file_info.get('size', 0) if file_info else 0
                    }
                else:
                    return {
                        "status": "error",
                        "message": "No recording files",
                        "filepath": "",
                        "session_id": session_id,
                        "duration": 0,
                        "file_size": 0
                    }

            else:
                return {
                    "status": "error",
                    "message": f"Unknown command: {command}",
                    "filepath": "",
                    "session_id": session_id,
                    "duration": 0,
                    "file_size": 0
                }

        except Exception as e:
            logger.error(f"Failed to process command: {e}")
            return {
                "status": "error",
                "message": f"Processing failed: {str(e)}",
                "filepath": "",
                "session_id": session_id,
                "duration": 0,
                "file_size": 0
            }

    def _start_recording(self, session_id: str) -> Dict[str, Any]:
        """Start recording (internal method)"""
        try:
            # Get recorder status
            status = self.recorder.get_status()

            if status["is_recording"]:
                return {
                    "status": "warning",
                    "message": "Already recording",
                    "filepath": "",
                    "session_id": session_id,
                    "duration": 0,
                    "file_size": 0
                }

            # Start recording - directly call internal method, since we don't have start_recording command
            # Note: Since recording is usually controlled by spacebar, just return info message
            return {
                "status": "info",
                "message": "Recording module ready, please use spacebar to control recording",
                "filepath": "",
                "session_id": session_id,
                "duration": 0,
                "file_size": 0
            }

        except Exception as e:
            logger.error(f"Failed to start recording: {e}")
            return {
                "status": "error",
                "message": f"Failed to start recording: {str(e)}",
                "filepath": "",
                "session_id": session_id,
                "duration": 0,
                "file_size": 0
            }

    def _stop_recording(self, session_id: str = None) -> Dict[str, Any]:
        """Stop recording (internal method)"""
        try:
            # Get recorder status
            status = self.recorder.get_status()

            if status["is_recording"]:
                # Call recorder's stop method
                self.recorder.stop_recording()

                # Get the latest recording file
                latest_file = self.recorder.get_latest_file()

                if latest_file:
                    # Get file info
                    file_info = self.recorder.file_manager.get_file_info(latest_file)
                    return {
                        "status": "success",
                        "message": "Recording stopped and saved",
                        "filepath": latest_file,
                        "session_id": session_id or str(uuid.uuid4()),
                        "duration": file_info.get('duration', 0) if file_info else 0,
                        "file_size": file_info.get('size', 0) if file_info else 0
                    }
                else:
                    return {
                        "status": "warning",
                        "message": "Recording stopped but no file saved",
                        "filepath": "",
                        "session_id": session_id or str(uuid.uuid4()),
                        "duration": 0,
                        "file_size": 0
                    }
            else:
                return {
                    "status": "warning",
                    "message": "Not currently recording",
                    "filepath": "",
                    "session_id": session_id or str(uuid.uuid4()),
                    "duration": 0,
                    "file_size": 0
                }
        except Exception as e:
            logger.error(f"Failed to stop recording: {e}")
            return {
                "status": "error",
                "message": f"Failed to stop recording: {str(e)}",
                "filepath": "",
                "session_id": session_id or str(uuid.uuid4()),
                "duration": 0,
                "file_size": 0
            }

    def subscribe(self, event_type: str, callback: Callable[[Dict[str, Any]], None]):
        """
        Subscribe to module events

        Args:
            event_type: Event type
            callback: Callback function, receives event data dictionary
        """
        def wrapped_callback(event: RecordingEvent):
            # Convert RecordingEvent to standard dictionary format
            event_data = {
                "event_type": event.event_type,
                "session_id": event.session_id,
                "timestamp": event.timestamp,
                "data": event.data,
                "metadata": event.metadata or {}
            }
            callback(event_data)

        self.recorder.subscribe(event_type, wrapped_callback)
        self.callbacks[(event_type, callback)] = wrapped_callback

    def unsubscribe(self, event_type: str, callback: Callable):
        """Unsubscribe from event"""
        wrapped_callback = self.callbacks.get((event_type, callback))
        if wrapped_callback:
            self.recorder.unsubscribe(event_type, wrapped_callback)
            del self.callbacks[(event_type, callback)]

    def get_info(self) -> Dict[str, Any]:
        """Get module information"""
        info = self.metadata.copy()
        info["config"] = {
            "output_dir": self.config.output_dir,
            "sample_rate": self.config.sample_rate,
            "channels": self.config.channels,
            "file_format": self.config.file_format,
            "max_files": self.config.max_files
        }

        # Add status information
        info["status"] = {
            "is_initialized": self.recorder.audio_interface is not None,
            "keyboard_listening": self.recorder.keyboard_controller.is_listening,
            "files_count": len(self.recorder.get_all_files())
        }

        return info

    def update_config(self, new_config: Dict[str, Any]):
        """Update configuration"""
        # Note: Some configuration may require restarting recorder to take effect
        for key, value in new_config.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)

        # Reinitialize file manager
        self.recorder.file_manager = FileManager(self.config)

        logger.info("Module configuration updated")

    def get_latest_file(self) -> Optional[str]:
        """Get the latest recording file"""
        return self.recorder.get_latest_file()

    def get_file_info(self, filepath: str) -> Optional[Dict[str, Any]]:
        """Get file information"""
        return self.recorder.file_manager.get_file_info(filepath)


# Factory function
def create_speech_recorder_module(config: Optional[Dict[str, Any]] = None) -> SpeechRecorderModule:
    """Create recording module instance"""
    return SpeechRecorderModule(config)


# Example usage function
def example_usage():
    """Module usage example"""

    def event_callback(event_data: Dict[str, Any]):
        """Event callback example"""
        event_type = event_data["event_type"]
        if event_type == "file_saved":
            print(f"\n[Event] New recording file saved: {event_data['data']['filepath']}")
            print(f"      Duration: {event_data['data']['duration']:.2f}s")
            print(f"      Size: {event_data['data']['file_size']/1024:.1f}KB")

    print("=" * 70)
    print("Recording Module Test - Modular Version")
    print("=" * 70)
    print("Instructions:")
    print("1. Hold spacebar to start recording, release spacebar to stop recording")
    print("2. Press spacebar once to start recording, press again to stop")
    print("3. Press Ctrl+C to exit program")
    print("=" * 70)

    # Create module
    module = create_speech_recorder_module({
        "output_dir": "E:/Robotarm/Robotarm/speech",
        "max_files": 50,
        "auto_clean": True,
        "clean_days": 3
    })

    # Subscribe to file saved event
    module.subscribe("file_saved", event_callback)

    # Display module information
    info = module.get_info()
    print(f"\nModule information:")
    print(f"  Name: {info['module_name']}")
    print(f"  Version: {info['version']}")
    print(f"  Description: {info['description']}")
    print(f"  Output directory: {info['config']['output_dir']}")

    # Start module
    if not module.start():
        print("Module start failed")
        return

    try:
        print("\nRecording module started, waiting for spacebar operation...")
        print("Current status: Waiting to start recording")

        # Test active recording command
        print("\nTesting active recording command...")
        result = module.process({
            "command": "record",
            "duration": 3.0,
            "session_id": "test_session"
        })

        if result["status"] == "success":
            print(f"Active recording successful: {result['filepath']}")
        else:
            print(f"Active recording failed: {result['message']}")

        # Main loop to display status
        while True:
            status_result = module.process({"command": "status"})
            if status_result["status"] == "success":
                data = status_result.get("data", {})
                if data.get("is_recording"):
                    duration = data.get("recording_duration", 0)
                    print(f"\rRecording... {duration:.1f}s", end="", flush=True)
                else:
                    print(f"\rWaiting to start recording...", end="", flush=True)
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n\nInterrupt received, stopping module...")
    finally:
        module.stop()
        print("Program exited")


def setup_environment():
    """Setup environment and check dependencies"""
    print("Checking environment dependencies...")

    # Check Python version
    python_version = sys.version_info
    if python_version.major != 3 or python_version.minor < 7:
        print(f"Warning: Python 3.9+ recommended, current version: {python_version.major}.{python_version.minor}")

    # Check audio dependencies
    dependencies = {
        "pyaudio": ("Audio input", True),
        "pynput": ("Keyboard control", True),
        "simpleaudio": ("Beep playback", True),
        "soundfile": ("FLAC format support", False),
        "pydub": ("MP3 format support", False),
    }

    all_ok = True
    for lib, (desc, required) in dependencies.items():
        try:
            __import__(lib)
            print(f"✓ {lib:15} - {desc}")
        except ImportError:
            if required:
                print(f"✗ {lib:15} - {desc} (required)")
                all_ok = False
            else:
                print(f"○ {lib:15} - {desc} (optional)")

    print()

    # Check directories
    required_dirs = [
        "E:/Robotarm/Robotarm",
        "E:/Robotarm/Robotarm/speech",
        "E:/Robotarm/Robotarm/logs"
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
                all_ok = False

    print()
    return all_ok


if __name__ == "__main__":
    # Check environment
    if not setup_environment():
        print("Environment check failed, please install necessary dependencies:")
        print("1. conda activate \"E:\\Robotarm\\system\\system\"")
        print("2. pip install pyaudio pynput simpleaudio")
        print("3. Optional: pip install soundfile pydub")
        choice = input("\nContinue anyway? (y/n): ")
        if choice.lower() != 'y':
            sys.exit(1)

    # Run example
    example_usage()