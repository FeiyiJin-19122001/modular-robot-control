"""
Online TTS Speech Synthesis Module - Complete and Enhanced Version
Function: Input text, automatically select voice (Chinese/English), synthesize and play, save audio file
Supports: Complete configuration of volume, speed, voice selection, convenient for later integration
"""

import os
import sys
import re
import asyncio
import json
import time
import threading
import tempfile
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, asdict
from enum import Enum
from datetime import datetime
import logging
import warnings
from paths import TTS_OUTPUT_DIR

# Ignore pkg_resources deprecation warning
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Check and import dependencies
try:
    import edge_tts
    EDGE_TTS_AVAILABLE = True
except ImportError:
    EDGE_TTS_AVAILABLE = False
    logger.error("edge-tts not installed, please run: pip install edge-tts")

try:
    import pygame
    # Initialize pygame mixer to avoid warnings
    pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    logger.warning("pygame not installed, audio playback functionality limited")

try:
    from pydub import AudioSegment
    from pydub.playback import play
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False
    logger.warning("pydub not installed, audio processing functionality limited")

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False
    logger.warning("soundfile not installed, some audio format support limited")


class OutputFormat(Enum):
    """Output format enumeration"""
    MP3 = "mp3"
    WAV = "wav"
    FLAC = "flac"
    OGG = "ogg"
    M4A = "m4a"


class PlaybackMode(Enum):
    """Playback mode enumeration"""
    PLAY_ONLY = "play_only"       # Play only, do not save
    SAVE_ONLY = "save_only"       # Save only, do not play
    PLAY_AND_SAVE = "play_save"   # Play and save


@dataclass
class VoiceProfile:
    """Voice configuration information"""
    voice_id: str           # Voice ID (e.g., "zh-CN-XiaoxiaoNeural")
    name: str              # Voice name (e.g., "Xiaoxiao")
    language: str          # Language code (e.g., "zh-CN")
    gender: str            # Gender ("male" or "female")
    description: str       # Description
    is_online: bool = True # Whether online voice


@dataclass
class TTSParameters:
    """TTS parameter configuration"""
    # Voice configuration
    chinese_voice: str = "zh-CN-XiaoxiaoNeural"
    english_voice: str = "en-US-JennyNeural"

    # Speed configuration (0.5x to 2x)
    speed: float = 1.0

    # Volume configuration (0-100)
    volume: int = 80

    # Pitch configuration (optional, edge-tts does not support, reserved)
    pitch: float = 1.0

    # Output configuration
    output_format: str = OutputFormat.MP3.value
    playback_mode: str = PlaybackMode.PLAY_AND_SAVE.value

    # Save configuration
    save_directory: str = str(TTS_OUTPUT_DIR)
    auto_cleanup: bool = False  # Whether to automatically clean up old files
    max_files: int = 100        # Maximum number of saved files

    # Audio quality configuration
    bitrate: str = "192k"       # Audio bitrate

    # Processing configuration
    max_text_length: int = 5000  # Maximum text length
    split_long_text: bool = True # Whether to split long text


class VoiceManager:
    """Voice manager - supports online and offline voices"""

    # Predefined online voices (Edge-TTS)
    ONLINE_VOICES = {
        # Chinese voices
        "zh-CN-XiaoxiaoNeural": VoiceProfile(
            voice_id="zh-CN-XiaoxiaoNeural",
            name="Xiaoxiao",
            language="zh-CN",
            gender="female",
            description="Chinese female voice, natural and fluent, suitable for general scenarios"
        ),
        "zh-CN-YunxiNeural": VoiceProfile(
            voice_id="zh-CN-YunxiNeural",
            name="Yunxi",
            language="zh-CN",
            gender="male",
            description="Chinese male voice, warm and steady, suitable for broadcasting and explanations"
        ),
        "zh-CN-YunjianNeural": VoiceProfile(
            voice_id="zh-CN-YunjianNeural",
            name="Yunjian",
            language="zh-CN",
            gender="male",
            description="Chinese male voice, professional and formal, suitable for news and announcements"
        ),
        "zh-CN-XiaoyiNeural": VoiceProfile(
            voice_id="zh-CN-XiaoyiNeural",
            name="Xiaoyi",
            language="zh-CN",
            gender="female",
            description="Chinese female voice, lively and cheerful, suitable for children's content"
        ),
        "zh-CN-XiaochenNeural": VoiceProfile(
            voice_id="zh-CN-XiaochenNeural",
            name="Xiaochen",
            language="zh-CN",
            gender="female",
            description="Chinese female voice, sweet and cute, suitable for entertainment content"
        ),
        "zh-CN-XiaohanNeural": VoiceProfile(
            voice_id="zh-CN-XiaohanNeural",
            name="Xiaohan",
            language="zh-CN",
            gender="female",
            description="Chinese female voice, gentle and intellectual, suitable for educational content"
        ),
        "zh-CN-XiaomengNeural": VoiceProfile(
            voice_id="zh-CN-XiaomengNeural",
            name="Xiaomeng",
            language="zh-CN",
            gender="female",
            description="Chinese female voice, soft and friendly, suitable for customer service scenarios"
        ),
        "zh-CN-XiaoruiNeural": VoiceProfile(
            voice_id="zh-CN-XiaoruiNeural",
            name="Xiaorui",
            language="zh-CN",
            gender="female",
            description="Chinese female voice, clear and bright, suitable for audiobooks"
        ),

        # English voices
        "en-US-JennyNeural": VoiceProfile(
            voice_id="en-US-JennyNeural",
            name="Jenny",
            language="en-US",
            gender="female",
            description="English female voice, standard American pronunciation, suitable for general scenarios"
        ),
        "en-US-GuyNeural": VoiceProfile(
            voice_id="en-US-GuyNeural",
            name="Guy",
            language="en-US",
            gender="male",
            description="English male voice, professional broadcast tone, suitable for formal occasions"
        ),
        "en-US-AriaNeural": VoiceProfile(
            voice_id="en-US-AriaNeural",
            name="Aria",
            language="en-US",
            gender="female",
            description="English female voice, natural and friendly, suitable for dialogue scenarios"
        ),
        "en-US-DavisNeural": VoiceProfile(
            voice_id="en-US-DavisNeural",
            name="Davis",
            language="en-US",
            gender="male",
            description="English male voice, steady and powerful, suitable for explanations and teaching"
        ),
        "en-US-AmberNeural": VoiceProfile(
            voice_id="en-US-AmberNeural",
            name="Amber",
            language="en-US",
            gender="female",
            description="English female voice, young and lively, suitable for entertainment content"
        ),
        "en-US-AndrewNeural": VoiceProfile(
            voice_id="en-US-AndrewNeural",
            name="Andrew",
            language="en-US",
            gender="male",
            description="English male voice, youthful and energetic, suitable for youth content"
        ),
        "en-US-EmmaNeural": VoiceProfile(
            voice_id="en-US-EmmaNeural",
            name="Emma",
            language="en-US",
            gender="female",
            description="English female voice, clear and elegant, suitable for business scenarios"
        ),
        "en-US-BrianNeural": VoiceProfile(
            voice_id="en-US-BrianNeural",
            name="Brian",
            language="en-US",
            gender="male",
            description="English male voice, friendly and confident, suitable for podcasts and broadcasting"
        ),
    }

    # Can extend offline voices (placeholders here)
    OFFLINE_VOICES = {
        # Offline voices can be added here
    }

    @classmethod
    def get_all_voices(cls) -> Dict[str, VoiceProfile]:
        """Get all voices"""
        return {**cls.ONLINE_VOICES, **cls.OFFLINE_VOICES}

    @classmethod
    def get_voices_by_language(cls, language: str) -> List[VoiceProfile]:
        """Get voice list by language"""
        all_voices = cls.get_all_voices()
        return [v for v in all_voices.values() if v.language.startswith(language)]

    @classmethod
    def get_voice_by_id(cls, voice_id: str) -> Optional[VoiceProfile]:
        """Get voice configuration by ID"""
        all_voices = cls.get_all_voices()
        return all_voices.get(voice_id)

    @classmethod
    def get_default_voice(cls, language: str) -> VoiceProfile:
        """Get default voice for specified language"""
        if language.startswith("zh"):
            return cls.ONLINE_VOICES["zh-CN-XiaoxiaoNeural"]
        elif language.startswith("en"):
            return cls.ONLINE_VOICES["en-US-JennyNeural"]
        else:
            return cls.ONLINE_VOICES["en-US-JennyNeural"]  # Default English


class TextProcessor:
    """Text processor"""

    @staticmethod
    def detect_language(text: str) -> str:
        """
        Detect text language

        Args:
            text: Input text

        Returns:
            str: Language code ('zh-CN' or 'en-US')
        """
        if not text or not text.strip():
            return "en-US"

        # Clean text
        text = text.strip()

        # Count Chinese characters and English words
        chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
        english_words = re.findall(r'\b[a-zA-Z]+\b', text)

        chinese_count = len(chinese_chars)
        english_count = len(english_words)

        # If no characters of either type, default to English
        if chinese_count == 0 and english_count == 0:
            return "en-US"

        # If only Chinese
        if chinese_count > 0 and english_count == 0:
            return "zh-CN"

        # If only English
        if english_count > 0 and chinese_count == 0:
            return "en-US"

        # Mixed text, decide based on character count
        total = chinese_count + english_count
        if chinese_count / total > 0.5:
            return "zh-CN"
        else:
            return "en-US"

    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize text"""
        if not text:
            return ""

        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)

        # Replace multiple newlines with single newline
        text = re.sub(r'\n+', '\n', text)

        # Remove leading/trailing whitespace
        text = text.strip()

        return text

    @staticmethod
    def split_long_text(text: str, max_length: int = 500) -> List[str]:
        """Split long text"""
        if len(text) <= max_length:
            return [text]

        # Try to split by sentences
        sentences = re.split(r'(?<=[。！？.!?])\s+', text)

        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if not sentence:
                continue

            if len(current_chunk) + len(sentence) + 1 <= max_length:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    @staticmethod
    def prepare_ssml(text: str, voice_id: str, rate: str, volume: str) -> str:
        """Prepare text in SSML format"""
        # SSML functionality can be extended here
        return text


class AudioManager:
    """Audio manager - handles audio playback and saving"""

    def __init__(self):
        self.is_playing = False
        self.current_player = None

    def play_audio(self, file_path: str) -> bool:
        """Play audio file"""
        if not os.path.exists(file_path):
            logger.error(f"Audio file does not exist: {file_path}")
            return False

        try:
            if PYGAME_AVAILABLE:
                return self._play_with_pygame(file_path)
            elif PYDUB_AVAILABLE:
                return self._play_with_pydub(file_path)
            else:
                logger.error("No available audio playback library")
                return False
        except Exception as e:
            logger.error(f"Failed to play audio: {e}")
            return False

    def _play_with_pygame(self, file_path: str) -> bool:
        """Play audio using pygame"""
        try:
            pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            pygame.mixer.music.load(file_path)
            pygame.mixer.music.play()

            self.is_playing = True

            # Wait for playback to finish
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)

            pygame.mixer.quit()
            self.is_playing = False
            return True
        except Exception as e:
            logger.error(f"pygame playback failed: {e}")
            self.is_playing = False
            return False

    def _play_with_pydub(self, file_path: str) -> bool:
        """Play audio using pydub"""
        try:
            audio = AudioSegment.from_file(file_path)

            # Create playback thread
            play_thread = threading.Thread(target=self._play_pydub_thread, args=(audio,))
            play_thread.daemon = True
            play_thread.start()

            # Wait for playback to start
            time.sleep(0.1)

            # Wait for playback to finish
            play_thread.join()

            self.is_playing = False
            return True
        except Exception as e:
            logger.error(f"pydub playback failed: {e}")
            self.is_playing = False
            return False

    def _play_pydub_thread(self, audio):
        """pydub playback thread"""
        try:
            self.is_playing = True
            play(audio)
        except Exception as e:
            logger.error(f"pydub playback thread error: {e}")
        finally:
            self.is_playing = False

    def stop_playback(self):
        """Stop playback"""
        if self.is_playing:
            if PYGAME_AVAILABLE and pygame.mixer.get_init():
                pygame.mixer.music.stop()
                pygame.mixer.quit()

            self.is_playing = False
            logger.info("Audio playback stopped")

    def convert_format(self, input_file: str, output_format: str, output_file: Optional[str] = None) -> Optional[str]:
        """Convert audio format"""
        if not PYDUB_AVAILABLE:
            logger.error("pydub not installed, cannot convert format")
            return None

        try:
            if output_file is None:
                output_file = tempfile.mktemp(suffix=f".{output_format}")

            audio = AudioSegment.from_file(input_file)

            # Export according to format
            if output_format == "mp3":
                audio.export(output_file, format="mp3", bitrate="192k")
            elif output_format == "wav":
                audio.export(output_file, format="wav")
            elif output_format == "flac":
                audio.export(output_file, format="flac")
            elif output_format == "ogg":
                audio.export(output_file, format="ogg")
            elif output_format == "m4a":
                audio.export(output_file, format="mp4")
            else:
                logger.error(f"Unsupported output format: {output_format}")
                return None

            logger.info(f"Audio format conversion completed: {output_file}")
            return output_file
        except Exception as e:
            logger.error(f"Audio format conversion failed: {e}")
            return None


class TTSEngine:
    """TTS engine core class"""

    def __init__(self, params: TTSParameters):
        self.params = params
        self.voice_manager = VoiceManager()
        self.text_processor = TextProcessor()
        self.audio_manager = AudioManager()

        # Check dependencies
        if not EDGE_TTS_AVAILABLE:
            logger.error("edge-tts not installed, TTS functionality unavailable")
            raise ImportError("edge-tts not installed, please run: pip install edge-tts")

        # Create save directory
        os.makedirs(self.params.save_directory, exist_ok=True)

        logger.info(f"TTS engine initialized, save directory: {self.params.save_directory}")

    def get_edge_tts_params(self, voice_id: str) -> Dict[str, str]:
        """Get edge-tts parameters"""
        # Speed conversion (0.5-2.0 to -50% to +100%)
        rate_percent = (self.params.speed - 1) * 100
        rate_str = f"{rate_percent:+.0f}%"

        # Volume conversion (0-100 to -100% to 0%)
        volume_percent = self.params.volume - 100
        volume_str = f"{volume_percent:+.0f}%"

        return {
            "voice": voice_id,
            "rate": rate_str,
            "volume": volume_str
        }

    def generate_filename(self, text: str, language: str) -> str:
        """Generate a unique filename"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

        # Generate short preview from text
        text_preview = text[:30].strip()
        text_preview = re.sub(r'[\\/*?:"<>|]', "", text_preview)  # Remove illegal characters
        text_preview = re.sub(r'\s+', "_", text_preview)  # Replace spaces with underscores

        # If text too long, use hash
        if len(text_preview) > 20:
            import hashlib
            text_hash = hashlib.md5(text.encode()).hexdigest()[:8]
            text_preview = f"text_{text_hash}"

        # Get voice name
        voice_profile = self.voice_manager.get_voice_by_id(
            self.params.chinese_voice if language == "zh-CN" else self.params.english_voice
        )
        voice_name = voice_profile.name if voice_profile else "unknown"

        filename = f"tts_{timestamp}_{language}_{voice_name}_{text_preview}.{self.params.output_format}"
        return os.path.join(self.params.save_directory, filename)

    async def synthesize_text(self, text: str, voice_id: str) -> Optional[str]:
        """Synthesize text to speech"""
        try:
            # Clean text
            cleaned_text = self.text_processor.clean_text(text)
            if not cleaned_text:
                logger.warning("Cleaned text is empty")
                return None

            # Get parameters
            tts_params = self.get_edge_tts_params(voice_id)

            # Create temporary file
            temp_fd, temp_file = tempfile.mkstemp(suffix=".mp3")
            os.close(temp_fd)

            logger.info(f"Starting speech synthesis, text length: {len(cleaned_text)}, voice: {voice_id}")

            # Synthesize using edge-tts
            communicate = edge_tts.Communicate(
                text=cleaned_text,
                voice=tts_params["voice"],
                rate=tts_params["rate"],
                volume=tts_params["volume"]
            )

            await communicate.save(temp_file)

            logger.info(f"Speech synthesis completed, temporary file: {temp_file}")
            return temp_file

        except Exception as e:
            logger.error(f"Speech synthesis failed: {e}")
            return None

    async def synthesize_long_text(self, text: str, voice_id: str) -> Optional[str]:
        """Synthesize long text (split processing)"""
        try:
            # Split text
            text_chunks = self.text_processor.split_long_text(text)

            if len(text_chunks) == 1:
                # Single chunk, synthesize directly
                return await self.synthesize_text(text, voice_id)

            logger.info(f"Long text split into {len(text_chunks)} chunks")

            # Synthesize chunks
            temp_files = []
            for i, chunk in enumerate(text_chunks, 1):
                logger.info(f"Synthesizing chunk {i}/{len(text_chunks)}...")
                temp_file = await self.synthesize_text(chunk, voice_id)
                if temp_file:
                    temp_files.append(temp_file)
                else:
                    logger.error(f"Chunk {i} synthesis failed")

            if not temp_files:
                logger.error("All chunks failed")
                return None

            if len(temp_files) == 1:
                # Only one chunk succeeded
                return temp_files[0]

            # Merge audio files
            return self._merge_audio_files(temp_files)

        except Exception as e:
            logger.error(f"Long text synthesis failed: {e}")
            return None

    def _merge_audio_files(self, audio_files: List[str]) -> Optional[str]:
        """Merge multiple audio files"""
        if not PYDUB_AVAILABLE:
            logger.error("pydub not installed, cannot merge audio")
            return None

        try:
            # Create combined audio
            combined = AudioSegment.empty()

            for i, audio_file in enumerate(audio_files, 1):
                try:
                    audio = AudioSegment.from_file(audio_file)
                    # Add a short silence (except for the first segment)
                    if i > 1:
                        combined += AudioSegment.silent(duration=200)  # 200ms silence
                    combined += audio
                    logger.debug(f"Merged chunk {i}")
                except Exception as e:
                    logger.error(f"Failed to load chunk {i} audio: {e}")

            # Create temporary file for merged result
            temp_fd, temp_file = tempfile.mkstemp(suffix=".mp3")
            os.close(temp_fd)

            combined.export(temp_file, format="mp3", bitrate="192k")

            # Clean up temporary files
            for audio_file in audio_files:
                try:
                    os.remove(audio_file)
                except:
                    pass

            logger.info(f"Audio merge completed, total duration: {len(combined)/1000:.2f}s")
            return temp_file

        except Exception as e:
            logger.error(f"Audio merge failed: {e}")
            return None

    def convert_audio_format(self, input_file: str, output_file: str) -> bool:
        """Convert audio format"""
        return self.audio_manager.convert_format(input_file, self.params.output_format, output_file) is not None

    def play_audio(self, file_path: str) -> bool:
        """Play audio"""
        return self.audio_manager.play_audio(file_path)

    def stop_playback(self):
        """Stop playback"""
        self.audio_manager.stop_playback()

    def cleanup_old_files(self):
        """Clean up old files"""
        try:
            save_dir = Path(self.params.save_directory)
            if not save_dir.exists():
                return

            # Get all files sorted by modification time
            files = list(save_dir.glob(f"*.{self.params.output_format}"))
            files.sort(key=lambda x: x.stat().st_mtime, reverse=True)

            # Keep the most recent max_files files
            if len(files) > self.params.max_files:
                files_to_delete = files[self.params.max_files:]
                for file in files_to_delete:
                    try:
                        file.unlink()
                        logger.debug(f"Cleaned up old file: {file.name}")
                    except Exception as e:
                        logger.warning(f"Failed to delete file {file}: {e}")

                logger.info(f"Cleaned up {len(files_to_delete)} old files")
        except Exception as e:
            logger.error(f"Failed to clean up old files: {e}")


class OnlineTTSModule:
    """Online TTS module - main class"""

    def __init__(self, params: Optional[TTSParameters] = None):
        """
        Initialize online TTS module

        Args:
            params: TTS parameter configuration, if None uses default configuration
        """
        self.params = params or TTSParameters()
        self.tts_engine = TTSEngine(self.params)
        self.text_processor = TextProcessor()

        # State tracking
        self.is_processing = False
        self.is_playing = False
        self.current_output_file = None

        # Callback functions
        self.on_synthesis_start = None
        self.on_synthesis_complete = None
        self.on_playback_start = None
        self.on_playback_complete = None
        self.on_file_saved = None

        logger.info("Online TTS module initialized")

    def set_parameters(self, params: TTSParameters):
        """Set TTS parameters"""
        self.params = params
        self.tts_engine.params = params
        logger.info("TTS parameters updated")

    def update_parameter(self, param_name: str, value: Any):
        """Update a single parameter"""
        if hasattr(self.params, param_name):
            setattr(self.params, param_name, value)
            setattr(self.tts_engine.params, param_name, value)
            logger.info(f"Parameter {param_name} updated to {value}")
        else:
            logger.warning(f"Unknown parameter: {param_name}")

    def set_callback(self, callback_type: str, callback_func: Callable):
        """Set callback function"""
        callback_map = {
            "synthesis_start": "on_synthesis_start",
            "synthesis_complete": "on_synthesis_complete",
            "playback_start": "on_playback_start",
            "playback_complete": "on_playback_complete",
            "file_saved": "on_file_saved"
        }

        if callback_type in callback_map:
            setattr(self, callback_map[callback_type], callback_func)
            logger.info(f"Callback {callback_type} set")
        else:
            logger.warning(f"Unknown callback type: {callback_type}")

    async def _synthesize_async(self, text: str, language: Optional[str] = None) -> Optional[str]:
        """Asynchronous synthesis (internal method)"""
        try:
            # Call callback
            if self.on_synthesis_start:
                self.on_synthesis_start(text)

            # Detect language (if not specified)
            if language is None:
                language = self.text_processor.detect_language(text)

            # Select voice
            voice_id = (self.params.chinese_voice if language == "zh-CN"
                       else self.params.english_voice)

            # Check text length
            if len(text) > self.params.max_text_length and self.params.split_long_text:
                logger.warning(f"Text too long ({len(text)} characters), will split")
                temp_file = await self.tts_engine.synthesize_long_text(text, voice_id)
            else:
                temp_file = await self.tts_engine.synthesize_text(text, voice_id)

            if not temp_file:
                logger.error("Speech synthesis failed")
                return None

            # Generate final filename
            output_file = self.tts_engine.generate_filename(text, language)

            # Convert format (if needed)
            if self.params.output_format != "mp3":
                if not self.tts_engine.convert_audio_format(temp_file, output_file):
                    logger.warning("Format conversion failed, using original MP3 file")
                    shutil.copy(temp_file, output_file)
            else:
                shutil.copy(temp_file, output_file)

            # Clean up temporary file
            try:
                os.remove(temp_file)
            except:
                pass

            self.current_output_file = output_file

            # Call callback
            if self.on_synthesis_complete:
                self.on_synthesis_complete(output_file, text)

            logger.info(f"Speech synthesis completed, file: {output_file}")
            return output_file

        except Exception as e:
            logger.error(f"Error during synthesis: {e}")
            return None

    def synthesize_and_play(self, text: str, language: Optional[str] = None) -> Optional[str]:
        """
        Synthesize speech and play

        Args:
            text: Text to synthesize
            language: Language code (optional), if None automatically detect

        Returns:
            Saved audio file path (if saved), otherwise None
        """
        if self.is_processing:
            logger.warning("Already processing, please wait for completion")
            return None

        self.is_processing = True

        try:
            # Asynchronous synthesis
            output_file = asyncio.run(self._synthesize_async(text, language))

            if not output_file:
                self.is_processing = False
                return None

            # Handle based on playback mode
            if self.params.playback_mode in [PlaybackMode.PLAY_ONLY.value,
                                             PlaybackMode.PLAY_AND_SAVE.value]:
                # Play audio
                if self.on_playback_start:
                    self.on_playback_start(output_file)

                self.is_playing = True

                # Play in separate thread
                play_thread = threading.Thread(
                    target=self._playback_thread,
                    args=(output_file,)
                )
                play_thread.daemon = True
                play_thread.start()

            # If not saving, clean up file
            if self.params.playback_mode == PlaybackMode.PLAY_ONLY.value:
                def cleanup_file():
                    try:
                        if os.path.exists(output_file):
                            os.remove(output_file)
                            logger.info(f"Temporary file cleaned up: {output_file}")
                    except:
                        pass

                # Delay cleanup to ensure playback completes
                threading.Timer(1.0, cleanup_file).start()
                return None

            # Call file saved callback
            if self.on_file_saved:
                self.on_file_saved(output_file)

            # Clean up old files (if enabled)
            if self.params.auto_cleanup:
                self.tts_engine.cleanup_old_files()

            return output_file

        except Exception as e:
            logger.error(f"Error during processing: {e}")
            return None

        finally:
            self.is_processing = False

    def _playback_thread(self, file_path: str):
        """Playback thread"""
        try:
            # Play audio
            success = self.tts_engine.play_audio(file_path)

            if success and self.on_playback_complete:
                self.on_playback_complete(file_path)

        except Exception as e:
            logger.error(f"Error during playback: {e}")
        finally:
            self.is_playing = False

    def stop(self):
        """Stop all activities"""
        self.tts_engine.stop_playback()
        self.is_playing = False
        logger.info("TTS module stopped")

    def get_available_voices(self, language: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get list of available voices"""
        if language:
            voices = self.tts_engine.voice_manager.get_voices_by_language(language)
        else:
            voices = list(self.tts_engine.voice_manager.get_all_voices().values())

        return [asdict(voice) for voice in voices]

    def get_current_status(self) -> Dict[str, Any]:
        """Get current status"""
        return {
            "is_processing": self.is_processing,
            "is_playing": self.is_playing,
            "current_output_file": self.current_output_file,
            "parameters": asdict(self.params)
        }

    def save_config(self, file_path: str):
        """Save configuration to file"""
        try:
            config_dict = asdict(self.params)
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, ensure_ascii=False, indent=2)
            logger.info(f"Configuration saved to: {file_path}")
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")

    def load_config(self, file_path: str):
        """Load configuration from file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)

            # Create new TTSParameters object from dictionary
            self.params = TTSParameters(**config_dict)
            self.tts_engine.params = self.params
            logger.info(f"Configuration loaded from: {file_path}")
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")


# Utility functions
def check_dependencies() -> Dict[str, bool]:
    """Check all dependencies"""
    dependencies = {
        "edge-tts": EDGE_TTS_AVAILABLE,
        "pygame": PYGAME_AVAILABLE,
        "pydub": PYDUB_AVAILABLE,
        "soundfile": SOUNDFILE_AVAILABLE
    }

    logger.info("Dependency check:")
    for name, available in dependencies.items():
        status = "✓ Installed" if available else "✗ Not installed"
        logger.info(f"  {name:15} {status}")

    return dependencies


def create_default_params() -> TTSParameters:
    """Create default parameters"""
    return TTSParameters(
        chinese_voice="zh-CN-XiaoxiaoNeural",
        english_voice="en-US-JennyNeural",
        speed=1.0,
        volume=80,
        output_format=OutputFormat.MP3.value,
        playback_mode=PlaybackMode.PLAY_AND_SAVE.value,
        save_directory=str(TTS_OUTPUT_DIR),
        auto_cleanup=True,
        max_files=100,
        bitrate="192k",
        max_text_length=5000,
        split_long_text=True
    )


# Example usage and test
def example_usage():
    """Module usage example"""

    print("=" * 70)
    print("Online TTS Module - Example Usage")
    print("=" * 70)

    # Check dependencies
    deps = check_dependencies()
    if not deps["edge-tts"]:
        print("Error: edge-tts is required, please install it first!")
        print("Install command: pip install edge-tts")
        return

    # Create parameters
    params = create_default_params()

    # Create TTS module
    tts = OnlineTTSModule(params)

    # Set callback functions (optional)
    def on_synthesis_start(text):
        print(f"Synthesis started: {text[:50]}...")

    def on_synthesis_complete(file_path, text):
        print(f"Synthesis completed: {file_path}")

    def on_playback_start(file_path):
        print(f"Playback started: {file_path}")

    def on_playback_complete(file_path):
        print(f"Playback completed: {file_path}")

    def on_file_saved(file_path):
        print(f"File saved: {file_path}")

    tts.set_callback("synthesis_start", on_synthesis_start)
    tts.set_callback("synthesis_complete", on_synthesis_complete)
    tts.set_callback("playback_start", on_playback_start)
    tts.set_callback("playback_complete", on_playback_complete)
    tts.set_callback("file_saved", on_file_saved)

    # Example texts
    test_texts = [
        "Hello, this is a Chinese speech synthesis test.",
        "Hello, this is an English text-to-speech test.",
        "This is a mixed Chinese and English text. 混合中英文文本.",
        "Speech synthesis technology can convert text into natural and fluent speech. This technology has wide applications in assistive reading, navigation systems, smart assistants, and more."
    ]

    # Process texts one by one
    for i, text in enumerate(test_texts, 1):
        print(f"\n{'=' * 60}")
        print(f"Test {i}: {text}")
        print(f"{'=' * 60}")

        # Synthesize and play
        result = tts.synthesize_and_play(text)

        if result:
            print(f"✓ Processing completed, file saved to: {result}")
        else:
            print(f"✓ Processing completed (file not saved)")

        # Wait for playback to finish
        while tts.is_playing:
            time.sleep(0.1)

        # Brief pause
        time.sleep(0.5)

    # Show available voices
    print(f"\n{'=' * 60}")
    print("Available Chinese voices:")
    print(f"{'=' * 60}")

    chinese_voices = tts.get_available_voices("zh-CN")
    for voice in chinese_voices[:5]:  # Show only first 5
        print(f"  {voice['name']} ({voice['voice_id']}): {voice['description']}")

    print(f"\n{'=' * 60}")
    print("Test completed!")
    print(f"{'=' * 60}")

    # Save configuration
    config_file = "tts_config.json"
    tts.save_config(config_file)
    print(f"Configuration saved to: {config_file}")


def main():
    """Main function"""
    import argparse

    parser = argparse.ArgumentParser(description="Online TTS Module")
    parser.add_argument("--text", type=str, help="Text to synthesize")
    parser.add_argument("--language", type=str, choices=["zh-CN", "en-US"], help="Language code")
    parser.add_argument("--voice", type=str, help="Voice ID")
    parser.add_argument("--speed", type=float, help="Speed (0.5-2.0)")
    parser.add_argument("--volume", type=int, help="Volume (0-100)")
    parser.add_argument("--output", type=str, help="Output file path")
    parser.add_argument("--mode", type=str, choices=["play", "save", "both"], default="both", help="Playback mode")
    parser.add_argument("--example", action="store_true", help="Run example")

    args = parser.parse_args()

    if args.example:
        example_usage()
        return

    # If text provided, synthesize
    if args.text:
        # Check dependencies
        deps = check_dependencies()
        if not deps["edge-tts"]:
            print("Error: edge-tts is required!")
            return

        # Create parameters
        params = create_default_params()

        # Apply command line arguments
        if args.voice:
            if args.voice.startswith("zh"):
                params.chinese_voice = args.voice
            else:
                params.english_voice = args.voice

        if args.speed is not None:
            params.speed = max(0.5, min(2.0, args.speed))

        if args.volume is not None:
            params.volume = max(0, min(100, args.volume))

        if args.mode == "play":
            params.playback_mode = PlaybackMode.PLAY_ONLY.value
        elif args.mode == "save":
            params.playback_mode = PlaybackMode.SAVE_ONLY.value
        else:
            params.playback_mode = PlaybackMode.PLAY_AND_SAVE.value

        if args.output:
            params.save_directory = os.path.dirname(args.output) if os.path.dirname(args.output) else params.save_directory

        # Create TTS module
        tts = OnlineTTSModule(params)

        print(f"Synthesizing text: {args.text}")
        result = tts.synthesize_and_play(args.text, args.language)

        if result:
            print(f"✓ Completed: {result}")
        else:
            print("✗ Failed")
    else:
        # If no arguments provided, show help and run example
        print("=" * 70)
        print("Online TTS Speech Synthesis Module")
        print("=" * 70)
        print("Usage:")
        print("1. Run example: python tts_module.py --example")
        print("2. Synthesize text: python tts_module.py --text \"Hello\"")
        print("3. More options: python tts_module.py --help")
        print()
        print("Automatically running example...")
        print()
        example_usage()


if __name__ == "__main__":
    # When script run directly, if no arguments, automatically run example
    if len(sys.argv) == 1:
        print("No arguments detected, automatically running example...")
        print()
        example_usage()
    else:
        main()