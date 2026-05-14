"""
Large Language Model Module - Modular Version
Encapsulates conversation, history management, conversation analysis, etc., adapted to modular system
"""

import os
import sys
import json
import re
import textwrap
import datetime
import glob
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Union
from dataclasses import dataclass, asdict
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
import uuid
from enum import Enum
from paths import CONVERSATION_LOGS_DIR

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Try to import dependencies
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False
    logger.error("requests not installed, unable to use Ollama")

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    logger.warning("numpy not installed, some features limited")


class ModuleMode(Enum):
    """Module mode enumeration"""
    OFFLINE = "offline"
    ONLINE = "online"
    AUTO = "auto"


class LLMProvider(Enum):
    """LLM provider enumeration"""
    OLLAMA = "ollama"
    OPENAI = "openai"
    CLAUDE = "claude"
    CUSTOM = "custom"


@dataclass
class LanguageModelConfig:
    """Language model configuration"""
    # Basic configuration
    mode: ModuleMode = ModuleMode.OFFLINE  # Module mode
    provider: LLMProvider = LLMProvider.OLLAMA  # Provider

    # Ollama configuration
    ollama_model_name: str = "gemma3:4b"  # Ollama model name
    ollama_base_url: str = "http://localhost:11434"  # Ollama service address

    # Online service configuration
    openai_api_key: str = ""  # OpenAI API key
    openai_model: str = "gpt-3.5-turbo"  # OpenAI model
    openai_base_url: str = "https://api.openai.com/v1"  # OpenAI API address

    claude_api_key: str = ""  # Claude API key
    claude_model: str = "claude-3-haiku-20240307"  # Claude model

    # Generation configuration
    max_response_length: int = 1000  # Maximum response length
    temperature: float = 0.7  # Temperature parameter
    top_p: float = 0.9  # Top-p sampling
    frequency_penalty: float = 0.0  # Frequency penalty
    presence_penalty: float = 0.0  # Presence penalty

    # Conversation management
    logs_dir: str = str(CONVERSATION_LOGS_DIR)  # Conversation logs directory
    auto_save: bool = True  # Whether to auto-save conversations
    max_history_length: int = 10  # Maximum history length

    # System prompts
    system_prompt_zh: str = """Please respond in clear, natural language, avoiding markdown symbols (such as *, #, -, etc.).
Use paragraph format in your responses, do not use bullet points or numbered lists.
Express each point in complete sentences, ensuring the response is suitable for voice reading."""

    system_prompt_en: str = """Please respond in clear, natural language, avoiding markdown symbols (such as *, #, -, etc.).
Use paragraph format in your responses, do not use bullet points or numbered lists.
Express each point in complete sentences, ensuring the response is suitable for voice reading."""


@dataclass
class ProcessingResult:
    """Processing result data class"""
    session_id: str  # Session ID
    status: str  # Status: success, error, warning
    data_type: str  # Data type: text, conversation_info, analysis_result
    data: Any  # Main data
    metadata: Dict[str, Any]  # Metadata
    processing_time: float  # Processing time (seconds)
    error_message: Optional[str] = None  # Error message


@dataclass
class ConversationInfo:
    """Conversation information data class"""
    conversation_id: str
    file_path: str
    start_time: datetime.datetime
    end_time: Optional[datetime.datetime]
    messages_count: int
    language: str
    summary: Optional[str] = None


class OllamaLanguageModel:
    """
    Ollama-based large language model wrapper class
    Retains all original functionality unchanged
    """

    def __init__(self, model_name="gemma3:4b", base_url="http://localhost:11434"):
        """
        Initialize language model instance

        Args:
            model_name: Model name to use
            base_url: Ollama service address
        """
        if not HAS_REQUESTS:
            raise ImportError("requests module not installed, please run: pip install requests")

        self.model_name = model_name
        self.base_url = base_url
        self.conversation_history = []
        self.current_language = "zh"  # Default language is Chinese
        self.conversation_file = None
        self.logs_dir = str(CONVERSATION_LOGS_DIR)

        # Session state
        self.active_conversation_id = None
        self.conversation_start_time = None

        # Create conversation logs directory
        self.logs_dir = Path(self.logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        # Get current maximum conversation number
        self.conversation_count = self._get_max_conversation_count()

        # Test connection
        self._test_connection()

        logger.info(f"Ollama language model initialized, model: {model_name}")

    def _test_connection(self):
        """Test Ollama connection"""
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                logger.info(f"Successfully connected to Ollama, using model: {self.model_name}")
                return True
            else:
                logger.error("Unable to connect to Ollama service")
                return False
        except Exception as e:
            logger.error(f"Failed to connect to Ollama service: {e}")
            raise

    def _get_max_conversation_count(self):
        """Get current maximum conversation number"""
        pattern = str(self.logs_dir / "conversation_*.txt")
        files = glob.glob(pattern)
        if not files:
            return 0

        # Extract all file numbers and find maximum
        max_count = 0
        for file in files:
            filename = Path(file).name
            match = re.search(r'conversation_(\d+)_', filename)
            if match:
                count = int(match.group(1))
                if count > max_count:
                    max_count = count

        return max_count

    def detect_language(self, text):
        """
        Detect language of input text

        Args:
            text: Input text

        Returns:
            str: Language code ('zh' or 'en')
        """
        # Simple Chinese detection: if contains Chinese characters, consider it Chinese
        if re.search(r'[\u4e00-\u9fff]', text):
            return "zh"
        else:
            return "en"

    def create_new_conversation_file(self):
        """Create new conversation record file"""
        self.conversation_count += 1
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        conversation_id = f"conv_{self.conversation_count}_{timestamp}"

        filename = self.logs_dir / f"conversation_{self.conversation_count}_{timestamp}.txt"

        self.conversation_file = str(filename)
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(f"Conversation Record - Start Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Conversation ID: {conversation_id}\n")
            f.write(f"Model used: {self.model_name}\n")
            f.write("=" * 50 + "\n\n")

        logger.info(f"Created new conversation record: {filename}")

        # Update session state
        self.active_conversation_id = conversation_id
        self.conversation_start_time = datetime.datetime.now()

        return str(filename)

    def save_conversation(self, question, answer):
        """
        Save conversation to file

        Args:
            question: User question
            answer: AI answer
        """
        if not self.conversation_file:
            self.create_new_conversation_file()

        with open(self.conversation_file, 'a', encoding='utf-8') as f:
            f.write(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] User: {question}\n")
            f.write(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] AI: {answer}\n")
            f.write("-" * 50 + "\n")

        logger.debug(f"Conversation saved: {question[:50]}...")

    def get_conversation_files(self):
        """Get all conversation record files"""
        pattern = str(self.logs_dir / "conversation_*.txt")
        files = glob.glob(pattern)
        # Sort by creation time
        files.sort(key=os.path.getctime)
        return files

    def get_total_conversations(self):
        """Get total number of conversations"""
        return len(self.get_conversation_files())

    def get_conversation_by_index(self, index):
        """
        Get conversation record file by index

        Args:
            index: Conversation index

        Returns:
            str: File path, or None if not found
        """
        files = self.get_conversation_files()

        if 1 <= index <= len(files):
            return files[index - 1]
        return None

    def get_conversations_by_date(self, target_date=None):
        """
        Get conversation record files for a specific date

        Args:
            target_date: Target date, can be string or date object

        Returns:
            list: Matching conversation files list
        """
        if target_date is None:
            target_date = datetime.datetime.now().date()
        elif isinstance(target_date, str):
            # Handle relative dates
            today = datetime.datetime.now().date()
            if target_date == "今天" or target_date.lower() == "today":
                target_date = today
            elif target_date == "昨天" or target_date.lower() == "yesterday":
                target_date = today - datetime.timedelta(days=1)
            elif target_date == "前天" or target_date.lower() == "day before yesterday":
                target_date = today - datetime.timedelta(days=2)
            else:
                # Try to parse specific date
                try:
                    for fmt in ["%Y-%m-%d", "%Y年%m月%d日", "%Y/%m/%d"]:
                        try:
                            target_date = datetime.datetime.strptime(target_date, fmt).date()
                            break
                        except ValueError:
                            continue
                    else:
                        return []
                except:
                    return []

        files = self.get_conversation_files()
        date_files = []

        for file in files:
            # Extract date information from filename
            filename = Path(file).name
            # Filename format: conversation_number_YYYYMMDD_HHMMSS.txt
            date_str = filename.split('_')[2]  # Get date part
            try:
                file_date = datetime.datetime.strptime(date_str, "%Y%m%d").date()
                if file_date == target_date:
                    date_files.append(file)
            except:
                continue

        return date_files

    def read_conversation_file(self, filepath):
        """
        Read conversation record file content

        Args:
            filepath: File path

        Returns:
            str: File content
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            return f"Error reading file: {str(e)}"

    def chinese_to_arabic(self, chinese_num):
        """
        Convert Chinese numerals to Arabic numerals

        Args:
            chinese_num: Chinese numeral string

        Returns:
            int: Converted Arabic numeral
        """
        chinese_numerals = {
            '零': 0, '〇': 0, '一': 1, '二': 2, '三': 3, '四': 4,
            '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10,
            '百': 100, '千': 1000, '万': 10000, '亿': 100000000
        }

        # If it's an Arabic numeral, return directly
        if chinese_num.isdigit():
            return int(chinese_num)

        # Handle simple Chinese numerals (one to ninety-nine)
        if len(chinese_num) == 1:
            return chinese_numerals.get(chinese_num, 0)
        elif len(chinese_num) == 2:
            if chinese_num[0] == '十':
                return 10 + chinese_numerals.get(chinese_num[1], 0)
            elif chinese_num[1] == '十':
                return chinese_numerals.get(chinese_num[0], 0) * 10
        elif len(chinese_num) == 3:
            if chinese_num[1] == '十':
                return chinese_numerals.get(chinese_num[0], 0) * 10 + chinese_numerals.get(chinese_num[2], 0)

        # Handle more complex Chinese numerals (like twenty-one, one hundred and one, etc.)
        result = 0
        temp = 0
        for char in chinese_num:
            if char in ['十', '百', '千', '万', '亿']:
                if temp == 0:
                    temp = 1
                result += temp * chinese_numerals[char]
                temp = 0
            else:
                temp = chinese_numerals.get(char, 0)
        result += temp

        return result

    def replace_conversation_reference(self, text, language="zh"):
        """
        Replace 'Xth conversation' in the question with 'this conversation'

        Args:
            text: Original question text
            language: Language code

        Returns:
            str: Replaced text
        """
        if language == "zh":
            # Match Chinese pattern: 第X个对话, supports Chinese numerals and Arabic numerals
            pattern = r'第\s*([零一二三四五六七八九十百千万亿〇\d]+)\s*个对话'
            replacement = "这个对话"
        else:
            # Match English pattern: Xth conversation or the Xth conversation
            pattern = r'(\d+)(?:st|nd|rd|th)?\s*conversation'
            replacement = "this conversation"

        return re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    def analyze_conversation_content(self, filepath, question=None):
        """
        Use the model to analyze the complete content of a conversation record file

        Args:
            filepath: Conversation record file path
            question: User's specific question

        Returns:
            str: Analysis result
        """
        # Read file content
        content = self.read_conversation_file(filepath)
        if content.startswith("Error reading file"):
            return content

        # Build analysis prompt based on language
        if self.current_language == "zh":
            if question:
                system_prompt = """You are a conversation analysis assistant. Please carefully read the following complete conversation record and provide a detailed analysis based on the user's specific question.

Please ensure your answer is clear, well-organized, and based on the provided complete conversation content."""

                prompt = f"""Please analyze the following complete conversation record:

{content}

The user's specific question is: {question}

Please answer the user's question based on the complete conversation record above."""
            else:
                system_prompt = """You are a conversation summary assistant. Please carefully read the following complete conversation record and provide a comprehensive summary.

Please ensure the summary is comprehensive, accurate, and based on the provided complete conversation content."""

                prompt = f"""Please summarize the following complete conversation record:

{content}

Please provide a comprehensive summary of this conversation."""
        else:
            if question:
                system_prompt = """You are a conversation analysis assistant. Please carefully read the following complete conversation record and provide a detailed analysis based on the user's specific question.

Please ensure your answer is clear, well-organized, and based on the provided complete conversation content."""

                prompt = f"""Please analyze the following complete conversation record:

{content}

The user's specific question is: {question}

Please answer the user's question based on the complete conversation record above."""
            else:
                system_prompt = """You are a conversation summary assistant. Please carefully read the following complete conversation record and provide a comprehensive summary.

Please ensure the summary is comprehensive, accurate, and based on the provided complete conversation content."""

                prompt = f"""Please summarize the following complete conversation record:

{content}

Please provide a comprehensive summary of this conversation."""

        # Use the model for analysis
        return self._generate_analysis_response(system_prompt, prompt)

    def _generate_analysis_response(self, system_prompt, prompt, max_length=4000, temperature=0.7):
        """
        Generate analysis response

        Args:
            system_prompt: System prompt
            prompt: User prompt
            max_length: Maximum generation length
            temperature: Temperature parameter

        Returns:
            str: Cleaned response text
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_length,
            }
        }

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=120
            )

            if response.status_code == 200:
                result = response.json()
                raw_response = result["message"]["content"]
                # Clean response
                cleaned_response = self._clean_response(raw_response)
                return cleaned_response
            else:
                return f"Error: Request failed, status code {response.status_code}"

        except requests.exceptions.Timeout:
            return "Error: Request timeout, please try again later"
        except Exception as e:
            return f"Error: {str(e)}"

    def _clean_response(self, text):
        """
        Clean response text, remove markdown symbols and optimize paragraph structure

        Args:
            text: Original response text

        Returns:
            str: Cleaned text
        """
        # Remove markdown symbols: * ** __ etc.
        text = re.sub(r'[\*\_\`\#\-\+\>]', '', text)

        # Remove extra newlines and spaces
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r' +', ' ', text)
        text = text.strip()

        # Split text into paragraphs
        paragraphs = text.split('\n\n')

        # Optimize paragraph structure: merge very short paragraphs, ensure each paragraph has reasonable length
        cleaned_paragraphs = []
        current_paragraph = ""

        for para in paragraphs:
            para = para.strip()
            if len(para) < 50 and current_paragraph:  # Short paragraph merged with previous
                current_paragraph += " " + para
            elif len(para) < 50 and not current_paragraph:  # Very short standalone paragraph
                if para:  # Add only if non-empty
                    cleaned_paragraphs.append(para)
            else:  # Normal length paragraph
                if current_paragraph:
                    cleaned_paragraphs.append(current_paragraph)
                    current_paragraph = ""
                cleaned_paragraphs.append(para)

        if current_paragraph:
            cleaned_paragraphs.append(current_paragraph)

        # Ensure reasonable number of paragraphs, avoid too many bullet points
        if len(cleaned_paragraphs) > 6:
            # If too many paragraphs, merge some
            merged_paragraphs = []
            temp_para = ""
            for i, para in enumerate(cleaned_paragraphs):
                temp_para += " " + para
                if i % 2 == 1 or i == len(cleaned_paragraphs) - 1:
                    merged_paragraphs.append(temp_para.strip())
                    temp_para = ""
            cleaned_paragraphs = merged_paragraphs

        return '\n\n'.join(cleaned_paragraphs)

    def generate_response(self, prompt, max_length=1000, temperature=0.7):
        """
        Generate model response - main interface method

        Args:
            prompt: User input
            max_length: Maximum generation length
            temperature: Temperature parameter

        Returns:
            str: AI response
        """
        # Detect user input language
        self.current_language = self.detect_language(prompt)

        # Check if it's a conversation analysis request
        conversation_index = None

        if self.current_language == "zh":
            # Conversation analysis request detection in Chinese mode - supports Chinese numerals and Arabic numerals
            conversation_match = re.search(r'第\s*([零一二三四五六七八九十百千万亿〇\d]+)\s*个对话', prompt)
            if conversation_match:
                chinese_num = conversation_match.group(1)
                conversation_index = self.chinese_to_arabic(chinese_num)
            else:
                # Try other possible patterns
                conversation_match = re.search(r'分析.*?第\s*([零一二三四五六七八九十百千万亿〇\d]+)\s*个对话', prompt)
                if conversation_match:
                    chinese_num = conversation_match.group(1)
                    conversation_index = self.chinese_to_arabic(chinese_num)
                else:
                    # Try looser pattern
                    conversation_match = re.search(r'第\s*([零一二三四五六七八九十百千万亿〇\d]+)\s*个', prompt)
                    if conversation_match:
                        chinese_num = conversation_match.group(1)
                        conversation_index = self.chinese_to_arabic(chinese_num)
        else:
            # Conversation analysis request detection in English mode
            conversation_match = re.search(r'(\d+)(?:st|nd|rd|th)?\s*conversation', prompt, re.IGNORECASE)
            if conversation_match:
                conversation_index = int(conversation_match.group(1))

        # If conversation index detected, handle conversation analysis request
        if conversation_index:
            filepath = self.get_conversation_by_index(conversation_index)
            if filepath:
                # Replace conversation reference in the question
                modified_question = self.replace_conversation_reference(prompt, self.current_language)

                # Directly call conversation analysis method, passing modified question
                return self.analyze_conversation_content(filepath, modified_question)
            else:
                if self.current_language == "zh":
                    return f"Conversation record {conversation_index} not found"
                else:
                    return f"Conversation {conversation_index} not found"

        # Check if it's a request to query today's conversations
        if self.current_language == "zh":
            if "今天" in prompt and "对话" in prompt:
                today_files = self.get_conversations_by_date("今天")
                if today_files:
                    response = f"Today there are {len(today_files)} conversation records:\n\n"
                    for i, file in enumerate(today_files, 1):
                        filename = Path(file).name
                        # Extract time information
                        time_str = filename.split('_')[3].split('.')[0]  # Get time part
                        time_obj = datetime.datetime.strptime(time_str, "%H%M%S")
                        formatted_time = time_obj.strftime("%H:%M:%S")
                        conversation_num = filename.split('_')[1]
                        response += f"{i}. Conversation {conversation_num} - Time: {formatted_time}\n"

                    # Add hint
                    response += "\nYou can say 'analyze the Xth conversation' to view specific content"
                    return response
                else:
                    return "No conversation records today"

            # Check if it's a request to query conversations on a specific date
            date_match = re.search(r'(\d{4}年\d{1,2}月\d{1,2}日|昨天|前天)', prompt)
            if date_match and "对话" in prompt:
                date_str = date_match.group(1)
                date_files = self.get_conversations_by_date(date_str)
                if date_files:
                    response = f"{date_str} has {len(date_files)} conversation records:\n\n"
                    for i, file in enumerate(date_files, 1):
                        filename = Path(file).name
                        # Extract time information
                        time_str = filename.split('_')[3].split('.')[0]  # Get time part
                        time_obj = datetime.datetime.strptime(time_str, "%H%M%S")
                        formatted_time = time_obj.strftime("%H:%M:%S")
                        conversation_num = filename.split('_')[1]
                        response += f"{i}. Conversation {conversation_num} - Time: {formatted_time}\n"

                    # Add hint
                    response += "\nYou can say 'analyze the Xth conversation' to view specific content"
                    return response
                else:
                    return f"No conversation records on {date_str}"

            # Check if it's a request to query total number of conversations
            if "多少" in prompt and "对话" in prompt and ("总共" in prompt or "一共" in prompt or "总数" in prompt):
                total = self.get_total_conversations()
                return f"There are {total} conversation records in total."
        else:
            # Conversation analysis request detection in English mode
            if ("today" in prompt.lower() and "conversation" in prompt.lower()) or "today's conversations" in prompt.lower():
                today_files = self.get_conversations_by_date("today")
                if today_files:
                    response = f"Today there are {len(today_files)} conversation records:\n\n"
                    for i, file in enumerate(today_files, 1):
                        filename = Path(file).name
                        # Extract time information
                        time_str = filename.split('_')[3].split('.')[0]  # Get time part
                        time_obj = datetime.datetime.strptime(time_str, "%H%M%S")
                        formatted_time = time_obj.strftime("%H:%M:%S")
                        conversation_num = filename.split('_')[1]
                        response += f"{i}. Conversation {conversation_num} - Time: {formatted_time}\n"

                    # Add hint
                    response += "\nYou can say 'analyze the Xth conversation' to view specific content"
                    return response
                else:
                    return "No conversation records today"

            # Check if it's a request to query conversations on a specific date
            date_match = re.search(r'(yesterday|day before yesterday|\d{4}-\d{1,2}-\d{1,2}|\d{4}/\d{1,2}/\d{1,2})',
                                   prompt, re.IGNORECASE)
            if date_match and "conversation" in prompt.lower():
                date_str = date_match.group(1)
                date_files = self.get_conversations_by_date(date_str)
                if date_files:
                    response = f"{date_str} has {len(date_files)} conversation records:\n\n"
                    for i, file in enumerate(date_files, 1):
                        filename = Path(file).name
                        # Extract time information
                        time_str = filename.split('_')[3].split('.')[0]  # Get time part
                        time_obj = datetime.datetime.strptime(time_str, "%H%M%S")
                        formatted_time = time_obj.strftime("%H:%M:%S")
                        conversation_num = filename.split('_')[1]
                        response += f"{i}. Conversation {conversation_num} - Time: {formatted_time}\n"

                    # Add hint
                    response += "\nYou can say 'analyze the Xth conversation' to view specific content"
                    return response
                else:
                    return f"No conversation records on {date_str}"

            # Check if it's a request to query total number of conversations
            if ("how many" in prompt.lower() and "conversation" in prompt.lower() and
                    ("total" in prompt.lower() or "all" in prompt.lower())):
                total = self.get_total_conversations()
                return f"There are {total} conversation records in total."

        # If not a special request, generate normal response
        # Select system prompt based on language
        if self.current_language == "zh":
            system_prompt = self.config.system_prompt_zh if hasattr(self, 'config') else """Please respond in clear, natural language, avoiding markdown symbols (such as *, #, -, etc.).
Use paragraph format in your responses, do not use bullet points or numbered lists.
Express each point in complete sentences, ensuring the response is suitable for voice reading."""
        else:
            system_prompt = self.config.system_prompt_en if hasattr(self, 'config') else """Please respond in clear, natural language, avoiding markdown symbols (such as *, #, -, etc.).
Use paragraph format in your responses, do not use bullet points or numbered lists.
Express each point in complete sentences, ensuring the response is suitable for voice reading."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_length,
                "stop": ["\n\n\n"]  # Prevent excessive blank lines
            }
        }

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=120
            )

            if response.status_code == 200:
                result = response.json()
                raw_response = result["message"]["content"]

                # Clean response
                cleaned_response = self._clean_response(raw_response)

                # Save to conversation history
                self.conversation_history.append({
                    "question": prompt,
                    "answer": cleaned_response,
                    "timestamp": datetime.datetime.now().isoformat(),
                    "language": self.current_language
                })

                # Save conversation to file
                self.save_conversation(prompt, cleaned_response)

                logger.info(f"Response generated successfully, length: {len(cleaned_response)} characters")
                return cleaned_response
            else:
                error_msg = f"Error: Request failed, status code {response.status_code}"
                logger.error(error_msg)
                return error_msg

        except requests.exceptions.Timeout:
            error_msg = "Error: Request timeout, please try again later"
            logger.error(error_msg)
            return error_msg
        except Exception as e:
            error_msg = f"Error: {str(e)}"
            logger.error(error_msg)
            return error_msg

    def start_new_conversation(self):
        """Start a new conversation"""
        # Reset conversation history
        self.conversation_history = []

        # Create new conversation file
        new_file = self.create_new_conversation_file()

        logger.info(f"Started new conversation, record file: {new_file}")
        return new_file

    def get_conversation_info(self):
        """Get current conversation information"""
        return {
            "model_name": self.model_name,
            "current_language": self.current_language,
            "conversation_file": self.conversation_file,
            "history_count": len(self.conversation_history),
            "total_conversations": self.get_total_conversations(),
            "active_conversation_id": self.active_conversation_id,
            "conversation_start_time": self.conversation_start_time
        }

    def get_conversation_statistics(self):
        """Get conversation statistics"""
        if HAS_NUMPY:
            # If numpy available, calculate more statistics
            total_chars = sum(len(msg.get("question", "")) + len(msg.get("answer", ""))
                            for msg in self.conversation_history)
            avg_chars = total_chars / len(self.conversation_history) if self.conversation_history else 0
        else:
            avg_chars = 0

        return {
            "total_messages": len(self.conversation_history),
            "current_language": self.current_language,
            "avg_chars_per_message": avg_chars,
            "conversation_duration": (datetime.datetime.now() - self.conversation_start_time).total_seconds()
                                    if self.conversation_start_time else 0
        }


class OpenAILanguageModel:
    """OpenAI language model wrapper class"""

    def __init__(self, api_key, model="gpt-3.5-turbo", base_url="https://api.openai.com/v1"):
        """
        Initialize OpenAI language model

        Args:
            api_key: OpenAI API key
            model: Model name to use
            base_url: OpenAI API address
        """
        if not HAS_REQUESTS:
            raise ImportError("requests module not installed, please run: pip install requests")

        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.conversation_history = []
        self.current_language = "zh"

        logger.info(f"OpenAI language model initialized, model: {model}")

    def generate_response(self, prompt, max_length=1000, temperature=0.7):
        """
        Generate model response

        Args:
            prompt: User input
            max_length: Maximum generation length
            temperature: Temperature parameter

        Returns:
            str: AI response
        """
        # Detect language
        if re.search(r'[\u4e00-\u9fff]', prompt):
            self.current_language = "zh"
            system_prompt = "Please respond in clear, natural language, using paragraph format."
        else:
            self.current_language = "en"
            system_prompt = "Please respond in clear, natural language, using paragraph format."

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_length,
            "temperature": temperature
        }

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=60
            )

            if response.status_code == 200:
                result = response.json()
                content = result["choices"][0]["message"]["content"]

                # Save to history
                self.conversation_history.append({
                    "question": prompt,
                    "answer": content,
                    "timestamp": datetime.datetime.now().isoformat(),
                    "language": self.current_language
                })

                return content
            else:
                return f"Error: API request failed, status code {response.status_code}"

        except Exception as e:
            return f"Error: {str(e)}"


class LanguageModelModule:
    """
    Large Language Model Module - Standardized Interface
    Supports offline (Ollama) and online (OpenAI) modes
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize language model module

        Args:
            config: Configuration dictionary
        """
        self.config = self._load_config(config)
        self.models = {}  # Store model instances for different providers
        self.active_model = None
        self.executor = ThreadPoolExecutor(max_workers=2)

        # Session management
        self.active_session_id = None
        self.sessions = {}  # {session_id: {history, metadata}}

        # Module metadata
        self.metadata = {
            "module_name": "language_model_v2",
            "version": "2.0.0",
            "author": "System",
            "description": "Large language model module, supports offline (Ollama) and online (OpenAI) modes",
            "input_types": ["text", "command"],  # Supported input types
            "output_types": ["text", "conversation_info", "analysis_result"],  # Supported output types
            "features": [
                "Conversation generation",
                "Conversation history management",
                "Conversation analysis",
                "Date query",
                "Chinese numeral recognition",
                "Multilingual support",
                "Multi-session management"
            ],
            "supported_providers": ["ollama", "openai", "claude"]
        }

        # Initialize language models
        self._initialize_models()

        logger.info(f"Large language model module initialized, mode: {self.config.mode.value}, provider: {self.config.provider.value}")

    def _load_config(self, config_dict: Optional[Dict[str, Any]]) -> LanguageModelConfig:
        """Load configuration"""
        default_config = LanguageModelConfig()

        if config_dict:
            for key, value in config_dict.items():
                if hasattr(default_config, key):
                    # Handle enum types
                    if key == "mode" and isinstance(value, str):
                        value = ModuleMode(value)
                    elif key == "provider" and isinstance(value, str):
                        value = LLMProvider(value)
                    setattr(default_config, key, value)

        # Ensure logs directory exists
        logs_dir = Path(default_config.logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)

        return default_config

    def _initialize_models(self):
        """Initialize language models"""
        try:
            if self.config.mode == ModuleMode.OFFLINE or self.config.mode == ModuleMode.AUTO:
                # Initialize Ollama model
                self.models["ollama"] = OllamaLanguageModel(
                    model_name=self.config.ollama_model_name,
                    base_url=self.config.ollama_base_url
                )
                logger.info(f"Ollama model initialized successfully: {self.config.ollama_model_name}")

                # If current provider is Ollama, set as active model
                if self.config.provider == LLMProvider.OLLAMA:
                    self.active_model = self.models["ollama"]

            if self.config.mode == ModuleMode.ONLINE or self.config.mode == ModuleMode.AUTO:
                # Initialize OpenAI model (if API key present)
                if self.config.openai_api_key:
                    self.models["openai"] = OpenAILanguageModel(
                        api_key=self.config.openai_api_key,
                        model=self.config.openai_model,
                        base_url=self.config.openai_base_url
                    )
                    logger.info(f"OpenAI model initialized successfully: {self.config.openai_model}")

                    # If current provider is OpenAI, set as active model
                    if self.config.provider == LLMProvider.OPENAI:
                        self.active_model = self.models["openai"]
                else:
                    logger.warning("OpenAI API key not configured, skipping OpenAI model initialization")

            # If no active model, use first available model
            if not self.active_model and self.models:
                first_key = list(self.models.keys())[0]
                self.active_model = self.models[first_key]
                self.config.provider = LLMProvider(first_key)
                logger.info(f"Using default model: {first_key}")

            if not self.active_model:
                logger.warning("No available language model")

        except Exception as e:
            logger.error(f"Failed to initialize language model: {e}")
            self.active_model = None

    def _generate_session_id(self) -> str:
        """Generate session ID"""
        return f"session_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

    def _get_or_create_session(self, session_id: Optional[str] = None) -> str:
        """Get or create session"""
        if not session_id:
            session_id = self._generate_session_id()
            self.sessions[session_id] = {
                "history": [],
                "created_at": datetime.datetime.now(),
                "last_active": datetime.datetime.now(),
                "language": "zh"  # Default language
            }
            self.active_session_id = session_id
            logger.debug(f"Created new session: {session_id}")
        elif session_id not in self.sessions:
            self.sessions[session_id] = {
                "history": [],
                "created_at": datetime.datetime.now(),
                "last_active": datetime.datetime.now(),
                "language": "zh"
            }

        return session_id

    def _update_session_activity(self, session_id: str):
        """Update session activity time"""
        if session_id in self.sessions:
            self.sessions[session_id]["last_active"] = datetime.datetime.now()

    def _clean_old_sessions(self, max_age_hours: int = 24):
        """Clean old sessions"""
        current_time = datetime.datetime.now()
        sessions_to_remove = []

        for session_id, session_data in self.sessions.items():
            age_hours = (current_time - session_data["last_active"]).total_seconds() / 3600
            if age_hours > max_age_hours:
                sessions_to_remove.append(session_id)

        for session_id in sessions_to_remove:
            del self.sessions[session_id]
            logger.debug(f"Cleaned expired session: {session_id}")

    def _detect_language_from_text(self, text: str) -> str:
        """Detect language from text"""
        if re.search(r'[\u4e00-\u9fff]', text):
            return "zh"
        else:
            return "en"

    def _process_command(self, command: str, params: Dict[str, Any], session_id: str) -> ProcessingResult:
        """Process command"""
        start_time = time.time()

        try:
            if command == "start_new_conversation":
                # Start new conversation
                if isinstance(self.active_model, OllamaLanguageModel):
                    result = self.active_model.start_new_conversation()
                    return ProcessingResult(
                        session_id=session_id,
                        status="success",
                        data_type="conversation_info",
                        data={"file_path": result},
                        metadata={"command": command, "provider": self.config.provider.value},
                        processing_time=time.time() - start_time
                    )
                else:
                    return ProcessingResult(
                        session_id=session_id,
                        status="warning",
                        data_type="text",
                        data="Current model does not support conversation history management",
                        metadata={"command": command},
                        processing_time=time.time() - start_time,
                        error_message="Model does not support this feature"
                    )

            elif command == "get_history":
                # Get conversation history
                history = self.sessions[session_id]["history"]
                return ProcessingResult(
                    session_id=session_id,
                    status="success",
                    data_type="conversation_info",
                    data={"history": history, "count": len(history)},
                    metadata={"command": command, "session_id": session_id},
                    processing_time=time.time() - start_time
                )

            elif command == "analyze_conversation":
                # Analyze conversation
                conv_index = params.get("conversation_index")
                question = params.get("question")

                if isinstance(self.active_model, OllamaLanguageModel):
                    analysis_result = self.active_model.analyze_conversation_content(conv_index, question)
                    return ProcessingResult(
                        session_id=session_id,
                        status="success",
                        data_type="analysis_result",
                        data=analysis_result,
                        metadata={
                            "command": command,
                            "conversation_index": conv_index,
                            "question": question
                        },
                        processing_time=time.time() - start_time
                    )
                else:
                    return ProcessingResult(
                        session_id=session_id,
                        status="warning",
                        data_type="text",
                        data="Current model does not support conversation analysis",
                        metadata={"command": command},
                        processing_time=time.time() - start_time,
                        error_message="Model does not support this feature"
                    )

            elif command == "switch_provider":
                # Switch provider
                provider = params.get("provider")
                if provider in self.models:
                    self.active_model = self.models[provider]
                    self.config.provider = LLMProvider(provider)
                    return ProcessingResult(
                        session_id=session_id,
                        status="success",
                        data_type="text",
                        data=f"Switched to {provider} provider",
                        metadata={"command": command, "new_provider": provider},
                        processing_time=time.time() - start_time
                    )
                else:
                    return ProcessingResult(
                        session_id=session_id,
                        status="error",
                        data_type="text",
                        data=f"Unsupported provider: {provider}",
                        metadata={"command": command},
                        processing_time=time.time() - start_time,
                        error_message=f"Provider {provider} not initialized"
                    )

            elif command == "get_info":
                # Get module information
                info = self.get_info()
                return ProcessingResult(
                    session_id=session_id,
                    status="success",
                    data_type="conversation_info",
                    data=info,
                    metadata={"command": command},
                    processing_time=time.time() - start_time
                )

            else:
                return ProcessingResult(
                    session_id=session_id,
                    status="error",
                    data_type="text",
                    data=f"Unknown command: {command}",
                    metadata={"command": command},
                    processing_time=time.time() - start_time,
                    error_message="Unknown command"
                )

        except Exception as e:
            logger.error(f"Failed to process command: {e}")
            return ProcessingResult(
                session_id=session_id,
                status="error",
                data_type="text",
                data=f"Error processing command: {str(e)}",
                metadata={"command": command},
                processing_time=time.time() - start_time,
                error_message=str(e)
            )

    def process(self, input_data: Dict[str, Any]) -> ProcessingResult:
        """
        Process input data and return result

        Args:
            input_data: Input data dictionary, must contain one of the following fields:
                - "text": Text to process
                - "command": Command to execute

        Returns:
            ProcessingResult object containing processing result
        """
        import time

        start_time = time.time()

        try:
            # Validate input
            if "text" not in input_data and "command" not in input_data:
                return ProcessingResult(
                    session_id="",
                    status="error",
                    data_type="text",
                    data="Input must contain 'text' or 'command'",
                    metadata={},
                    processing_time=0.0,
                    error_message="Invalid input format"
                )

            # Get or create session
            session_id = self._get_or_create_session(input_data.get("session_id"))
            self._update_session_activity(session_id)

            # Clean old sessions
            self._clean_old_sessions()

            # Check if there is a command
            if "command" in input_data:
                command = input_data["command"]
                params = input_data.get("params", {})
                return self._process_command(command, params, session_id)

            # Otherwise process text
            text = input_data["text"]

            # Check if model is available
            if not self.active_model:
                return ProcessingResult(
                    session_id=session_id,
                    status="error",
                    data_type="text",
                    data="Language model not initialized",
                    metadata={},
                    processing_time=time.time() - start_time,
                    error_message="Model not initialized"
                )

            # Get parameters from input data
            max_length = input_data.get("max_length", self.config.max_response_length)
            temperature = input_data.get("temperature", self.config.temperature)

            # Detect language
            language = self._detect_language_from_text(text)
            self.sessions[session_id]["language"] = language

            logger.info(f"Processing text input, length: {len(text)} characters, language: {language}")

            # Call model to generate response
            response = self.active_model.generate_response(
                prompt=text,
                max_length=max_length,
                temperature=temperature
            )

            # Update session history
            self.sessions[session_id]["history"].append({
                "role": "user",
                "content": text,
                "timestamp": datetime.datetime.now().isoformat(),
                "language": language
            })

            self.sessions[session_id]["history"].append({
                "role": "assistant",
                "content": response,
                "timestamp": datetime.datetime.now().isoformat(),
                "language": language
            })

            # Limit history length
            if len(self.sessions[session_id]["history"]) > self.config.max_history_length * 2:
                self.sessions[session_id]["history"] = self.sessions[session_id]["history"][-self.config.max_history_length * 2:]

            # Get model information
            model_info = {}
            if isinstance(self.active_model, OllamaLanguageModel):
                model_info = self.active_model.get_conversation_info()

            processing_time = time.time() - start_time

            return ProcessingResult(
                session_id=session_id,
                status="success",
                data_type="text",
                data=response,
                metadata={
                    "language": language,
                    "provider": self.config.provider.value,
                    "model_name": getattr(self.active_model, 'model_name', getattr(self.active_model, 'model', 'unknown')),
                    "processing_time": processing_time,
                    "session_info": {
                        "history_count": len(self.sessions[session_id]["history"]) // 2,
                        "created_at": self.sessions[session_id]["created_at"].isoformat(),
                        "last_active": self.sessions[session_id]["last_active"].isoformat()
                    },
                    **model_info
                },
                processing_time=processing_time
            )

        except Exception as e:
            logger.error(f"Failed to process text: {e}")
            import traceback
            traceback.print_exc()

            return ProcessingResult(
                session_id=input_data.get("session_id", ""),
                status="error",
                data_type="text",
                data=f"Processing failed: {str(e)}",
                metadata={},
                processing_time=time.time() - start_time,
                error_message=str(e)
            )

    def process_async(self, input_data: Dict[str, Any]) -> asyncio.Future:
        """
        Process input data asynchronously

        Args:
            input_data: Input data dictionary

        Returns:
            asyncio.Future object, resolves to ProcessingResult when done
        """
        loop = asyncio.get_event_loop()
        return loop.run_in_executor(self.executor, self.process, input_data)

    def start_new_conversation(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Start a new conversation

        Args:
            session_id: Optional, session ID

        Returns:
            Result dictionary
        """
        if isinstance(self.active_model, OllamaLanguageModel):
            result = self.active_model.start_new_conversation()
            return {
                "status": "success",
                "message": "New conversation started",
                "conversation_file": result,
                "session_id": session_id or self.active_session_id
            }
        else:
            return {
                "status": "warning",
                "message": "Current model does not support conversation history management",
                "session_id": session_id or self.active_session_id
            }

    def get_conversation_history(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Get conversation history

        Args:
            session_id: Optional, session ID

        Returns:
            Conversation history dictionary
        """
        sid = session_id or self.active_session_id
        if sid and sid in self.sessions:
            history = self.sessions[sid]["history"]
            return {
                "status": "success",
                "message": "Conversation history retrieved successfully",
                "history": history,
                "count": len(history),
                "session_id": sid
            }
        else:
            return {
                "status": "error",
                "message": "Session does not exist",
                "history": [],
                "session_id": sid
            }

    def analyze_conversation(self, conversation_index: int,
                           question: Optional[str] = None,
                           session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyze the specified conversation record

        Args:
            conversation_index: Conversation index
            question: Optional analysis question
            session_id: Optional, session ID

        Returns:
            Analysis result dictionary
        """
        if isinstance(self.active_model, OllamaLanguageModel):
            filepath = self.active_model.get_conversation_by_index(conversation_index)
            if not filepath:
                return {
                    "status": "error",
                    "message": f"Conversation record {conversation_index} not found",
                    "analysis": "",
                    "session_id": session_id
                }

            analysis = self.active_model.analyze_conversation_content(filepath, question)

            return {
                "status": "success",
                "message": "Conversation analysis successful",
                "analysis": analysis,
                "conversation_index": conversation_index,
                "filepath": filepath,
                "session_id": session_id
            }
        else:
            return {
                "status": "error",
                "message": "Current model does not support conversation analysis",
                "analysis": "",
                "session_id": session_id
            }

    def switch_provider(self, provider: str) -> Dict[str, Any]:
        """
        Switch model provider

        Args:
            provider: Provider name (ollama, openai, claude)

        Returns:
            Switch result dictionary
        """
        if provider in self.models:
            self.active_model = self.models[provider]
            self.config.provider = LLMProvider(provider)
            return {
                "status": "success",
                "message": f"Switched to {provider} provider",
                "provider": provider
            }
        else:
            return {
                "status": "error",
                "message": f"Unsupported provider: {provider}",
                "provider": provider
            }

    def get_active_sessions(self) -> List[Dict[str, Any]]:
        """
        Get list of active sessions

        Returns:
            List of session information
        """
        sessions = []
        for session_id, session_data in self.sessions.items():
            sessions.append({
                "session_id": session_id,
                "created_at": session_data["created_at"],
                "last_active": session_data["last_active"],
                "history_count": len(session_data["history"]) // 2,
                "language": session_data["language"],
                "is_active": session_id == self.active_session_id
            })

        # Sort by last active time
        sessions.sort(key=lambda x: x["last_active"], reverse=True)
        return sessions

    def cleanup_session(self, session_id: str) -> bool:
        """
        Clean up specified session

        Args:
            session_id: Session ID

        Returns:
            Whether cleanup succeeded
        """
        if session_id in self.sessions:
            del self.sessions[session_id]

            # If cleaning up the active session, reset active session
            if session_id == self.active_session_id:
                self.active_session_id = None
                if self.sessions:
                    self.active_session_id = list(self.sessions.keys())[0]

            logger.info(f"Cleaned up session: {session_id}")
            return True

        return False

    def get_info(self) -> Dict[str, Any]:
        """Get module information"""
        info = self.metadata.copy()
        info["config"] = asdict(self.config)
        info["config"]["mode"] = self.config.mode.value
        info["config"]["provider"] = self.config.provider.value

        # Add model status information
        info["models_initialized"] = list(self.models.keys())
        info["active_model"] = self.config.provider.value if self.active_model else None
        info["active_session_id"] = self.active_session_id
        info["total_sessions"] = len(self.sessions)

        # Add active session information
        active_sessions = self.get_active_sessions()
        info["active_sessions"] = active_sessions[:5]  # Show only first 5

        if isinstance(self.active_model, OllamaLanguageModel):
            model_info = self.active_model.get_conversation_info()
            info["model_status"] = "active"
            info["current_conversation"] = {
                "file": model_info["conversation_file"],
                "history_count": model_info["history_count"],
                "language": model_info["current_language"]
            }
            info["total_conversations"] = model_info["total_conversations"]
        else:
            info["model_status"] = "active" if self.active_model else "inactive"

        return info

    def update_config(self, new_config: Dict[str, Any]):
        """Update configuration"""
        for key, value in new_config.items():
            if hasattr(self.config, key):
                # Handle enum types
                if key == "mode" and isinstance(value, str):
                    value = ModuleMode(value)
                elif key == "provider" and isinstance(value, str):
                    value = LLMProvider(value)
                setattr(self.config, key, value)

        # Reinitialize models
        self._initialize_models()
        logger.info("Module configuration updated")

    def cleanup(self):
        """Clean up resources"""
        self.executor.shutdown(wait=True)
        logger.info("Language model module resources cleaned up")


# Factory functions
def create_language_model_module(config: Optional[Dict[str, Any]] = None) -> LanguageModelModule:
    """Create large language model module"""
    return LanguageModelModule(config)


def create_ollama_model(model_name: str = "gemma3:4b",
                       base_url: str = "http://localhost:11434") -> OllamaLanguageModel:
    """Create Ollama language model instance"""
    return OllamaLanguageModel(model_name=model_name, base_url=base_url)


def create_openai_model(api_key: str,
                       model: str = "gpt-3.5-turbo",
                       base_url: str = "https://api.openai.com/v1") -> OpenAILanguageModel:
    """Create OpenAI language model instance"""
    return OpenAILanguageModel(api_key=api_key, model=model, base_url=base_url)


# Test main function
def main():
    """Test large language model module"""
    print("=" * 60)
    print("Large Language Model Module Test (Modular Version)")
    print("=" * 60)

    # Check dependencies
    print("Dependency check:")
    print("-" * 30)

    dependencies = [
        ("requests", "✓ Installed" if HAS_REQUESTS else "✗ Not installed (required)"),
    ]

    for dep, status in dependencies:
        print(f"{dep:20} {status}")

    if not HAS_REQUESTS:
        print("\nPlease install requests: pip install requests")
        return

    # Create module
    print("\n1. Creating language model module...")
    try:
        config = {
            "mode": "auto",
            "provider": "ollama",
            "ollama_model_name": "gemma3:4b",
            "ollama_base_url": "http://localhost:11434",
            "max_response_length": 1000,
            "temperature": 0.7,
            "logs_dir": str(CONVERSATION_LOGS_DIR)
        }

        module = create_language_model_module(config)

        # Display module information
        info = module.get_info()
        print(f"Module name: {info['module_name']}")
        print(f"Version: {info['version']}")
        print(f"Mode: {info['config']['mode']}")
        print(f"Provider: {info['config']['provider']}")
        print(f"Model status: {info.get('model_status', 'unknown')}")
        print(f"Initialized models: {', '.join(info['models_initialized'])}")

        # Test normal conversation
        print("\n2. Testing normal conversation...")
        test_inputs = [
            "Hello, introduce yourself",
            "What is artificial intelligence?",
            "用英文回答：What is machine learning?"
        ]

        for i, text in enumerate(test_inputs, 1):
            print(f"\nTest {i}: {text[:30]}...")
            result = module.process({"text": text})

            print(f"  Status: {result.status}")
            print(f"  Data type: {result.data_type}")
            print(f"  Session ID: {result.session_id}")
            print(f"  Language: {result.metadata.get('language', 'unknown')}")
            print(f"  Processing time: {result.processing_time:.3f}s")

            if result.status == 'success':
                print(f"  Response: {result.data[:100]}...")
            else:
                print(f"  Error: {result.error_message}")

        # Test command functionality
        print("\n3. Testing command functionality...")

        # Get history
        print("\nTesting get history command:")
        if module.active_session_id:
            result = module.process({
                "command": "get_history",
                "session_id": module.active_session_id
            })
            print(f"  Status: {result.status}")
            print(f"  History count: {result.data.get('count', 0)}")

        # Get info
        print("\nTesting get info command:")
        result = module.process({"command": "get_info"})
        print(f"  Status: {result.status}")
        if result.status == 'success':
            info_data = result.data
            print(f"  Active sessions count: {info_data.get('total_sessions', 0)}")
            print(f"  Active model: {info_data.get('active_model', 'none')}")

        # Test multi-session
        print("\n4. Testing multi-session management...")

        # Create new sessions
        session1_result = module.process({"text": "I am the first session", "session_id": "test_session_1"})
        session2_result = module.process({"text": "I am the second session", "session_id": "test_session_2"})

        print(f"  Session 1 ID: {session1_result.session_id}")
        print(f"  Session 2 ID: {session2_result.session_id}")

        # Get active sessions list
        active_sessions = module.get_active_sessions()
        print(f"  Active sessions count: {len(active_sessions)}")

        # Test asynchronous processing
        print("\n5. Testing asynchronous processing...")
        import asyncio

        async def test_async():
            future = module.process_async({"text": "Async test message"})
            result = await future
            print(f"  Async status: {result.status}")
            print(f"  Async response: {result.data[:50]}...")

        asyncio.run(test_async())

        # Test cleanup functionality
        print("\n6. Testing session cleanup...")
        if active_sessions:
            session_to_clean = active_sessions[0]["session_id"]
            cleaned = module.cleanup_session(session_to_clean)
            print(f"  Clean up session {session_to_clean}: {'Success' if cleaned else 'Failed'}")

        # Display final information
        print("\n7. Final module state:")
        final_info = module.get_info()
        print(f"  Total sessions: {final_info['total_sessions']}")
        print(f"  Active model: {final_info['active_model']}")
        print(f"  Model status: {final_info['model_status']}")

        # Clean up module
        module.cleanup()

    except Exception as e:
        print(f"Module test failed: {e}")
        import traceback
        traceback.print_exc()

    print("\nTest completed!")
    print("=" * 60)


if __name__ == "__main__":
    # Import time module
    import time

    # Run test
    main()