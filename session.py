import threading
from typing import Optional, List, Dict
from model_client import compress_context


class SessionManager:
    def __init__(self):
        self._raw_messages: List[Dict[str, str]] = []
        self._compressed_context: Optional[str] = None
        self._compression_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._compression_version = 0
        self._last_compressed_version = 0

    def add_user_message(self, content: str):
        with self._lock:
            self._raw_messages.append({"role": "user", "content": content})

    def add_assistant_message(self, content: str):
        with self._lock:
            self._raw_messages.append({"role": "assistant", "content": content})

    def get_messages_for_request(self) -> List[Dict[str, str]]:
        with self._lock:
            messages = []
            if self._compressed_context:
                messages.append({
                    "role": "system",
                    "content": f"之前对话的摘要：\n{self._compressed_context}"
                })
            for msg in self._raw_messages:
                messages.append(msg.copy())
            return messages

    def _messages_to_text(self, messages: List[Dict[str, str]]) -> str:
        text = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                text += f"[历史摘要] {content}\n\n"
            elif role == "user":
                text += f"用户: {content}\n\n"
            elif role == "assistant":
                text += f"AI: {content}\n\n"
        return text

    def _do_compress(self, conversation_text: str, version: int):
        try:
            compressed = compress_context(conversation_text)
            with self._lock:
                if version > self._last_compressed_version:
                    self._compressed_context = compressed
                    self._last_compressed_version = version
                    cutoff = len(self._raw_messages)
                    self._raw_messages = self._raw_messages[max(0, cutoff - 2):]
        except Exception as e:
            print(f"\n[压缩失败: {e}]")

    def start_background_compression(self):
        with self._lock:
            messages_to_compress = []
            if self._compressed_context:
                messages_to_compress.append({
                    "role": "system",
                    "content": f"之前对话的摘要：\n{self._compressed_context}"
                })
            messages_to_compress.extend(self._raw_messages.copy())
            conversation_text = self._messages_to_text(messages_to_compress)
            self._compression_version += 1
            current_version = self._compression_version
        thread = threading.Thread(
            target=self._do_compress,
            args=(conversation_text, current_version),
            daemon=True
        )
        thread.start()
        self._compression_thread = thread

    def reset(self):
        with self._lock:
            self._raw_messages = []
            self._compressed_context = None
            self._compression_version = 0
            self._last_compressed_version = 0
