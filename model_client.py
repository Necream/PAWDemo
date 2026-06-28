import json
import requests
from openai import OpenAI
from typing import Callable, Optional
from config import (
    LOCAL_MODEL_BASE_URL,
    LOCAL_MODEL_NAME,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_API_KEY,
    DEEPSEEK_MODEL_NAME,
    ROUTER_SYSTEM_PROMPT,
    COMPRESSOR_SYSTEM_PROMPT,
)
from tools import DEEPSEEK_TOOLS, execute_deepseek_tool, load_memories_text

deepseek_client = OpenAI(base_url=DEEPSEEK_BASE_URL, api_key=DEEPSEEK_API_KEY)


def _extract_content(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "content" in item:
                    parts.append(_extract_content(item["content"]))
                elif "text" in item:
                    parts.append(_extract_content(item["text"]))
        return "".join(parts).strip()
    if isinstance(content, dict):
        if "content" in content:
            return _extract_content(content["content"])
        if "text" in content:
            return _extract_content(content["text"])
    return str(content).strip()


def _call_local_model(system_prompt: str, user_input: str, temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> str:
    url = f"{LOCAL_MODEL_BASE_URL}/api/v1/chat"
    payload = {
        "model": LOCAL_MODEL_NAME,
        "system_prompt": system_prompt,
        "input": user_input,
    }
    headers = {"Content-Type": "application/json"}
    response = requests.post(url, json=payload, headers=headers, timeout=120)
    response.raise_for_status()
    result = response.json()
    if "choices" in result and len(result["choices"]) > 0:
        choice = result["choices"][0]
        if "message" in choice:
            return _extract_content(choice["message"].get("content", ""))
        if "text" in choice:
            return _extract_content(choice["text"])
    if "output" in result:
        return _extract_content(result["output"])
    if "content" in result:
        return _extract_content(result["content"])
    return str(result)


def _call_local_model_stream(system_prompt: str, user_input: str, on_token: Optional[Callable[[str], None]] = None) -> str:
    url = f"{LOCAL_MODEL_BASE_URL}/api/v1/chat"
    payload = {
        "model": LOCAL_MODEL_NAME,
        "system_prompt": system_prompt,
        "input": user_input,
        "stream": True,
    }
    headers = {"Content-Type": "application/json"}
    response = requests.post(url, json=payload, headers=headers, stream=True, timeout=120)
    response.raise_for_status()
    full_content = ""
    buffer = b""
    for chunk in response.iter_content(chunk_size=1024):
        if not chunk:
            continue
        buffer += chunk
        while b"\n" in buffer:
            line_bytes, buffer = buffer.split(b"\n", 1)
            line = line_bytes.decode("utf-8", errors="replace")
            if not line:
                continue
            if line.startswith("data: "):
                line = line[6:]
            if line == "[DONE]":
                break
            try:
                data = json.loads(line)
                token = None
                if "choices" in data and data["choices"]:
                    delta = data["choices"][0].get("delta", {})
                    token = delta.get("content", "")
                elif "token" in data:
                    token = data["token"]
                elif "content" in data:
                    token = data["content"]
                if token:
                    full_content += token
                    if on_token:
                        on_token(token)
            except json.JSONDecodeError:
                continue
    return full_content


def route_request(user_input: str) -> dict:
    content = _call_local_model(
        system_prompt=ROUTER_SYSTEM_PROMPT,
        user_input=user_input,
        temperature=0.1,
        max_tokens=200,
    )
    try:
        if content.startswith("```"):
            lines = content.split("\n")
            lines = [l for l in lines if not l.startswith("```")]
            content = "\n".join(lines).strip()
        result = json.loads(content)
        raw_tools = result.get("local_tools", []) or []
        local_tools = []
        for item in raw_tools:
            if isinstance(item, str):
                local_tools.append({"name": item})
            elif isinstance(item, dict):
                local_tools.append(item)
        return {
            "need_web": bool(result.get("need_web", False)),
            "local_tools": local_tools,
        }
    except json.JSONDecodeError:
        return {"need_web": True, "local_tools": []}


def chat_with_deepseek_stream(messages: list, on_token: Optional[Callable[[str], None]] = None) -> str:
    current_messages = [m.copy() for m in messages]
    memories = load_memories_text()
    if memories:
        current_messages.insert(0, {"role": "system", "content": memories})
    for i in range(10):
        response = deepseek_client.chat.completions.create(
            model=DEEPSEEK_MODEL_NAME,
            messages=current_messages,
            tools=DEEPSEEK_TOOLS,  # type: ignore[arg-type]
            temperature=0.7,
            stream=False,
        )
        choice = response.choices[0]
        if choice.finish_reason == "tool_calls" and choice.message.tool_calls:
            current_messages.append(choice.message)
            for tc in choice.message.tool_calls:
                if on_token:
                    on_token(f"\n  [调用工具: {tc.function.name}]\n")
                tool_args = json.loads(tc.function.arguments)
                result = execute_deepseek_tool(tool_name=tc.function.name, tool_args=tool_args)
                current_messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })
        else:
            full = ""
            stream = deepseek_client.chat.completions.create(
                model=DEEPSEEK_MODEL_NAME,
                messages=current_messages,
                temperature=0.7,
                stream=True,
            )
            for chunk in stream:
                token = chunk.choices[0].delta.content
                if token:
                    full += token
                    if on_token:
                        on_token(token)
            return full
    return "工具调用超过最大轮次，请重试。"


def chat_with_deepseek(messages: list) -> str:
    return chat_with_deepseek_stream(messages)


def compress_context(conversation_text: str) -> str:
    return _call_local_model(
        system_prompt=COMPRESSOR_SYSTEM_PROMPT,
        user_input=conversation_text,
        temperature=0.3,
        max_tokens=1024,
    )