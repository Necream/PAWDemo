import os
import json
import subprocess
import requests
from typing import List, Dict, Any, Optional
from bs4 import BeautifulSoup

MEMORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory.json")


# ========== Memory 记忆管理 ==========

def _load_memories() -> dict:
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_memories(data: dict) -> None:
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_memories_text() -> str:
    """返回格式化的记忆文本，用于注入系统提示词"""
    memories = _load_memories()
    if not memories:
        return ""
    lines = ["用户记忆/偏好："]
    for key, value in memories.items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines)


def _save_memory(key: str, value: str) -> str:
    memories = _load_memories()
    memories[key] = value
    _save_memories(memories)
    return f"已保存记忆: {key} = {value}"


def _get_memory(key: str) -> str:
    memories = _load_memories()
    if key in memories:
        return f"{key}: {memories[key]}"
    return f"未找到记忆: {key}"


def _delete_memory(key: str) -> str:
    memories = _load_memories()
    if key in memories:
        del memories[key]
        _save_memories(memories)
        return f"已删除记忆: {key}"
    return f"未找到记忆: {key}"


def _list_memories() -> str:
    memories = _load_memories()
    if not memories:
        return "当前没有任何已保存的记忆。"
    lines = ["已保存的记忆："]
    for key, value in memories.items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines)


# ========== 本地工具（本地模型路由判断后调用） ==========

def call_local_tools(local_tools: List[dict], user_input: str) -> Dict[str, Any]:
    results = {}
    counts: Dict[str, int] = {}
    for item in local_tools:
        if isinstance(item, str):
            name, args = item, {}
        else:
            name = item.get("name", "")
            args = {k: v for k, v in item.items() if k != "name"}
        func = LOCAL_TOOLS.get(name)
        if func:
            try:
                if args:
                    result = func(**args)
                else:
                    result = func(user_input)
                counts[name] = counts.get(name, 0) + 1
                key = f"{name}_{counts[name]}" if counts[name] > 1 else name
                results[key] = result
            except Exception as e:
                results[name] = f"工具调用失败: {e}"
        else:
            results[name] = f"未知工具: {name}"
    return results


def _tool_placeholder(user_input: str) -> str:
    return "【本地工具待实现】"


def _run_command_local(command: Optional[str] = None, user_input: Optional[str] = None) -> str:
    cmd = command or user_input or ""
    return _run_command(command=cmd)


LOCAL_TOOLS = {
    "placeholder": _tool_placeholder,
    "run_command": _run_command_local,
    "save_memory": _save_memory,
    "get_memory": _get_memory,
    "delete_memory": _delete_memory,
    "list_memories": _list_memories,
}


# ========== DeepSeek 联网工具（function calling） ==========

DEEPSEEK_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "搜索互联网获取实时信息。当需要查询最新新闻、天气、股票、事实数据等实时内容时使用此工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词或问题",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "在本地命令行执行命令并返回输出。用于文件操作、代码运行、系统信息查询、目录浏览等。",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "要执行的命令行命令",
                    }
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": "保存一条用户记忆或偏好到本地存储。当用户明确说'记住'、'保存'、'记下'等内容时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "记忆的标题/关键词，如'用户偏好'、'用户名'等",
                    },
                    "value": {
                        "type": "string",
                        "description": "要保存的具体内容",
                    },
                },
                "required": ["key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_memory",
            "description": "获取一条已保存的用户记忆。",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "要获取的记忆标题/关键词",
                    }
                },
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_memory",
            "description": "删除一条已保存的用户记忆。",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "要删除的记忆标题/关键词",
                    }
                },
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_memories",
            "description": "列出所有已保存的用户记忆。",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
]


def execute_deepseek_tool(tool_name: str, tool_args: dict) -> str:
    func = DEEPSEEK_TOOL_HANDLERS.get(tool_name)
    if func:
        try:
            return func(**tool_args)
        except Exception as e:
            return f"工具执行失败: {e}"
    return f"未知工具: {tool_name}"


def _web_search(query: str) -> str:
    url = "https://html.duckduckgo.com/html/"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    try:
        resp = requests.post(url, data={"q": query}, headers=headers, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        results = []
        for item in soup.select(".result"):
            title_el = item.select_one(".result__title a, .result__a")
            snippet_el = item.select_one(".result__snippet")
            title = title_el.get_text(strip=True) if title_el else ""
            snippet = snippet_el.get_text(strip=True) if snippet_el else ""
            if title or snippet:
                results.append(f"{title}\n{snippet}")
        if not results:
            return f"未找到与 '{query}' 相关的结果。"
        return "\n\n".join(results[:5])
    except Exception as e:
        return f"搜索失败: {e}"


def _run_command(command: str) -> str:
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=30,
            cwd=".",
        )
        output = result.stdout.strip()
        if result.stderr:
            err = result.stderr.strip()
            if err:
                output += f"\n[stderr]\n{err}"
        return output if output else "(无输出)"
    except subprocess.TimeoutExpired:
        return "命令执行超时（30秒）"
    except Exception as e:
        return f"命令执行失败: {e}"


DEEPSEEK_TOOL_HANDLERS = {
    "web_search": _web_search,
    "run_command": _run_command,
    "save_memory": _save_memory,
    "get_memory": _get_memory,
    "delete_memory": _delete_memory,
    "list_memories": _list_memories,
}