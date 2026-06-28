from model_client import (
    route_request,
    chat_with_deepseek_stream,
    _call_local_model_stream,
)
from session import SessionManager
from tools import call_local_tools, load_memories_text

LOCAL_CHAT_SYSTEM_PROMPT = """你是PAW，一个友好的AI助手。请自然地回答用户的问题，保持简洁有帮助。"""


def main():
    print("=" * 50)
    print("PAW - Powerful AI Widget")
    print("输入 'exit' 或 'quit' 退出，输入 'reset' 重置会话")
    print("=" * 50)

    session = SessionManager()

    while True:
        try:
            user_input = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("再见！")
            break

        if user_input.lower() == "reset":
            session.reset()
            print("[会话已重置]")
            continue

        try:
            route_result = route_request(user_input)
            need_web = route_result["need_web"]
            local_tools = route_result["local_tools"]

            tool_outputs = ""
            if local_tools:
                tool_results = call_local_tools(local_tools, user_input)
                tool_parts = []
                for name, result in tool_results.items():
                    tool_parts.append(f"[{name}]: {result}")
                tool_outputs = "\n".join(tool_parts)

            if need_web:
                print("\nPAW [联网]: ", end="", flush=True)
                session.add_user_message(user_input)
                messages = session.get_messages_for_request()
                if tool_outputs:
                    messages.append({
                        "role": "system",
                        "content": f"本地工具调用结果：\n{tool_outputs}"
                    })

                def on_token(token: str):
                    print(token, end="", flush=True)

                reply = chat_with_deepseek_stream(messages, on_token=on_token)
                print()
                session.add_assistant_message(reply)
                session.start_background_compression()
            else:
                print("\nPAW [本地]: ", end="", flush=True)
                messages_for_local = session.get_messages_for_request()
                system_prompt = LOCAL_CHAT_SYSTEM_PROMPT
                memories = load_memories_text()
                if memories:
                    system_prompt += "\n\n" + memories
                context_parts = []
                recent_messages_text = ""
                for msg in messages_for_local:
                    if msg["role"] == "system":
                        context_parts.append(msg["content"])
                    elif msg["role"] == "user":
                        recent_messages_text += f"用户: {msg['content']}\n"
                    elif msg["role"] == "assistant":
                        recent_messages_text += f"AI: {msg['content']}\n"
                if context_parts:
                    system_prompt += "\n\n" + "\n".join(context_parts)
                if tool_outputs:
                    recent_messages_text += f"\n[工具结果]\n{tool_outputs}\n"
                full_input = recent_messages_text + f"用户: {user_input}\n"

                def on_token(token: str):
                    print(token, end="", flush=True)

                reply = _call_local_model_stream(
                    system_prompt=system_prompt,
                    user_input=full_input,
                    on_token=on_token,
                )
                print()
                session.add_user_message(user_input)
                session.add_assistant_message(reply)

        except Exception as e:
            print(f"\n出错了: {e}")


if __name__ == "__main__":
    main()