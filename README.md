# PAW - Powerful AI Widget

基于本地模型 + 联网模型的命令行 AI 助手。

## 架构

```
用户输入 → 本地模型路由判断 → 调用本地工具 / 联网模型(DeepSeek) → 流式输出
                                  ↓
                             后台压缩上下文
```

- **本地模型**: `mistralai/ministral-3-3b` (LM Studio)
- **联网模型**: `deepseek-v4-flash` (DeepSeek API)
- **路由判断**: 本地模型判断是否需要联网 + 需要哪些本地工具

## 安装

```bash
pip install -r requirements.txt
```

## 配置

1. 启动 LM Studio，加载 `mistralai/ministral-3-3b`，确保 API 运行在 `http://127.0.0.1:1234`
2. 编辑 `config.py` 填入 DeepSeek API Key
3. 运行：

```bash
python main.py
```

## 命令

| 输入 | 功能 |
|------|------|
| 直接输入 | 对话 |
| `reset` | 重置会话 |
| `exit` / `quit` | 退出 |

## 工具

| 工具 | 说明 |
|------|------|
| web_search | DuckDuckGo 搜索 |
| run_command | 执行命令行 |
| save_memory | 保存记忆 |
| get_memory | 获取记忆 |
| delete_memory | 删除记忆 |
| list_memories | 列出所有记忆 |

## 文件说明

| 文件 | 用途 |
|------|------|
| `main.py` | 主程序入口 |
| `model_client.py` | 模型调用（本地/DeepSeek，流式输出） |
| `tools.py` | 工具定义与实现 |
| `config.py` | 配置与提示词 |
| `session.py` | 会话管理（上下文压缩） |
| `memory.json` | 记忆存储文件 |