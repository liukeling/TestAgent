# pythonTest - Agent 基础练手项目

基于 **ollama 本地大模型 + chromadb 向量库 + FastAPI** 的 Agent 练习项目，覆盖三块基础能力：RAG 知识库、工具调用、多轮记忆对话。

## 环境要求

- Python 3.10+
- 本地已安装并启动 Ollama（默认 `http://127.0.0.1:11434`）
- 需要两个模型：

```bash
ollama pull qwen_instruct:latest      # 对话模型
ollama pull nomic-embed-text          # 向量化模型
```

安装依赖：

```bash
pip install -r requirements.txt
```

## 目录结构

| 文件 | 职责 |
|---|---|
| `main.py` | FastAPI 入口，对外接口 |
| `utils/config.py` | 集中配置：模型名、路径、阈值、上限 |
| `utils/ollama_tools.py` | 模型调用与向量化（embedding 支持批量） |
| `utils/chromadb_tools.py` | 向量库连接、文档切分、加载记录读写 |
| `utils/function_tools.py` | 模型可调用的工具（read_file） |
| `utils/common.py` | 检索、提示词组装、工具循环、文档入库/删除 |
| `utils/session_tools.py` | 多轮会话：上下文窗口 + 历史对话转记忆库 |

## 接口

### 1. 加载本地文档入库

```
GET /testLoadRag?fileName=test2.txt
```

读取 `D:\ragFiles\test2.txt`（见 `utils/config.py` 的 `rag_file_path`），切分成词条转向量后写入 `test_base` 集合。
已加载过的同名文件会跳过并返回 `null`。

### 2. 上传文档入库

```
POST /uploadRag     (multipart/form-data, 字段名 file)
```

把文件存到知识库目录并直接入库，支持 `txt / md / csv / log`，默认上限 5 MB。返回文件名、词条数量和词条内容。

### 3. 删除 / 清空知识库

```
DELETE /deleteRag?fileName=test2.txt
DELETE /clearRag
```

`deleteRag` 按文件的 `source` 元数据删除对应词条并更新加载记录；`clearRag` 清空 `test_base` 中所有词条并重置记录。

### 4. 单轮对话

```
GET /chatTest?msg=读取D:\ragFiles\test.txt的内容
```

流程：知识库检索（余弦相似度过滤，无命中则不拼提示词）→ 调模型 → 如需工具则进入工具循环（最多 5 轮）→ 返回模型原始响应。

### 5. 多轮对话（带记忆）

```
GET /sessioChatTest?msg=我叫小明        （header 可选：session_id）
```

- 首次不传 `session_id` 会自动生成一个，并通过 **响应头 `session_id`** 返回，后续请求带上它即可接上同一会话
- 窗口保留最近 4 轮用户消息，更早的对话会转成向量存进该会话专属集合 `session_coll_<sessionId>`，作为长期记忆按相似度检索（阈值 0.25）
- 会话状态落盘到 `session_store/sessions.json`，重启后不会丢

示例：

```bash
curl "http://127.0.0.1:8080/sessioChatTest?msg=我叫小明" -D -
# 响应头里拿到 session_id
curl "http://127.0.0.1:8080/sessioChatTest?msg=我叫什么名字" -H "session_id: xxx"
```

## 关键实现说明

- **工具调用**：`utils/function_tools.py` 注册 `read_file`，只允许读取 `rag_file_path` 目录下的文件（真实路径比对，防目录穿越），单文件上限 200 KB，读失败返回文字说明而不是抛异常
- **检索过滤**：不依赖集合的 distance 度量，自己算余弦相似度并按 `min_similarity`（0.35）过滤，避免无关内容硬塞进提示词
- **会话 id 规整**：空值自动生成；含中文/空格等非法字符会替换并追加原文哈希，保证不同 id 不会落到同一个集合；重复调用结果稳定
- **历史入库 id**：使用 uuid，避免固定自增序号在第二次归档时触发 `DuplicateIDError`

## 运行

```bash
python main.py
# 或
uvicorn main:app --host 127.0.0.1 --port 8080
```

启动后打开 http://127.0.0.1:8080/docs 可直接调试。
