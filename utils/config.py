#集中配置 - 各工具模块共用，避免循环引用

#模型名称 - 统一在这里改
chat_model = "qwen_instruct:latest"
embed_model = "nomic-embed-text"

#知识库文档目录 - 同时也是 read_file 工具允许访问的根目录
rag_file_path = "D:\\ragFiles\\"

#检索相似度阈值 - 低于该余弦相似度的结果不再塞进提示词
min_similarity = 0.35
#历史会话记忆的阈值 - 会话内容更松散，放宽一些
min_session_similarity = 0.25

#工具调用最大轮次 - 防止模型反复调用工具导致死循环
max_tool_rounds = 5

#单个文件读取上限 - 防止把超大文件整个塞进上下文
max_read_bytes = 200 * 1024
#上传文件大小上限
max_upload_bytes = 5 * 1024 * 1024
