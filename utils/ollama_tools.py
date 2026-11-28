import ollama
from utils.function_tools import tools
from utils.config import chat_model, embed_model

#单条doc文本 进行 向量转换
def embed_texts(msg):
    resp = ollama.embed(
        model=embed_model,
        input=msg
    )
    return resp.embeddings[0]
#使用 ollama的文档转换向量 - 批量（一次请求转完，不再逐条往返）
def ollama_embed(texts):
    if not texts:
        return []
    if isinstance(texts, str):
        texts = [texts]
    resp = ollama.embed(
        model=embed_model,
        input=list(texts)
    )
    return list(resp.embeddings)
#模型交互
def model_chat(messages):
    resp = ollama.chat(
        model=chat_model,
        messages=messages,
        tools=tools,
        options={
           "num_ctx":4096,
           "num_gpu":24
        }
    )
    return resp;
