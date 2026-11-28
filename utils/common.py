import os
import math

from utils.ollama_tools import ollama_embed
from utils.ollama_tools import model_chat

from utils.chromadb_tools import filePath
from utils.chromadb_tools import collection
from utils.chromadb_tools import splitter
from utils.chromadb_tools import load_info
from utils.chromadb_tools import save_info

from utils.function_tools import tool_map
from utils.function_tools import tool_desc

from utils.config import min_similarity
from utils.config import max_tool_rounds

#余弦相似度 - 自己算，不依赖集合的 distance 度量（不同集合可能是 l2 或 cosine）
def cosine_similarity(vec_a, vec_b):
    if vec_a is None or vec_b is None:
        return 0.0
    dot = 0.0
    sq_a = 0.0
    sq_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        sq_a += a * a
        sq_b += b * b
    if sq_a == 0 or sq_b == 0:
        return 0.0
    return dot / (math.sqrt(sq_a) * math.sqrt(sq_b))
#通用检索 - 按余弦相似度过滤，低于阈值的直接丢弃，避免硬塞无关内容
def retrieve(coll, msg:str, n_results:int=3, min_sim:float=min_similarity):
    try:
        total = coll.count()
    except Exception as e:
        print(f"retrieve 读取集合失败：{e}")
        return []
    if total <= 0:
        return []
    q_ver = ollama_embed([msg])
    if not q_ver:
        return []
    res = coll.query(
        query_embeddings=q_ver,
        n_results=min(n_results, total),
        include=["documents","embeddings"]
    )
    docs = (res.get("documents") or [[]])[0]
    embs = (res.get("embeddings") or [[]])[0]
    hits = []
    for doc, emb in zip(docs, embs):
        if not doc:
            continue
        score = float(cosine_similarity(q_ver[0], emb))
        if score >= min_sim:
            hits.append((doc, round(score,3)))
    hits.sort(key=lambda item: item[1], reverse=True)
    return hits
#向量库查询 - 返回 [(文档, 相似度)]
def queryInfos(msg:str, n_results:int=3):
    return retrieve(collection, msg, n_results)
#把 pydantic / 对象转成可 json 序列化的 dict
def to_dict(obj):
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj
    for name in ("model_dump","dict"):
        method = getattr(obj, name, None)
        if callable(method):
            try:
                return method()
            except Exception:
                pass
    func = getattr(obj, "function", None)
    return {
        "name": getattr(func, "name", None),
        "arguments": getattr(func, "arguments", None)
    }
#解析callTool 参数：resp 模型返回数据，解析他是否需要调用tool; toolMsgs函数词条
def handle_tools(resp, toolMsgs):
    handleInfo = {
        "hasFun": False,
        "function_results":[]
    }
    if resp is not None:
        calls = resp.message.tool_calls;
        if(calls is not None and len(calls) > 0):
            handleInfo["hasFun"] = True
            for call in calls:
                func_name = call.function.name
                func_args = call.function.arguments
                func_method = tool_map.get(func_name)
                #未知工具或工具内部异常 - 都回一段说明给模型，不打断整条链路
                if func_method is None:
                    func_result = f"调用失败：不存在名为 {func_name} 的工具"
                else:
                    try:
                        func_result = func_method(func_args)
                    except Exception as e:
                        func_result = f"调用失败：{e}"
                tool_msg = {
                    "function":{
                        "name":func_name,
                        "result":func_result
                    }
                }
                handleInfo["function_results"].append(tool_msg)
                #函数调用提示词
                if toolMsgs is not None:
                    func_tip = f"方法：{func_name} 描述：{tool_desc.get(func_name,'')} 参数：{func_args} 调用结果：{func_result}"
                    toolMsgs.append(func_tip)
    return handleInfo
#默认rag知识库加载 - 没有命中则返回 None，不拼空的系统提示词
def msg_default_rag(msg:str):
    hits = retrieve(collection, msg)
    if not hits:
        return None
    context = "\n".join(doc for doc, _ in hits)
    docMsg = {"role":"system","content":f"""
    以下是知识库检索到的相关文档信息：
    {context}
    """}
    return docMsg
#循环检测是否需要工具调用 - 入参：messages - 会话内容  resp 模型当前返回内容  
#返回：轮询工具调用后的结果；轮询内容会话放置在messages里,工具返回的数据词条加入toolMsgs
def tool_loop_chat(messages,resp,toolMsgs):
    resp_tmp = resp;
    tools_info = handle_tools(resp_tmp,toolMsgs)
    rounds = 0
    while tools_info["hasFun"]:
        #超过最大轮次 - 直接收尾，防止模型反复要工具的死循环
        if rounds >= max_tool_rounds:
            print(f"工具调用达到上限 {max_tool_rounds} 轮，强制结束")
            break
        rounds = rounds + 1
        #有工具调用 -组装tool工具返回结果
        tool_results = tools_info["function_results"]
        content = "\n".join(
            f"方法：{item['function']['name']} 结果：{item['function']['result']}"
            for item in tool_results
        )
        tool_msg = {
            "role":"tool",
            "content":content
        }
        #模型请求工具调用的对话信息 - 转成普通 dict，便于持久化与复用
        assistant_dict = {
            "role": resp_tmp.message.role,
            "content":resp_tmp.message.content,
            "tool_calls":[to_dict(call) for call in resp_tmp.message.tool_calls],
        }
        messages.append(assistant_dict)
        messages.append(tool_msg)
        resp_tmp = model_chat(messages);
        tools_info = handle_tools(resp_tmp,toolMsgs)
    return resp_tmp;
#简单模型问答 - 知识库&工具使用
def agent_handle(msg:str):
    messages = []
    #知识库提示内容 - 没命中则不拼
    docMsg = msg_default_rag(msg);
    if docMsg is not None:
        messages.append(docMsg)
    #当前对话内容
    curMsg = {"role":"user","content":msg}
    messages.append(curMsg)
    resp = model_chat(messages)
    return tool_loop_chat(messages, resp,None)

#加载 路径下的文档存入 向量库
def loadFiles(fileName:str):
    full_file_path = os.path.join(filePath, fileName);
    if not os.path.isfile(full_file_path):
        raise FileNotFoundError(f"文件不存在：{full_file_path}")
    with open(full_file_path,"r",encoding="utf-8") as f:
        full_text =f.read();
    chunks = [c for c in splitter.split_text(full_text) if c.strip()]
    if not chunks:
        return []
    embeddings=ollama_embed(chunks)
    #upsert - 重复加载同一文件时覆盖而不是报 id 冲突
    collection.upsert(
        ids=[f"{fileName}_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[{"source":fileName} for _ in chunks]
    )
    return chunks
#加载文档 - 读取配置判断是否加载过
def loadFiles_check(fileName:str):
    #读取配置 - 是否加载过，加载过不再处理
    localPropeties = load_info();
    print(localPropeties)
    fileNames = localPropeties.get("fileNames",None)
    has = False;
    curLen = 0
    if fileNames is not None:
        curLen = len(fileNames);
        for n in fileNames:
            has = (has or n==fileName)
    if has:
        print("=====skip...")
        return None;
    chunks = loadFiles(fileName);
    if curLen == 0:
        fileNames = []
        localPropeties["fileNames"]= fileNames
    if fileName not in fileNames:
        fileNames.append(fileName);
    #保存配置 - 记录当前rag加载了哪些内容
    save_info(localPropeties)
    return chunks
#保存上传的文件到知识库目录 - 只取文件名，去掉路径部分
def save_upload(fileName:str, data:bytes):
    if not fileName:
        raise ValueError("缺少文件名")
    safe_name = os.path.basename(fileName.replace("\\","/"))
    if safe_name in ("", ".", ".."):
        raise ValueError("文件名不合法")
    if not safe_name.lower().endswith((".txt",".md",".markdown",".csv",".log")):
        raise ValueError("仅支持 txt / md / csv / log 文本文件")
    os.makedirs(filePath, exist_ok=True)
    full_file_path = os.path.join(filePath, safe_name)
    with open(full_file_path,"wb") as f:
        f.write(data)
    return safe_name
#删除单个文件的知识库内容
def delete_file(fileName:str):
    collection.delete(where={"source":fileName})
    propeties = load_info()
    fileNames = [n for n in (propeties.get("fileNames") or []) if n != fileName]
    propeties["fileNames"] = fileNames
    save_info(propeties)
    return fileNames
#清空知识库 - 删除所有词条并重置加载记录
def clear_all_rag():
    ids = collection.get()["ids"]
    if ids:
        collection.delete(ids=ids)
    save_info({"fileNames":[]})
    return len(ids)
