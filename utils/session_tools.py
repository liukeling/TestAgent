#根据sessionId 存储 会话上下文，并把上下文作为临时知识库，进行调用模型对话 - 长记忆
import json
import os
import re
import hashlib
import threading
from uuid import uuid4

from utils.chromadb_tools import client
from utils.common import tool_loop_chat
from utils.common import msg_default_rag
from utils.common import retrieve
from utils.ollama_tools import model_chat
from utils.ollama_tools import ollama_embed
from utils.config import min_session_similarity

#对话阈值 - 用户发送消息数量 - 超过就放入历史库
count_flag = 4
#历史会话集合名前缀
collection_prefix = "session_coll_"
#会话状态落盘位置 - 避免进程重启（含 uvicorn reload）后记忆丢失
state_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "session_store")
state_file = os.path.join(state_dir, "sessions.json")
_state_lock = threading.Lock()

#总会话数量 - key session_id value 用户对话次数
session_counts = {

}
#当前会话上下文 - 不包括历史的 、 包括工具调用、系统提示词等
session_messages = {

}

#加载会话状态 - 模块导入时执行一次
def load_state():
    global session_counts, session_messages
    if not os.path.isfile(state_file):
        return
    try:
        with open(state_file,"r",encoding="utf-8") as f:
            data = json.load(f)
        session_counts = data.get("counts") or {}
        session_messages = data.get("messages") or {}
        print(f"已恢复 {len(session_messages)} 个会话状态")
    except Exception as e:
        print(f"会话状态加载失败，按空状态启动：{e}")
#保存会话状态 - 先写临时文件再替换，避免写一半崩了把文件搞坏
def save_state():
    try:
        with _state_lock:
            os.makedirs(state_dir, exist_ok=True)
            tmp_file = state_file + ".tmp"
            with open(tmp_file,"w",encoding="utf-8") as f:
                json.dump(
                    {"counts":session_counts,"messages":session_messages},
                    f,
                    ensure_ascii=False,
                    default=str
                )
            os.replace(tmp_file, state_file)
    except Exception as e:
        print(f"会话状态保存失败：{e}")

#sessionId 规整 - 外部传入的 id 可能为空、含中文空格等非法字符，直接拼集合名会报错或撞库
def normalize_session_id(session_id):
    if session_id is None or str(session_id).strip() == "":
        #没传 sessionId - 直接开新会话，避免所有匿名请求挤进同一个集合
        return uuid4().hex
    raw = str(session_id).strip()
    sid = re.sub(r"[^0-9a-zA-Z._-]", "_", raw)
    sid = re.sub(r"\.{2,}", "_", sid).strip("._-")
    if sid == "":
        return uuid4().hex
    #被替换过字符或超长 - 追加原文哈希，保证不同的 id 不会规整成同一个集合名
    if sid != raw or len(sid) > 32:
        sid = sid[:23] + "_" + hashlib.md5(raw.encode("utf-8")).hexdigest()[:8]
    return sid
#获取当前sessonId 会话次数 并 +1
def getAndIncreament(session_id):
    cur_count = session_counts.get(session_id,0)
    if cur_count is None:
        cur_count = 0
    cur_count = cur_count + 1
    session_counts[session_id] = cur_count
    return cur_count
#sessionId 知识库 collection
def getCollection(sessionId:str):
    return client.get_or_create_collection(name=collection_prefix + normalize_session_id(sessionId))
#历史会话处理 - 返回 去除多余会话后的messages 去除的存入知识库
def add_his_msg(curMessages,cur_count,session_id):
    new_cur_messages = curMessages
    if cur_count > count_flag:
        new_cur_messages = []
        session_coll = getCollection(session_id)
        #去除的数量 - 当前窗口内容数量 减去 阈值
        cur_user_len = 0;
        for h in curMessages:
            role = h.get("role",None)
            is_user = role == "user";
            if is_user:
                cur_user_len = cur_user_len+1;
        his_count = cur_user_len - count_flag
        #转换字符串后的历史消息
        str_msgs = [];
        has_chage = False
        for his_msg in curMessages:
            role = his_msg.get("role",None)
            is_user = role == "user";
            if his_count > 0:
                #历史对话转词条
                msg_str = str(his_msg)
                str_msgs.append(msg_str)
                has_chage = True
                if is_user:
                    his_count = his_count - 1
            else:
                if role != "system":
                    new_cur_messages.append(his_msg);
        if has_chage:
            #一次批量转向量
            embeddings=ollama_embed(str_msgs)
            #id 用 uuid - 自增序号每次从 0 开始，第二次归档必然和上一次重复，触发 DuplicateIDError
            session_coll.add(
                ids=[uuid4().hex for _ in str_msgs],
                documents=str_msgs,
                embeddings=embeddings
            )
    return new_cur_messages;
#组装内容 - 默认知识库、历史对话知识库相关内容（记忆功能）、最近N条对话、当前对话、工具调用对话
def session_chat(msg:str,session_id:str):
    #0.规整 sessionId - 一并返回给调用方，后续轮次沿用它才能接上同一个会话
    sid = normalize_session_id(session_id)

    #2.历史对话知识库
    cur_count = getAndIncreament(sid)
    #当前会话窗口
    curMessages = session_messages.get(sid, [])
    if curMessages is None:
        curMessages = []
    #3.最近N条对话
    new_cur_messages = add_his_msg(curMessages, cur_count,sid)
    print("new_cur_messages========")
    print(new_cur_messages)
    #4.当前对话内容
    messages = []
    docMsg = msg_default_rag(msg);
    if docMsg is not None:
        messages.append(docMsg)
    curMsg = {"role":"user","content":msg}
    #历史会话知识库 - 记忆功能 - 检索N条相关历史消息，按相似度过滤
    session_coll = getCollection(sid)
    his_hits = retrieve(session_coll, msg, 10, min_session_similarity)
    if his_hits:
        his_msg_content = "\n".join(doc for doc, _ in his_hits)
        his_msg_coll = {"role":"system","content":f"""
以下是历史对话知识库检索信息：
{his_msg_content}
"""
        }
        messages.append(his_msg_coll)
    for m in new_cur_messages:
        cur_role = m.get("role",None)
        if cur_role != "system":
            messages.append(m)
    messages.append(curMsg)
    resp = model_chat(messages)
    #5.工具调用对话
    tool_tips = [];
    resp_tool = tool_loop_chat(messages, resp,tool_tips)
    assistant_msg = {
        "role": resp_tool.message.role,
        "content":resp_tool.message.content
    }
    messages.append(assistant_msg)
    session_messages[sid] = messages;
    #落盘 - 重启后还能接上
    save_state()
    print("=============session messages:")
    print(messages)

    return resp_tool, sid

#模块加载时恢复上次的会话状态
load_state()
