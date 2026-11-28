from typing import Annotated
from fastapi import FastAPI,Header,Response,UploadFile,File,HTTPException

from utils.common import agent_handle
from utils.common import queryInfos
from utils.common import loadFiles_check
from utils.common import save_upload
from utils.common import delete_file
from utils.common import clear_all_rag
from utils.config import max_upload_bytes

from utils.session_tools import session_chat

app = FastAPI(title="Test")

#全局知识库加载 D:\\ragFiles\\fileName  @{chromadb_tools.filePath}
@app.get("/testLoadRag")
def testLoadRag(fileName:str):
    chunks = []
    if fileName:
        try:
            chunks = loadFiles_check(fileName)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404,detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=400,detail=str(e))
    return chunks
#上传文档到知识库目录并直接入库
@app.post("/uploadRag")
async def uploadRag(file:UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400,detail="文件内容为空")
    if len(data) > max_upload_bytes:
        raise HTTPException(status_code=413,detail=f"文件超过 {max_upload_bytes // (1024*1024)} MB 上限")
    try:
        fileName = save_upload(file.filename,data)
    except ValueError as e:
        raise HTTPException(status_code=400,detail=str(e))
    chunks = loadFiles_check(fileName)
    return {
        "fileName":fileName,
        "loaded":chunks is not None,
        "chunkCount":len(chunks) if chunks else 0,
        "chunks":chunks
    }
#删除单个文件的知识库内容
@app.delete("/deleteRag")
def deleteRag(fileName:str):
    return {"fileNames":delete_file(fileName)}
#清空知识库
@app.delete("/clearRag")
def clearRag():
    return {"deleted":clear_all_rag()}
#测试对话 - 简单对话
@app.get("/chatTest")
def chatTest(msg:str):
    if msg:
        return agent_handle(msg);
    return {"test":"data Info"+msg}

#测试对话 - sessionId长对话
@app.get("/sessioChatTest")
def sessioChatTest(
    msg:str,
    response:Response,
    session_id:Annotated[str|None,Header(alias="session_id")]=None
):
    if msg:
        resp, sid = session_chat(msg,session_id);
        #把规整后的 sessionId 回传，客户端下一轮带上这个值即可接上同一会话
        response.headers["session_id"] = sid
        return resp;
    return {"test":"data Info"+msg}
if __name__ == "__main__":
    import uvicorn
    #reload 会重启进程，内存中的会话状态会丢；即便有落盘也不再需要它的热重载能力
    uvicorn.run("main:app",host="127.0.0.1",port=8080,reload=False)
