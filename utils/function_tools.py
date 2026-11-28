import os

from utils.config import rag_file_path, max_read_bytes

tool_desc = {
    "read_file":f"读取本地文本文件，仅允许读取 {rag_file_path} 目录下的文件"
}
#模型工具方法描述
tools = [
    {
        "type": "function",
        "function":{
            "name":"read_file",
            "description":tool_desc["read_file"],
            "parameters":{
                "type":"object",
                "properties": {
                    "path":{
                        "type":"string",
                        "description":"需要读取文本文件的绝对路径"
                    }
                },
                "required":["path"]
            }
        }
    }
]

#允许读取的根目录 - 统一成真实路径再比对
allowed_root = os.path.realpath(rag_file_path)

#判断路径是否落在白名单目录内
def is_allowed_path(real_path):
    try:
        return os.path.commonpath([real_path, allowed_root]) == allowed_root
    except ValueError:
        #不同盘符时 commonpath 会抛 ValueError
        return False
#读取文本文件 - 提供给模型使用，失败统一返回文字说明而不是抛异常
def read_file(params):
    try:
        path = params.get("path") if isinstance(params, dict) else None
        if not path:
            return "读取失败：缺少 path 参数"
        real_path = os.path.realpath(path)
        if not is_allowed_path(real_path):
            return f"读取被拒绝：只能读取 {allowed_root} 目录下的文件"
        if not os.path.isfile(real_path):
            return f"读取失败：文件不存在 {path}"
        if os.path.getsize(real_path) > max_read_bytes:
            return f"读取失败：文件超过 {max_read_bytes // 1024} KB 上限"
        with open(real_path,"r",encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        return "读取失败：文件不是 UTF-8 编码的文本"
    except OSError as e:
        return f"读取失败：{e}"
    except Exception as e:
        return f"读取失败：{e}"
#模型可调用方法字典
tool_map={
    "read_file":read_file
}
