from pathlib import Path
from rag.factory import rag_factory
from tools.registry import registered_tool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INGEST_ROOT = PROJECT_ROOT / "data"


@registered_tool
def rag_query(query:str):
    """ 仅执行向量库检索，返回拼接后的参考文档文本，不直接生成回答 """
    return rag_factory.query(query)



@registered_tool
def rag_stores(path:str):
    """ 文档入库工具，仅允许 data 目录内文档入库，参数传 data """
    requested = (PROJECT_ROOT / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()

    if requested != INGEST_ROOT and not requested.is_relative_to(INGEST_ROOT):
        return "[ERROR] 入库路径必须在 data 目录内"
    if not requested.is_dir():
        return f"[ERROR] 入库目录不存在：{requested}"
    rag_factory.index_directory(dir_path=str(requested))
    return "文档入库成功"

if __name__ == '__main__':
    path = "./data"
    res  = rag_stores(path)
    print(res)