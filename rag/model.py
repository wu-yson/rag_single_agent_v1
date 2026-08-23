
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from llm.factory import llm_factory


# ======================================================================
# 异常
# ======================================================================


class StoreNotFoundException(Exception):
    """请求的向量存储后端未注册。"""

    def __init__(self, name: str, supported: list[str]) ->  None:
        self.name = name
        self.supported = supported
        # 调用父类的构造函数, 传入异常信息,抛出去, 细分异常精准找到错误
        super().__init__(f"请求的向量存储后端: {name}, 未注册. 已注册的向量存储: {supported}")



class LoaderNotFoundException(Exception):
    """请求的文件类型没有对应的加载器。"""

    # extension为传进来的错误文件后缀, supported为支持的后缀列表
    def __init__(self, extension: str, supported: list[str]):
        self.extension = extension
        self.supported = supported
        # 调用父类的构造函数, 传入异常信息,抛出去, 细分异常精准找到错误
        super().__init__(f"文件扩展名: {extension}, 无对应加载器. 已注册的加载器: {supported}")




# ======================================================================
# 配置数据类
# ======================================================================
@dataclass
class VectorStoreConfig:
    """向量存储配置。"""
    persist_path: Optional[str] = None   # 持久化路径
    embedding_model: Optional[str] = "qwen3.7-text-embedding"   # 嵌入模型
    search_top_k: int = 4   # 搜索相似度检索返回条数
    embedding_override: Optional[str] = None  # 单次实例临时覆盖


@dataclass
class SplitConfig:
    """分割器配置。"""
    chunk_size: int = 500
    chunk_overlap: int = 50

@dataclass
class RAGConfig:
    """rag配置。"""
    vector_store_name = "chroma"
    chat_model: Optional[str] = "qwen3.7-flash"



# ======================================================================
# 文档加载器策略接口
# ======================================================================


class DocumentLoader(ABC):
    """文档加载器策略接口。"""

    SUPPORTED_EXTENSIONS: list[str] = []

    @abstractmethod
    def load(self, file_path: str) -> list[dict]:
        """加载文件，返回 [{"content": ..., "metadata": {"source": ...}}]。"""




# ======================================================================
# 向量存储策略接口
# ======================================================================

class VectorStoreProvider(ABC):
    """向量存储供应商接口。"""
    @abstractmethod
    def add_texts(self, texts: list[str], metadatas: Optional[list[dict]] = None) -> None:
        """添加文本到向量存储。"""

    @abstractmethod
    def similarity_search(self, query: str, k: int = None) -> list[dict]:
        """相似度检索，返回 [{"content": ..., "metadata": ...}]。"""


    def save(self, path: str) -> None:
        """持久化到磁盘。"""

    @abstractmethod
    def load(self, path: str) -> None:
        """从磁盘加载。"""


# ======================================================================
# 文本分割器策略接口
# ======================================================================


class TextSplitter(ABC):
    """文本分割器策略接口。"""
    @abstractmethod
    def split(self, documents: list[dict]) -> list[dict]:
        """分割文档列表，返回 [{"content": ..., "metadata": ...}]。"""


