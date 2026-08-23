from pathlib import Path
from typing import Optional, List, Any
from langchain_chroma import Chroma

from llm.factory import llm_factory
from rag.factory import register_vectorstore
from rag.model import VectorStoreProvider, VectorStoreConfig
import logging

logger = logging.getLogger(__name__)

@register_vectorstore("chroma",lambda: VectorStoreConfig())
class ChromaStore(VectorStoreProvider):
    """
    Chroma 向量存储，对齐顶层抽象接口规范
    """
    def __init__(self, config: VectorStoreConfig) -> None:
        # 初始化
        # 1.默认配置用定义好的配置数据类,或者自行传参,但是传参需要满足数据类要求
        self._config = config or VectorStoreConfig()
        # 优先级：临时覆盖参数 > 全局默认嵌入模型
        if self._config.embedding_override is not None:
            self._embedding = self._config.embedding_override
        else:
            self._embedding = self._config.embedding_model
        self.k = self._config.search_top_k

        # 3. 初始化持久化路径, 先判断持久化路径是否为空 或者 not取反 去首尾空格后是否没有有效内容, 满足一个就报错
        if self._config.persist_path is None  or not self._config.persist_path.strip():
            # 两层判断：空路径 → 再区分当前使用的嵌入模型
            if self._embedding == VectorStoreConfig.embedding_model:
                # 默认云端模型，分配云端Chroma目录
                self._config.persist_path = "./db/cloud_chroma_db"
            else:
                # 自定义本地模型，分配本地Chroma目录
                self._config.persist_path = "./db/local_chroma_db"
            # raise ValueError("请设置持久化路径")

        self.persist_path = Path(self._config.persist_path)
        # 4. 初始化向量存储, 先设置为空, 后面会根据需要初始化, 懒加载
        self._store: Optional[Chroma] = None

        # 判断持久化路径及判断这个文件夹是否存在,存在则进去
        if self.persist_path and self.persist_path.exists():
            try:
                # 路径和文件夹都存在, 创建向量存储
                self._store = Chroma(
                    persist_directory=str(self.persist_path),
                    embedding_function=llm_factory.get_client(self._embedding),
                )
                logging.info(f"从{self.persist_path} 载 Chroma 向量库")
                return
            except Exception as e:
                logging.error(f"加载失败，将创建全新Chroma库: {e}")

        # 本地没有创建过则创建向量库
        self._store = Chroma(

            persist_directory = str(self.persist_path),
            embedding_function=llm_factory.get_client(self._embedding),
        )
        logger.info(f"创建新 Chroma 向量库: {self.persist_path}")

    def add_texts(self, texts: list[str], metadatas: Optional[list[dict]] = None,
                  ids: Optional[List[str]] = None) -> None:
        """
        添加文本到向量库，ids仅透传上层唯一标识，本层不计算MD5
        texts: 文本传参
        metadatas = 元数据 默认为空
        ids = 标识 默认为空
        """
        # 判断文本是否为空
        if not texts:
            logger.warning(f"传入文本共{len(texts)}条，无数据，放弃入库，请检查上游分片输出")
            return
        # 判断元数据是否为空
        if metadatas is None:
            # len获取文本个数, 通过range()组合成个数元组(0,1,2...), 然后遍历一次得到一个{} ,_代表做循环计数,
            metadatas = [{} for _ in range(len(texts))]

        texts_list = []
        metadatas_list = []
        # 通过zip函数将文本和元数据按下标循序进行匹配,格式为元组("t", {"mk": "mv"}), 再遍历元组
        for t, m in zip(texts, metadatas):
            # 去除文本首尾空格
            clean_text = t.strip()
            # 判断文本是否为空
            if clean_text:
                # 不为空就添加进列表
                texts_list.append(clean_text)
                metadatas_list.append(m)
        # 判断列表是否为空,为空直接返回
        if not texts_list:
            logger.warning(f"原始传入{len(texts)}条文本，清洗后无有效内容，放弃入库，请检查文档是否全为空字符")
            return
        # 添加文本,对应的元数据及id存到保存向量库
        self._store.add_texts(
            texts=texts_list,
            metadatas=metadatas_list,
            ids=ids
        )

        logger.info(f"向量库添加 {len(texts_list)} 条数据")

    def similarity_search(self, query: str, k: int = None) -> list[dict[str, Any]]:
        """
        相似度搜索，返回结构和原FAISS完全对齐，上层不用改代码
        query: 提问内容
        k: 检索条数, 默认4条
        """
        # 判断k是否为空, 为空则使用默认值
        use_k = k if k is not None else self.k
        # 通过similarity_search方法检索
        docs = self._store.similarity_search(query, k=use_k)
        res = []
        for doc in docs:
            # 判断获取的元数据 .get获取"_tmp" 能拿到就返回对应值, 没拿到就None, not取反, 没有进入
            if not doc.metadata.get("_tmp"):
                # 把文本内容,即对应元数据添加进列表
                res.append({"content": doc.page_content, "metadata": doc.metadata})
        return  res

    def save(self, path: Optional[str] = None) -> None:
        """
        保存索引到磁盘
        Chroma向量库开启持久化目录之后会自动落盘，无需手动执行保存操作。
        """
        pass

    def delete_texts(self, ids: List[str]) -> int:
        """根据ID批量删除向量"""
        # 判断ID是否为空, 为空则返回0
        if  not ids:
            return 0
        # 根据id删除向量库对应内容
        self._store.delete(ids=ids)
        logger.info(f"根据ID删除 {len(ids)} 条数据")
        return len(ids)

    # 装饰器作用, 方法变成属性，即通过对象.属性的方式调用方法
    @property
    def store(self) -> Chroma:
        """直接暴露原生 Chroma 对象"""
        return self._store

    def load(self, path: str) -> None:
        """
        切换加载指定路径的存量向量库，运行中动态切换数据源(分别做有2个已存在的向量库数据)
        执行完毕需要使用别的库, 需要手动切库
        """
        new_path = Path(path)
        # 路径存在性校验, 不存在则报错
        if not new_path.exists():
            logger.error(f"向量库路径不存在：{path}")
            return

        # 重新实例化，覆盖原有向量库实例，完成数据源切换
        self._store = Chroma(
            persist_directory=str(new_path),
            embedding_function=llm_factory.get_client(self._embedding),
        )
        logger.info(f"临时加载向量库:{path}")

if __name__ == "__main__":
    # 创建向量库实例
    chroma_store = ChromaStore(VectorStoreConfig())
    # 添加文本
    chroma_store.add_texts(["hello world", "hello rag"])

