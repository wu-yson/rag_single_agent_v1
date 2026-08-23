from pathlib import Path
from typing import Optional, List, Any

from langchain_community.vectorstores import FAISS

from llm.factory import llm_factory
from rag.factory import register_vectorstore
from rag.model import VectorStoreProvider, VectorStoreConfig
import logging

logger = logging.getLogger(__name__)

@register_vectorstore("faiss",lambda: VectorStoreConfig())
class FAISSStore(VectorStoreProvider):
    """
    FAISS 向量存储后端，对齐顶层抽象接口规范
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
            # 判断满足就进入手动设置路径, 上线的话,就删掉这个 打开下面报错注释
            self._config.persist_path = "./db/cloud_faiss_db"
            # raise ValueError("请设置持久化路径")

        self.persist_path = Path(self._config.persist_path)
        # 4. 初始化向量存储, 先设置为空, 后面会根据需要初始化, 懒加载
        self._store: Optional[FAISS] = None

        # 判断持久化路径及判断这个文件夹是否存在,存在则进去
        if self.persist_path and self.persist_path.exists():
            try:
                # 路径和文件夹都存在, 创建向量存储, .load_local()从本地磁盘加载之前保存过的FAISS索引, 恢复成可用的向量库对象
                self._store = FAISS.load_local(
                    folder_path=str(self.persist_path),  # 持久化路径
                    embeddings=llm_factory.get_client(self._embedding),   # 嵌入模型
                    allow_dangerous_deserialization=True,  # 安全配置参数
                )
                logging.info(f"从{self.persist_path} 载 FAISS 向量库")
                return
            except Exception as e:
                logging.error(f"加载失败，将创建全新FAISS库: {e}")


        # 本地没有创建过则创建向量库
        # FAISS.from_texts()作用 根据传入的文本生成向量新索引
        self._store = FAISS.from_texts(
            texts=["__init_placeholder__"],  # 创建一个占位符, 用来初始化向量库, 避免向量库报错
            embedding=llm_factory.get_client(self._embedding),  # 嵌入模型
            metadatas=[{"_tmp": True}],  # 创建一个元数据, 用来初始化向量库, 避免向量库报错
        )
        # 获取自动生成的真实字符串文档ID，再执行删除
        all_doc_ids = list(self._store.index_to_docstore_id.values())
        if all_doc_ids:
            self._store.delete(all_doc_ids)
        logger.info(f"创建新 FAISS 向量库: {self.persist_path}")

    def add_texts(self, texts: list[str], metadatas: Optional[list[dict]] = None, ids: Optional[List[str]] = None) -> None:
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
            logger.warning(f"原始传入{len(texts_list)}条文本，清洗后无有效内容，放弃入库，请检查文档是否全为空字符")
            return
        # 添加文本,对应的元数据及id存到保存向量库
        self._store.add_texts(
            texts=texts_list,
            metadatas=metadatas_list,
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
        """
        if path is None:
            # 直接拿实例模型 和 配置类默认云端模型对比
            if self._embedding == VectorStoreConfig.embedding_model:
                save_path = self.persist_path
            else:
                # 任何自定义模型统一走本地库
                save_path = "./db/local_faiss_db"
        else:
            save_path = path
        # 保存索引
        self._store.save_local(save_path)
        logger.info(f"保存 FAISS 索引到 {save_path}")


    def delete_texts(self, ids: List[str]) -> int:
        """FAISS 不支持按 ID 删除，抛出明确异常"""
        raise NotImplementedError("FAISS 底层不支持按 ID 删除，请重建索引或使用其他向量库")

    # 装饰器作用, 方法变成属性，即通过对象.属性的方式调用方法
    @property
    def store(self) -> FAISS:
        """直接暴露原生 FAISS 对象"""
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
        self._store = FAISS.load_local(
            folder_path= str(new_path),
            embeddings=self._embedding,
            allow_dangerous_deserialization=True
        )
        logger.info(f"临时加载向量库:{path}")

if __name__ == "__main__":
    # 创建向量库实例
    chroma_store = FAISSStore(VectorStoreConfig())
    # 添加文本
    chroma_store.add_texts(["hello world", "hello rag"])

