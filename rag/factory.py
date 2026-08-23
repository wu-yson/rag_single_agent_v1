import hashlib,logging
from pathlib import Path
from typing import Optional, Callable, Any

from llm.factory import llm_factory
from rag.model import (DocumentLoader,
                       TextSplitter,
                       VectorStoreProvider,
                       VectorStoreConfig,
                       SplitConfig,
                        RAGConfig,
                        StoreNotFoundException,
                        LoaderNotFoundException,
                       )

logger = logging.getLogger(__name__)

_BATCH_SIZE = 500

class RAGFactory:
    """RAG 抽象工厂，整合向量存储、文档加载、文本分割。"""
    def __init__(self) -> None:

        self._loader_registry: dict[str, type[DocumentLoader]] = {}
        self._splitter_registry: dict[str, type[TextSplitter]] = {}
        self._splitter_configs: dict[str, Callable[[], SplitConfig]] = {}
        self._default_splitter: Optional[str] = None
        self._store_configs: dict[str, Callable[[], VectorStoreConfig]] = {}
        self._store_registry: dict[str, type[VectorStoreProvider]] = {}
        self._store_cache: dict[str, VectorStoreProvider] = {}

    # ── 注册 ────────────────────────────────────────────
    def register_store(
        self,
        name: str,
        store_cls: type[VectorStoreProvider],
        config_fn: Callable[[], VectorStoreConfig]
    ) -> None:
        """注册向量库类与对应默认配置生成函数"""
        self._store_registry[name] = store_cls
        self._store_configs[name] = config_fn

    def register_loader(self, loader_cls: type[DocumentLoader]) -> None:
        """注册文本加载器。"""
        for ext in getattr(loader_cls, "SUPPORTED_EXTENSIONS", []):
            self._loader_registry[ext] = loader_cls

    def register_splitter(
        self,
        name: str,
        splitter_cls: type[TextSplitter],
        config_fn: Callable[[], SplitConfig],
        default: bool = False
    ) -> None:
        """注册文本分割器。default=True 设为默认分割器。"""
        self._splitter_registry[name] = splitter_cls
        self._splitter_configs[name] = config_fn
        if default or self._default_splitter is None:
            self._default_splitter = name

    def create_store(self, name: str, config: Optional[VectorStoreConfig] = None) -> VectorStoreProvider:
        """创建向量库。"""
        if config is None and name in self._store_cache:
            return self._store_cache[name]

        if name not in self._store_registry:
            raise StoreNotFoundException(name, list(self._store_registry))

        use_default = config is None
        if use_default:
            config = self._store_configs[name]()

        store = self._store_registry[name](config)
        if use_default:
            self._store_cache[name] = store
        return store

    def create_loader(self, file_path: str) -> DocumentLoader:
        """创建文档加载器实例。"""
        text = Path(file_path).suffix.lower()
        if text not in self._loader_registry:
            raise LoaderNotFoundException(text, list(self._loader_registry))
        return self._loader_registry[text]()

    def create_splitter(self, name: Optional[str] = None, **kwargs: Any) -> TextSplitter:
        """创建文本分割器实例。不传 name 则使用默认"""
        splitter_name = name or self._default_splitter
        if splitter_name not in self._splitter_registry:
            raise ValueError(
                f"splitter [{splitter_name}] not registered, available: {list(self._splitter_registry)}")
        return self._splitter_registry[splitter_name](**kwargs)

    # ── 去重 ────────────────────────────────────────────

    def _calc_chunk_md5(self, chunk_text: str) -> str:
        """计算文本块MD5，用于文件重复入库校验 """
        md5_obj = hashlib.md5(chunk_text.encode("utf-8"))
        return md5_obj.hexdigest()

    # ─── 轻量化入库核心方法（保留在类内，精简冗余重型逻辑）──────────────────────

    def index_directory(
        self,
        dir_path: str,
        store_name: str = None,
        store_config: Optional[VectorStoreConfig] = None,
        splitter_name: Optional[str] = None,
        splitter_config: Optional[SplitConfig] = None
    ) -> VectorStoreProvider:
        """扫描目录 → 加载文档 → 分割 → 入库（分批写入 ）。"""
        vs_name = store_name or RAGConfig.vector_store_name
        store = self.create_store(vs_name, store_config)
        real_name = splitter_name or self._default_splitter
        cfg = splitter_config or self._splitter_configs[real_name]()
        splitter = self.create_splitter(splitter_name, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
        directory = Path(dir_path)

        all_chunks: list[str] = []
        all_metadata: list[dict] = []
        exist_md5_set: set[str] = set()

        for file_path in directory.rglob("*"):
            if file_path.is_file():
                try:
                    loader = self.create_loader(str(file_path))
                    documents = loader.load(str(file_path))
                    chunks = splitter.split(documents)
                    for chunk in chunks:
                        chunk_content = chunk["content"]
                        chunk_md5 = self._calc_chunk_md5(chunk_content)
                        if chunk_md5 in exist_md5_set:
                            continue
                        exist_md5_set.add(chunk_md5)
                        all_chunks.append(chunk_content)
                        all_metadata.append(chunk["metadata"])
                except Exception as e:

                    logger.warning(f"skip file {file_path}: {e}")
            if len(all_chunks) >= _BATCH_SIZE:
                store.add_texts(all_chunks, all_metadata)
                all_chunks, all_metadata = [], []
        if all_chunks:
            store.add_texts(all_chunks, all_metadata)
            store.save()
        logger.info(f"index dir {dir_path} done")
        return store

    # ─── 检索 ────────────────────────────────────────────────────
    def query(self, query: str, store: VectorStoreProvider = None,
              config: VectorStoreConfig = None, k: int = None) -> list[dict]:
        """向量库检索。通过用户输入内容检索相关内容"""
        if config is None:
            config = VectorStoreConfig()

        if store is None:
            store = self.create_store(RAGConfig.vector_store_name, config)

        top_k = k if k is not None else config.search_top_k
        return store.similarity_search(query, k=top_k)

    def simple_rag_chat(
            self,
            query: str,
            llm = None,
            config: VectorStoreConfig = None,
            store: VectorStoreProvider = None,
            k: int = None,
            prompt_key: str = "standard"
    ) -> tuple[str, list[dict]]:
        """ rag 简单问答链,  仅用于无智能体时, 纯独立RAG服务 """

        if llm is None:
            llm = llm_factory.get_client(RAGConfig.chat_model)
        else:
            llm = llm_factory.get_client(llm)


        config = config or VectorStoreConfig()
        top_k = k if k is not None else config.search_top_k

        if store is None:
            store = self.create_store(RAGConfig.vector_store_name, config)
        search_docs = self.query(query, store, k=top_k)
        context_block = "\n\n".join(doc["content"] for doc in search_docs)
        from prompts.prompt_pool import get_prompt
        template = get_prompt(prompt_key)
        final_prompt = template.format(context=context_block, question=query)
        answer = llm.invoke(final_prompt).content
        return answer, search_docs


# 创建工厂实例
rag_factory = RAGFactory()


# ======================================================================
# 装饰器
# ======================================================================


def register_loader():
    """类装饰器：自动注册文档加载器。"""
    def decorator(cls: type[DocumentLoader]) -> type[DocumentLoader]:
        rag_factory.register_loader(cls)
        return cls
    return decorator

def register_splitter(name: str, default: bool = False):
    """类装饰器：自动注册文本分割器。"""
    def decorator(cls: type[TextSplitter]) -> type[TextSplitter]:
        # 调用注册器类方法
        rag_factory.register_splitter(name, cls, lambda: SplitConfig(), default=default)
        return cls
    return decorator

def register_vectorstore(name: str, config_fn: Callable[[], VectorStoreConfig]):
    """类装饰器：自动注册向量库。"""
    def decorator(cls: type[VectorStoreProvider]) -> type[VectorStoreProvider]:
        # 调用注册器类方法
        rag_factory.register_store(name, cls, config_fn)
        return cls
    return decorator

