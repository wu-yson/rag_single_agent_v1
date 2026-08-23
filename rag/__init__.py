"""RAG 包——导入各组件以触发 @register_loader/@register_splitter/@register_vectorstore 注册。"""

from rag.loaders import text_loader
from rag.splitters import character, recursive
from rag.stores import chroma, faiss
