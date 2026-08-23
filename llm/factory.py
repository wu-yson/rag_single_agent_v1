import logging
import os
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.language_models import BaseChatModel
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.embeddings import Embeddings
from llm.models import ProviderConfig, ProviderInitializationError, ModelNotSupportedError

logger = logging.getLogger(__name__)

# ========== 加载供应商配置 ==========

def load_qwen_config() -> ProviderConfig:
    """ 加载 云端供应商Qwen 配置。"""
    return ProviderConfig(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url="https://ws-30uu5ov858l45bjs.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        timeout=int(os.getenv("QWEN_TIMEOUT", "60"))
    )

def load_ollama_config() -> ProviderConfig:
    """ 加载 本地模型Ollama 配置。"""
    return ProviderConfig(
        base_url="http://localhost:11434",
        timeout=int(os.getenv("OLLAMA_TIMEOUT", "60"))
    )

# ========== 供应商类（负责创建客户端） ==========

class QWENProvider:
    """ QWEN供应商类, 创建客户端."""
    # 支持的模型
    supported_models_chat = ["qwen3.7-flash"]
    supported_models_embed = ["qwen3.7-text-embedding"]
    # 初始化配置
    def __init__(self, config: ProviderConfig):
        if not config.api_key:
            raise ProviderInitializationError("qwen API Key 未设置，请检查环境变量 DASHSCOPE_API_KEY")
        self.config =  config

    def get_client(self, model_name: str) -> BaseChatModel | DashScopeEmbeddings:
        """ 获取模型客户端。"""
        if model_name not in self.supported_models_chat and model_name not in self.supported_models_embed:
            raise ModelNotSupportedError(f"模型 {model_name} 不是通义模型, 仅支持模型: {self.supported_models_chat}, {self.supported_models_embed}")
        if model_name in self.supported_models_chat:
            logger.info(f"使用云端供应商 聊天模型: {model_name}")
            return ChatOpenAI(
                model=model_name,
                api_key=self.config.api_key,
                base_url=self.config.base_url,
                timeout=self.config.timeout,
                temperature=self.config.temperature
            )
        else:
            logger.info(f"使用云端供应商 文本嵌入模型: {model_name}")
            return DashScopeEmbeddings(
                model=model_name,
                dashscope_api_key=self.config.api_key,

            )


class OllamaProvider:
    """ Ollama供应商类, 创建客户端."""
    supported_models_chat = ["qwen3.5:9b"]
    supported_models_embed = ["qwen3-embedding:4b"]

    def __init__(self, config: ProviderConfig):
        self.config = config

    def get_client(self, model_name: str) -> BaseChatModel | OllamaEmbeddings:
        """ 获取模型客户端。"""
        if model_name not in self.supported_models_chat and model_name not in self.supported_models_embed:
            raise ModelNotSupportedError(
                f"模型 {model_name} 不是本地模型, 仅支持模型: {self.supported_models_chat}, {self.supported_models_embed}")
        if model_name in self.supported_models_chat:
            logger.info(f"创建 Ollama 客户端, 使用本地模型: {model_name}")
            return ChatOllama(
                model=model_name,
                base_url=self.coning.base_url,
                timeout=self.coning.timeout,
                temperature=self.coning.temperature
            )
        else:
            logger.info(f"创建 Ollama 嵌入模型客户端, 使用本地模型: {model_name}")
            return OllamaEmbeddings(
                model=model_name,
                base_url=self.config.base_url,
                client_kwargs={"timeout": self.config.timeout}
            )

# ==========  工厂核心 ================

class LLMFactory:
    """
        轻量级工厂：
        - 根据模型名称自动路由到对应供应商
        - 配置外部化，支持环境变量
        - 无缓存、无重试、无复杂观测（这些由上层或网关处理）
    """
    def __init__(self):
        self._clients: dict[str, Any] = {}
        # 注册供应商：需要写入供应商名称: 加载配置函数、供应商类
        self._providers: dict[str, tuple] = {
            "qwen":(load_qwen_config, QWENProvider),
            "ollama":(load_ollama_config, OllamaProvider)
        }

        self._routing: dict[str, str] = {}
        self._build_routing()

    def _build_routing(self):
        """从每个供应商的 supported_models 构建路由表"""
        # .clear()清空路由表
        self._routing.clear()

        for providers_name, (_, provider_class) in self._providers.items():
            all_models = []

            if hasattr(provider_class, "supported_models_chat"):
                all_models.extend(provider_class.supported_models_chat)

            if hasattr(provider_class, "supported_models_embed"):
                all_models.extend(provider_class.supported_models_embed)


            for model_name in all_models:
                if model_name in self._routing:
                    logger.warning(f"模型 {model_name} 已被 {self._routing[model_name]} 注册，将被覆盖")
                self._routing[model_name] = providers_name
        logger.info(f"工厂路由表构建完成，共 {len(self._routing)} 个模型")

    def get_client(self, model_name: str) -> BaseChatModel | Embeddings:
        """ 根据模型名称获取对应的供应商和客户端"""
        if model_name in self._clients:
            return self._clients[model_name]
        provider_name = self._routing.get(model_name)
        if not provider_name:
            raise ModelNotSupportedError(f"模型 {model_name}不支持 ,支持列表为:{list(self._routing)}")

        try:

            (config_loader, provider_cls) = self._providers[provider_name]
            coning = config_loader()
            provider = provider_cls(coning)
            client = provider.get_client(model_name)
            self._clients[model_name] = client
            return client

        except ProviderInitializationError as e:
            logger.error(f"供应商 {provider_name} 初始化失败: {e}")
            raise
        except Exception as e:
            logger.error(f"创建客户端失败: {e}")
            raise ProviderInitializationError(f"无法创建 {provider_name} 客户端: {e}")

    # 工具函数,可写可不写
    def get_supported_models(self) -> list[str]:
        """ 获取所有支持的模型列表"""
        return list(self._routing.keys())



    def add_provider(self, name: str, config_loader, provider_cls):
        """
        运行时添加新供应商（企业扩展用）
        前置需求, 要先写好加载配置函数和对应的供应商类, 才能调用这个函数
        """
        self._providers[name] = (config_loader, provider_cls)
        all_models = []

        if hasattr(provider_cls, "supported_models_chat"):
            all_models.extend(provider_cls.supported_models_chat)
        if hasattr(provider_cls, "supported_models_embed"):
            all_models.extend(provider_cls.supported_models_embed)
        for model in all_models:
            self._routing[model] = name
        logger.info(f"动态添加供应商 {name} 添加成功，支持的模型为: {all_models}")

# ==========  全局实例对象 ==========
llm_factory = LLMFactory()




