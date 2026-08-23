"""可对话, 操作文档Agent"""
import logging
from dataclasses import dataclass
from typing import Optional, List, Any

from langchain.agents import create_agent
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.messages import SystemMessage
from memory.memory import CommonMemory
from llm.factory import llm_factory
from tools.registry import tool_registry
from prompts.prompt_pool import get_agent_prompt

logger = logging.getLogger(__name__)

@dataclass
class AgentConfig:
    """Agent配置"""
    default_model = "qwen3.7-flash"
    tools_names:Optional[List[str]] = None
    debug_mode: bool = True


class ChatAgent:
    """可对话, 操作文档Agent"""
    def __init__(self,model:str = None, config:Optional[AgentConfig] = None, memory: Optional[Any] = None):
        # 配置
        self.config = config or AgentConfig()
        self.model = model or self.config.default_model
        self.memory = memory if memory is not None else CommonMemory()

        self._llm = None
        self._tools = None
        self._system_prompt = None
        self._default_agent = None



    @property
    def llm(self):
        if self._llm is None:
            self._llm = llm_factory.get_client(self.model)
            logger.info(f"初始化大模型: {self.model}")
        return self._llm

    @property
    def tools(self):

        if self._tools is None:
            all_tools = tool_registry.get_all()
            if self.config.tools_names:

                self._tools = [t for t in all_tools if t.name in self.config.tools_names]
            else:
                self._tools = all_tools
            logger.info(f"初始化工具列表: {self._tools}")
        return self._tools

    @property
    def system_prompt(self):
        if self._system_prompt is None:
            self._system_prompt = get_agent_prompt()
        return self._system_prompt

    @property
    def default_agent(self):
        """ 完成 agent 实例"""
        if self._default_agent is None:
            self._default_agent = create_agent(
                model = self.llm,
                system_prompt=self.system_prompt,
                tools = self.tools,
                middleware=[]
            )
        return self._default_agent

    def _get_agent(self, tmp_model, tmp_tools, tmp_prompt):
        """ 获取自定义的Agent实例 """
        if not any((tmp_model, tmp_tools, tmp_prompt)):
            return self.default_agent
        use_llm = llm_factory.get_client(tmp_model) if tmp_model else self.llm
        use_tools = tmp_tools if tmp_tools is not None else self.tools
        use_prompt = tmp_prompt if tmp_prompt else self.system_prompt

        logger.info(f"初始化自定义Agent: {use_llm} {use_tools} {use_prompt}")
        return create_agent(
            model = use_llm,
            tools = use_tools,
            system_prompt = use_prompt,
        )

    def _build_messages(
        self,
        user_input: str,
        history: Optional[List[BaseMessage]],
        override_prompt: Optional[ str],
    ):
        """ 构建消息列表 """
        msg_list = []

        if override_prompt and override_prompt.strip():
            msg_list.append(SystemMessage(content=override_prompt))
        else:
            msg_list.append(SystemMessage(content=self.system_prompt))

        if self.memory:
            try:
                history_items = self.memory.get_recent()
                for item in history_items:
                    if item["role"] == "human":
                        msg_list.append(HumanMessage(content=item["content"]))
                    elif item["role"] == "assistant":
                        msg_list.append(AIMessage(content=item["content"]))
                    elif item["role"] == "tool":
                        msg_list.append(ToolMessage(content=item["content"], tool_call_id="tool_default"))
            except Exception as e:
                logger.warning(f"获取历史会话失败: {e}")

        if history:

            msg_list.extend(history)

        msg_list.append(HumanMessage(content=user_input))

        return msg_list

    def invoke(
        self,
        user_input: str,
        history: Optional[List[BaseMessage]] = None,
        override_prompt: Optional[str] = None,
        tmp_model: Optional[str] = None,
        tmp_tools: Optional[List] = None,
        tmp_prompt: Optional[str] = None,
    ) -> str:
        """ 调用智能体"""
        try:

            messages = self._build_messages(user_input, history, override_prompt)
            agent = self._get_agent(tmp_model, tmp_tools, tmp_prompt)
            resp = agent.invoke({"messages": messages})
            msg_list = resp["messages"]
            reply = msg_list[-1].content

            if self.memory:
                for msg in msg_list:
                    if isinstance(msg, HumanMessage):
                        self.memory.add("human", msg.content)
                    elif isinstance(msg, AIMessage):
                        self.memory.add("ai", msg.content)
                    elif isinstance(msg, ToolMessage):
                        tool_content = msg.content if isinstance(msg.content, str) else str(msg.content)
                        self.memory.add("tool", tool_content)

            return reply
        except Exception as e:
            logger.error(f"调用大模型失败: {e}", exc_info=True)
            if self.config.debug_mode:
                raise RuntimeError(e)
            return "对话服务临时出错，请重试"







