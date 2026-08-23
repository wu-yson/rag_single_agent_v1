"""工具包——导入所有工具模块以触发 @registered_tool 注册。"""

# 导入工具模块，使模块顶层的 @registered_tool 装饰器得以执行
from tools import file_io
from tools import paths
from tools import search
from tools import rag_query
