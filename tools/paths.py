"""项目内路径与目录工具。
全部路径强制校验，仅允许访问项目内部目录
"""

import json
from pathlib import Path
from tools._helpers import ensure_project_path, to_project_relative
from tools.registry import registered_tool


def _safe_target(raw_path: str) -> Path |str:
    """统一路径安全校验，非法路径直接返回错误字符串"""
    try:
        return ensure_project_path(raw_path)
    except ValueError as e:
        return f"[ERROR] {e}"

def _dump_json(data: dict) -> str:
    """统一json序列化输出，消除重复参数"""
    return json.dumps(data, ensure_ascii=False, indent=2)

def _walk_with_depth(directory: Path, max_depth: int):
    """递归遍历目录，限制最大深度（独有递归逻辑保留）"""

    def _walk(current: Path, depth: int):
        if depth > max_depth:
            return
        try:
            for item in sorted(current.iterdir()):
                yield item
                if item.is_dir():
                    yield from _walk(item, depth + 1)
        except PermissionError:
            # 忽略权限错误
            pass

    yield from _walk(directory, 0)

# ---------------------- 对外业务工具 ----------------------
@registered_tool
def list_dir(
    path: str = ".",  # 默认当前目录 "."
    recursive: bool = False,  # 是否递归, 默认不递归
    include_hidden: bool = False,   # 是否包含隐藏文件, 默认不包含
    max_depth: int = 5,  # 递归最大深度, 默认5级
) -> str:
    """列出项目内目录内容。"""
    target = _safe_target(path)
    if isinstance(target, str):
        return target
    if not target.exists():
        return f"[ERROR] 路径不存在: {path}"
    if not target.is_dir():
        return f"[ERROR] 不是目录: {path}"

    iterator = _walk_with_depth(target, max_depth) if recursive else target.iterdir()

    entries = []
    for item in sorted(iterator) if not recursive else iterator:
        if not include_hidden and item.name.startswith("."):
            continue

        entries.append({
            "name": item.name,
            "type": "dir" if item.is_dir() else "file",
            "path": to_project_relative(item),
            "abs_path": str(item)
        })
    return _dump_json({
        "ok": True,
        "query_rel_dir": to_project_relative(target),
        "query_abs_dir": str(target),
        "entries": entries,
    })
@registered_tool
def make_dir(path: str, parents: bool = True) -> str:
    """在项目根目录内创建目录。"""
    target = _safe_target(path)
    if isinstance(target, str):
        return target

    try:
        target.mkdir(parents=parents, exist_ok=True)
    except OSError as e:
        return f"[ERROR] 创建目录失败：{e}"

    return _dump_json({
        "ok": True,
        "created": True,
        "path": to_project_relative(target),
        "abs_path": str(target),
    })

@registered_tool
def glob_files(pattern: str, root_dir: str = ".") -> str:
    """按 glob 模式在项目内查找文件。"""
    root = _safe_target(root_dir)
    if isinstance(root, str):
        return root
    if not root.exists():
        return f"[ERROR] 路径不存在：{root_dir}"
    if not root.is_dir():
        return f"[ERROR] 路径不是目录：{root_dir}"
    if not pattern:
        return "[ERROR] pattern 不能为空"

    matches = [
        to_project_relative(path)
        for path in sorted(root.rglob(pattern))
        if path.is_file()
    ]
    return _dump_json({
        "ok": True,
        "root_dir": to_project_relative(root),
        "root_abs": str(root),
        "pattern": pattern,
        "matches": matches,
    })



