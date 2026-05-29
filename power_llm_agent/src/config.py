"""配置加载模块。"""  # 模块文档字符串，说明本模块负责配置管理

from __future__ import annotations  # 启用延迟类型注解

from pathlib import Path  # 路径操作库
from typing import Any  # 任意类型注解

import yaml  # YAML 配置文件解析库

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # 项目根目录（src 的上级目录）
INTENT_LABELS = (  # 定义全部5类意图标签元组
    "user_profile",  # 用户画像生成
    "fault_diagnosis",  # 故障诊断报告
    "energy_saving",  # 节能建议策略
    "dispatch_decision",  # 调度辅助决策
    "other",  # 其他通用问题
)
RAG_INTENTS = frozenset(  # 需要走 RAG 检索的意图集合（不可变，other 不在其中）
    {"user_profile", "fault_diagnosis", "energy_saving", "dispatch_decision"}
)


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:  # 加载并解析配置文件
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"  # 确定配置文件路径
    with open(path, encoding="utf-8") as f:  # 以 UTF-8 编码打开配置文件
        config = yaml.safe_load(f)  # 安全解析 YAML 内容为字典
    return _resolve_paths(config)  # 将相对路径转为绝对路径后返回


def _resolve_paths(config: dict[str, Any]) -> dict[str, Any]:  # 内部函数：解析配置中的相对路径
    """将相对路径解析为基于项目根目录的绝对路径。"""  # 函数文档字符串
    for section in ("models",):  # 遍历需要处理路径的配置节
        if section not in config:  # 若配置中不存在该节
            continue  # 跳过
        for key, value in config[section].items():  # 遍历该节下的每个模型配置项
            if isinstance(value, dict) and "local_path" in value:  # 若该项包含 local_path 字段
                value["local_path"] = str(PROJECT_ROOT / value["local_path"])  # 拼接为绝对路径

    if "vector_db" in config and "base_path" in config["vector_db"]:  # 处理向量库根路径
        config["vector_db"]["base_path"] = str(  # 转为绝对路径字符串
            PROJECT_ROOT / config["vector_db"]["base_path"]  # 基于项目根目录拼接
        )

    if "knowledge_base" in config and "data_path" in config["knowledge_base"]:  # 处理知识库数据路径
        config["knowledge_base"]["data_path"] = str(  # 转为绝对路径字符串
            PROJECT_ROOT / config["knowledge_base"]["data_path"]  # 基于项目根目录拼接
        )

    return config  # 返回路径已解析的配置字典
