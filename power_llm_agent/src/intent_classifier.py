"""LLM-1 意图分类模块。"""  # 模块文档字符串，说明本模块负责意图识别（LLM-1）

from __future__ import annotations  # 启用延迟类型注解

import logging  # 日志库
import re  # 正则表达式库，用于解析 LLM 输出中的意图标签
from typing import Any  # 任意类型注解

from langchain_core.prompts import PromptTemplate  # LangChain 提示词模板

from .config import INTENT_LABELS  # 导入预定义的5类意图标签

logger = logging.getLogger(__name__)  # 获取当前模块日志记录器

# LLM-1 意图分类提示词模板，要求模型只输出5类标签之一
INTENT_PROMPT = PromptTemplate.from_template(
    """你是电力领域智能助手的意图分类器。请分析用户问题，从以下5个标签中选择一个最匹配的意图，只输出标签本身，不要输出其他内容。

意图标签说明：
- user_profile: 用户画像生成、用电特征分析、客户画像
- fault_diagnosis: 故障诊断、设备异常、变压器/线路故障处理
- energy_saving: 节能建议、能耗优化、能效提升策略
- dispatch_decision: 调度辅助决策、负荷调度、电网运行决策
- other: 与电力领域无关的通用问题

用户问题：{query}

意图标签："""
)

# demo 模式关键词规则字典（无模型时用于验证工作流路由）
_DEMO_KEYWORDS: dict[str, list[str]] = {
    "user_profile": ["用户画像", "用电特征", "客户画像", "工业园区用电"],  # 用户画像类关键词
    "fault_diagnosis": ["故障", "诊断", "温度过高", "异常", "跳闸", "漏油"],  # 故障诊断类关键词
    "energy_saving": ["节能", "能耗", "能效", "省电", "降耗"],  # 节能策略类关键词
    "dispatch_decision": ["调度", "负荷分配", "运行决策", "峰谷"],  # 调度决策类关键词
}


class IntentClassifier:  # LLM-1 意图分类器类
    """LLM-1：将用户输入分类为5类预定义意图之一。"""  # 类文档字符串

    def __init__(self, llm: Any | None = None, demo_mode: bool = False):  # 初始化分类器
        self.llm = llm  # 保存 LLM 实例引用（demo 模式下为 None）
        self.demo_mode = demo_mode  # 是否为 demo 模式

    def classify(self, query: str) -> str:  # 对外分类接口，返回意图标签字符串
        if self.demo_mode or self.llm is None:  # demo 模式或未加载模型时
            return self._classify_by_rules(query)  # 使用关键词规则分类
        return self._classify_by_llm(query)  # 使用 LLM 分类

    def _classify_by_rules(self, query: str) -> str:  # 基于关键词的规则分类（内部方法）
        for intent, keywords in _DEMO_KEYWORDS.items():  # 遍历每个意图及其关键词列表
            if any(kw in query for kw in keywords):  # 若查询中包含任一关键词
                logger.info("规则分类: %s -> %s", query[:30], intent)  # 记录分类日志
                return intent  # 返回匹配的意图标签
        logger.info("规则分类: %s -> other", query[:30])  # 无匹配时记录为 other
        return "other"  # 默认返回 other

    def _classify_by_llm(self, query: str) -> str:  # 基于 LLM 的分类（内部方法）
        prompt = INTENT_PROMPT.format(query=query)  # 将用户问题填入提示词模板
        raw = self.llm.invoke(prompt, max_tokens=32)  # 意图分类仅需少量 token，加速 vLLM 推理
        text = raw if isinstance(raw, str) else str(raw)  # 统一转为字符串
        label = self._parse_intent(text)  # 从 LLM 输出中解析意图标签
        logger.info("LLM分类: %s -> %s", query[:30], label)  # 记录分类日志
        return label  # 返回解析后的意图标签

    @staticmethod
    def _parse_intent(text: str) -> str:  # 静态方法：从 LLM 原始输出中提取意图标签
        text = text.strip().lower()  # 去除首尾空白并转小写
        for label in INTENT_LABELS:  # 遍历所有合法意图标签
            if label in text:  # 若输出文本中包含该标签
                return label  # 直接返回该标签
        match = re.search(  # 用正则精确匹配标签单词
            r"\b(user_profile|fault_diagnosis|energy_saving|dispatch_decision|other)\b",
            text,
        )
        if match:  # 若正则匹配成功
            return match.group(1)  # 返回捕获组中的标签
        return "other"  # 无法解析时兜底返回 other
