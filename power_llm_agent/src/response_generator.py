"""LLM-2 回答生成模块。"""  # 模块文档字符串，说明本模块负责最终回答生成（LLM-2）

from __future__ import annotations  # 启用延迟类型注解

import logging  # 日志库
from typing import Any  # 任意类型注解

from langchain_core.prompts import PromptTemplate  # LangChain 提示词模板

logger = logging.getLogger(__name__)  # 获取当前模块日志记录器

# 各工作流对应的 LLM-2 提示词模板字典
WORKFLOW_PROMPTS: dict[str, PromptTemplate] = {
    "user_profile": PromptTemplate.from_template(  # 用户画像工作流提示词
        """你是电力行业用户画像分析专家。请根据检索到的专业知识和用户问题，生成详细的用户画像分析报告。

[检索结果]
{retrieved_docs}

[用户问题]
{user_query}

请输出结构化的用户画像报告，包含：基本信息推断、用电特征分析、负荷模式、优化建议方向。"""
    ),
    "fault_diagnosis": PromptTemplate.from_template(  # 故障诊断工作流提示词
        """你是电力设备故障诊断专家。请根据检索到的专业知识和用户描述，生成故障诊断报告。

[检索结果]
{retrieved_docs}

[用户问题]
{user_query}

请输出结构化的故障诊断报告，包含：故障现象分析、可能原因、处理步骤、预防建议。"""
    ),
    "energy_saving": PromptTemplate.from_template(  # 节能策略工作流提示词
        """你是电力节能顾问。请根据检索到的专业知识和用户需求，生成节能建议策略。

[检索结果]
{retrieved_docs}

[用户问题]
{user_query}

请输出结构化的节能策略，包含：现状分析、节能措施、预期效益、实施优先级。"""
    ),
    "dispatch_decision": PromptTemplate.from_template(  # 调度决策工作流提示词
        """你是电网调度辅助决策专家。请根据检索到的专业知识和用户问题，生成调度建议。

[检索结果]
{retrieved_docs}

[用户问题]
{user_query}

请输出结构化的调度辅助决策建议，包含：运行态势分析、调度方案、风险提示、执行建议。"""
    ),
    "other": PromptTemplate.from_template(  # 其他问题工作流提示词（无 RAG）
        """请直接回答用户的问题。如果问题与电力领域无关，请如实回答。

[用户问题]
{user_query}

回答："""
    ),
}

# demo 模式下各意图的预设回答文本
_DEMO_RESPONSES: dict[str, str] = {
    "user_profile": (  # 用户画像 demo 回答
        "【用户画像报告】\n"
        "1. 用户类型：工业园区大型工商业用户\n"
        "2. 用电特征：负荷呈现明显的双峰特征，工作日白天为用电高峰\n"
        "3. 负荷模式：连续型生产负荷为主，功率因数约0.88\n"
        "4. 优化方向：建议开展无功补偿改造，优化峰谷用电结构\n"
        "（基于 RAG 检索增强生成）"
    ),
    "fault_diagnosis": (  # 故障诊断 demo 回答
        "【故障诊断报告】\n"
        "1. 故障现象：变压器运行温度超过额定值\n"
        "2. 可能原因：冷却系统异常、过载运行、环境温度过高\n"
        "3. 处理步骤：检查负载率→检查冷却装置→测量油温→必要时降负荷\n"
        "4. 预防建议：定期巡检冷却系统，建立温度在线监测\n"
        "（基于 RAG 检索增强生成）"
    ),
    "energy_saving": (  # 节能策略 demo 回答
        "【节能建议策略】\n"
        "1. 无功补偿：将功率因数提升至0.95以上\n"
        "2. 峰谷调整：将部分负荷转移至谷时段\n"
        "3. 设备更新：更换低效电机和变压器\n"
        "4. 预期效益：综合能耗可降低8%-15%\n"
        "（基于 RAG 检索增强生成）"
    ),
    "dispatch_decision": (  # 调度决策 demo 回答
        "【调度辅助决策】\n"
        "1. 运行态势：当前负荷处于日间高峰段\n"
        "2. 调度方案：优先调用经济性较好的机组，保留充足旋转备用\n"
        "3. 风险提示：关注线路热稳定极限\n"
        "4. 执行建议：密切监视频率和电压，必要时启动需求侧响应\n"
        "（基于 RAG 检索增强生成）"
    ),
    "other": "今天天气情况需要查看当地气象预报。作为电力智能助手，我主要提供电力领域相关服务。",  # other 意图 demo 回答
}


class ResponseGenerator:  # LLM-2 回答生成器类
    """LLM-2：根据意图和检索结果生成最终回答。"""  # 类文档字符串

    def __init__(self, llm: Any | None = None, demo_mode: bool = False):  # 初始化生成器
        self.llm = llm  # 保存 LLM 实例（demo 模式下为 None）
        self.demo_mode = demo_mode  # 是否为 demo 模式

    def generate(  # 对外生成接口
        self,
        user_query: str,  # 用户原始问题
        intent_label: str,  # 意图标签
        retrieved_docs: str = "",  # RAG 检索结果（other 意图为空）
    ) -> str:
        if self.demo_mode or self.llm is None:  # demo 模式或未加载模型
            return self._generate_demo(user_query, intent_label, retrieved_docs)  # 返回预设回答

        if intent_label == "other":  # other 意图不走 RAG
            prompt = WORKFLOW_PROMPTS["other"].format(user_query=user_query)  # 仅使用用户问题构建提示词
        else:  # 其余4类意图使用 RAG 增强提示词
            prompt = WORKFLOW_PROMPTS[intent_label].format(  # 填入检索结果和用户问题
                retrieved_docs=retrieved_docs or "（无检索结果）",  # 检索结果为空时显示占位
                user_query=user_query,  # 用户问题
            )

        raw = self.llm.invoke(prompt)  # 调用 LLM 生成回答
        return raw if isinstance(raw, str) else str(raw)  # 统一转为字符串返回

    def _generate_demo(  # demo 模式回答生成（内部方法）
        self, user_query: str, intent_label: str, retrieved_docs: str
    ) -> str:
        base = _DEMO_RESPONSES.get(intent_label, _DEMO_RESPONSES["other"])  # 获取对应意图的预设回答
        if intent_label != "other" and retrieved_docs:  # 非 other 且有检索结果
            return f"{base}\n\n[参考知识]\n{retrieved_docs}"  # 附加参考知识展示 RAG 效果
        if intent_label == "other":  # other 意图特殊处理
            if "天气" in user_query:  # 天气类问题
                return _DEMO_RESPONSES["other"]  # 返回天气相关预设回答
            return f"收到您的问题：{user_query}\n\n{base}"  # 其他通用问题回显
        return base  # 返回预设回答
