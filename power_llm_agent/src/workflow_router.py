"""工作流路由模块。"""  # 模块文档字符串，说明本模块负责意图到工作流的路由调度

from __future__ import annotations  # 启用延迟类型注解

import logging  # 日志库
from dataclasses import dataclass  # 数据类装饰器，简化结果对象定义
from typing import Any  # 任意类型注解

from .config import RAG_INTENTS  # 导入需要 RAG 的意图集合
from .intent_classifier import IntentClassifier  # 导入 LLM-1 意图分类器
from .rag_retriever import RAGRetriever  # 导入 RAG 检索器
from .response_generator import ResponseGenerator  # 导入 LLM-2 回答生成器

logger = logging.getLogger(__name__)  # 获取当前模块日志记录器


@dataclass  # 自动生成 __init__、__repr__ 等方法
class WorkflowResult:  # 工作流执行结果数据类
    """工作流执行结果。"""  # 类文档字符串

    input_query: str  # 用户原始输入（文字）
    intent_label: str  # LLM-1 识别的意图标签
    retrieved_docs: str  # RAG 检索到的知识文本（other 为空）
    response: str  # LLM-2 生成的最终回答
    used_rag: bool  # 是否使用了 RAG 检索


class WorkflowRouter:  # 工作流路由器类
    """根据 LLM-1 意图分类结果，路由到对应工作流。"""  # 类文档字符串

    def __init__(  # 初始化路由器，注入三个核心组件
        self,
        intent_classifier: IntentClassifier,  # LLM-1 意图分类器
        rag_retriever: RAGRetriever,  # RAG 检索器
        response_generator: ResponseGenerator,  # LLM-2 回答生成器
    ):
        self.intent_classifier = intent_classifier  # 保存意图分类器引用
        self.rag_retriever = rag_retriever  # 保存 RAG 检索器引用
        self.response_generator = response_generator  # 保存回答生成器引用

    def run(self, input_query: str) -> WorkflowResult:  # 执行完整工作流
        intent_label = self.intent_classifier.classify(input_query)  # 阶段一：LLM-1 意图分类
        logger.info("工作流路由: intent=%s", intent_label)  # 记录路由到的意图

        used_rag = intent_label in RAG_INTENTS  # 判断当前意图是否需要 RAG
        retrieved_docs = ""  # 初始化检索结果为空

        if used_rag:  # 工作流 A/B/C/D：需要 RAG 增强
            retrieved_docs = self.rag_retriever.query(input_query, intent_label)  # 执行知识检索
            logger.info("RAG 检索完成, 结果长度=%d", len(retrieved_docs))  # 记录检索结果长度
        else:  # 工作流 E：other 意图
            logger.info("other 意图，跳过 RAG 检索")  # 记录跳过 RAG

        response = self.response_generator.generate(  # 阶段二：LLM-2 生成回答
            user_query=input_query,  # 传入用户问题
            intent_label=intent_label,  # 传入意图标签
            retrieved_docs=retrieved_docs,  # 传入检索结果（other 为空）
        )

        return WorkflowResult(  # 封装并返回完整执行结果
            input_query=input_query,  # 原始输入
            intent_label=intent_label,  # 意图标签
            retrieved_docs=retrieved_docs,  # 检索文档
            response=response,  # 最终回答
            used_rag=used_rag,  # 是否使用 RAG
        )

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "WorkflowRouter":  # 工厂方法：从配置创建路由器
        demo_mode = config.get("demo_mode", False)  # 读取 demo 模式配置
        llm = None  # 初始化 LLM 为 None
        embeddings = None  # 初始化嵌入模型为 None

        if not demo_mode:  # 生产模式需要加载模型
            from .model_loader import load_embeddings, load_llm  # 延迟导入，避免 demo 模式依赖

            llm = load_llm(config)  # 加载大语言模型
            embeddings = load_embeddings(config)  # 加载嵌入模型

        intent_classifier = IntentClassifier(llm=llm, demo_mode=demo_mode)  # 创建意图分类器
        rag_retriever = RAGRetriever(  # 创建 RAG 检索器
            base_path=config["vector_db"]["base_path"],  # 向量库根路径
            embeddings=embeddings,  # 嵌入模型
            top_k=config["vector_db"].get("top_k", 3),  # 检索数量
            demo_mode=demo_mode,  # demo 模式标志
        )
        response_generator = ResponseGenerator(llm=llm, demo_mode=demo_mode)  # 创建回答生成器

        return cls(intent_classifier, rag_retriever, response_generator)  # 组装并返回路由器实例
