"""RAG 知识检索模块。"""  # 模块文档字符串，说明本模块负责向量检索

from __future__ import annotations  # 启用延迟类型注解

import logging  # 日志库
from pathlib import Path  # 路径操作库
from typing import Any  # 任意类型注解

from langchain_community.vectorstores import FAISS  # LangChain 的 FAISS 向量库封装
from langchain_core.documents import Document  # LangChain 文档对象

from .config import RAG_INTENTS  # 导入需要 RAG 的意图集合

logger = logging.getLogger(__name__)  # 获取当前模块日志记录器


class RAGRetriever:  # RAG 检索器类
    """基于 FAISS 向量库的意图知识检索器。"""  # 类文档字符串

    def __init__(  # 初始化检索器
        self,
        base_path: str,  # 向量库根目录路径
        embeddings: Any | None = None,  # 嵌入模型实例（demo 模式可为 None）
        top_k: int = 3,  # 每次检索返回的文档数量
        demo_mode: bool = False,  # 是否为 demo 模式
    ):
        self.base_path = Path(base_path)  # 向量库根目录 Path 对象
        self.embeddings = embeddings  # 保存嵌入模型引用
        self.top_k = top_k  # 保存检索数量配置
        self.demo_mode = demo_mode  # 保存 demo 模式标志
        self._stores: dict[str, FAISS | None] = {}  # 意图标签 -> FAISS 实例的缓存字典
        self._demo_docs = self._load_demo_docs()  # 加载 demo 模式内置知识片段

    def _load_demo_docs(self) -> dict[str, list[str]]:  # 加载 demo 模式内置知识
        """demo 模式下的内置知识片段。"""  # 方法文档字符串
        return {  # 返回各意图对应的示例知识文本列表
            "user_profile": [  # 用户画像意图的知识
                "工业园区用户画像维度：行业类型、用电容量、负荷曲线特征、峰谷比、功率因数、主要用电设备。",
                "用户画像生成方法：采集历史用电数据，分析日/月/年负荷曲线，识别用电模式（连续型/间歇型），结合行业基准对标。",
            ],
            "fault_diagnosis": [  # 故障诊断意图的知识
                "变压器温度过高的常见原因：冷却系统故障、过载运行、绕组绝缘老化、环境温度过高。",
                "变压器过热处理步骤：1)立即检查负载率；2)检查冷却风扇/油泵；3)测量油温与绕组温度；4)必要时降负荷或停运检修。",
            ],
            "energy_saving": [  # 节能策略意图的知识
                "工业节能策略：优化无功补偿、调整峰谷用电结构、更换高效电机、实施需求侧响应。",
                "配电系统节能：降低线路损耗、提高功率因数至0.95以上、合理配置变压器容量。",
            ],
            "dispatch_decision": [  # 调度决策意图的知识
                "电网调度原则：安全第一、经济优化、保证电能质量、满足供电可靠性。",
                "负荷调度策略：根据预测负荷曲线，优化机组出力组合，平衡供需，控制备用容量。",
            ],
        }

    def _get_store_path(self, intent_label: str) -> Path:  # 获取指定意图的向量库目录路径
        return self.base_path / intent_label  # 根目录下按意图名分子目录

    def load_store(self, intent_label: str) -> FAISS | None:  # 加载（或从缓存获取）FAISS 向量库
        if intent_label not in RAG_INTENTS:  # 若意图不需要 RAG（如 other）
            return None  # 返回 None
        if intent_label in self._stores:  # 若已缓存
            return self._stores[intent_label]  # 直接返回缓存实例

        store_path = self._get_store_path(intent_label)  # 获取向量库目录路径
        index_file = store_path / "index.faiss"  # FAISS 索引文件路径
        if index_file.exists() and self.embeddings is not None:  # 索引存在且嵌入模型可用
            store = FAISS.load_local(  # 从磁盘加载 FAISS 向量库
                str(store_path),  # 向量库目录
                self.embeddings,  # 嵌入模型（用于查询编码）
                allow_dangerous_deserialization=True,  # 允许反序列化本地 pickle 文件
            )
            self._stores[intent_label] = store  # 写入缓存
            return store  # 返回加载的向量库

        self._stores[intent_label] = None  # 标记该意图向量库不可用
        return None  # 返回 None

    def query(self, input_query: str, intent_label: str) -> str:  # 对外检索接口
        """检索与意图对应的知识库，返回格式化文本。"""  # 方法文档字符串
        if intent_label not in RAG_INTENTS:  # 若意图不在 RAG 范围内（如 other）
            logger.info("意图 %s 不需要 RAG 检索", intent_label)  # 记录跳过日志
            return ""  # 返回空字符串

        store = self.load_store(intent_label)  # 尝试加载对应意图的向量库
        if store is not None:  # 向量库加载成功
            docs = store.similarity_search(input_query, k=self.top_k)  # 相似度检索 top_k 文档
            return self._format_docs(docs)  # 格式化并返回检索结果

        if self.demo_mode and intent_label in self._demo_docs:  # demo 模式且有内置知识
            logger.info("使用 demo 知识库: %s", intent_label)  # 记录使用 demo 知识
            return "\n".join(f"- {doc}" for doc in self._demo_docs[intent_label])  # 返回内置知识文本

        logger.warning("向量库 %s 未就绪，返回空检索结果", intent_label)  # 向量库不可用警告
        return ""  # 返回空字符串

    @staticmethod
    def _format_docs(docs: list[Document]) -> str:  # 将 Document 列表格式化为可读文本
        if not docs:  # 若无检索结果
            return ""  # 返回空字符串
        parts = []  # 存放格式化后的文本片段
        for i, doc in enumerate(docs, 1):  # 遍历文档并编号（从1开始）
            parts.append(f"[{i}] {doc.page_content}")  # 添加编号和文档内容
        return "\n".join(parts)  # 用换行符拼接所有片段

    def build_store(self, intent_label: str, documents: list[Document]) -> None:  # 构建并保存向量库
        """构建并持久化指定意图的向量库。"""  # 方法文档字符串
        if self.embeddings is None:  # 未提供嵌入模型
            raise RuntimeError("构建向量库需要 Embedding 模型")  # 抛出运行时错误

        store_path = self._get_store_path(intent_label)  # 获取存储目录
        store_path.mkdir(parents=True, exist_ok=True)  # 创建目录
        store = FAISS.from_documents(documents, self.embeddings)  # 从文档列表构建 FAISS 索引
        store.save_local(str(store_path))  # 持久化到磁盘
        self._stores[intent_label] = store  # 更新内存缓存
        logger.info("向量库已保存: %s (%d 文档)", store_path, len(documents))  # 记录构建日志
