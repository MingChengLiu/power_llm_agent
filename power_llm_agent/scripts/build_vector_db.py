"""将知识库文本入库为各意图的 FAISS 向量库。"""  # 脚本文档字符串，说明用途

from __future__ import annotations  # 启用延迟类型注解

import sys  # 系统模块，用于修改搜索路径
from pathlib import Path  # 路径操作库

from langchain_core.documents import Document  # LangChain 文档对象
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 递归文本切分器

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 将项目根目录加入模块搜索路径

from src.config import RAG_INTENTS, load_config  # 导入 RAG 意图集合和配置加载
from src.model_loader import load_embeddings  # 导入嵌入模型加载函数
from src.rag_retriever import RAGRetriever  # 导入 RAG 检索器


def load_documents(data_path: Path, intent: str) -> list[Document]:  # 从磁盘加载指定意图的知识库文档
    intent_dir = data_path / intent  # 意图对应的子目录路径
    docs: list[Document] = []  # 初始化文档列表
    if not intent_dir.exists():  # 若目录不存在
        return docs  # 返回空列表

    for file_path in sorted(intent_dir.glob("*.txt")):  # 遍历该目录下所有 .txt 文件
        content = file_path.read_text(encoding="utf-8").strip()  # 读取文件内容并去空白
        if content:  # 若内容非空
            docs.append(  # 创建 Document 对象并加入列表
                Document(
                    page_content=content,  # 文档正文
                    metadata={"source": str(file_path), "intent": intent},  # 元数据：来源路径和意图
                )
            )
    return docs  # 返回文档列表


def main() -> None:  # 脚本主函数
    config = load_config()  # 加载配置文件
    config["demo_mode"] = False  # 强制关闭 demo 模式，使用真实嵌入模型

    data_path = Path(config["knowledge_base"]["data_path"])  # 知识库数据根目录
    embeddings = load_embeddings(config)  # 加载嵌入模型
    retriever = RAGRetriever(  # 创建 RAG 检索器实例
        base_path=config["vector_db"]["base_path"],  # 向量库根路径
        embeddings=embeddings,  # 嵌入模型
        demo_mode=False,  # 非 demo 模式
    )
    splitter = RecursiveCharacterTextSplitter(  # 创建文本切分器
        chunk_size=300,  # 每个文本块最大字符数
        chunk_overlap=50,  # 相邻块重叠字符数
        separators=["\n\n", "\n", "。", "；", " "],  # 切分优先级分隔符
    )

    for intent in RAG_INTENTS:  # 遍历需要 RAG 的4类意图
        raw_docs = load_documents(data_path, intent)  # 加载该意图的原始文档
        if not raw_docs:  # 若无文档
            print(f"[跳过] {intent}: 无知识库文件")  # 打印跳过提示
            continue  # 处理下一个意图

        chunks = splitter.split_documents(raw_docs)  # 将文档切分为小块
        retriever.build_store(intent, chunks)  # 构建并保存 FAISS 向量库
        print(f"[完成] {intent}: {len(chunks)} 个文本块")  # 打印完成信息

    print("\n向量库构建完成。")  # 打印全部完成提示


if __name__ == "__main__":  # 直接运行脚本时执行
    main()  # 调用主函数
