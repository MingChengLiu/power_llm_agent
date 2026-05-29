"""电力大语音模型智能体 - 入口程序。"""  # 模块文档字符串，说明本文件是程序入口

from __future__ import annotations  # 启用延迟类型注解，允许前向引用

import argparse  # 命令行参数解析库
import logging  # 日志记录库
import sys  # 系统相关功能，用于修改模块搜索路径
from pathlib import Path  # 面向对象的路径操作库

# 确保可从项目根目录导入 src 包
sys.path.insert(0, str(Path(__file__).resolve().parent))  # 将当前文件所在目录插入 Python 模块搜索路径首位

from src.audio_processor import AudioProcessor  # 导入语音处理模块（ASR）
from src.config import load_config  # 导入配置加载函数
from src.workflow_router import WorkflowRouter  # 导入工作流路由核心类

logging.basicConfig(  # 配置全局日志基础设置
    level=logging.INFO,  # 设置日志级别为 INFO
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",  # 设置日志输出格式
)
logger = logging.getLogger(__name__)  # 获取当前模块的日志记录器


def print_result(result) -> None:  # 定义打印工作流结果的函数，无返回值
    print("\n" + "=" * 60)  # 打印分隔线，便于阅读输出
    print(f"意图标签: {result.intent_label}")  # 打印 LLM-1 识别出的意图标签
    print(f"RAG 检索: {'是' if result.used_rag else '否（other 工作流）'}")  # 打印是否使用了 RAG 检索
    if result.retrieved_docs:  # 若存在检索到的文档内容
        print(f"\n[检索结果]\n{result.retrieved_docs}")  # 打印 RAG 检索结果
    print(f"\n[回答]\n{result.response}")  # 打印 LLM-2 生成的最终回答
    print("=" * 60 + "\n")  # 打印结束分隔线


def run_text_mode(router: WorkflowRouter, query: str) -> None:  # 文字输入模式处理函数
    result = router.run(query)  # 调用工作流路由器处理用户文字查询
    print_result(result)  # 格式化打印处理结果


def run_audio_mode(router: WorkflowRouter, audio_processor: AudioProcessor, path: str) -> None:  # 语音输入模式处理函数
    text = audio_processor.transcribe(path)  # 将语音文件通过 ASR 转为文字
    print(f"[语音转写] {text}")  # 显示语音转写后的文字内容
    result = router.run(text)  # 将转写文字送入工作流处理
    print_result(result)  # 格式化打印处理结果


def run_interactive(router: WorkflowRouter, audio_processor: AudioProcessor) -> None:  # 交互式命令行模式
    print("电力大语音模型智能体（输入 quit 退出）")  # 打印欢迎提示
    print("输入文字问题，或输入 audio:<文件路径> 进行语音输入\n")  # 打印使用说明

    while True:  # 无限循环，持续接收用户输入
        try:  # 捕获键盘中断等异常
            user_input = input(">>> ").strip()  # 读取用户输入并去除首尾空白
        except (EOFError, KeyboardInterrupt):  # 用户按 Ctrl+C 或 Ctrl+D
            print("\n再见！")  # 打印退出问候
            break  # 跳出循环

        if not user_input:  # 若输入为空
            continue  # 跳过本次循环，重新等待输入
        if user_input.lower() in ("quit", "exit", "q"):  # 若用户输入退出命令
            print("再见！")  # 打印退出问候
            break  # 跳出循环

        if user_input.startswith("audio:"):  # 若以 audio: 开头，表示语音输入
            audio_path = user_input[6:].strip()  # 截取 audio: 之后的文件路径
            run_audio_mode(router, audio_processor, audio_path)  # 进入语音处理模式
        else:  # 否则视为普通文字输入
            run_text_mode(router, user_input)  # 进入文字处理模式


def main() -> None:  # 主函数，程序入口逻辑
    parser = argparse.ArgumentParser(description="电力大语音模型智能体")  # 创建命令行参数解析器
    parser.add_argument("--config", default=None, help="配置文件路径")  # 添加配置文件路径参数
    parser.add_argument("--text", "-t", help="文字输入")  # 添加文字输入参数
    parser.add_argument("--audio", "-a", help="语音文件路径")  # 添加语音文件路径参数
    parser.add_argument(  # 添加 demo 模式开关参数
        "--demo",  # 参数名
        action="store_true",  # 出现该参数时值为 True
        help="强制使用 demo 模式（无需下载模型）",  # 参数帮助说明
    )
    args = parser.parse_args()  # 解析命令行参数

    config = load_config(args.config)  # 加载 YAML 配置文件
    if args.demo:  # 若命令行指定了 --demo
        config["demo_mode"] = True  # 强制开启 demo 模式

    logger.info("启动模式: %s", "demo" if config.get("demo_mode") else "production")  # 记录当前运行模式
    router = WorkflowRouter.from_config(config)  # 根据配置初始化工作流路由器
    audio_processor = AudioProcessor(  # 初始化语音处理器
        config=config,  # 传入配置字典
        demo_mode=config.get("demo_mode", False),  # 传入是否为 demo 模式
    )

    if args.text:  # 若指定了文字输入参数
        run_text_mode(router, args.text)  # 执行单次文字查询
    elif args.audio:  # 若指定了语音文件参数
        run_audio_mode(router, audio_processor, args.audio)  # 执行单次语音查询
    else:  # 未指定输入参数
        run_interactive(router, audio_processor)  # 进入交互式模式


if __name__ == "__main__":  # 仅当直接运行本文件时执行
    main()  # 调用主函数
