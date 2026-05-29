"""从魔塔社区下载 LLM、Embedding、ASR 模型到本地。"""  # 脚本文档字符串，说明用途

from __future__ import annotations  # 启用延迟类型注解

import sys  # 系统模块，用于修改搜索路径
from pathlib import Path  # 路径操作库

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 将项目根目录加入模块搜索路径

from src.config import load_config  # 导入配置加载函数
from src.model_loader import download_from_modelscope  # 导入模型下载函数


def main() -> None:  # 脚本主函数
    config = load_config()  # 加载默认配置文件
    models = config["models"]  # 获取模型配置节

    for name in ("llm", "embedding", "asr"):  # 遍历三类模型
        cfg = models[name]  # 获取该模型的配置项
        print(f"\n>>> 下载 {name}: {cfg['modelscope_id']}")  # 打印下载提示
        path = download_from_modelscope(cfg["modelscope_id"], cfg["local_path"])  # 执行下载
        print(f"    已保存到: {path}")  # 打印保存路径

    print("\n全部模型下载完成。")  # 打印完成提示


if __name__ == "__main__":  # 直接运行脚本时执行
    main()  # 调用主函数
