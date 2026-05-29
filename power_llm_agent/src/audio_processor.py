"""语音输入处理模块（ASR）。"""  # 模块文档字符串，说明本模块负责语音转文字

from __future__ import annotations  # 启用延迟类型注解

import logging  # 日志库
from pathlib import Path  # 路径操作库
from typing import Any  # 任意类型注解

logger = logging.getLogger(__name__)  # 获取当前模块日志记录器


class AudioProcessor:  # 语音处理器类
    """将语音文件转换为文字，供后续工作流处理。"""  # 类文档字符串

    def __init__(self, config: dict[str, Any] | None = None, demo_mode: bool = False):  # 初始化处理器
        self.config = config or {}  # 保存配置字典，默认空字典
        self.demo_mode = demo_mode  # 是否为 demo 模式
        self._model = None  # ASR 模型实例缓存，延迟加载

    def _load_asr_model(self):  # 延迟加载 ASR 模型（内部方法）
        if self._model is not None:  # 若已加载
            return self._model  # 直接返回缓存

        from .model_loader import resolve_model_path  # 导入模型路径解析函数

        asr_cfg = self.config["models"]["asr"]  # 读取 ASR 模型配置
        model_path = resolve_model_path(asr_cfg["modelscope_id"], asr_cfg["local_path"])  # 获取本地模型路径

        from funasr import AutoModel  # 延迟导入 FunASR 自动模型加载器

        self._model = AutoModel(model=model_path, trust_remote_code=True)  # 加载 ASR 模型并缓存
        return self._model  # 返回模型实例

    def transcribe(self, audio_path: str | Path) -> str:  # 语音转文字对外接口
        """语音转文字。"""  # 方法文档字符串
        audio_path = Path(audio_path)  # 统一转为 Path 对象
        if not audio_path.exists():  # 若音频文件不存在
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")  # 抛出文件未找到异常

        if self.demo_mode:  # demo 模式
            return self._transcribe_demo(audio_path)  # 从同名 txt 读取转写文本

        model = self._load_asr_model()  # 加载 ASR 模型
        result = model.generate(input=str(audio_path))  # 调用模型进行语音识别
        text = self._extract_text(result)  # 从模型输出中提取文字
        logger.info("ASR 转写完成: %s -> %s", audio_path.name, text[:50])  # 记录转写日志
        return text  # 返回转写文字

    @staticmethod
    def _extract_text(result: Any) -> str:  # 从 ASR 模型返回值中提取文本
        if isinstance(result, list) and result:  # 若返回值为非空列表
            item = result[0]  # 取第一个元素
            if isinstance(item, dict):  # 若为字典
                return item.get("text", str(item))  # 优先取 text 字段
            return str(item)  # 否则直接转字符串
        if isinstance(result, dict):  # 若返回值为字典
            return result.get("text", str(result))  # 优先取 text 字段
        return str(result)  # 其他类型直接转字符串

    def _transcribe_demo(self, audio_path: Path) -> str:  # demo 模式语音转写（内部方法）
        """demo 模式：从同名 .txt 文件读取预期转写文本。"""  # 方法文档字符串
        txt_path = audio_path.with_suffix(".txt")  # 构造同名 .txt 文件路径
        if txt_path.exists():  # 若转写文件存在
            text = txt_path.read_text(encoding="utf-8").strip()  # 读取 UTF-8 文本并去空白
            logger.info("demo ASR: 从 %s 读取转写文本", txt_path.name)  # 记录 demo 转写日志
            return text  # 返回转写文本

        raise RuntimeError(  # 无转写文件时抛出错误
            f"demo 模式下请提供同名转写文件: {txt_path}\n"
            "或在文本模式下直接输入问题。"
        )
