"""本地模型加载（魔塔社区 ModelScope + vLLM GPU 推理）。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def download_from_modelscope(modelscope_id: str, local_path: str) -> str:
    """从魔塔社区下载模型到本地目录。"""
    from modelscope import snapshot_download

    path = Path(local_path)
    path.mkdir(parents=True, exist_ok=True)
    logger.info("正在从魔塔社区下载模型: %s -> %s", modelscope_id, local_path)
    return snapshot_download(modelscope_id, cache_dir=str(path.parent), local_dir=local_path)


def resolve_model_path(modelscope_id: str, local_path: str) -> str:
    """若本地模型不存在则下载，返回可用路径。"""
    path = Path(local_path)
    if path.exists() and any(path.iterdir()):
        return str(path)
    return download_from_modelscope(modelscope_id, local_path)


def _ensure_cuda() -> None:
    """生产模式下要求 GPU，vLLM 推理依赖 CUDA。"""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "未检测到可用 GPU。vLLM 需要 CUDA 环境，请确认已安装 NVIDIA 驱动与 CUDA 版 PyTorch，"
            "或使用 --demo 模式验证工作流。"
        )
    device_name = torch.cuda.get_device_name(0)
    logger.info("使用 GPU: %s", device_name)


def load_llm(config: dict[str, Any]):
    """加载 LLM（vLLM + LangChain），在 GPU 上高速推理。"""
    from langchain_community.llms import VLLM

    llm_cfg = config["models"]["llm"]
    vllm_cfg = llm_cfg.get("vllm", {})
    model_path = resolve_model_path(llm_cfg["modelscope_id"], llm_cfg["local_path"])

    _ensure_cuda()

    vllm_kwargs: dict[str, Any] = {
        "gpu_memory_utilization": vllm_cfg.get("gpu_memory_utilization", 0.9),
    }
    if "max_model_len" in vllm_cfg:
        vllm_kwargs["max_model_len"] = vllm_cfg["max_model_len"]

    logger.info(
        "正在通过 vLLM 加载模型: %s (tensor_parallel=%d, dtype=%s)",
        model_path,
        vllm_cfg.get("tensor_parallel_size", 1),
        vllm_cfg.get("dtype", "auto"),
    )

    return VLLM(
        model=model_path,
        trust_remote_code=True,
        tensor_parallel_size=vllm_cfg.get("tensor_parallel_size", 1),
        dtype=vllm_cfg.get("dtype", "auto"),
        max_new_tokens=llm_cfg.get("max_new_tokens", 1024),
        temperature=llm_cfg.get("temperature", 0.7),
        vllm_kwargs=vllm_kwargs,
    )


def load_embeddings(config: dict[str, Any]):
    """加载中文 Embedding 模型，支持 GPU 加速。"""
    from langchain_huggingface import HuggingFaceEmbeddings

    emb_cfg = config["models"]["embedding"]
    model_path = resolve_model_path(emb_cfg["modelscope_id"], emb_cfg["local_path"])
    device = emb_cfg.get("device", "cuda")

    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            logger.warning("GPU 不可用，Embedding 模型回退到 CPU")
            device = "cpu"

    return HuggingFaceEmbeddings(
        model_name=model_path,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )
