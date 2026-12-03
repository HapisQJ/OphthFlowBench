# HuatuoGPT-Vision 推理依赖

此目录只保留原 `vLLM/medicine/HuatuoGPT-Vision/llava/` 中运行 7B Qwen2 版本所需的六个模块，不包含训练代码、权重或旧测评循环。模型来自 FreedomIntelligence/HuatuoGPT-Vision-7B；原目录 README 指向项目 HuatuoGPT-Vision。

来源文件、SHA-256 和修改记录见项目的 `docs/source_manifest.json`。保留原文件版权与 Apache-2.0 头，以及 Apache-2.0 许可证文本。私有命名空间替换避免与其他 `llava` 包冲突。`llava_qwen2.py` 的 forward 增加生成参数转发，以兼容 transformers 4.57.6 的 `cache_position` 等参数；此变更有随机小模型 CPU 生成回归测试。推理入口重新整理在 `backends/huatuo.py`。

仅支持原目录的 7B Qwen2 架构，未迁入 34B Yi/LLaMA 模型定义。它使用自定义视觉编码器与生成方法，不可直接替换为普通 Hugging Face LLaVA。视觉编码器的 `./vit/...` 路径相对于本地模型快照解析。
