"""Patch exported Qwen tokenizer metadata without touching the checkpoint."""

import json
import tempfile
from pathlib import Path


def prepare_tokenizer_copy(model: str, enabled: bool, cache_root: Path | None = None) -> str:
    source = Path(model).expanduser()
    config_path = source / "tokenizer_config.json"
    if not enabled or not source.is_dir() or not config_path.is_file():
        return model
    values = json.loads(config_path.read_text(encoding="utf-8"))
    if values.get("fix_mistral_regex") is True:
        return model
    if cache_root:
        cache_root.mkdir(parents=True, exist_ok=True)
    target = Path(tempfile.mkdtemp(prefix="ophthflowbench-tokenizer-", dir=cache_root))
    for entry in source.iterdir():
        if entry.name != "tokenizer_config.json":
            (target / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
    values["fix_mistral_regex"] = True
    (target / "tokenizer_config.json").write_text(
        json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return str(target)
