from __future__ import annotations

import os
import re
from dataclasses import dataclass


CONTEXTS = {"baseline": 2048, "compact": 2048, "local-long": 4096, "chat": 32768, "agent": 65536}
GIB = 1024 ** 3
DRAFT_SIZE = 170194016
DRAFT_SHA256 = "48a801d2ea0ff2c1cd6617f26c06a9bd7c876e90168a6d4494cdbbcd7e5963fb"


@dataclass(frozen=True)
class NativeTuning:
    mode: str
    context: int
    threads: int
    auto_gpu: bool

    @classmethod
    def select(cls, mode, physical_cores, *, ram_bytes=None, free_percent=None):
        if mode not in CONTEXTS:
            raise ValueError("Unsupported native tuning profile")
        if type(physical_cores) is not int or not 1 <= physical_cores <= 32:
            raise ValueError("Unsupported native physical core count")
        context = CONTEXTS[mode]
        if mode in {"local-long", "chat", "agent"}:
            minimum_ram, minimum_headroom = {
                "local-long": (16 * GIB, 10 * GIB),
                "chat": (24 * GIB, 12 * GIB),
                "agent": (32 * GIB, 16 * GIB),
            }[mode]
            if (type(ram_bytes) is not int or ram_bytes < minimum_ram
                    or type(free_percent) is not int or not 0 <= free_percent <= 100
                    or ram_bytes * free_percent < minimum_headroom * 100):
                raise ValueError("Requested context lacks conservative memory headroom; choose compact or baseline")
        return cls(mode, context, physical_cores if mode in {"baseline", "local-long"} else max(1, physical_cores // 2),
                   mode in {"chat", "agent"})

    def native_args(self, help_text="", *, draft=None):
        args = ["--ctx-size", str(self.context), "--threads", str(self.threads)]
        if self.mode in {"baseline", "local-long"}:
            if draft is not None:
                raise ValueError("Draft models require an explicit compact, chat or agent tuned profile")
            return args + ["--n-gpu-layers", "0"]
        required = ["--flash-attn", "--cache-type-k", "--cache-type-v"]
        if self.auto_gpu:
            required += ["--fit", "--fit-target", "--fit-ctx", "--n-gpu-layers"]
        if draft is not None:
            required += ["--model-draft", "--spec-type", "--spec-draft-n-max", "--n-gpu-layers-draft"]
        if any(not re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", help_text) for flag in required):
            raise ValueError("Pinned server build does not expose the requested tuning options")
        args += ["--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
        if self.auto_gpu:
            args += ["--n-gpu-layers", "auto", "--fit", "on", "--fit-target", "1024", "--fit-ctx", str(self.context)]
        else:
            args += ["--n-gpu-layers", "0"]
        if draft is not None:
            args += ["--model-draft", str(draft), "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
                     "--n-gpu-layers-draft", "auto" if self.auto_gpu else "0"]
        return args

    def ollama_modelfile(self, base, gpu_layers):
        if not isinstance(base, str) or not re.fullmatch(r"[A-Za-z0-9_./:@-]+", base) or base.startswith("-"):
            raise ValueError("Use an explicit existing local Ollama model name or absolute compatible GGUF path without spaces")
        if type(gpu_layers) is not int or not 0 <= gpu_layers <= 4096:
            raise ValueError("GPU layers must be a measured integer count")
        return (f"FROM {base}\nPARAMETER num_gpu {gpu_layers}\n"
                f"PARAMETER num_thread {self.threads}\nPARAMETER num_ctx {self.context}\n")

    @property
    def ollama_environment(self):
        return {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}


def selected_mode(environ=None):
    environ = os.environ if environ is None else environ
    mode = environ.get("KEYE_NATIVE_TUNING", "baseline")
    if mode not in CONTEXTS:
        raise ValueError("KEYE_NATIVE_TUNING must be baseline, compact, local-long, chat or agent")
    return mode


def verify_context(props, expected, *, draft=False):
    settings = props.get("default_generation_settings") if isinstance(props, dict) else None
    if not isinstance(settings, dict) or type(settings.get("n_ctx")) is not int or settings["n_ctx"] != expected:
        raise ValueError("Effective native context does not match the requested profile")
    if draft and settings.get("speculative") is not True:
        raise ValueError("Native model did not confirm speculative decoding")
