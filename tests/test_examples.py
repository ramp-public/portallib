from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
from torch import nn

ROOT = Path(__file__).parents[1]
EXAMPLES = ROOT / "examples"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))


def load_example(name: str) -> ModuleType:
    path = EXAMPLES / name
    spec = importlib.util.spec_from_file_location(f"test_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_training_example_starts_only_from_raw_source_bases() -> None:
    example = load_example("train_example.py")

    assert example.DATASET_REVISION == "ffc3c0e44f529bf64a5ae62ed5db090952db97ea"
    assert tuple(base.model_id for base in example.SOURCE_BASES) == (
        "Qwen/Qwen3-1.7B",
        "Qwen/Qwen3-4B",
    )
    assert example.TRAINING_CONFIG.epochs == 12
    assert example.TRAINING_CONFIG.source_steps_per_epoch == 500


def test_refit_example_uses_published_source_artifact_and_raw_target() -> None:
    example = load_example("refit_example.py")

    assert example.DATASET_REVISION == "ffc3c0e44f529bf64a5ae62ed5db090952db97ea"
    assert example.SOURCE_ARTIFACT == "RampPublic/portal-qwen3-4b"
    assert example.SOURCE_ARTIFACT_REVISION == "v0.2.0"
    assert example.TARGET_BASE.model_id == "Qwen/Qwen3-8B"
    assert example.REFIT_MAX_EXAMPLES == 1000


def test_evaluation_example_uses_published_artifact_and_matching_base() -> None:
    example = load_example("evaluate_example.py")

    assert example.DATASET_REVISION == "ffc3c0e44f529bf64a5ae62ed5db090952db97ea"
    assert example.PORTAL_ARTIFACT == "RampPublic/portal-qwen3-8b"
    assert example.PORTAL_ARTIFACT_REVISION == "v0.2.0"
    assert example.BASE.model_id == "Qwen/Qwen3-8B"
    assert example.EVAL_BATCH_SIZE == 8


def test_base_recipe_forwards_host_loading_controls_without_bulk_device_move(monkeypatch) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from portallib.runtime import BaseModelSpec, load_base

    calls: dict[str, object] = {}

    class FakeTokenizer:
        pad_token_id = 0
        eos_token = "<eos>"

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))
            self.to_calls = 0

        def to(self, *args, **kwargs):
            self.to_calls += 1
            return self

    model = FakeModel()

    def load_tokenizer(model_id: str, **kwargs: object) -> FakeTokenizer:
        calls["tokenizer"] = (model_id, kwargs)
        return FakeTokenizer()

    def load_model(model_id: str, **kwargs: object) -> FakeModel:
        calls["model"] = (model_id, kwargs)
        return model

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load_model)
    recipe = BaseModelSpec(
        "example/base",
        "exact-revision",
        module_paths={"q": "self_attn.q_proj"},
        dtype="float32",
        device_map="cuda",
        max_memory={0: "20GiB"},
        attn_implementation="sdpa",
    )

    base = load_base(recipe, device=torch.device("cpu"), dtype=torch.bfloat16)

    assert base.model is model
    assert calls["tokenizer"] == ("example/base", {"revision": "exact-revision"})
    assert calls["model"] == (
        "example/base",
        {
            "revision": "exact-revision",
            "dtype": "float32",
            "device_map": "cuda",
            "max_memory": {0: "20GiB"},
            "attn_implementation": "sdpa",
        },
    )
    assert model.to_calls == 0
    assert base.module_paths == {"q": "self_attn.q_proj"}


def test_multimodal_base_recipe_uses_processor_tokenizer_and_explicit_topology(monkeypatch) -> None:
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    from portallib.runtime import BaseModelSpec, load_base

    calls: dict[str, object] = {}

    class FakeTokenizer:
        pad_token_id = None
        pad_token = None
        eos_token = "<eos>"

    class FakeProcessor:
        tokenizer = FakeTokenizer()

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))

    model = FakeModel()

    def load_processor(model_id: str, **kwargs: object) -> FakeProcessor:
        calls["processor"] = (model_id, kwargs)
        return FakeProcessor()

    def load_model(model_id: str, **kwargs: object) -> FakeModel:
        calls["model"] = (model_id, kwargs)
        return model

    monkeypatch.setattr(AutoProcessor, "from_pretrained", load_processor)
    monkeypatch.setattr(AutoModelForMultimodalLM, "from_pretrained", load_model)
    recipe = BaseModelSpec(
        "google/gemma-4-E2B",
        "exact-revision",
        layer_path="model.language_model.layers",
        loader="multimodal_lm",
        allow_heterogeneous_targets=True,
    )

    base = load_base(recipe, device=torch.device("cpu"), dtype=torch.float32)

    assert calls["processor"] == ("google/gemma-4-E2B", {"revision": "exact-revision"})
    assert calls["model"] == (
        "google/gemma-4-E2B",
        {"revision": "exact-revision", "dtype": torch.float32},
    )
    assert base.tokenizer.pad_token == "<eos>"
    assert base.layer_path == "model.language_model.layers"
    assert base.allow_heterogeneous_targets is True


def test_base_recipe_uses_an_explicit_known_pad_token(monkeypatch) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from portallib.runtime import BaseModelSpec, load_base

    class FakeTokenizer:
        pad_token = None
        eos_token = "<eos>"

        @property
        def pad_token_id(self) -> int | None:
            return 7 if self.pad_token == "<pad>" else None

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))

    tokenizer = FakeTokenizer()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_args, **_kwargs: tokenizer)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *_args, **_kwargs: FakeModel())

    base = load_base(
        BaseModelSpec("example/base", pad_token="<pad>"),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert base.tokenizer.pad_token == "<pad>"
    assert base.tokenizer.pad_token_id == 7


def test_base_recipe_rejects_an_unknown_explicit_pad_token(monkeypatch) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from portallib.runtime import BaseModelSpec, load_base

    class FakeTokenizer:
        pad_token = None
        eos_token = "<eos>"
        pad_token_id = None

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_args, **_kwargs: FakeTokenizer())
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *_args, **_kwargs: nn.Linear(1, 1))

    with pytest.raises(ValueError, match="does not recognize configured pad token"):
        load_base(
            BaseModelSpec("example/base", pad_token="<missing>"),
            device=torch.device("cpu"),
            dtype=torch.float32,
        )


def test_cuda_context_initialization_is_guarded_and_device_scoped(monkeypatch) -> None:
    from portallib import runtime

    calls: list[object] = []

    class DeviceContext:
        def __enter__(self):
            calls.append("enter")

        def __exit__(self, *_args):
            calls.append("exit")

    monkeypatch.setattr(runtime.torch.cuda, "device", lambda device: calls.append(device) or DeviceContext())
    monkeypatch.setattr(runtime.torch.cuda, "init", lambda: calls.append("init"))
    monkeypatch.setattr(runtime.torch, "zeros", lambda size, *, device: calls.append((size, device)))

    runtime._initialize_cuda_context(torch.device("cpu"))
    assert calls == []

    cuda = torch.device("cuda:2")
    runtime._initialize_cuda_context(cuda)
    assert calls == [cuda, "enter", "init", (1, cuda), "exit"]


def test_export_example_pins_published_artifact_and_task() -> None:
    example = load_example("export_example.py")

    assert example.PORTAL_ARTIFACT == "RampPublic/portal-qwen3-4b"
    assert example.PORTAL_ARTIFACT_REVISION == "v0.2.0"
    assert example.TASK == "rte"
