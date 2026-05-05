"""Model-name resolution across the private HTTP backend, Hugging Face, and the cloud adapter."""

from __future__ import annotations


_MODEL_MAPPINGS: tuple[dict[str, str | tuple[str, ...] | None], ...] = (
    {
        "huggingface": "meta-llama/Llama-3.1-8B-Instruct",
        "private_http_training": "meta-llama/Llama-3.1-8B-Instruct",
        "private_http_eval": "llama-3.1-8b",
        "aliases": (
            "llama-3.1-8b",
            "meta-llama/meta-llama-3.1-8b-instruct",
            "meta-llama/llama-3.1-8b-instruct",
        ),
    },
    {
        "huggingface": "meta-llama/Llama-3.1-70B-Instruct",
        "private_http_training": "meta-llama/Llama-3.1-70B-Instruct",
        "private_http_eval": "llama-3.1-70b",
        "aliases": (
            "llama-3.1-70b",
            "meta-llama/meta-llama-3.1-70b-instruct",
            "meta-llama/llama-3.1-70b-instruct",
        ),
    },
    {
        "huggingface": "meta-llama/Llama-3.3-70B-Instruct",
        "private_http_training": "meta-llama/Llama-3.3-70B-Instruct",
        "private_http_eval": "llama-3.3-70b",
        "aliases": (
            "llama-3.3-70b",
            "meta-llama/meta-llama-3.3-70b-instruct",
            "meta-llama/llama-3.3-70b-instruct",
        ),
    },
)


def _lookup_model_mapping(model_name: str) -> dict[str, str | tuple[str, ...] | None] | None:
    normalized = model_name.strip().lower()
    for mapping in _MODEL_MAPPINGS:
        names = {str(mapping["huggingface"]).lower()}
        private_http_name = mapping.get("private_http")
        if private_http_name:
            names.add(str(private_http_name).lower())
        aliases = mapping.get("aliases") or ()
        names.update(str(alias).lower() for alias in aliases)
        if normalized in names:
            return mapping
    return None


def resolve_huggingface_model_name(model_name: str) -> str:
    """Return a Hugging Face model id for local tokenizer / cloud-adapter use."""
    mapping = _lookup_model_mapping(model_name)
    if mapping is None:
        return model_name
    return str(mapping["huggingface"])


def resolve_private_http_model_name(model_name: str) -> str:
    """Return a private HTTP backend-compatible base-eval model name when known."""
    mapping = _lookup_model_mapping(model_name)
    if mapping is None:
        return model_name
    private_http_name = mapping.get("private_http_eval")
    return str(private_http_name) if private_http_name else model_name


def resolve_private_http_training_model_name(model_name: str) -> str:
    """Return a private HTTP backend-compatible training model name when known."""
    mapping = _lookup_model_mapping(model_name)
    if mapping is None:
        return model_name
    private_http_name = mapping.get("private_http_training")
    return str(private_http_name) if private_http_name else model_name
