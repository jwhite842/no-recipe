from benchmark_runner.model_names import (
    resolve_huggingface_model_name,
    resolve_private_http_model_name,
    resolve_private_http_training_model_name,
)


# -- Llama 3.1 8B Instruct ----------------------------------------------------

def test_llama_instruct_alias_resolves_to_huggingface_for_local_runtime():
    assert (
        resolve_huggingface_model_name("llama-3.1-8b")
        == "meta-llama/Llama-3.1-8B-Instruct"
    )


def test_llama_instruct_huggingface_id_resolves_to_private_http_alias_for_base_eval():
    assert resolve_private_http_model_name("meta-llama/Llama-3.1-8B-Instruct") == "llama-3.1-8b"


def test_llama_instruct_alias_resolves_to_training_model_name_for_private_http_training():
    assert (
        resolve_private_http_training_model_name("llama-3.1-8b")
        == "meta-llama/Llama-3.1-8B-Instruct"
    )


# -- Llama 3.3 70B Instruct ---------------------------------------------------

def test_llama_70b_resolves_to_huggingface_for_local_runtime():
    assert (
        resolve_huggingface_model_name("llama-3.3-70b")
        == "meta-llama/Llama-3.3-70B-Instruct"
    )


def test_llama_70b_huggingface_id_resolves_to_private_http_alias_for_base_eval():
    assert resolve_private_http_model_name("meta-llama/Llama-3.3-70B-Instruct") == "llama-3.3-70b"
