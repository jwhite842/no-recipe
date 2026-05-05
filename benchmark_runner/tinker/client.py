"""Tinker API client - interfaces with https://tinker-docs.thinkingmachines.ai/

The Tinker API uses:
- ServiceClient: main entry point
- TrainingClient: obtained via service_client.create_lora_training_client()
- SamplingClient: obtained via training_client.save_weights_and_get_sampling_client()
"""

import os
from typing import Any, TYPE_CHECKING

from ..model_names import resolve_huggingface_model_name

if TYPE_CHECKING:
    from tinker import ServiceClient as TinkerServiceClient
    from tinker import TrainingClient as TinkerTrainingClient
    from tinker import SamplingClient as TinkerSamplingClient


class TinkerAPIError(Exception):
    """Exception raised when Tinker API returns an error."""
    
    def __init__(self, message: str, status_code: int | None = None, response: dict | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.response = response


class TinkerClient:
    """
    Client wrapper for Tinker API.
    
    See: https://tinker-docs.thinkingmachines.ai/
    
    Usage:
        client = TinkerClient(api_key="...")
        training = client.create_training_client("meta-llama/Llama-3.2-1B", lora_rank=16)
        # ... run training loop ...
        sampling = training.save_and_get_sampling_client("my-weights")
        # ... run inference ...
    """
    
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("TINKER_API_KEY")
        
        if not self.api_key:
            raise ValueError(
                "Tinker API key required. Set TINKER_API_KEY environment variable "
                "or pass api_key parameter. See: https://tinker-docs.thinkingmachines.ai/"
            )
        
        self._service_client: "TinkerServiceClient | None" = None
    
    def _get_service_client(self) -> "TinkerServiceClient":
        """Lazy-load the Tinker ServiceClient."""
        if self._service_client is None:
            try:
                from tinker import ServiceClient
                self._service_client = ServiceClient(api_key=self.api_key)
            except ImportError:
                raise ImportError(
                    "Tinker SDK not installed. Install with: pip install tinker\n"
                    "See: https://tinker-docs.thinkingmachines.ai/"
                )
        return self._service_client
    
    def create_training_client(
        self,
        base_model: str,
        lora_rank: int = 32,
        seed: int | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> "TinkerTrainingWrapper":
        """
        Create a LoRA training client with timeout and retry.
        
        Args:
            base_model: Model identifier (e.g., "meta-llama/Llama-3.2-1B")
            lora_rank: LoRA rank for fine-tuning
            seed: Optional random seed
            timeout: Seconds to wait before retrying (default 60)
            max_retries: Number of attempts (default 3)
            
        Returns:
            TinkerTrainingWrapper for running training
        """
        import logging
        from concurrent.futures import ThreadPoolExecutor, TimeoutError

        logger = logging.getLogger(__name__)
        base_model = resolve_huggingface_model_name(base_model)
        service = self._get_service_client()

        for attempt in range(1, max_retries + 1):
            logger.info(
                "Creating training client for %s (attempt %d/%d)...",
                base_model, attempt, max_retries,
            )
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(
                    service.create_lora_training_client,
                    base_model=base_model,
                    rank=lora_rank,
                    seed=seed,
                )
                try:
                    training_client = future.result(timeout=timeout)
                    logger.info(
                        "Training client ready for %s (attempt %d/%d)",
                        base_model, attempt, max_retries,
                    )
                    return TinkerTrainingWrapper(training_client, base_model)
                except TimeoutError:
                    future.cancel()
                    logger.warning(
                        "Training client creation timed out after %.0fs "
                        "(attempt %d/%d)",
                        timeout, attempt, max_retries,
                    )
                    if attempt == max_retries:
                        raise RuntimeError(
                            f"Failed to create training client for {base_model} "
                            f"after {max_retries} attempts (timeout={timeout}s)"
                        )
                except Exception as e:
                    logger.warning(
                        "Training client creation failed: %s (attempt %d/%d)",
                        e, attempt, max_retries,
                    )
                    if attempt == max_retries:
                        raise
    
    def create_sampling_client(
        self,
        model_path: str | None = None,
        base_model: str | None = None,
    ) -> "TinkerSamplingWrapper":
        """
        Create a sampling client for inference.
        
        Args:
            model_path: Path to saved weights (from training)
            base_model: Base model identifier (for base model inference)
            
        Returns:
            TinkerSamplingWrapper for running inference
        """
        if base_model is not None:
            base_model = resolve_huggingface_model_name(base_model)
        service = self._get_service_client()
        sampling_client = service.create_sampling_client(
            model_path=model_path,
            base_model=base_model,
        )
        return TinkerSamplingWrapper(sampling_client)
    
    def close(self) -> None:
        """Close the client and release the server-side session."""
        import gc
        if self._service_client is not None:
            del self._service_client
            self._service_client = None
            gc.collect()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class TinkerTrainingWrapper:
    """Wrapper around Tinker's TrainingClient with simplified interface."""
    
    def __init__(self, client: "TinkerTrainingClient", base_model: str):
        self._client = client
        self.base_model = base_model
        self._tokenizer = None
    
    def get_tokenizer(self):
        """Get the model's tokenizer."""
        if self._tokenizer is None:
            self._tokenizer = self._client.get_tokenizer()
        return self._tokenizer
    
    def prepare_data(self, messages_list: list[list[dict[str, str]]]) -> list:
        """Tokenize chat messages into ``tinker.Datum`` objects.

        This is pure CPU work (no server round-trip) so it can run while
        a previous batch is in-flight on the Tinker server.
        """
        from tinker import Datum, ModelInput, EncodedTextChunk, TensorData

        tokenizer = self.get_tokenizer()
        data = []

        for messages in messages_list:
            prompt_messages = [m for m in messages if m["role"] != "assistant"]
            assistant_msg = next((m for m in messages if m["role"] == "assistant"), None)
            if assistant_msg is None:
                continue

            prompt_tokens = tokenizer.apply_chat_template(
                prompt_messages, add_generation_prompt=True, tokenize=True,
            )
            completion_tokens = tokenizer.encode(
                assistant_msg["content"], add_special_tokens=False,
            )
            if tokenizer.eos_token_id is not None:
                completion_tokens = completion_tokens + [tokenizer.eos_token_id]

            full_tokens = prompt_tokens + completion_tokens

            if len(full_tokens) < 2:
                continue

            input_tokens = full_tokens[:-1]
            target_tokens = full_tokens[1:]

            prompt_len = len(prompt_tokens)
            weights = [0.0] * (prompt_len - 1) + [1.0] * len(completion_tokens)

            chunk = EncodedTextChunk(tokens=input_tokens)
            model_input = ModelInput(chunks=[chunk])

            datum = Datum(
                model_input=model_input,
                loss_fn_inputs={
                    "target_tokens": TensorData(
                        data=target_tokens,
                        dtype="int64",
                        shape=[len(target_tokens)],
                    ),
                    "weights": TensorData(
                        data=weights,
                        dtype="float32",
                        shape=[len(weights)],
                    ),
                },
            )
            data.append(datum)

        return data

    def submit_forward_backward(self, data: list, loss_fn: str = "cross_entropy"):
        """Submit a forward/backward pass and return the ``APIFuture`` immediately.

        The caller is responsible for calling ``.result()`` on the returned
        future when it needs the output.
        """
        return self._client.forward_backward(data, loss_fn=loss_fn)

    def submit_optim_step(
        self,
        learning_rate: float = 2e-5,
        beta1: float = 0.9,
        beta2: float = 0.999,
        weight_decay: float = 0.01,
    ):
        """Submit an optimizer step and return the ``APIFuture`` immediately."""
        from tinker import AdamParams

        params = AdamParams(
            learning_rate=learning_rate,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
        )
        return self._client.optim_step(params)

    @staticmethod
    def compute_loss_from_result(result, data: list) -> float:
        """Extract mean negative log-likelihood from a resolved forward/backward result."""
        total_weighted_logprobs = 0.0
        total_weights = 0.0

        for i, output in enumerate(result.loss_fn_outputs):
            if "logprobs" in output:
                logprobs = output["logprobs"].to_numpy()
                weights_data = data[i].loss_fn_inputs["weights"].to_numpy()
                total_weighted_logprobs += float((logprobs * weights_data).sum())
                total_weights += float(weights_data.sum())

        if total_weights == 0:
            return 0.0
        return float(-total_weighted_logprobs / total_weights)

    def forward_backward(
        self,
        messages_list: list[list[dict[str, str]]],
        loss_fn: str = "cross_entropy",
    ) -> float:
        """Synchronous convenience wrapper: prepare, submit, wait, compute loss."""
        data = self.prepare_data(messages_list)
        if not data:
            return 0.0

        future = self.submit_forward_backward(data, loss_fn=loss_fn)
        try:
            result = future.result(timeout=600)
        except Exception as exc:
            raise RuntimeError(
                f"forward_backward failed ({type(exc).__name__}): {exc or 'timeout after 600s'}"
            ) from exc

        return self.compute_loss_from_result(result, data)

    def forward(
        self,
        messages_list: list[list[dict[str, str]]],
        loss_fn: str = "cross_entropy",
    ) -> float:
        """Run forward pass only (no gradient computation). Use for validation."""
        data = self.prepare_data(messages_list)
        if not data:
            return 0.0

        future = self._client.forward(data, loss_fn=loss_fn)
        try:
            result = future.result(timeout=600)
        except Exception as exc:
            raise RuntimeError(
                f"forward failed ({type(exc).__name__}): {exc or 'timeout after 600s'}"
            ) from exc

        return self.compute_loss_from_result(result, data)
    
    def optim_step(
        self,
        learning_rate: float = 2e-5,
        beta1: float = 0.9,
        beta2: float = 0.999,
        weight_decay: float = 0.01,
    ) -> None:
        """Apply optimizer step."""
        from tinker import AdamParams
        
        params = AdamParams(
            learning_rate=learning_rate,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
        )
        try:
            self._client.optim_step(params).result(timeout=600)
        except Exception as exc:
            raise RuntimeError(
                f"optim_step failed ({type(exc).__name__}): {exc or 'timeout after 600s'}"
            ) from exc
    
    def save_state(self, name: str) -> str:
        """
        Save model weights.
        
        Args:
            name: Name for the checkpoint
            
        Returns:
            Path to saved weights
        """
        result = self._client.save_state(name).result()
        return result.path
    
    def save_and_get_sampling_client(self, name: str | None = None) -> "TinkerSamplingWrapper":
        """
        Save weights and create a sampling client.
        
        Args:
            name: Optional name for checkpoint
            
        Returns:
            TinkerSamplingWrapper for inference
        """
        sampling_client = self._client.save_weights_and_get_sampling_client(name=name)
        return TinkerSamplingWrapper(sampling_client)


class TinkerSamplingWrapper:
    """Wrapper around Tinker's SamplingClient with simplified interface."""
    
    def __init__(self, client: "TinkerSamplingClient"):
        self._client = client
        self._tokenizer = None
    
    def get_tokenizer(self):
        """Get the model's tokenizer."""
        if self._tokenizer is None:
            self._tokenizer = self._client.get_tokenizer()
        return self._tokenizer

    def _tokenize_prompt(self, messages: list[dict[str, str]]) -> list[int]:
        """Apply the model's chat template to produce prompt token IDs."""
        tokenizer = self.get_tokenizer()
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
        )

    def _eos_stop_ids(self) -> list[int]:
        """Return EOS / end-of-turn token IDs for use as stop conditions."""
        tokenizer = self.get_tokenizer()
        ids: set[int] = set()
        if tokenizer.eos_token_id is not None:
            ids.add(tokenizer.eos_token_id)
        for attr in ("eot_id", "eos_token_id"):
            v = getattr(tokenizer, attr, None)
            if isinstance(v, int):
                ids.add(v)
        if hasattr(tokenizer, "added_tokens_encoder"):
            for tok_str in ("<|eot_id|>", "<|end_of_text|>"):
                tid = tokenizer.added_tokens_encoder.get(tok_str)
                if tid is not None:
                    ids.add(tid)
        return sorted(ids)

    def sample(
        self,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
        messages: list[dict[str, str]] | None = None,
    ) -> str:
        """Generate a completion.

        If *messages* is provided, the chat template is applied directly.
        Otherwise *prompt* is wrapped as a single user message for
        backward compatibility.
        """
        from tinker import ModelInput, EncodedTextChunk, SamplingParams

        if messages is None:
            messages = [{"role": "user", "content": prompt}]

        tokens = self._tokenize_prompt(messages)
        model_input = ModelInput(chunks=[EncodedTextChunk(tokens=tokens)])

        stop_ids = self._eos_stop_ids()
        params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop_ids or stop or [],
        )

        result = self._client.sample(model_input, num_samples=1, sampling_params=params).result()

        if result.sequences:
            generated_tokens = result.sequences[0].tokens
            return self.get_tokenizer().decode(generated_tokens, skip_special_tokens=True)
        return ""

    def score_completion(
        self,
        prompt: str,
        target: str,
        top_k_prompt_logprobs: int = 10,
        messages: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Score a target completion with prompt token logprobs and top-k alternatives.

        If *messages* is provided, the chat template is applied directly.
        Otherwise *prompt* is wrapped as a single user message.
        """
        from tinker import ModelInput, EncodedTextChunk, SamplingParams

        tokenizer = self.get_tokenizer()
        if messages is None:
            messages = [{"role": "user", "content": prompt}]
        prompt_tokens = self._tokenize_prompt(messages)
        completion_tokens = tokenizer.encode(target, add_special_tokens=False)
        full_tokens = prompt_tokens + completion_tokens

        if len(full_tokens) < 2 or not completion_tokens:
            return {
                "prompt_token_count": len(prompt_tokens),
                "completion_token_count": len(completion_tokens),
                "token_stats": [],
            }

        model_input = ModelInput(chunks=[EncodedTextChunk(tokens=full_tokens)])
        result = self._client.sample(
            prompt=model_input,
            num_samples=1,
            sampling_params=SamplingParams(max_tokens=1, temperature=0.0, top_p=1.0),
            include_prompt_logprobs=True,
            topk_prompt_logprobs=top_k_prompt_logprobs,
        ).result()

        prompt_logprobs = list(result.prompt_logprobs or [])
        topk_prompt = list(result.topk_prompt_logprobs or [])
        token_stats: list[dict[str, Any]] = []

        # prompt_logprobs[i] = logprob of token i given tokens 0..i-1,
        # so the completion token at full_tokens[j] has its logprob at prompt_logprobs[j].
        for j in range(len(prompt_tokens), len(full_tokens)):
            token_id = full_tokens[j]
            token_stats.append({
                "token_id": token_id,
                "token_text": tokenizer.decode([token_id], skip_special_tokens=False),
                "logprob": prompt_logprobs[j] if j < len(prompt_logprobs) else None,
                "topk_logprobs": topk_prompt[j] if j < len(topk_prompt) else [],
            })

        observed_logprobs = [
            token_stat["logprob"] for token_stat in token_stats if token_stat["logprob"] is not None
        ]
        mean_logprob = (
            float(sum(observed_logprobs) / len(observed_logprobs))
            if observed_logprobs else None
        )
        return {
            "prompt_token_count": len(prompt_tokens),
            "completion_token_count": len(completion_tokens),
            "token_stats": token_stats,
            "mean_logprob": mean_logprob,
            "mean_loss": float(-mean_logprob) if mean_logprob is not None else None,
        }


class MockTinkerClient(TinkerClient):
    """Mock client for testing without API access."""
    
    def __init__(self):
        self.api_key = "mock-key"
        self._service_client = None
        self._calls: list[dict[str, Any]] = []
        self._weights_counter = 0
    
    def get_calls(self) -> list[dict[str, Any]]:
        """Get all recorded API calls."""
        return self._calls
    
    def create_training_client(
        self,
        base_model: str,
        lora_rank: int = 32,
        seed: int | None = None,
    ) -> "MockTrainingWrapper":
        """Create a mock training client."""
        self._calls.append({
            "method": "create_training_client",
            "base_model": base_model,
            "lora_rank": lora_rank,
        })
        return MockTrainingWrapper(self, base_model)
    
    def create_sampling_client(
        self,
        model_path: str | None = None,
        base_model: str | None = None,
    ) -> "MockSamplingWrapper":
        """Create a mock sampling client."""
        self._calls.append({
            "method": "create_sampling_client",
            "model_path": model_path,
            "base_model": base_model,
        })
        return MockSamplingWrapper(self)
    
    def _increment_weights_counter(self) -> str:
        self._weights_counter += 1
        return f"tinker://mock-weights-{self._weights_counter}"


class _MockFuture:
    """Minimal future returned by mock submit methods."""

    def __init__(self, value):
        self._value = value

    def result(self, timeout=None):
        return self._value


class MockTrainingWrapper:
    """Mock training wrapper for testing."""

    def __init__(self, client: MockTinkerClient, base_model: str):
        self._client = client
        self.base_model = base_model
        self._step = 0
        self._weights_path = None

    # -- async-pipeline API ------------------------------------------------

    def prepare_data(self, messages_list: list[list[dict[str, str]]]) -> list:
        """Mock prepare_data — returns one placeholder datum per message list."""
        return [{"_mock": True} for _ in messages_list]

    def submit_forward_backward(self, data: list, loss_fn: str = "cross_entropy"):
        self._step += 1
        self._client._calls.append({
            "method": "forward_backward",
            "n_samples": len(data),
            "loss_fn": loss_fn,
        })
        mock_loss = max(0.1, 2.0 - self._step * 0.1)
        return _MockFuture(mock_loss)

    def submit_optim_step(
        self,
        learning_rate: float = 2e-5,
        beta1: float = 0.9,
        beta2: float = 0.999,
        weight_decay: float = 0.01,
    ):
        self._client._calls.append({
            "method": "optim_step",
            "learning_rate": learning_rate,
        })
        return _MockFuture(None)

    @staticmethod
    def compute_loss_from_result(result, data: list) -> float:
        return float(result)

    # -- synchronous convenience API (kept for backward compat) -----------

    def forward_backward(
        self,
        messages_list: list[list[dict[str, str]]],
        loss_fn: str = "sft",
    ) -> float:
        """Mock forward_backward - returns decreasing loss."""
        data = self.prepare_data(messages_list)
        future = self.submit_forward_backward(data, loss_fn=loss_fn)
        return self.compute_loss_from_result(future.result(), data)

    def forward(
        self,
        messages_list: list[list[dict[str, str]]],
        loss_fn: str = "sft",
    ) -> float:
        """Mock forward (validation) - returns decreasing loss."""
        data = self.prepare_data(messages_list)
        future = self.submit_forward_backward(data, loss_fn=loss_fn)
        return self.compute_loss_from_result(future.result(), data)

    def optim_step(
        self,
        learning_rate: float = 2e-5,
        beta1: float = 0.9,
        beta2: float = 0.999,
        weight_decay: float = 0.01,
    ) -> None:
        """Mock optim_step."""
        self.submit_optim_step(learning_rate=learning_rate).result()
    
    def save_state(self, name: str) -> str:
        """Mock save_state."""
        self._weights_path = self._client._increment_weights_counter()
        self._client._calls.append({
            "method": "save_state",
            "name": name,
            "path": self._weights_path,
        })
        return self._weights_path
    
    def save_and_get_sampling_client(self, name: str | None = None) -> "MockSamplingWrapper":
        """Mock save and create sampling client."""
        self._weights_path = self._client._increment_weights_counter()
        self._client._calls.append({
            "method": "save_and_get_sampling_client",
            "name": name,
            "path": self._weights_path,
        })
        return MockSamplingWrapper(self._client)


class MockSamplingWrapper:
    """Mock sampling wrapper for testing."""
    
    def __init__(self, client: MockTinkerClient):
        self._client = client
    
    def sample(
        self,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
        messages: list[dict[str, str]] | None = None,
    ) -> str:
        """Mock sample - returns fixed response."""
        self._client._calls.append({
            "method": "sample",
            "prompt_len": len(prompt),
        })
        return "Mock response"

    def score_completion(
        self,
        prompt: str,
        target: str,
        top_k_prompt_logprobs: int = 10,
        messages: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Mock scoring interface used by D3 metrics tests."""
        self._client._calls.append({
            "method": "score_completion",
            "prompt_len": len(prompt),
            "target_len": len(target),
            "top_k_prompt_logprobs": top_k_prompt_logprobs,
        })
        token_count = max(len(target.split()), 1) if target else 0
        token_stats = []
        for _ in range(token_count):
            token_stats.append({
                "token_id": 0,
                "token_text": "mock",
                "logprob": -0.5,
                "topk_logprobs": [
                    (0, -0.5),
                    (1, -1.0),
                    (2, -2.0),
                ],
            })
        mean_logprob = -0.5 if token_stats else None
        return {
            "prompt_token_count": max(len(prompt.split()), 1),
            "completion_token_count": token_count,
            "token_stats": token_stats,
            "mean_logprob": mean_logprob,
            "mean_loss": 0.5 if token_stats else None,
        }
