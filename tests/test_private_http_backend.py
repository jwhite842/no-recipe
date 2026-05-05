import asyncio

import httpx
import pytest

from benchmark_runner.backends.private_http import PrivateHttpBackend


class _FakeAsyncClient:
    def __init__(self, outcomes):
        self._outcomes = list(outcomes)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, *_args, **_kwargs):
        if not self._outcomes:
            raise AssertionError("No fake outcomes left for post() call")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _training_response(status_code: int, payload: dict) -> httpx.Response:
    request = httpx.Request("POST", "http://localhost:5001/v1/training-jobs")
    return httpx.Response(status_code=status_code, request=request, json=payload)


async def _no_sleep(_seconds: float) -> None:
    return None


def test_launch_training_retries_on_transport_timeout(monkeypatch) -> None:
    backend = PrivateHttpBackend(api_key="test-key", api_url="http://localhost:5001")
    timeout_error = httpx.ReadTimeout(
        "timed out",
        request=httpx.Request("POST", "http://localhost:5001/v1/training-jobs"),
    )
    fake_client = _FakeAsyncClient(
        [timeout_error, _training_response(200, {"id": "job-123"})]
    )

    monkeypatch.setattr(
        "benchmark_runner.backends.private_http.httpx.AsyncClient",
        lambda: fake_client,
    )
    monkeypatch.setattr("benchmark_runner.backends.private_http.asyncio.sleep", _no_sleep)

    job_id = asyncio.run(
        backend._launch_training(
            model_name="toolA",
            dataset_name="dataset-1",
            base_model="meta-llama/Llama-3.1-8B-Instruct",
            epochs=1,
            learning_rate=2e-5,
            batch_size=8,
            retries=2,
        )
    )

    assert job_id == "job-123"


def test_launch_training_surfaces_transport_error_details(monkeypatch) -> None:
    backend = PrivateHttpBackend(api_key="test-key", api_url="http://localhost:5001")
    timeout_error = httpx.ReadTimeout(
        "timed out",
        request=httpx.Request("POST", "http://localhost:5001/v1/training-jobs")
    )
    fake_client = _FakeAsyncClient([timeout_error, timeout_error])

    monkeypatch.setattr(
        "benchmark_runner.backends.private_http.httpx.AsyncClient",
        lambda: fake_client,
    )
    monkeypatch.setattr("benchmark_runner.backends.private_http.asyncio.sleep", _no_sleep)

    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(
            backend._launch_training(
                model_name="toolA",
                dataset_name="dataset-1",
                base_model="meta-llama/Llama-3.1-8B-Instruct",
                epochs=1,
                learning_rate=2e-5,
                batch_size=8,
                retries=2,
            )
        )

    message = str(exc_info.value)
    assert "transport error" in message.lower()
    assert "ReadTimeout" in message
    assert "toolA" in message


def test_launch_training_wraps_http_error_with_status_and_body(monkeypatch) -> None:
    backend = PrivateHttpBackend(api_key="test-key", api_url="http://localhost:5001")
    fake_client = _FakeAsyncClient(
        [_training_response(400, {"detail": "invalid base_model"})]
    )

    monkeypatch.setattr(
        "benchmark_runner.backends.private_http.httpx.AsyncClient",
        lambda: fake_client,
    )

    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(
            backend._launch_training(
                model_name="toolA",
                dataset_name="dataset-1",
                base_model="meta-llama/Llama-3.1-8B-Instruct",
                epochs=1,
                learning_rate=2e-5,
                batch_size=8,
                retries=1,
            )
        )

    message = str(exc_info.value)
    assert "status=400" in message
    assert "invalid base_model" in message
