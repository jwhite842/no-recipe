"""Caching system for benchmark runs - enables idempotent re-runs."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class CacheEntry(BaseModel):
    """A single cache entry with metadata."""
    
    key: str
    value: Any
    created_at: str
    metadata: dict[str, Any] = {}


class CacheManager:
    """
    Manages caching of fine-tune jobs, model IDs, and evaluation results.
    
    Cache structure:
        {output_dir}/cache/
            finetune_jobs.json    - Maps training_set_hash -> job_id
            model_ids.json        - Maps training_set_hash -> fine_tuned_model_id
            eval_results.json     - Maps (model_id, eval_subset_hash) -> metrics
            predictions/          - Raw predictions per dataset
    """
    
    def __init__(self, output_dir: Path):
        self.cache_dir = output_dir / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self._finetune_jobs_path = self.cache_dir / "finetune_jobs.json"
        self._model_ids_path = self.cache_dir / "model_ids.json"
        self._eval_results_path = self.cache_dir / "eval_results.json"
        self._predictions_dir = self.cache_dir / "predictions"
        self._predictions_dir.mkdir(exist_ok=True)
        
        # Load existing caches
        self._finetune_jobs = self._load_cache(self._finetune_jobs_path)
        self._model_ids = self._load_cache(self._model_ids_path)
        self._eval_results = self._load_cache(self._eval_results_path)
    
    def _load_cache(self, path: Path) -> dict[str, Any]:
        """Load a cache file, returning empty dict if not exists."""
        if path.exists():
            with open(path) as f:
                return json.load(f)
        return {}
    
    def _save_cache(self, cache: dict[str, Any], path: Path) -> None:
        """Persist a cache to disk."""
        with open(path, "w") as f:
            json.dump(cache, f, indent=2, default=str)
    
    @staticmethod
    def compute_file_hash(path: Path) -> str:
        """Compute SHA256 hash of a file for cache keys."""
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()[:16]
    
    @staticmethod
    def compute_data_hash(data: list[dict]) -> str:
        """Compute hash of data for cache keys."""
        hasher = hashlib.sha256()
        # Sort keys for deterministic hashing
        serialized = json.dumps(data, sort_keys=True, default=str)
        hasher.update(serialized.encode())
        return hasher.hexdigest()[:16]
    
    def get_cache_key(self, training_set_name: str, training_set_path: Path, base_model: str) -> str:
        """Generate a cache key for a training set + base model combination."""
        file_hash = self.compute_file_hash(training_set_path)
        return f"{training_set_name}_{base_model}_{file_hash}"
    
    # Fine-tune job caching
    def get_finetune_job_id(self, cache_key: str) -> str | None:
        """Get cached fine-tune job ID if exists."""
        entry = self._finetune_jobs.get(cache_key)
        return entry.get("job_id") if entry else None
    
    def set_finetune_job_id(self, cache_key: str, job_id: str) -> None:
        """Cache a fine-tune job ID."""
        self._finetune_jobs[cache_key] = {
            "job_id": job_id,
            "created_at": datetime.now().isoformat(),
        }
        self._save_cache(self._finetune_jobs, self._finetune_jobs_path)
    
    # Model ID caching
    def get_model_id(self, cache_key: str) -> str | None:
        """Get cached fine-tuned model ID if exists."""
        entry = self._model_ids.get(cache_key)
        return entry.get("model_id") if entry else None
    
    def set_model_id(self, cache_key: str, model_id: str, job_id: str | None = None) -> None:
        """Cache a fine-tuned model ID."""
        self._model_ids[cache_key] = {
            "model_id": model_id,
            "job_id": job_id,
            "created_at": datetime.now().isoformat(),
        }
        self._save_cache(self._model_ids, self._model_ids_path)
    
    # Evaluation results caching
    def get_eval_results(self, model_id: str, eval_subset_hash: str) -> dict[str, Any] | None:
        """Get cached evaluation results if exists."""
        key = f"{model_id}_{eval_subset_hash}"
        return self._eval_results.get(key)
    
    def set_eval_results(
        self,
        model_id: str,
        eval_subset_hash: str,
        metrics: dict[str, Any],
        predictions_path: Path | None = None,
    ) -> None:
        """Cache evaluation results."""
        key = f"{model_id}_{eval_subset_hash}"
        self._eval_results[key] = {
            "metrics": metrics,
            "predictions_path": str(predictions_path) if predictions_path else None,
            "created_at": datetime.now().isoformat(),
        }
        self._save_cache(self._eval_results, self._eval_results_path)
    
    # Predictions caching
    def get_predictions_path(self, dataset_name: str) -> Path:
        """Get path for storing/loading predictions for a dataset."""
        return self._predictions_dir / f"{dataset_name}.jsonl"
    
    def predictions_exist(self, dataset_name: str) -> bool:
        """Check if predictions file exists for a dataset."""
        return self.get_predictions_path(dataset_name).exists()
    
    def clear_cache(self) -> None:
        """Clear all cached data."""
        self._finetune_jobs = {}
        self._model_ids = {}
        self._eval_results = {}
        
        for path in [self._finetune_jobs_path, self._model_ids_path, self._eval_results_path]:
            if path.exists():
                path.unlink()
        
        # Clear predictions
        for pred_file in self._predictions_dir.glob("*.jsonl"):
            pred_file.unlink()
