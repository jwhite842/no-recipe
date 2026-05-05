"""JSON schema validation evaluator."""

import json
from pathlib import Path
from typing import Any

from ..metrics import MetricResult, extract_json
from ...tinker.inference import InferenceResult


class JsonSchemaEvaluator:
    """
    Evaluates outputs against a JSON schema.
    
    Checks:
    - JSON validity
    - Schema compliance (if schema provided)
    - Required field presence
    - Type correctness
    """
    
    def __init__(
        self,
        schema_path: Path | None = None,
        schema: dict[str, Any] | None = None,
        required_fields: list[str] | None = None,
    ):
        self.schema = schema
        self.required_fields = required_fields or []
        
        if schema_path and schema_path.exists():
            with open(schema_path) as f:
                self.schema = json.load(f)
        
        # Extract required fields from schema if not provided
        if self.schema and not self.required_fields:
            self.required_fields = self.schema.get("required", [])
        
        self._validator = None
        if self.schema:
            try:
                import jsonschema
                self._validator = jsonschema.Draft7Validator(self.schema)
            except ImportError:
                pass
    
    def evaluate(self, results: list[InferenceResult]) -> dict[str, MetricResult]:
        """Evaluate all results against schema."""
        metrics = {}
        
        outputs = [r.output for r in results]
        
        # JSON validity
        valid_count = 0
        parsed_outputs = []
        for output in outputs:
            parsed = extract_json(output)
            parsed_outputs.append(parsed)
            if parsed is not None:
                valid_count += 1
        
        metrics["json_valid_rate"] = MetricResult(
            name="json_valid_rate",
            value=valid_count / len(outputs) if outputs else 0.0,
            count=len(outputs),
            details={"n_valid": valid_count},
        )
        
        # Schema validation (if validator available)
        if self._validator:
            schema_pass_count = 0
            for parsed in parsed_outputs:
                if parsed is not None:
                    errors = list(self._validator.iter_errors(parsed))
                    if not errors:
                        schema_pass_count += 1
            
            metrics["schema_pass_rate"] = MetricResult(
                name="schema_pass_rate",
                value=schema_pass_count / len(outputs) if outputs else 0.0,
                count=len(outputs),
                details={"n_pass": schema_pass_count},
            )
        
        # Required fields check
        if self.required_fields:
            fields_count = 0
            for parsed in parsed_outputs:
                if isinstance(parsed, dict):
                    if all(field in parsed for field in self.required_fields):
                        fields_count += 1
            
            metrics["contains_required_fields_rate"] = MetricResult(
                name="contains_required_fields_rate",
                value=fields_count / len(outputs) if outputs else 0.0,
                count=len(outputs),
                details={
                    "n_with_fields": fields_count,
                    "required_fields": self.required_fields,
                },
            )
        
        return metrics
    
    def validate_single(self, output: str) -> dict[str, Any]:
        """
        Validate a single output.
        
        Returns dict with validation details.
        """
        result = {
            "is_valid_json": False,
            "schema_valid": None,
            "has_required_fields": None,
            "errors": [],
        }
        
        parsed = extract_json(output)
        if parsed is None:
            result["errors"].append("Invalid JSON")
            return result
        
        result["is_valid_json"] = True
        
        if self._validator:
            errors = list(self._validator.iter_errors(parsed))
            result["schema_valid"] = len(errors) == 0
            result["errors"].extend([e.message for e in errors])
        
        if self.required_fields and isinstance(parsed, dict):
            missing = [f for f in self.required_fields if f not in parsed]
            result["has_required_fields"] = len(missing) == 0
            if missing:
                result["errors"].append(f"Missing required fields: {missing}")
        
        return result
