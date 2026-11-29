"""Pydantic models and template-leakage verifier for the TransitIQ evaluation benchmark (§11.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

DifficultyLevel = Literal["easy", "medium", "hard"]
ExpectedStatus = Literal["ok", "clarification_needed", "refused"]
SplitName = Literal["few_shot", "dev", "test"]


class BenchmarkItem(BaseModel):
    """A single question/SQL item in the Text-to-SQL evaluation benchmark (§11.1 PRD)."""

    id: str = Field(description="Unique question identifier (e.g., 'q_0001').")
    template_id: str = Field(description="Query template identifier (e.g., 't_001').")
    split: SplitName = Field(description="Dataset split ('few_shot', 'dev', or 'test').")
    question: str = Field(description="Natural-language question posed to TransitIQ.")
    difficulty: DifficultyLevel = Field(description="Difficulty tier ('easy', 'medium', 'hard').")
    expected_status: ExpectedStatus = Field(
        default="ok",
        description="Expected pipeline status ('ok', 'clarification_needed', or 'refused').",
    )
    gold_sql: str | None = Field(
        default=None,
        description="Verified ground-truth DuckDB SQL query when expected_status is 'ok'.",
    )
    expected_tables: list[str] = Field(
        default_factory=list,
        description="Tables required to answer the question (for Schema-Linking Recall).",
    )
    expected_columns: list[str] = Field(
        default_factory=list,
        description="Table.column references required by gold_sql (for Schema-Linking Recall).",
    )
    order_matters: bool = Field(
        default=False,
        description="Whether row order in the result set matters (True for ORDER BY queries).",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Feature tags (e.g., 'aggregation', 'join', 'window', 'glossary', 'date').",
    )
    notes: str | None = Field(
        default=None,
        description="Optional rationale for refusal/clarification or domain notes.",
    )

    @model_validator(mode="after")
    def _validate_gold_sql_for_status(self) -> BenchmarkItem:
        if self.expected_status == "ok":
            if not self.gold_sql or not self.gold_sql.strip():
                raise ValueError(f"BenchmarkItem '{self.id}' has status 'ok' but empty gold_sql.")
            if not self.expected_tables:
                raise ValueError(
                    f"BenchmarkItem '{self.id}' has status 'ok' but empty expected_tables."
                )
        else:
            if self.gold_sql is not None:
                raise ValueError(
                    f"BenchmarkItem '{self.id}' has status '{self.expected_status}' "
                    "so gold_sql must be None."
                )
        return self


class BenchmarkDataset(BaseModel):
    """Collection of benchmark items with split filtering and template-leakage checks."""

    version: str = "v0"
    items: list[BenchmarkItem]

    def by_split(self, split: SplitName) -> list[BenchmarkItem]:
        """Return all benchmark items belonging to `split`."""
        return [item for item in self.items if item.split == split]

    def verify_no_template_leakage(self) -> list[str]:
        """Verify that no template_id is shared across different splits (§11.1 & §23 PRD).

        Returns a list of violation descriptions (empty list means zero leakage).
        """
        splits_by_template: dict[str, set[SplitName]] = {}
        seen_ids: set[str] = set()
        violations: list[str] = []

        for item in self.items:
            if item.id in seen_ids:
                violations.append(f"Duplicate benchmark item ID '{item.id}'.")
            seen_ids.add(item.id)
            splits_by_template.setdefault(item.template_id, set()).add(item.split)

        for template_id, splits in sorted(splits_by_template.items()):
            if len(splits) > 1:
                splits_str = ", ".join(sorted(splits))
                violations.append(
                    f"Template leakage detected: template_id '{template_id}' "
                    f"appears in multiple splits [{splits_str}]."
                )

        return violations


def save_benchmark_dataset(dataset: BenchmarkDataset, output_dir: Path) -> dict[str, Path]:
    """Verify zero leakage and write full benchmark plus per-split JSON files to `output_dir`."""
    violations = dataset.verify_no_template_leakage()
    if violations:
        raise ValueError("Benchmark validation failed:\n" + "\n".join(violations))

    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    all_path = output_dir / "benchmark_all.json"
    all_path.write_text(
        json.dumps(dataset.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    written["all"] = all_path

    for split_name in ("few_shot", "dev", "test"):
        split_items = dataset.by_split(split_name)
        split_payload = {
            "version": dataset.version,
            "split": split_name,
            "count": len(split_items),
            "items": [item.model_dump(mode="json") for item in split_items],
        }
        split_path = output_dir / f"{split_name}.json"
        split_path.write_text(json.dumps(split_payload, indent=2) + "\n", encoding="utf-8")
        written[split_name] = split_path

    return written


def load_benchmark_dataset(path: Path) -> BenchmarkDataset:
    """Load a BenchmarkDataset from a JSON file (`benchmark_all.json` or a split JSON)."""
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark file not found at {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return BenchmarkDataset.model_validate(
        {
            "version": raw.get("version", "v0"),
            "items": raw["items"],
        }
    )
