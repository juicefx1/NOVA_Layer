from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from test_domain import make_project

from nova_layer.adapters.persistence.json_store import JsonProjectStore
from nova_layer.adapters.persistence.migrations import (
    CURRENT_SCHEMA_VERSION,
    MigrationRegistry,
    migrate_1_0_to_1_1,
)


def test_current_schema_version_is_1_5() -> None:
    assert CURRENT_SCHEMA_VERSION == "1.9"


def test_migrate_1_0_to_1_1_sets_version_and_leaves_color_absent() -> None:
    project = make_project()
    manifest = project.model_dump(mode="json")
    manifest["schema_version"] = "1.0"
    manifest.pop("color_settings", None)
    migrated = migrate_1_0_to_1_1(manifest)
    assert migrated["schema_version"] == "1.1"
    assert "color_settings" not in migrated or migrated.get("color_settings") is None


def test_migrate_1_2_to_1_3_preserves_existing_layer_history() -> None:
    project = make_project()
    manifest = project.model_dump(mode="json")
    manifest["schema_version"] = "1.2"
    original_layers = deepcopy(manifest["sequences"])

    result = MigrationRegistry().migrate(manifest)

    assert result.original_version == "1.2"
    assert result.final_version == "1.9"
    assert result.applied_steps == (
        "1.2 → 1.3", "1.3 → 1.4", "1.4 → 1.5", "1.5 → 1.6", "1.6 → 1.7", "1.7 → 1.8", "1.8 → 1.9"
    )
    assert result.manifest["sequences"] == original_layers
    assert manifest["schema_version"] == "1.2"


def test_migrate_1_3_to_1_4_defaults_interior_corrections() -> None:
    manifest = make_project().model_dump(mode="json")
    manifest["schema_version"] = "1.3"
    for sequence in manifest["sequences"]:
        for shot in sequence["shots"]:
            for layer in shot["smart_layers"]:
                layer.pop("mask_corrections", None)

    result = MigrationRegistry().migrate(manifest)

    assert result.applied_steps == (
        "1.3 → 1.4", "1.4 → 1.5", "1.5 → 1.6", "1.6 → 1.7", "1.7 → 1.8", "1.8 → 1.9"
    )
    restored = JsonProjectStore()._load_project_json(json.dumps(result.manifest))
    assert restored.schema_version == "1.9"
    assert restored.sequences[0].shots[0].smart_layers[0].mask_corrections == []


def test_registry_migrates_1_0_to_1_1_preserving_fields() -> None:
    project = make_project()
    original_name = project.name
    shot_count = len(project.sequences[0].shots)
    manifest = project.model_dump(mode="json")
    manifest["schema_version"] = "1.0"
    manifest.pop("color_settings", None)
    before = deepcopy(manifest)

    result = MigrationRegistry().migrate(manifest)
    assert result.original_version == "1.0"
    assert result.final_version == "1.9"
    assert result.applied_steps == (
        "1.0 → 1.1", "1.1 → 1.2", "1.2 → 1.3", "1.3 → 1.4", "1.4 → 1.5", "1.5 → 1.6",
        "1.6 → 1.7", "1.7 → 1.8", "1.8 → 1.9",
    )
    assert result.manifest["name"] == original_name
    assert len(result.manifest["sequences"][0]["shots"]) == shot_count
    assert before["schema_version"] == "1.0"
    restored = JsonProjectStore()._load_project_json(json.dumps(result.manifest))
    assert restored.color_settings is None


def test_migration_chain_0_9_through_1_1() -> None:
    project = make_project()
    legacy = project.model_dump(mode="json")
    legacy["schema_version"] = "0.9"
    legacy["shots"] = legacy.pop("sequences")[0]["shots"]
    legacy.pop("color_settings", None)

    result = MigrationRegistry().migrate(legacy)
    assert result.original_version == "0.9"
    assert result.final_version == "1.9"
    assert result.applied_steps == (
        "0.9 → 1.0", "1.0 → 1.1", "1.1 → 1.2", "1.2 → 1.3", "1.3 → 1.4",
        "1.4 → 1.5", "1.5 → 1.6", "1.6 → 1.7", "1.7 → 1.8", "1.8 → 1.9",
    )
    assert "sequences" in result.manifest
    assert "shots" not in result.manifest


def test_store_load_migrates_1_0_on_disk(tmp_path: Path) -> None:
    project = make_project()
    manifest = project.model_dump(mode="json")
    manifest["schema_version"] = "1.0"
    manifest.pop("color_settings", None)
    package = tmp_path / "Old.nova"
    package.mkdir()
    manifest_path = package / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    store = JsonProjectStore()
    restored = store.load(package)
    assert restored.schema_version == "1.9"
    assert restored.color_settings is None
    assert store.last_migration_steps == (
        "1.0 → 1.1", "1.1 → 1.2", "1.2 → 1.3", "1.3 → 1.4", "1.4 → 1.5", "1.5 → 1.6",
        "1.6 → 1.7", "1.7 → 1.8", "1.8 → 1.9",
    )
    # Source file unchanged until explicit save.
    on_disk = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert on_disk["schema_version"] == "1.0"


def test_migrate_1_4_to_1_5_defaults_recipe_foreground_to_source() -> None:
    manifest = make_project().model_dump(mode="json")
    manifest["schema_version"] = "1.4"
    for sequence in manifest["sequences"]:
        for shot in sequence["shots"]:
            for layer in shot["smart_layers"]:
                layer["alpha_extraction_recipe"].pop("foreground_color", None)

    result = MigrationRegistry().migrate(manifest)

    assert result.applied_steps == (
        "1.4 → 1.5", "1.5 → 1.6", "1.6 → 1.7", "1.7 → 1.8", "1.8 → 1.9",
    )
    restored = JsonProjectStore()._load_project_json(json.dumps(result.manifest))
    assert restored.schema_version == "1.9"
    recipe = restored.sequences[0].shots[0].smart_layers[0].alpha_extraction_recipe
    assert recipe.foreground_color == "source"


def test_migrate_1_5_to_1_6_defaults_temporal_smoothing_off() -> None:
    manifest = make_project().model_dump(mode="json")
    manifest["schema_version"] = "1.5"
    for sequence in manifest["sequences"]:
        for shot in sequence["shots"]:
            for layer in shot["smart_layers"]:
                layer["alpha_extraction_recipe"].pop("temporal_smoothing", None)

    result = MigrationRegistry().migrate(manifest)

    assert result.applied_steps == ("1.5 → 1.6", "1.6 → 1.7", "1.7 → 1.8", "1.8 → 1.9")
    restored = JsonProjectStore()._load_project_json(json.dumps(result.manifest))
    assert restored.schema_version == "1.9"
    recipe = restored.sequences[0].shots[0].smart_layers[0].alpha_extraction_recipe
    assert recipe.temporal_smoothing == "off"


def test_migrate_1_6_to_1_7_defaults_research_prior_off() -> None:
    manifest = make_project().model_dump(mode="json")
    manifest["schema_version"] = "1.6"
    for sequence in manifest["sequences"]:
        for shot in sequence["shots"]:
            for layer in shot["smart_layers"]:
                layer["alpha_extraction_recipe"].pop("research_prior", None)

    result = MigrationRegistry().migrate(manifest)

    assert result.applied_steps == ("1.6 → 1.7", "1.7 → 1.8", "1.8 → 1.9")
    restored = JsonProjectStore()._load_project_json(json.dumps(result.manifest))
    assert restored.schema_version == "1.9"
    recipe = restored.sequences[0].shots[0].smart_layers[0].alpha_extraction_recipe
    assert recipe.research_prior == "off"


def test_migrate_1_7_to_1_8_defaults_input_resample_bilinear() -> None:
    manifest = make_project().model_dump(mode="json")
    manifest["schema_version"] = "1.7"
    for sequence in manifest["sequences"]:
        for shot in sequence["shots"]:
            for layer in shot["smart_layers"]:
                layer["alpha_extraction_recipe"].pop("matting_input_resample", None)

    result = MigrationRegistry().migrate(manifest)

    assert result.applied_steps == ("1.7 → 1.8", "1.8 → 1.9")
    restored = JsonProjectStore()._load_project_json(json.dumps(result.manifest))
    assert restored.schema_version == "1.9"
    recipe = restored.sequences[0].shots[0].smart_layers[0].alpha_extraction_recipe
    assert recipe.matting_input_resample == "bilinear"


def test_migrate_1_8_to_1_9_defaults_subjects_together() -> None:
    manifest = make_project().model_dump(mode="json")
    manifest["schema_version"] = "1.8"
    for sequence in manifest["sequences"]:
        for shot in sequence["shots"]:
            for layer in shot["smart_layers"]:
                layer["alpha_extraction_recipe"].pop("matting_subjects", None)

    result = MigrationRegistry().migrate(manifest)

    assert result.applied_steps == ("1.8 → 1.9",)
    restored = JsonProjectStore()._load_project_json(json.dumps(result.manifest))
    assert restored.schema_version == "1.9"
    recipe = restored.sequences[0].shots[0].smart_layers[0].alpha_extraction_recipe
    assert recipe.matting_subjects == "together"
