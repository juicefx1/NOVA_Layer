from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nova_layer.object_workflow.adapters.core_inference_factory import (
        create_core_inference_engine,
        default_sam2_checkpoint,
    )
    from nova_layer.object_workflow.adapters.core_inference_registry import (
        CoreInferenceProviderRegistry,
        build_default_core_inference_registry,
    )
    from nova_layer.object_workflow.adapters.json_project_store import JsonProjectStore
    from nova_layer.object_workflow.adapters.local_matting_extraction import (
        LocalMattingExtractionEngine,
    )
    from nova_layer.object_workflow.adapters.local_precision_extraction import (
        LocalPrecisionExtractionEngine,
    )
    from nova_layer.object_workflow.adapters.mock_core_inference import MockCoreInferenceEngine
    from nova_layer.object_workflow.adapters.mock_operation_executor import MockOperationExecutor
    from nova_layer.object_workflow.adapters.mock_precision_extraction import (
        MockPrecisionExtractionEngine,
    )
    from nova_layer.object_workflow.adapters.precision_extraction_registry import (
        PrecisionExtractionProviderRegistry,
        build_default_precision_extraction_registry,
        create_precision_extraction_engine,
    )
    from nova_layer.object_workflow.adapters.project_migrations import (
        CURRENT_OBJECT_WORKFLOW_SCHEMA_VERSION,
        OBJECT_WORKFLOW_WRITE_SCHEMA_VERSION,
        SUPPORTED_OBJECT_WORKFLOW_SCHEMA_VERSIONS,
        ObjectWorkflowMigrationError,
        ObjectWorkflowMigrationRegistry,
        ObjectWorkflowMigrationResult,
        UnsupportedObjectWorkflowSchemaError,
    )
    from nova_layer.object_workflow.adapters.sam2_core_inference import Sam2CoreInferenceEngine
    from nova_layer.object_workflow.adapters.source_probe import probe_source_bytes

# Preserve the public imports without loading unrelated Qt/ML adapters eagerly.
_EXPORT_MODULES = {
    "core_inference_factory": ("create_core_inference_engine", "default_sam2_checkpoint"),
    "core_inference_registry": (
        "CoreInferenceProviderRegistry", "build_default_core_inference_registry",
    ),
    "json_project_store": ("JsonProjectStore",),
    "local_matting_extraction": ("LocalMattingExtractionEngine",),
    "local_precision_extraction": ("LocalPrecisionExtractionEngine",),
    "mock_core_inference": ("MockCoreInferenceEngine",),
    "mock_operation_executor": ("MockOperationExecutor",),
    "mock_precision_extraction": ("MockPrecisionExtractionEngine",),
    "precision_extraction_registry": (
        "PrecisionExtractionProviderRegistry", "build_default_precision_extraction_registry",
        "create_precision_extraction_engine",
    ),
    "project_migrations": (
        "CURRENT_OBJECT_WORKFLOW_SCHEMA_VERSION", "OBJECT_WORKFLOW_WRITE_SCHEMA_VERSION",
        "SUPPORTED_OBJECT_WORKFLOW_SCHEMA_VERSIONS", "ObjectWorkflowMigrationError",
        "ObjectWorkflowMigrationRegistry", "ObjectWorkflowMigrationResult",
        "UnsupportedObjectWorkflowSchemaError",
    ),
    "sam2_core_inference": ("Sam2CoreInferenceEngine",),
    "source_probe": ("probe_source_bytes",),
}
_EXPORTS = {name: module for module, names in _EXPORT_MODULES.items() for name in names}


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value

__all__ = [
    "CoreInferenceProviderRegistry",
    "CURRENT_OBJECT_WORKFLOW_SCHEMA_VERSION",
    "JsonProjectStore",
    "LocalMattingExtractionEngine",
    "LocalPrecisionExtractionEngine",
    "MockCoreInferenceEngine",
    "MockOperationExecutor",
    "MockPrecisionExtractionEngine",
    "OBJECT_WORKFLOW_WRITE_SCHEMA_VERSION",
    "ObjectWorkflowMigrationError",
    "ObjectWorkflowMigrationRegistry",
    "ObjectWorkflowMigrationResult",
    "PrecisionExtractionProviderRegistry",
    "Sam2CoreInferenceEngine",
    "SUPPORTED_OBJECT_WORKFLOW_SCHEMA_VERSIONS",
    "UnsupportedObjectWorkflowSchemaError",
    "build_default_core_inference_registry",
    "build_default_precision_extraction_registry",
    "create_core_inference_engine",
    "create_precision_extraction_engine",
    "default_sam2_checkpoint",
    "probe_source_bytes",
]
