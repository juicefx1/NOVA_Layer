from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nova_layer.object_workflow.application.service import ObjectWorkflowService
from nova_layer.object_workflow.domain.binary_mask import BinaryMask
from nova_layer.object_workflow.domain.models import Project, WorkflowState

__all__ = [
    "BinaryMask",
    "ObjectWorkflowService",
    "Project",
    "WorkflowState",
]


def __getattr__(name: str) -> Any:
    # Domain/port imports must not initialize desktop image codecs or services.
    if name == "ObjectWorkflowService":
        from nova_layer.object_workflow.application.service import ObjectWorkflowService

        globals()[name] = ObjectWorkflowService
        return ObjectWorkflowService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
