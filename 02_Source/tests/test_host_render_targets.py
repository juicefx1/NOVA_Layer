import json
import sys
from uuid import uuid4

import pytest
from test_host_render_preflight import package as package
from test_host_session import FakeMediaReader
from test_render_commit_validation import candidate as candidate
from test_render_operation import preparation as preparation
from test_render_readiness import ready_input as ready_input

from nova_layer.adapters.persistence.json_store import JsonProjectStore
from nova_layer.domain.models import Project, Sequence
from nova_layer.host.session import HeadlessHostSession, HostSessionError


def test_lists_all_targets_and_preserves_duplicate_names(package, monkeypatch):
    path, shot_id, layer_id = package
    with HeadlessHostSession(media_reader=FakeMediaReader()) as session:
        session.open_project(path)
        project = session.project
        shot = project.sequences[0].shots[0]
        other = shot.model_copy(deep=True)
        other.id = uuid4()
        other.smart_layers[0].id = uuid4()
        second_layer = shot.smart_layers[0].model_copy(deep=True)
        second_layer.id = uuid4()
        shot.smart_layers.append(second_layer)
        project.sequences.append(Sequence(name="Other", shots=[other]))
        before = project.model_dump_json()
        monkeypatch.setattr(session, "render_preflight", lambda **_: pytest.fail("no preflight"))
        monkeypatch.setattr(session._media_reader, "inspect", lambda _: pytest.fail("no media IO"))
        report = session.list_render_targets()
        assert report["target_count"] == 3
        assert report["sequence_count"] == 2 and report["shot_count"] == 2
        assert report["readiness_checked"] is False
        assert [t["layer_id"] for t in report["targets"]] == [
            str(layer_id), str(second_layer.id), str(other.smart_layers[0].id),
        ]
        assert report["targets"][0]["shot_id"] == str(shot_id)
        assert len({t["layer_name"] for t in report["targets"]}) == 1
        assert "ready" not in report["targets"][0]
        report["targets"][0]["recipe"]["mode"] = "neural_onnx"
        assert project.model_dump_json() == before


def test_empty_project_returns_empty_discovery(tmp_path):
    path = tmp_path / "Empty.nova"
    JsonProjectStore().save(Project(name="Empty"), path)
    with HeadlessHostSession(media_reader=FakeMediaReader()) as session:
        session.open_project(path)
        result = session.list_render_targets()
        assert result["targets"] == [] and result["target_count"] == 0


def test_closed_session_cannot_list():
    with pytest.raises(HostSessionError, match="No project"):
        HeadlessHostSession().list_render_targets()


def test_discovered_nonfirst_target_is_independently_checked(package):
    from nova_layer.domain.models import MaturityState

    path, shot_id, layer_id = package
    with HeadlessHostSession(media_reader=FakeMediaReader()) as session:
        session.open_project(path)
        shot = session.project.sequences[0].shots[0]
        other = shot.model_copy(deep=True)
        other.id = uuid4()
        other.smart_layers[0].id = uuid4()
        session.project.sequences.append(Sequence(shots=[other]))
        shot.smart_layers[0].object_identity.maturity_state = MaturityState.HYPOTHESIS
        target = session.list_render_targets()["targets"][1]
        assert session.render_preflight(
            shot_id=other.id, layer_id=other.smart_layers[0].id,
        )["ready"]
        assert target["shot_id"] == str(other.id)
        assert not session.render_preflight(shot_id=shot_id, layer_id=layer_id)["ready"]


def test_cli_target_ids_can_be_used_for_preflight(package, monkeypatch, capsys):
    from nova_layer import host_session

    path, shot_id, layer_id = package
    monkeypatch.setattr(host_session, "HeadlessHostSession",
                        lambda: HeadlessHostSession(media_reader=FakeMediaReader()))
    monkeypatch.setattr(sys, "argv", ["nova-host-session", str(path), "list-render-targets"])
    assert host_session.main() == 0
    targets = json.loads(capsys.readouterr().out)["targets"]
    assert targets[0]["shot_id"] == str(shot_id)
    assert targets[0]["layer_id"] == str(layer_id)
    monkeypatch.setattr(sys, "argv", ["nova-host-session", str(path), "render-preflight",
                                     "--shot-id", targets[0]["shot_id"],
                                     "--layer-id", targets[0]["layer_id"]])
    assert host_session.main() == 0
    assert json.loads(capsys.readouterr().out)["ready"]
