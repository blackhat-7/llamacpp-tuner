"""Offline verification of Hub polling, release identity and publication rules."""

from copy import deepcopy
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from httpx import ReadTimeout

from llamacpp_tuner.boards import discovery

PIN = "1" * 40
REV = "2" * 40
CATALOG = {"recipes": [{"repo": "studio/known", "revision": PIN}]}


def file(path, size=10, sha="a"):
    return SimpleNamespace(
        rfilename=path, size=size, lfs=SimpleNamespace(sha256=sha * 64)
    )


def model(name, *files, sha=REV, task="text-generation", private=False):
    return SimpleNamespace(
        id=name,
        sha=sha,
        private=private,
        disabled=False,
        pipeline_tag=task,
        siblings=files,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        last_modified=datetime(2026, 3, 1, tzinfo=UTC),
    )


@pytest.fixture
def hub(monkeypatch):
    fake = Mock()
    monkeypatch.setattr(discovery, "HfApi", fake)
    api = fake.return_value
    api.list_models.return_value = []
    return fake


def test_public_gguf_release_detection_and_complete_build_sizes(tmp_path, hub):
    new = model(
        "studio/current",
        file("Q4/model-Q4-00001-of-00002.gguf", 21),
        file("Q4/model-Q4-00002-of-00002.gguf", 33),
        file("model-Q3.gguf", 37),
        file("model-IQ2_S.gguf", 16),
        file("model-Q6-00001-of-00002.gguf"),
        file("MTP/dflash-model-Q8.gguf"),
        file("model-imatrix.gguf"),
        file("model-Engram-IQ4_NL.gguf"),
        file("dspark-model.gguf"),
        file("README.md"),
        SimpleNamespace(rfilename="missing-hash.gguf", size=10, lfs=None),
    )
    known = model("studio/known", file("model-Q4.gguf"), sha=PIN)
    api = hub.return_value
    api.list_models.return_value = [
        known,
        new,
        model("other/model", file("model.gguf")),
        model("studio/ineligible", file("text.gguf"), task="feature-extraction"),
        model("studio/projector", file("mmproj.gguf")),
        model("studio/private", file("secret.gguf"), private=True),
        model("studio/malformed/extra", file("model.gguf")),
    ]
    api.model_info.side_effect = [new, known]
    cache = tmp_path / "data" / "feed.json"
    original = deepcopy(CATALOG)
    assert discovery.read(cache) == {"items": [], "checked_at": None, "errors": []}
    report = discovery.refresh(cache, CATALOG)
    hub.assert_called_once_with(endpoint="https://huggingface.co", token=False)
    assert {c.kwargs["sort"] for c in api.list_models.call_args_list} == {
        "created_at",
        "trending_score",
    }
    assert all(
        c.kwargs["author"] == "studio"
        and c.kwargs["limit"] == 8
        and c.kwargs["filter"] == "gguf"
        for c in api.list_models.call_args_list
    )
    assert api.model_info.call_count == 2
    assert original == CATALOG and not report["errors"]
    assert discovery.read(cache) == report
    [row] = report["items"]
    assert row["repo"] == "studio/current" and row["publisher"] == "studio"
    assert row["source"] == "https://huggingface.co/studio/current/tree/" + REV
    assert row["created_at"] == "2026-01-01T00:00:00+00:00"
    assert row["kind"] == "new" and row["revision"] == REV
    assert row["files"] == [
        "Q4/model-Q4-00001-of-00002.gguf",
        "model-Q3.gguf",
        "model-IQ2_S.gguf",
    ]
    assert row["sizes"] == [54, 37, 16]


def test_old_unlisted_files_and_document_edits_are_not_new_models(tmp_path, hub):
    known = [file("known.gguf"), file("other.gguf")]
    old = model("studio/known", *known, sha=PIN)
    new = model("studio/known", *known, file("README.md"), file("MTP/mtp.gguf"))
    api = hub.return_value
    api.model_info.side_effect = [new, old]
    report = discovery.refresh(tmp_path / "feed.json", CATALOG)
    assert not report["items"] and not report["errors"]
    assert api.model_info.call_args.kwargs["revision"] == PIN


def test_same_size_replacement_addition_removal_and_retired_shard(tmp_path, hub):
    old = model(
        "studio/known",
        file("Q4.gguf"),
        file("missing.gguf"),
        file("model-00001-of-00002.gguf"),
        file("model-00002-of-00002.gguf"),
        sha=PIN,
    )
    new = model(
        "studio/known",
        file("Q4.gguf", sha="b"),
        file("Q5.gguf"),
        file("model-00001-of-00002.gguf"),
    )
    hub.return_value.model_info.side_effect = [new, old]
    [r] = discovery.refresh(tmp_path / "feed.json", CATALOG)["items"]
    assert r["kind"] == "updated" and r["files"] == ["Q4.gguf", "Q5.gguf"]
    assert r["removed"] == ["missing.gguf"]


def test_transient_hub_failure_preserves_last_report_and_redacts_errors(tmp_path, hub):
    cache = tmp_path / "feed.json"
    api = hub.return_value
    api.list_models.side_effect = ReadTimeout("secret")
    api.model_info.return_value = model("studio/known", sha=PIN)
    report = discovery.refresh(cache, CATALOG)
    assert report["errors"] and "secret" not in str(report)
    api.model_info.side_effect = ReadTimeout("secret")
    with pytest.raises(RuntimeError, match="retained"):
        discovery.refresh(cache, CATALOG)
    assert discovery.read(cache) == report


@pytest.mark.parametrize(
    "untrusted",
    [
        model("untrusted/model"),
        model("studio/known", sha="main"),
        model("studio/known", sha="a" * 40),
    ],
)
def test_invalid_identity_or_unresolved_pin_never_enters_feed(tmp_path, hub, untrusted):
    hub.return_value.model_info.return_value = untrusted
    with pytest.raises(RuntimeError, match="retained"):
        discovery.refresh(tmp_path / "feed.json", CATALOG)
