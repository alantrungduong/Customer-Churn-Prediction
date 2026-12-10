"""Unit tests for register_model.py (artifact URI + guarded manual promotion)."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.scripts.register_model import (
    APPROVAL_TAG,
    PromotionError,
    approve_version,
    build_parser,
    promote_challenger,
    run_model_uri,
)


def _client(aliases, tags=None, champion_version=None):
    client = MagicMock()
    client.get_model_version.return_value = SimpleNamespace(aliases=aliases, tags=tags or {}, version="5")
    if champion_version is None:
        client.get_model_version_by_alias.side_effect = Exception("no champion")
    else:
        client.get_model_version_by_alias.return_value = SimpleNamespace(version=champion_version)
    return client


def test_register_uri_uses_config_model_name():
    assert run_model_uri("r1", {"model": {"name": "xgboost_churn"}}) == "runs:/r1/xgboost_churn"
    assert run_model_uri("r1", {"model": {"name": "x"}}, artifact_name="other") == "runs:/r1/other"


def test_promote_requires_challenger_alias():
    client = _client(aliases=["staging"], tags={APPROVAL_TAG: "alice"})
    with pytest.raises(PromotionError, match="challenger"):
        promote_challenger(client, "m", "5")
    client.set_registered_model_alias.assert_not_called()


def test_promote_requires_approval_tag():
    client = _client(aliases=["challenger"], tags={})
    with pytest.raises(PromotionError, match=APPROVAL_TAG):
        promote_challenger(client, "m", "5")
    client.set_registered_model_alias.assert_not_called()


def test_promote_moves_champion_when_preconditions_hold():
    client = _client(aliases=["challenger"], tags={APPROVAL_TAG: "alice"}, champion_version="3")
    previous = promote_challenger(client, "m", "5")
    assert previous == "3"
    client.set_registered_model_alias.assert_called_once_with(name="m", alias="champion", version="5")
    client.delete_registered_model_alias.assert_called_once_with(name="m", alias="challenger")


def test_approve_only_challenger_and_nonempty_reviewer():
    with pytest.raises(PromotionError):
        approve_version(_client(aliases=["challenger"]), "m", "5", "  ")
    with pytest.raises(PromotionError):
        approve_version(_client(aliases=[]), "m", "5", "bob")
    client = _client(aliases=["challenger"])
    approve_version(client, "m", "5", "bob")
    client.set_model_version_tag.assert_called_once_with(name="m", version="5", key=APPROVAL_TAG, value="bob")


def test_set_alias_cannot_assign_champion():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["set-alias", "--model-name", "m", "--version", "1", "--alias", "champion"])
