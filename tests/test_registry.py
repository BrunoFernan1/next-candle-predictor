from pathlib import Path

import mlflow
import numpy as np
import pytest
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression

from ncp.training.registry import apply_cleanup, plan_cleanup, promote

NAME = "modelo_teste"


@pytest.fixture
def registry(tmp_path):
    """MLflow temporário (SQLite + artefatos em tmp_path) com 6 versões registradas."""
    previous = mlflow.get_tracking_uri()
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    artifacts = tmp_path / "artifacts"
    exp_id = mlflow.create_experiment("teste", artifact_location=artifacts.as_uri())
    model = LogisticRegression().fit(np.array([[0], [1]]), [0, 1])
    for _ in range(6):
        with mlflow.start_run(experiment_id=exp_id):
            mlflow.sklearn.log_model(model, name="model", registered_model_name=NAME, pip_requirements=[])
    with mlflow.start_run(experiment_id=exp_id) as trash:
        mlflow.log_text("x", "a.txt")
    client = MlflowClient(uri)
    client.delete_run(trash.info.run_id)
    yield client, artifacts, trash.info.run_id
    mlflow.set_tracking_uri(previous)


def test_promote_marks_previous_champion(registry):
    client, _, _ = registry
    promote(client, NAME, "1", "champion", "challenger")
    client.set_registered_model_alias(NAME, "challenger", "2")
    msg = promote(client, NAME, "2", "champion", "challenger")
    assert "anterior: v1" in msg
    assert str(client.get_model_version_by_alias(NAME, "champion").version) == "2"
    assert "ex_champion" in client.get_model_version(NAME, "1").tags
    assert "challenger" not in client.get_model_version(NAME, "2").aliases  # promovido deixa de ser challenger
    assert "já é" in promote(client, NAME, "2", "champion", "challenger")


def test_cleanup_policy_and_apply(registry):
    client, artifacts, trash_id = registry
    for v in ("1", "2", "3", "4"):
        promote(client, NAME, v, "champion", "challenger")   # champion v4; ex: v1, v2, v3
    client.set_registered_model_alias(NAME, "challenger", "6")
    client.set_model_version_tag(NAME, "5", "manter", "true")

    plan = plan_cleanup(client, NAME, keep_ex=2, artifacts_root=artifacts)
    actions = dict(zip(plan["versao"], plan["acao"]))
    assert actions == {1: "apagar", 2: "manter", 3: "manter", 4: "manter", 5: "manter", 6: "manter"}
    assert plan["pasta"].notna().all()

    folder_v1 = Path(plan.loc[plan["versao"] == 1, "pasta"].iloc[0])
    assert folder_v1.exists()
    apply_cleanup(client, NAME, plan)

    assert not folder_v1.exists()
    remaining = {int(v.version) for v in client.search_model_versions(f"name = '{NAME}'")}
    assert remaining == {2, 3, 4, 5, 6}
    for p in plan.loc[plan["versao"] != 1, "pasta"]:
        assert Path(p).exists()
    # a lixeira de runs não é esvaziada
    assert client.get_run(trash_id).info.lifecycle_stage == "deleted"


def test_aliased_version_is_never_deleted(registry):
    client, artifacts, _ = registry
    promote(client, NAME, "3", "champion", "challenger")
    plan = plan_cleanup(client, NAME, keep_ex=2, artifacts_root=artifacts)
    plan["acao"] = "apagar"   # plano adulterado: a trava do apply deve proteger o champion
    apply_cleanup(client, NAME, plan)
    assert str(client.get_model_version_by_alias(NAME, "champion").version) == "3"


def test_paths_outside_root_are_never_deleted(registry, tmp_path):
    client, _, _ = registry
    plan = plan_cleanup(client, NAME, keep_ex=2, artifacts_root=tmp_path / "outra_pasta")
    assert plan["pasta"].isna().all()   # fora da raiz permitida -> sem pasta para apagar
