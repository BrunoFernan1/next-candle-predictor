import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression

from ncp.config import get_settings
from ncp.training.dataset import load_training_data, model_features
from ncp.training.dl_model import DLConfig
from ncp.training.registry import recipe_of, reference_of
from ncp.training.retrain import has_new_month, last_complete_month, parse_recipe, retrain
from tests.test_features import synthetic_bronze

NAME = get_settings()["mlflow"]["registered_model_name"]


def test_parse_recipe():
    kind, (model, scheme) = parse_recipe("random_forest__sem_peso")
    assert (kind, model, scheme.name) == ("arvore", "random_forest", "sem_peso")
    assert parse_recipe("taxa_constante__window_48m")[1][1].name == "window_48m"
    assert parse_recipe("rede__lstm_L10_h64") == ("rede", DLConfig("lstm", 10, 64))


def test_new_month_guard():
    trained = pd.Timestamp("2026-10-16 20:00")
    assert last_complete_month(pd.Timestamp("2026-11-20 10:00")) == pd.Period("2026-10", "M")
    assert not has_new_month(trained, pd.Timestamp("2026-11-30 21:00"))   # outubro ainda tem treino
    assert has_new_month(trained, pd.Timestamp("2026-12-01 02:00"))       # novembro inteiro é novo


@pytest.fixture
def tracking(tmp_path):
    previous = mlflow.get_tracking_uri()
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    exp_id = mlflow.create_experiment("retreino_teste", artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment(experiment_id=exp_id)
    yield MlflowClient(uri)
    mlflow.end_run()
    mlflow.set_tracking_uri(previous)


def register_champion(client, run_tags: dict, metrics: dict | None = None, version_tags: dict | None = None):
    """Simula um champion antigo: versão registrada pela run do holdout (Fases 3/5)."""
    model = LogisticRegression().fit(np.array([[0], [1]]), [0, 1])
    with mlflow.start_run() as run:
        mlflow.set_tags(run_tags)
        mlflow.log_metrics(metrics or {})
        mlflow.sklearn.log_model(model, name="model", registered_model_name=NAME, pip_requirements=[])
    mv = client.search_model_versions(f"name = '{NAME}'")[0]
    client.set_registered_model_alias(NAME, "champion", str(mv.version))
    for k, v in (version_tags or {}).items():
        client.set_model_version_tag(NAME, str(mv.version), k, v)
    return client.get_model_version(NAME, str(mv.version)), run.info.run_id


def test_recipe_and_reference_of_old_champions(tracking):
    mv, run_id = register_champion(tracking, {"stage": "holdout", "vencedor": "random_forest__sem_peso"},
                                   {"random_forest__sem_peso.logloss_n1": 0.69, "taxa_constante__window_48m.logloss_n1": 0.68})
    assert recipe_of(tracking, mv) == "random_forest__sem_peso"
    ref = reference_of(tracking, mv)
    assert ref["run_id"] == run_id and ref["metricas"] == {"logloss_n1": 0.69}
    assert ref["metricas_linha_de_base"] == {"logloss_n1": 0.68} and ref["origem"].startswith("holdout")

    mv2, _ = register_champion(tracking, {"stage": "dl_holdout", "config": "lstm_L10_h64"})
    assert recipe_of(tracking, mv2) == "rede__lstm_L10_h64"


@pytest.fixture(scope="module")
def data():
    return load_training_data(synthetic_bronze(weeks=13))   # set/2026 -> início de dez/2026


@pytest.mark.parametrize("recipe", ["random_forest__sem_peso", "rede__gru_L3_h8"])
def test_retrain_registers_challenger(tracking, data, recipe):
    champion, _ = register_champion(tracking, {"stage": "holdout", "vencedor": recipe},
                                    version_tags={"vence_todas_linhas_de_base": "False",
                                                  "treinado_ate": "2026-09-30 21:00:00"})
    now = pd.Timestamp("2026-12-03 10:00")
    out = retrain(tracking, champion, data, now, n_folds=2)

    new = tracking.get_model_version(NAME, out["version"])
    assert str(tracking.get_registered_model(NAME).aliases["challenger"]) == out["version"]
    assert str(tracking.get_registered_model(NAME).aliases["champion"]) == str(champion.version)   # não promove
    assert new.tags["receita"] == recipe and new.tags["origem"] == "retreino_mensal"
    assert new.tags["vence_todas_linhas_de_base"] == "False"            # herdada da receita
    assert new.tags["retreino_vence_linhas_de_base"] in ("True", "False")
    assert new.tags["treinado_ate"] == str(data["datetime"].max())
    assert "2026-10 a 2026-11" in new.tags["referencia_origem"]          # só meses completos

    ref = reference_of(tracking, new)
    assert ref["run_id"] == out["run_id"] and "logloss_n1" in ref["metricas"] and len(ref["cobertura"]) == 9
    assert recipe_of(tracking, new) == recipe

    py = mlflow.pyfunc.load_model(f"models:/{NAME}/{out['version']}")
    inner = py.unwrap_python_model()
    assert set(inner.coverage_thresholds) == {1, 2, 3}
    rows = data[model_features(data)].tail(5)
    pred = py.predict(rows.astype({c.name: c.type.to_numpy() for c in py.metadata.get_input_schema().inputs}))
    assert list(pred.columns) == ["prob_up_1", "prob_up_2", "prob_up_3"]
    assert ((pred > 0) & (pred < 1)).all().all()
