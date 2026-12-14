"""Promoção de modelos e retenção de armazenamento no MLflow Model Registry.

Política (aprovada em 2026-10-18): ficam o champion, o challenger, os N últimos ex-champions
(models.retention.keep_ex_champions) e versões com a tag manter=true. As demais versões são
removidas do registry e seus ARQUIVOS DE MODELO apagados do disco. As runs (métricas, tabelas,
gráficos) são preservadas. Não usa `mlflow gc` geral: ele esvaziaria também a lixeira de runs.

Vale para o modelo de direção e para os modelos de alvos registrados (targets.<alvo>.registered_model_name,
ex.: ger40_h1_candle).

Uso (MLflow rodando):
  python -m ncp.training.registry promote <versão> [--alvo candle_n1]
  python -m ncp.training.registry cleanup            # só simula
  python -m ncp.training.registry cleanup --apply    # executa
"""
import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.utils.file_utils import local_file_uri_to_path

from ncp.config import PROJECT_ROOT, add_instrument_argument, get_settings, instrument_path, set_instrument

ARTIFACTS_ROOT = PROJECT_ROOT / "infra" / "mlflow" / "artifacts"
CACHE_DIR = PROJECT_ROOT / "data" / "walk_forward"   # instrumento padrão (os outros: ncp.config.instrument_path)
EX_CHAMPION_TAG = "ex_champion"
CHAMPION_SINCE_TAG = "champion_desde"
PIN_TAG = "manter"
RECIPE_TAG = "receita"                 # "modelo__peso" (árvores/ingênuos) ou "rede__<config>"
REF_RUN_TAG = "referencia_run_id"      # run com as métricas fora da amostra da versão (retreino)
REF_PREFIX_TAG = "referencia_prefixo"
REF_ORIGIN_TAG = "referencia_origem"
DL_PREFIX = "rede"


# ---------------------------------------------------------------- caminhos e tamanhos
def logged_model_id(mv) -> str | None:
    return mv.source.split("models:/", 1)[1] if mv.source and mv.source.startswith("models:/") else None


def model_dir(client: MlflowClient, model_id: str, artifacts_root: Path) -> Path | None:
    """Pasta local do modelo (…/models/<model_id>), somente se estiver dentro de artifacts_root."""
    location = client.get_logged_model(model_id).artifact_location
    if location.startswith("mlflow-artifacts:/"):
        path = artifacts_root / location.removeprefix("mlflow-artifacts:/").lstrip("/")
    else:
        path = Path(local_file_uri_to_path(location))
    folder = path.parent if path.name == "artifacts" else path
    folder, root = folder.resolve(), artifacts_root.resolve()
    if folder.name != model_id or root not in folder.parents:
        return None
    return folder


def folder_mb(path: Path | None) -> float:
    if path is None or not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


# ---------------------------------------------------------------- receita e referência
def source_run(client: MlflowClient, mv):
    """Run que registrou a versão (holdout das Fases 3/5 ou retreino)."""
    run_id = mv.run_id or client.get_logged_model(logged_model_id(mv)).source_run_id
    return client.get_run(run_id)


def recipe_of(client: MlflowClient, mv) -> str:
    """Como reproduzir o treino da versão. Versões antigas (sem a tag) usam as tags da run do holdout."""
    if RECIPE_TAG in mv.tags:
        return mv.tags[RECIPE_TAG]
    tags = source_run(client, mv).data.tags
    if tags.get("stage") == "holdout":
        return tags["vencedor"]
    if tags.get("stage") == "dl_holdout":
        return f"{DL_PREFIX}__{tags['config']}"
    raise ValueError(f"Versão {mv.version}: receita desconhecida (sem tag '{RECIPE_TAG}' e run sem holdout).")


def reference_of(client: MlflowClient, mv) -> dict:
    """Métricas fora da amostra que acompanham a versão: holdout (Fases 3/5) ou mini walk-forward do retreino."""
    if REF_RUN_TAG in mv.tags:
        run = client.get_run(mv.tags[REF_RUN_TAG])
        prefix, origin = mv.tags[REF_PREFIX_TAG], mv.tags.get(REF_ORIGIN_TAG, "retreino")
    else:
        run = source_run(client, mv)
        recipe = recipe_of(client, mv)
        prefix = DL_PREFIX if recipe.startswith(DL_PREFIX + "__") else recipe
        v = get_settings()["validation"]
        how = "com retreino mensal" if v.get("holdout_monthly") else "com o modelo treinado só com dados anteriores"
        origin = f"holdout (a partir de {v['holdout_start']}, {how})"
    def with_prefix(p: str) -> dict:
        return {k[len(p) + 1:]: v for k, v in run.data.metrics.items() if k.startswith(p + ".")}

    metrics = with_prefix(prefix)
    baseline = get_settings()["performance"]["baseline"]
    try:
        path = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="cobertura.csv")
        coverage = pd.read_csv(path).to_dict("records")
    except Exception:
        coverage = []
    return {"origem": origin, "run_id": run.info.run_id, "experiment_id": run.info.experiment_id,
            "metricas": metrics, "linha_de_base": baseline, "metricas_linha_de_base": with_prefix(baseline),
            "cobertura": coverage}


def candle_reference(client: MlflowClient, mv) -> dict:
    """Métricas fora da amostra de uma versão do formato do candle: o holdout do alvo (versão registrada por
    registrar_alvo.bat; métricas do modelo sem prefixo) ou o mini walk-forward do retreino (prefixo na tag)."""
    s = get_settings()
    if REF_RUN_TAG in mv.tags:
        run = client.get_run(mv.tags[REF_RUN_TAG])
        prefix, origin = mv.tags.get(REF_PREFIX_TAG, ""), mv.tags.get(REF_ORIGIN_TAG, "retreino")
    else:
        run = client.get_run(mv.tags["holdout_run_id"])
        prefix = ""
        v = s["validation"]
        months = mv.tags.get("calibracao_meses", "?")
        how = "sem calibração" if months == "0" else f"e calibração com os {months} meses anteriores"
        origin = f"holdout ({v['holdout_start']} a {v['holdout_end']}, retreino mensal {how})"
    metrics = run.data.metrics

    def of(p: str) -> dict:
        if p:
            return {k[len(p) + 1:]: val for k, val in metrics.items() if k.startswith(p + ".")}
        # sem prefixo: as do próprio modelo (as dos rivais começam com "<receita>." ou "modelo_sem_calibracao."; no
        # holdout de grupos, também "controle.")
        return {k: val for k, val in metrics.items()
                if "__" not in k.split(".")[0] and not k.startswith(("modelo_sem_calibracao.", "controle."))}

    return {"origem": origin, "run_id": run.info.run_id, "experiment_id": run.info.experiment_id,
            "metricas": of(prefix), "linha_de_base": s["performance"]["candle_baseline"],
            "metricas_linha_de_base": of(s["performance"]["candle_baseline"])}


def target_model_names(settings) -> list[str]:
    """Modelos registrados dos alvos alternativos (targets.<alvo>.registered_model_name)."""
    names = [cfg["registered_model_name"] for cfg in settings.get("targets", {}).values() if cfg.get("registered_model_name")]
    return list(dict.fromkeys(names))   # vários alvos podem ser versões do mesmo modelo (ex.: candle_n1 e candle_n123)


# ---------------------------------------------------------------- promoção
def promote(client: MlflowClient, name: str, version: str, champion: str, challenger: str) -> str:
    try:
        old = client.get_model_version_by_alias(name, champion)
    except Exception:
        old = None
    # O MLflow devolve versões como int; aliases/argumentos podem vir como str
    if old is not None and str(old.version) == str(version):
        return f"v{version} já é o {champion}."
    now = datetime.now().isoformat()
    client.set_registered_model_alias(name, champion, str(version))
    client.set_model_version_tag(name, str(version), CHAMPION_SINCE_TAG, now)
    if old is not None:
        client.set_model_version_tag(name, str(old.version), EX_CHAMPION_TAG, now)
    if str(client.get_registered_model(name).aliases.get(challenger)) == str(version):
        client.delete_registered_model_alias(name, challenger)
    return f"v{version} agora é o {champion}" + (f" (anterior: v{old.version} -> {EX_CHAMPION_TAG})" if old else "")


# ---------------------------------------------------------------- retenção
def plan_cleanup(client: MlflowClient, name: str, keep_ex: int, artifacts_root: Path) -> pd.DataFrame:
    # search_model_versions NÃO traz aliases: lê do modelo registrado
    alias_map: dict[str, set] = {}
    for alias, ver in client.get_registered_model(name).aliases.items():
        alias_map.setdefault(str(ver), set()).add(alias)
    versions = client.search_model_versions(f"name = '{name}'")
    ex = sorted((v for v in versions if EX_CHAMPION_TAG in v.tags and str(v.version) not in alias_map),
                key=lambda v: v.tags[EX_CHAMPION_TAG], reverse=True)
    recent_ex = {str(v.version) for v in ex[:keep_ex]}

    rows = []
    for v in versions:
        aliases = alias_map.get(str(v.version), set())
        if aliases:
            reason = "alias " + ",".join(sorted(aliases))
        elif v.tags.get(PIN_TAG, "").lower() == "true":
            reason = f"tag {PIN_TAG}=true"
        elif str(v.version) in recent_ex:
            reason = f"um dos {keep_ex} últimos ex-champions"
        else:
            reason = None
        mid = logged_model_id(v)
        folder = model_dir(client, mid, artifacts_root) if mid else None
        rows.append({"versao": int(v.version), "acao": "manter" if reason else "apagar",
                     "motivo": reason or "fora da política", "model_id": mid,
                     "pasta": str(folder) if folder else None, "mb": round(folder_mb(folder), 3)})
    return pd.DataFrame(rows).sort_values("versao").reset_index(drop=True) if rows else pd.DataFrame()


def apply_cleanup(client: MlflowClient, name: str, plan: pd.DataFrame) -> float:
    freed = 0.0
    protected = {str(v) for v in client.get_registered_model(name).aliases.values()}
    for row in plan[plan["acao"] == "apagar"].itertuples():
        if str(row.versao) in protected:   # trava: versão com alias nunca é apagada
            continue
        client.delete_model_version(name, str(row.versao))
        if row.model_id:
            client.delete_logged_model(row.model_id)
        if row.pasta and Path(row.pasta).exists():
            shutil.rmtree(row.pasta)
            freed += row.mb
    return freed


def walk_forward_cache(client: MlflowClient, experiment_name: str) -> tuple[list[Path], float, bool]:
    """(arquivos .pkl, MB, pode_apagar). Só pode apagar se o holdout desse walk-forward já rodou."""
    files = sorted(instrument_path(CACHE_DIR).glob("*.pkl"))
    mb = sum(f.stat().st_size for f in files) / 1e6
    selection = instrument_path(CACHE_DIR) / "selection.json"
    if not files or not selection.exists():
        return files, mb, False
    wf_id = json.loads(selection.read_text(encoding="utf-8"))["walk_forward_run_id"]
    exp = client.get_experiment_by_name(experiment_name)
    done = client.search_runs([exp.experiment_id],
                              f"tags.stage = 'holdout' AND tags.walk_forward_run_id = '{wf_id}'") if exp else []
    return files, mb, len(done) > 0


# ---------------------------------------------------------------- CLI
def main() -> None:
    from ncp.training.run_baselines import check_mlflow

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("promote")
    p.add_argument("version")
    p.add_argument("--alvo", default=None,
                   help="modelo de um alvo de [targets.<nome>] (registered_model_name); padrão: o de direção")
    c = sub.add_parser("cleanup")
    c.add_argument("--apply", action="store_true")
    for sp in (p, c):
        add_instrument_argument(sp)
    args = parser.parse_args()
    set_instrument(args.instrumento)

    settings = get_settings()
    check_mlflow()
    client = MlflowClient()
    cfg = settings["mlflow"]
    name = cfg["registered_model_name"]

    if args.cmd == "promote":
        if args.alvo:
            name = settings.get("targets", {}).get(args.alvo, {}).get("registered_model_name")
            if not name:
                raise SystemExit(f"O alvo {args.alvo} não tem registered_model_name em [targets.{args.alvo}].")
        print(promote(client, name, args.version, cfg["champion_alias"], cfg["challenger_alias"]))
        return
    cleanup_report(client, settings, args.apply)


def cleanup_report(client: MlflowClient, settings: dict, apply: bool) -> None:
    """Mostra o plano de retenção (modelo de direção + modelos dos alvos); só apaga com apply=True."""
    cfg = settings["mlflow"]
    plans = {}
    pd.set_option("display.width", 200)
    for name in [cfg["registered_model_name"]] + target_model_names(settings):
        try:
            plans[name] = plan_cleanup(client, name, settings["models"]["retention"]["keep_ex_champions"], ARTIFACTS_ROOT)
        except Exception:   # modelo ainda não registrado
            continue
        plan = plans[name]
        print(f"=== Versões de {name} ===")
        print(plan.drop(columns=["model_id", "pasta"]).to_string(index=False) if len(plan) else "(nenhuma)")
        to_free = plan.loc[plan["acao"] == "apagar", "mb"].sum() if len(plan) else 0.0
        print(f"Modelos a apagar: {(plan['acao'] == 'apagar').sum() if len(plan) else 0} ({to_free:.1f} MB)\n")
    files, cache_mb, cache_ok = walk_forward_cache(client, cfg["experiment_name"])
    print(f"Cache do walk-forward: {len(files)} arquivos ({cache_mb:.1f} MB) -> "
          f"{'pode apagar (holdout já rodou)' if cache_ok else 'manter (holdout pendente ou sem cache)'}")

    if not apply:
        print("\nSimulação: nada foi apagado. Use --apply para executar.")
        return
    freed = sum(apply_cleanup(client, name, plan) for name, plan in plans.items() if len(plan))
    if cache_ok:
        for f in files:
            f.unlink()
        freed += cache_mb
    print(f"\nLiberado: {freed:.1f} MB")


if __name__ == "__main__":
    main()
