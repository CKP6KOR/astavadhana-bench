"""CLI entry point for AvadhānaBench evaluation runner."""

from __future__ import annotations

from pathlib import Path

import click
import yaml
from rich.console import Console

from avadhanabench.dataset import list_session_ids, load_session_by_id, load_sessions
from avadhanabench.runner import load_result, run_session, save_result
from avadhanabench.scorer import print_score_report, save_score_report, score_session

console = Console()

# Default paths relative to this script
DEFAULT_CONFIG = Path(__file__).parent / "configs" / "default.yaml"
DEFAULT_MODELS = Path(__file__).parent / "configs" / "models.yaml"
DEFAULT_DATA = Path(__file__).parent / "data" / "pilot_sessions.json"
DEFAULT_RESULTS = Path(__file__).parent / "results"


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _build_model_cfg_from_legacy(cfg: dict, model_override: str | None) -> dict:
    """Build a model_cfg dict from the legacy default.yaml format."""
    model_cfg = cfg.get("model", {})
    return {
        "provider": "azure_openai",
        "model": model_override or model_cfg.get("name", "gpt-5"),
        "api_key_env": model_cfg.get("api_key_env", "AZURE_OPENAI_API_KEY"),
        "azure_endpoint": model_cfg.get("azure_endpoint", "https://your-azure-endpoint.openai.azure.com/"),
        "api_version": model_cfg.get("api_version", "2024-10-21"),
        "temperature": model_cfg.get("temperature"),
        "max_tokens": model_cfg.get("max_tokens", 4096),
    }


@click.command()
@click.option(
    "--model",
    default=None,
    help="Model key from models.yaml (e.g. gpt-5, claude-opus-4.5, gemini-3.1-pro).",
)
@click.option(
    "--all-models",
    is_flag=True,
    default=False,
    help="Run the session against ALL models in configs/models.yaml.",
)
@click.option(
    "--session",
    "session_id",
    default=None,
    help="Session ID to run. Omit to run all sessions.",
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to config YAML. Defaults to configs/default.yaml.",
)
@click.option(
    "--models-config",
    "models_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to models.yaml. Defaults to configs/models.yaml.",
)
@click.option(
    "--data",
    "data_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to pilot_sessions.json. Defaults to data/pilot_sessions.json.",
)
@click.option(
    "--results-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Directory to save results. Defaults to results/.",
)
@click.option(
    "--list-sessions",
    is_flag=True,
    default=False,
    help="List available session IDs and exit.",
)
@click.option(
    "--list-models",
    is_flag=True,
    default=False,
    help="List available model keys from models.yaml and exit.",
)
@click.option(
    "--score",
    is_flag=True,
    default=False,
    help="Score existing results instead of running new sessions.",
)
@click.option(
    "--no-judge",
    is_flag=True,
    default=False,
    help="Skip LLM-as-judge scoring (use heuristics for S3/S6/S8).",
)
def main(
    model: str | None,
    all_models: bool,
    session_id: str | None,
    config_path: Path | None,
    models_path: Path | None,
    data_path: Path | None,
    results_dir: Path | None,
    list_sessions: bool,
    list_models: bool,
    score: bool,
    no_judge: bool,
) -> None:
    """AvadhānaBench — Run LLM evaluation sessions."""

    # Load configs
    cfg_path = config_path or DEFAULT_CONFIG
    cfg = _load_yaml(cfg_path) if cfg_path.exists() else {}

    m_path = models_path or DEFAULT_MODELS
    models_yaml = _load_yaml(m_path) if m_path.exists() else {}
    models_cfg = models_yaml.get("models", {})
    judge_cfg = models_yaml.get("judge") if not no_judge else None

    d_path = data_path or Path(cfg.get("paths", {}).get("data", str(DEFAULT_DATA)))
    r_dir = results_dir or Path(cfg.get("paths", {}).get("results", str(DEFAULT_RESULTS)))

    # List models
    if list_models:
        if not models_cfg:
            console.print("[bold red]No models found in models.yaml.[/bold red]")
            return
        console.print("[bold]Available models:[/bold]")
        for key, mcfg in models_cfg.items():
            prov = mcfg.get("provider", "?")
            mod = mcfg.get("model", "?")
            console.print(f"  • [bold]{key}[/bold]  ({prov} → {mod})")
        return

    # List sessions
    if list_sessions:
        ids = list_session_ids(d_path)
        console.print("[bold]Available sessions:[/bold]")
        for sid in ids:
            console.print(f"  • {sid}")
        return

    # Determine which models to run
    if all_models:
        if not models_cfg:
            console.print("[bold red]No models in models.yaml. Cannot use --all-models.[/bold red]")
            raise SystemExit(1)
        model_cfgs_to_run = list(models_cfg.items())
    elif model:
        if model in models_cfg:
            model_cfgs_to_run = [(model, models_cfg[model])]
        else:
            console.print(
                f"[bold red]Error:[/bold red] Model '{model}' not found in models.yaml."
            )
            console.print(
                f"Available: {', '.join(models_cfg.keys())}"
            )
            raise SystemExit(1)
    else:
        # Fallback: use legacy default.yaml single-model config
        model_cfgs_to_run = [("default", _build_model_cfg_from_legacy(cfg, None))]

    # Determine which sessions to run
    if session_id:
        session = load_session_by_id(d_path, session_id)
        if session is None:
            console.print(
                f"[bold red]Error:[/bold red] Session '{session_id}' not found."
            )
            console.print(
                f"Available: {', '.join(list_session_ids(d_path))}"
            )
            raise SystemExit(1)
        sessions_to_run = [session]
    else:
        sessions_to_run = load_sessions(d_path)

    # --- Scoring mode ---
    if score:
        console.print("[bold cyan]═══ Scoring Mode ═══[/bold cyan]")
        # Derive result file stem from --data path if provided, else from session id
        data_stem = d_path.stem if data_path else None
        for model_key, _mcfg in model_cfgs_to_run:
            for sess in sessions_to_run:
                file_stem = data_stem or sess.id
                result_path = r_dir / model_key / f"{file_stem}.json"
                if not result_path.exists():
                    console.print(
                        f"[yellow]No results found: {result_path}. Skipping.[/yellow]"
                    )
                    continue
                result = load_result(result_path)
                report = score_session(
                    session=sess, result=result, judge_cfg=judge_cfg
                )
                print_score_report(report)
                score_path = r_dir / model_key / f"{file_stem}_scores.json"
                save_score_report(report, str(score_path))
        console.print("\n[bold green]Scoring complete.[/bold green]")
        return

    # --- Run mode ---
    total = len(model_cfgs_to_run) * len(sessions_to_run)
    run_num = 0
    for model_key, mcfg in model_cfgs_to_run:
        for sess in sessions_to_run:
            run_num += 1
            console.print(
                f"\n[bold]═══ Run {run_num}/{total}: "
                f"{model_key} × {sess.id} ═══[/bold]"
            )
            try:
                result = run_session(session=sess, model_cfg=mcfg)
                save_result(result, r_dir)
            except Exception as exc:
                console.print(
                    f"[bold red]FAILED: {model_key} × {sess.id} — {exc}[/bold red]"
                )

    console.print("\n[bold green]All runs complete.[/bold green]")


if __name__ == "__main__":
    main()
