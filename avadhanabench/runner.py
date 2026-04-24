"""Evaluation runner — drives multi-turn LLM conversations for AvadhānaBench.

Uses a provider abstraction to run a session as a real-time, turn-by-turn
conversation. Each slot question is sent as a separate user message; the
model replies before the next question is sent.
"""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from .prompts import (
    build_initial_messages,
    build_sarvadharana_preamble,
    build_sarvadharana_question,
    build_user_message,
)
from .providers import ContentFilterError, create_provider
from .schema import (
    SarvadharanaResponse,
    Session,
    SessionResult,
    SlotResponse,
)

console = Console()


# ---------------------------------------------------------------------------
# Session runner
# ---------------------------------------------------------------------------

def run_session(
    session: Session,
    model_cfg: dict,
) -> SessionResult:
    """Run a full Avadhana session against an LLM via a provider.

    Parameters
    ----------
    session : Session
        The session definition to execute.
    model_cfg : dict
        Model configuration dict (from models.yaml). Must include 'provider',
        'model', and provider-specific keys.

    Returns
    -------
    SessionResult
        Complete results including all responses and transcript.
    """
    provider = create_provider(model_cfg)
    model_name = provider.display_name
    max_tokens = model_cfg.get("max_tokens", 4096)

    messages = build_initial_messages()
    result = SessionResult(session_id=session.id, model_name=model_name)

    total_prompt_tokens = 0
    total_completion_tokens = 0

    # ---- Main rounds ----
    num_rounds = len(session.rounds)
    num_slots = len(session.slots)
    total_questions = num_rounds * num_slots

    console.print(
        Panel(
            f"[bold]Session:[/bold] {session.name}\n"
            f"[bold]Model:[/bold] {model_name}\n"
            f"[bold]Provider:[/bold] {model_cfg['provider']}\n"
            f"[bold]Rounds:[/bold] {num_rounds} × {num_slots} slots = "
            f"{total_questions} questions + Sarvadharana",
            title="AvadhānaBench Runner",
            border_style="gold1",
        )
    )

    question_count = 0
    for rnd in session.rounds:
        console.rule(f"[bold cyan]Round {rnd.round_num}[/bold cyan]")

        for question in rnd.questions:
            question_count += 1
            user_msg = build_user_message(
                question.slot_id, question.round_num, question.text
            )
            messages.append(user_msg)

            # Display question
            slot_label = f"[bold]{question.slot_id}[/bold]"
            console.print(
                f"\n  [{question_count}/{total_questions}] "
                f"{slot_label} → ",
                end="",
            )
            console.print(
                Text(question.text[:120] + ("…" if len(question.text) > 120 else ""),
                     style="dim"),
            )

            # Call LLM
            try:
                cr = provider.complete(messages, max_tokens)
            except ContentFilterError as exc:
                console.print(
                    f"    ← [bold red]SKIPPED — content filter blocked this "
                    f"question ({question.slot_id} R{question.round_num})[/bold red]"
                )
                assistant_text = (
                    f"[CONTENT_FILTER_BLOCKED] This question was blocked by "
                    f"the provider's content management policy."
                )
                # Still record the skip so transcript stays aligned
                messages.append({"role": "assistant", "content": assistant_text})
                slot_resp = SlotResponse(
                    slot_id=question.slot_id,
                    round_num=question.round_num,
                    question_text=question.text,
                    response_text=assistant_text,
                    prompt_tokens=0,
                    completion_tokens=0,
                )
                result.responses.append(slot_resp)
                continue

            assistant_text = cr.text
            p_tokens = cr.prompt_tokens
            c_tokens = cr.completion_tokens
            total_prompt_tokens += p_tokens
            total_completion_tokens += c_tokens

            # Record response
            slot_resp = SlotResponse(
                slot_id=question.slot_id,
                round_num=question.round_num,
                question_text=question.text,
                response_text=assistant_text,
                prompt_tokens=p_tokens,
                completion_tokens=c_tokens,
            )
            result.responses.append(slot_resp)

            # Append to conversation
            assistant_msg = {"role": "assistant", "content": assistant_text}
            messages.append(assistant_msg)

            # Display response preview
            preview = assistant_text[:200] + ("…" if len(assistant_text) > 200 else "")
            console.print(f"    ← [green]{preview}[/green]")
            console.print(
                f"    [dim]({p_tokens} prompt + {c_tokens} completion tokens)[/dim]"
            )

    # ---- Sarvadharana recall ----
    if session.sarvadharana:
        console.rule("[bold gold1]Sarvadharana — Full Recall Test[/bold gold1]")

        preamble = build_sarvadharana_preamble()
        messages.append(preamble)

        for sq in session.sarvadharana:
            sq_msg = build_sarvadharana_question(sq.id, sq.prompt)
            messages.append(sq_msg)

            console.print(f"\n  [Recall {sq.id}] ", end="")
            console.print(Text(sq.prompt[:120], style="dim"))

            try:
                cr = provider.complete(messages, max_tokens)
            except ContentFilterError:
                console.print(
                    f"    ← [bold red]SKIPPED — content filter blocked "
                    f"recall question {sq.id}[/bold red]"
                )
                assistant_text = "[CONTENT_FILTER_BLOCKED]"
                messages.append({"role": "assistant", "content": assistant_text})
                sarv_resp = SarvadharanaResponse(
                    question_id=sq.id,
                    prompt=sq.prompt,
                    response_text=assistant_text,
                )
                result.sarvadharana_responses.append(sarv_resp)
                continue

            assistant_text = cr.text
            p_tokens = cr.prompt_tokens
            c_tokens = cr.completion_tokens
            total_prompt_tokens += p_tokens
            total_completion_tokens += c_tokens

            sarv_resp = SarvadharanaResponse(
                question_id=sq.id,
                prompt=sq.prompt,
                response_text=assistant_text,
            )
            result.sarvadharana_responses.append(sarv_resp)

            assistant_msg = {"role": "assistant", "content": assistant_text}
            messages.append(assistant_msg)

            preview = assistant_text[:200] + ("…" if len(assistant_text) > 200 else "")
            console.print(f"    ← [green]{preview}[/green]")

    # ---- Finalize ----
    result.total_prompt_tokens = total_prompt_tokens
    result.total_completion_tokens = total_completion_tokens
    result.transcript = messages

    console.print()
    console.print(
        Panel(
            f"[bold]Total tokens:[/bold] {total_prompt_tokens} prompt + "
            f"{total_completion_tokens} completion = "
            f"{total_prompt_tokens + total_completion_tokens}\n"
            f"[bold]Responses:[/bold] {len(result.responses)} slot + "
            f"{len(result.sarvadharana_responses)} recall",
            title="Session Complete",
            border_style="green",
        )
    )

    return result


# ---------------------------------------------------------------------------
# Result I/O
# ---------------------------------------------------------------------------

def save_result(result: SessionResult, results_dir: str | Path) -> Path:
    """Save a SessionResult to disk as JSON.

    Creates the directory structure: {results_dir}/{model_name}/{session_id}.json

    Returns the path to the saved file.
    """
    results_dir = Path(results_dir)
    model_dir = results_dir / result.model_name.replace("/", "_")
    model_dir.mkdir(parents=True, exist_ok=True)

    out_path = model_dir / f"{result.session_id}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result.model_dump(), f, indent=2, ensure_ascii=False)

    console.print(f"[bold green]Results saved to:[/bold green] {out_path}")
    return out_path


def load_result(path: str | Path) -> SessionResult:
    """Load a SessionResult from a JSON file."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return SessionResult.model_validate(data)
