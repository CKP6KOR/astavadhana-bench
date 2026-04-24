"""Probe the Azure OpenAI endpoint to discover available deployment names.

Sends a trivial prompt to each candidate name and reports which ones respond.
Usage:
    python discover_models.py
"""

from __future__ import annotations

import os
import sys

import openai
from rich.console import Console
from rich.table import Table

console = Console()

AZURE_ENDPOINT = os.environ.get("AZURE_ENDPOINT", "https://your-azure-endpoint.openai.azure.com/")
API_VERSION = "2024-10-21"

# Candidate deployment names to probe
CANDIDATES = [
    # GPT-5 (confirmed)
    "gpt-5",
    # Claude candidates
    "claude-opus-4-5",
    "claude-opus-4.5",
    "claude-4-opus",
    "claude-sonnet-4",
    "claude",
    "claude-3.5-sonnet",
    "claude-3-opus",
    "claude-opus",
    # Gemini candidates
    "gemini-3.1-pro",
    "gemini-pro-3.1",
    "gemini-pro",
    "gemini",
    "gemini-2.0-flash",
    "gemini-2.5-pro",
    "gemini-1.5-pro",
]


def probe_model(client: openai.AzureOpenAI, deployment: str) -> tuple[str, bool, str]:
    """Try a simple completion against a deployment name.

    Returns (deployment, success, detail).
    """
    try:
        resp = client.chat.completions.create(
            model=deployment,
            messages=[{"role": "user", "content": "Say hello in one word."}],
            max_completion_tokens=32,
        )
        text = (resp.choices[0].message.content or "").strip()[:80]
        return deployment, True, text
    except openai.NotFoundError:
        return deployment, False, "Not found (404)"
    except openai.BadRequestError as exc:
        err = str(exc)
        if "max_tokens" in err or "max_completion_tokens" in err:
            # Model exists but doesn't support max_completion_tokens — try max_tokens
            try:
                resp = client.chat.completions.create(
                    model=deployment,
                    messages=[{"role": "user", "content": "Say hello in one word."}],
                    max_tokens=32,
                )
                text = (resp.choices[0].message.content or "").strip()[:80]
                return deployment, True, f"{text}  [uses max_tokens]"
            except Exception as inner:
                return deployment, False, f"Retry failed: {str(inner)[:100]}"
        if "temperature" in err:
            # Model exists but doesn't like default temperature
            return deployment, True, "Exists (temperature constraint)"
        return deployment, False, f"Bad request: {err[:120]}"
    except openai.AuthenticationError:
        return deployment, False, "Auth error (401)"
    except openai.PermissionDeniedError:
        return deployment, False, "Permission denied (403)"
    except Exception as exc:
        return deployment, False, f"Error: {str(exc)[:120]}"


def main():
    key = os.environ.get("AZURE_OPENAI_API_KEY")
    if not key:
        console.print("[bold red]Set AZURE_OPENAI_API_KEY env var first.[/bold red]")
        sys.exit(1)

    client = openai.AzureOpenAI(
        api_key=key,
        azure_endpoint=AZURE_ENDPOINT,
        api_version=API_VERSION,
    )

    console.print(
        f"[bold]Probing {len(CANDIDATES)} candidate deployments at "
        f"{AZURE_ENDPOINT}…[/bold]\n"
    )

    table = Table(title="Model Discovery Results")
    table.add_column("Deployment", style="bold")
    table.add_column("Status")
    table.add_column("Detail")

    found = []
    for name in CANDIDATES:
        console.print(f"  Probing [cyan]{name}[/cyan]… ", end="")
        dep, ok, detail = probe_model(client, name)
        if ok:
            console.print("[green]✓[/green]")
            table.add_row(dep, "[bold green]FOUND[/bold green]", detail)
            found.append((dep, detail))
        else:
            console.print("[dim]✗[/dim]")
            table.add_row(dep, "[dim]not found[/dim]", f"[dim]{detail}[/dim]")

    console.print()
    console.print(table)

    if found:
        console.print(f"\n[bold green]{len(found)} model(s) discovered:[/bold green]")
        for dep, detail in found:
            console.print(f"  • {dep}  — {detail}")
    else:
        console.print("\n[bold red]No models found. Check API key and endpoint.[/bold red]")


if __name__ == "__main__":
    main()
