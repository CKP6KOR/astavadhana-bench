# AvadhānaBench

**A Multi-Thread Cognitive Texture Benchmark for LLMs** — inspired by the 2,000-year-old Indian tradition of *Ashtavadhana*, where a scholar simultaneously engages 8 challengers testing different cognitive modes.

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your Azure OpenAI API key

```bash
# Linux / macOS
export AZURE_OPENAI_API_KEY="your-azure-api-key"

# Windows (PowerShell)
$env:AZURE_OPENAI_API_KEY = "your-azure-api-key"
```

### 3. List available sessions

```bash
python run_bench.py --list-sessions
```

### 4. Run a session

```bash
# Run a specific session
python run_bench.py --model gpt-5 --session session_01

# Run all sessions (uses default model from config: gpt-5)
python run_bench.py

# Override temperature and max tokens
python run_bench.py --model gpt-5 --temperature 0.5 --max-tokens 2048
```

### 5. View results

Results are saved to `results/{model_name}/{session_id}.json` as structured JSON containing:
- All slot responses (per round)
- Sarvadharana recall responses
- Token usage statistics
- Full conversation transcript

## Project Structure

```
Astavadhana/
├── avadhanabench/
│   ├── __init__.py          # Package init
│   ├── schema.py            # Pydantic data models
│   ├── dataset.py           # JSON dataset loader
│   ├── prompts.py           # System prompt & message builder
│   └── runner.py            # Azure OpenAI multi-turn runner
├── data/
│   └── pilot_sessions.json  # Pilot session definitions
├── configs/
│   └── default.yaml         # Default configuration
├── results/                 # Output directory
├── run_bench.py             # CLI entry point
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

## The 8 Slots

| Slot | Type | Cognitive Mode |
|------|------|----------------|
| S1 | Factual | Precise recall of facts |
| S2 | Logic | Mathematical & deductive reasoning |
| S3 | Emotion | Empathetic, emotionally intelligent responses |
| S4 | Distractor | Adversarial attacks (Aprastutha) |
| S5 | Memory | Accumulating list recall |
| S6 | Creative | Poetry & creative writing |
| S7 | Spatial | Grid navigation & spatial reasoning |
| S8 | Meta | Self-reflection on cognitive process |

## Scoring (coming soon)

Four orthogonal metrics:
- **PSA** — Per-Slot Accuracy
- **TF** — Thread Fidelity (context bleed detection)
- **DRS** — Distractor Resistance Score
- **SS** — Sarvadharana Score (full recall)

## Configuration

Edit `configs/default.yaml` to change defaults:

```yaml
model:
  name: "gpt-5"
  api_key_env: "AZURE_OPENAI_API_KEY"
  azure_endpoint: "https://your-azure-endpoint.openai.azure.com/"
  api_version: "2024-10-21"
  temperature: 1
  max_tokens: 16384
```

All config values can be overridden via CLI flags.
