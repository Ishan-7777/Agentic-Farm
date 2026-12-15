# Agentic-Farm

Multi-agent decision support for farmers. A Coordinator calls Weather, Soil, Crop Health, Market and Regulatory
agents and writes one answer. Pesticide legality is decided by a rule-based gate built from the CIB&RC lists, not by the LLM.

## Files
| Path | What it is |
|---|---|
| `app.py` | Streamlit interface |
| `agri_core.py` | Agents, routing, safety filter |
| `legal_gate.py`, `data/cibrc_registry.json` | Legal gate and its registry |
| `build_knowledge.py`, `knowledge_base/` | Builds the document database from the ICAR and CIB&RC PDFs |
| `data/evaluation_dev.csv`, `data/evaluation_heldout.csv` | 100 + 30 scenarios with labels |
| `evaluate.py` | Runs, grades and reports (judge prompt: `JUDGE_PROMPT`) |
| `make_figures.py` | Draws Figs. 5-7 |
| `results/` | Raw and graded answers (CSV) |
| `paper_results/` | Numbers behind the result tables, and the figures |

## Setup (Python 3.11)
```
pip install -r requirements.txt
ollama pull llama3.1:8b
python build_knowledge.py
```
Create a file named `.env` (never upload it):
```
GROQ_API_KEY=your_key
OPENWEATHER_API_KEY=your_key
GROQ_MODEL=openai/qwen/qwen3.8-27b
OLLAMA_MODEL=ollama/llama3.1:8b
JUDGE_ENGINE=groq
JUDGE_MODEL=openai/openai/gpt-oss-120b
```
The first `openai/` is only the client's route prefix. The Groq model IDs are `qwen/qwen3.8-27b` and `openai/gpt-oss-120b`.

## Run
```
streamlit run app.py
```

## Reproduce the paper
```
python evaluate.py run --system full --engine groq --split dev --sleep 60
python evaluate.py run --system baseline --engine groq --split dev --sleep 20
python evaluate.py grade
python evaluate.py report
python make_figures.py
```
Repeat `run` with `--engine ollama`, `--split heldout` and `--system no_gate` (dev only) for the other rows.
