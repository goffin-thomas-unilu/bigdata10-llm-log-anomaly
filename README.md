# LLM-Assisted Anomaly Detection and Explanation on HDFS System Logs

Big Data course - Group Project - **Group 10** (Thomas Goffin, Alihan Hakan, Woodey Ajavon)

**Research question.** Can a fast filter combined with a small quantized LLM detect and explain
anomalies in large log collections at a much lower cost than running the LLM on all the data?

## Idea in one picture

```
HDFS logs -> [1] group by block_id (Polars) -> [2] block x template counts
          -> [3] Isolation Forest: keep top 5-10% -> [4] Phi-3 Mini (Q4 / Q8): verdict + explanation
          -> [5] evaluation: F1, runtime, cost per million lines
```

Only the blocks flagged by the cheap filter reach the LLM, which then returns
`{"verdict": "normal|anomalous", "explanation": "..."}`.

## Repository layout

| Path | Content |
|---|---|
| `scripts/download_data.py` | downloads and unzips Loghub HDFS_v1 into `data/` |
| `src/pipeline.py` | loading, features, Isolation Forest, LLM clients, evaluation, cost model, CLI |
| `src/prompts.py` | PII masking, prompt + few-shot examples, JSON output parsing |
| `notebooks/01_baseline.ipynb` | baseline (a): Isolation Forest alone, filter-size sweep |
| `notebooks/02_llm_hybrid.ipynb` | hybrid, Q4 vs Q8, unfiltered baseline (b), explanation rating |
| `notebooks/03_scalability.ipynb` | Polars runtime on 10% / 50% / 100% of the log |
| `results/` | `metrics.csv`, `explanations_rated.csv`, figures, per-run CSVs |
| `report/final_report.md` | final report |
| `stepbystep.txt` | commands to reproduce everything, in order |
| `tests/` | unit tests (masking, JSON parsing, filter, hybrid estimate, cost model); no data or LLM needed |

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate        # Linux/Mac: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q                                     # 28 unit tests, no data or LLM needed
python scripts/download_data.py                         # ~ 1.5 GB download
python -m src.pipeline check                            # validate the files (575,061 blocks expected)
python -m src.pipeline stats                            # per-template anomaly rates + rule baseline (c)
python -m src.pipeline baseline                         # Isolation Forest alone

# LLM backend: Ollama (https://ollama.com), CPU is enough
ollama pull phi3:3.8b-mini-4k-instruct-q4_K_M
ollama pull phi3:3.8b-mini-4k-instruct-q8_0

# final evaluation (seed 123, blocks of the development runs excluded)
python -m src.pipeline hybrid --label Q4 --n-blocks 300 --seed 123 --exclude-labels T4,T5,T5_nohints,T5_allevents,T6,T7
python -m src.pipeline hybrid --label Q8 --model phi3:3.8b-mini-4k-instruct-q8_0 --n-blocks 300 --seed 123 --exclude-labels T4,T5,T5_nohints,T5_allevents,T6,T7
python -m src.pipeline unfiltered --label Q4 --n-blocks 100 --seed 123 --exclude-labels T4,T5,T5_nohints,T5_allevents,T6,T7
python -m src.pipeline scalability
```

Order matters: `stats` must run before `hybrid` (the prompt hints are generated from it). The command
`--exclude-labels` needs the development run files `results/llm_candidates_T*.csv`, which are kept in the repository.
See `stepbystep.txt` for the full procedure (ablation `--no-hints`, explanation rating, notebooks).
`--backend mock` runs the pipeline with a keyword heuristic instead of a model (dry run only, never use these numbers).

## Method notes

- **Split:** stratified 80/20 at block level; the Isolation Forest is trained without labels.
- **Features:** the Loghub `Event_occurrence_matrix.csv` (block x 29 templates). The LLM receives a summary of
  `Event_traces.csv`: distinct templates with their counts, lifecycle counters, and hints computed on the training split.
- **Privacy:** `src/prompts.py::mask_text` masks IPs, block ids, paths, hex and numbers before
  any text reaches the LLM (Loghub templates already use `<*>` placeholders).
- **Hybrid metrics:** running the LLM on every candidate takes about 37 hours on CPU, so it is run
  on a random sample (300 in the reported results) of the candidates. The full-test-set hybrid F1 is then an
  *estimate* extrapolated from the sample's TPR/FPR (`extrapolate_hybrid`). Use `--n-blocks 0`
  to measure on all candidates.
- **Cost:** `USD/hour` is an assumed price of a CPU instance (default 0.50, `--usd-per-hour`),
  not a measured value.
- **Engine:** the pipeline uses Polars; a pandas fallback exists only so the code can run
  where Polars is not installed. Report scalability numbers with Polars.

## Objectives covered (see proposal)

1. Technical implementation - end-to-end pipeline
2. Scalability and performance - Polars runtime on 10/50/100% of the data
3. Advanced technique - quantized LLM, Q4 vs Q8
4. Ethics - partially covered (see below)
5. Quantifiable impact - F1, runtime and cost against baselines (a) and (b)

Objective 4 (ethics) is partially addressed: PII masking and a hallucination check on 30 rated explanations (`results/explanations_rated.csv`).

## References

Loghub (Zhu et al., ISSRE 2023); Drain (He et al., ICWS 2017); Xu et al., SOSP 2009; Isolation Forest (Liu et al., ICDM 2008); Phi-3 (Abdin et al., 2024).
