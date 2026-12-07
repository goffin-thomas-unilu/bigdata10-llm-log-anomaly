"""End-to-end pipeline: HDFS logs -> Isolation Forest filter -> quantized LLM.

Stages (see the proposal, section 3.1):
  [1] load + group by block_id            (Polars, pandas fallback)
  [2] block x template count matrix       (Loghub preprocessed files)
  [3] Isolation Forest: keep top-k% most suspicious blocks
  [4] quantized LLM on candidates only    (Ollama or llama-cpp-python)
  [5] evaluation: quality, speed, cost

Command line:
  python -m src.pipeline check          # validate downloaded files
  python -m src.pipeline stats          # per-template anomaly rates (train) -> data-driven prompt hints
  python -m src.pipeline baseline
  python -m src.pipeline hybrid --model phi3:3.8b-mini-4k-instruct-q4_K_M --label Q4 --n-blocks 300
  python -m src.pipeline unfiltered --model ... --label Q4 --n-blocks 100
  python -m src.pipeline scalability
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from . import prompts

try:  # Polars is the reference engine (proposal); pandas is only a fallback.
    import polars as pl
except ImportError:  # pragma: no cover - depends on environment
    pl = None

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRE = DATA / "preprocessed"
RESULTS = ROOT / "results"
SEED = 42

# Loghub HDFS_v1 statistics (used for cost extrapolation when only a sample is run)
HDFS_TOTAL_LINES = 11_175_629
HDFS_TOTAL_BLOCKS = 575_061


# ============================================================================
# [1][2] Loading, grouping and features
# ============================================================================
def _read_csv(path: Path, **kw) -> pd.DataFrame:
    """Read a CSV with Polars when available, always return a pandas frame."""
    if pl is not None:
        df = pl.read_csv(path, infer_schema_length=10_000, **kw)
        return pd.DataFrame(df.to_dict(as_series=False))
    return pd.read_csv(path, **kw)


def load_labels(path: Path = PRE / "anomaly_label.csv") -> pd.DataFrame:
    """BlockId, y (1 = anomalous, 0 = normal)."""
    df = _read_csv(path)
    bid, lab = _col(df, "BlockId"), _col(df, "Label")
    df["y"] = df[lab].astype(str).str.lower().str.startswith(("anom", "fail", "1")).astype(int)
    return df[[bid, "y"]].rename(columns={bid: "BlockId"})


def _first_existing(*paths: Path) -> Path:
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError("none of these files exist: " + ", ".join(str(p) for p in paths)
                            + "  (run: python scripts/download_data.py)")


def _col(df: pd.DataFrame, *names: str) -> str:
    """First matching column name, case-insensitive."""
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    raise KeyError(f"none of {names} in columns {list(df.columns)[:12]}")


def load_templates(path: Path | None = None) -> dict[str, str]:
    """EventId -> template string (e.g. 'E5' -> 'Receiving block <*> src: <*> dest: <*>').

    Loghub names the file HDFS.log_templates.csv (some docs say HDFS_templates.csv): both work.
    """
    path = path or _first_existing(PRE / "HDFS.log_templates.csv", PRE / "HDFS_templates.csv")
    df = _read_csv(path)
    return dict(zip(df[_col(df, "EventId")], df[_col(df, "EventTemplate", "Template")]))


def load_count_matrix(path: Path = PRE / "Event_occurrence_matrix.csv") -> pd.DataFrame:
    """Block x template count matrix, indexed by BlockId, columns E1..E29."""
    df = _read_csv(path)
    ecols = [c for c in df.columns if re.fullmatch(r"E\d+", c)]
    if not ecols:
        raise KeyError(f"no E1..En columns in {path.name}; columns: {list(df.columns)[:12]}")
    ecols.sort(key=lambda c: int(c[1:]))
    return df.set_index(_col(df, "BlockId"))[ecols]


def load_traces(path: Path = PRE / "Event_traces.csv", block_ids=None) -> dict[str, list[str]]:
    """BlockId -> ordered list of event ids, e.g. ['E5','E5','E22',...]."""
    df = _read_csv(path)
    bcol, fcol = _col(df, "BlockId"), _col(df, "Features", "Sequence", "Trace")
    if block_ids is not None:
        df = df[df[bcol].isin(set(block_ids))]
    out = {}
    for bid, feat in zip(df[bcol], df[fcol]):
        out[bid] = [e.strip() for e in str(feat).strip("[] ").replace("'", "").split(",") if e.strip()]
    return out


_BLK_RE = r"(blk_-?\d+)"


def count_lines(path: Path) -> int:
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            n += chunk.count(b"\n")
    return n


def group_raw_log(path: Path, n_lines: int | None = None) -> pd.DataFrame:
    """Stage [1] on the RAW log: lines per block_id. Returns BlockId, n_lines.

    This is the part benchmarked in the scalability study (Polars vs pandas).
    """
    if pl is not None:
        lf = pl.scan_csv(path, has_header=False, separator="\x1f", quote_char=None,
                         schema={"line": pl.Utf8})
        if n_lines is not None:
            lf = lf.head(n_lines)
        out = (lf.with_columns(pl.col("line").str.extract(_BLK_RE, 1).alias("BlockId"))
                 .drop_nulls("BlockId")
                 .group_by("BlockId").agg(pl.len().alias("n_lines"))
                 .collect())
        return pd.DataFrame(out.to_dict(as_series=False))
    df = pd.read_csv(path, header=None, sep="\x1f", quoting=3, names=["line"],
                     nrows=n_lines, dtype=str, engine="c")
    df["BlockId"] = df["line"].str.extract(_BLK_RE, expand=False)
    return (df.dropna(subset=["BlockId"]).groupby("BlockId").size()
              .rename("n_lines").reset_index())


@dataclass
class Dataset:
    X: pd.DataFrame          # count matrix (index = BlockId)
    y: pd.Series             # 0/1 labels aligned with X
    train_ids: np.ndarray
    test_ids: np.ndarray


def load_dataset(test_size: float = 0.2, seed: int = SEED, sample_frac: float = 1.0) -> Dataset:
    """Load counts + labels and make a stratified BLOCK-level train/test split."""
    X = load_count_matrix()
    lab = load_labels().set_index("BlockId")["y"]
    common = X.index.intersection(lab.index)
    X, y = X.loc[common], lab.loc[common]
    if sample_frac < 1.0:
        keep = y.groupby(y).sample(frac=sample_frac, random_state=seed).index
        X, y = X.loc[keep], y.loc[keep]
    tr, te = train_test_split(X.index.to_numpy(), test_size=test_size,
                              random_state=seed, stratify=y.to_numpy())
    return Dataset(X=X, y=y, train_ids=tr, test_ids=te)


# ============================================================================
# [3] Isolation Forest filter
# ============================================================================
def fit_isolation_forest(X_train: pd.DataFrame, n_estimators: int = 200,
                         seed: int = SEED) -> IsolationForest:
    """Unsupervised: labels are NOT used for training."""
    model = IsolationForest(n_estimators=n_estimators, contamination="auto",
                            random_state=seed, n_jobs=-1)
    model.fit(X_train.to_numpy(dtype=float))
    return model


def anomaly_scores(model: IsolationForest, X: pd.DataFrame) -> np.ndarray:
    """Higher = more suspicious."""
    return -model.score_samples(X.to_numpy(dtype=float))


def select_candidates(scores: np.ndarray, top_frac: float) -> np.ndarray:
    """Boolean mask of the top_frac most suspicious blocks."""
    k = max(1, int(round(len(scores) * top_frac)))
    thr = np.partition(scores, -k)[-k]
    return scores >= thr


def prf(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary",
                                                 pos_label=1, zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f)}


def sweep_top_frac(y_true: np.ndarray, scores: np.ndarray,
                   fracs=(0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20)) -> pd.DataFrame:
    """Baseline (a) at several filter sizes: quality of the IF alone."""
    rows = []
    for fr in fracs:
        mask = select_candidates(scores, fr)
        m = prf(y_true, mask.astype(int))
        m.update(top_frac=fr, n_candidates=int(mask.sum()),
                 anomalies_captured=int(y_true[mask].sum()),
                 anomalies_total=int(y_true.sum()))
        rows.append(m)
    return pd.DataFrame(rows)


# ============================================================================
# [4] LLM clients
# ============================================================================
class OllamaClient:
    """Chat client for a local Ollama server (https://ollama.com)."""

    def __init__(self, model: str, host: str = "http://localhost:11434",
                 temperature: float = 0.0, num_predict: int = 200, timeout: int = 300):
        self.model, self.host = model, host.rstrip("/")
        self.temperature, self.num_predict, self.timeout = temperature, num_predict, timeout

    def chat(self, messages: list[dict]) -> str:
        import requests
        fmt = getattr(self, "_fmt", prompts.OUTPUT_SCHEMA)

        def call(f):
            return requests.post(f"{self.host}/api/chat", timeout=self.timeout, json={
                "model": self.model, "messages": messages, "stream": False, "format": f,
                "options": {"temperature": self.temperature, "num_predict": self.num_predict},
            })

        r = call(fmt)
        if r.status_code == 400 and fmt != "json":  # older Ollama: no JSON-schema support
            self._fmt = fmt = "json"
            r = call(fmt)
        r.raise_for_status()
        return r.json()["message"]["content"]

    def memory_gb(self) -> float | None:
        """Resident size of the loaded model as reported by Ollama (/api/ps)."""
        import requests
        try:
            for m in requests.get(f"{self.host}/api/ps", timeout=10).json().get("models", []):
                # exact match: several phi3 variants (Q4, Q8) can be loaded at the same time
                if self.model in (m.get("name"), m.get("model")):
                    return m["size"] / 1e9
        except Exception:
            pass
        return None


class LlamaCppClient:
    """Chat client using llama-cpp-python with a local GGUF file."""

    def __init__(self, model_path: str, n_ctx: int = 4096, n_threads: int | None = None,
                 temperature: float = 0.0, num_predict: int = 160):
        from llama_cpp import Llama
        self.llm = Llama(model_path=model_path, n_ctx=n_ctx, n_threads=n_threads, verbose=False)
        self.model = Path(model_path).name
        self.temperature, self.num_predict = temperature, num_predict

    def chat(self, messages: list[dict]) -> str:
        out = self.llm.create_chat_completion(messages=messages, temperature=self.temperature,
                                              max_tokens=self.num_predict,
                                              response_format={"type": "json_object", "schema": prompts.OUTPUT_SCHEMA})
        return out["choices"][0]["message"]["content"]

    def memory_gb(self) -> float | None:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KB -> GB (Linux)


class MockClient:
    """Keyword heuristic, NO model. For tests and dry runs only - never for reported results."""
    model = "mock"

    def chat(self, messages: list[dict]) -> str:
        last = messages[-1]["content"].lower()
        bad = ("exception", "interrupted", "timeout", "broken pipe", "invalidset", "delete", "error")
        v = "anomalous" if any(k in last for k in bad) else "normal"
        return json.dumps({"verdict": v, "explanation": f"mock heuristic -> {v}"})

    def memory_gb(self):
        return None


def make_client(backend: str, model: str):
    if backend == "ollama":
        return OllamaClient(model)
    if backend == "llama_cpp":
        return LlamaCppClient(model)
    if backend == "mock":
        return MockClient()
    raise ValueError(f"unknown backend {backend!r}")


def _clean_template(t: str) -> str:
    """Normalize a Loghub template for the LLM.

    The HDFS_v1 file writes wildcards as '[*]' glued to the words, e.g.
    '[*]Receiving block[*]src:[*]dest:[*]'. We turn them into spaced '<*>' placeholders,
    drop the leading prefix wildcard, and run mask_text as a safety net.
    """
    t = re.sub(r"\[\*\]|<\*>", " <*> ", str(t))
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(<\*> )+", "", t).lstrip(": ")
    return prompts.mask_text(t)


def template_stats(ds: "Dataset", templates: dict[str, str]) -> pd.DataFrame:
    """Per template, on the TRAIN split only: blocks containing it and share that is anomalous."""
    Xtr, ytr = ds.X.loc[ds.train_ids], ds.y.loc[ds.train_ids].to_numpy()
    present = (Xtr.to_numpy() > 0)
    n = present.sum(axis=0)
    n_anom = present[ytr == 1].sum(axis=0)
    rows = [{"event": e, "template": _clean_template(templates.get(e, e)), "n_blocks": int(n[i]),
             "n_anomalous": int(n_anom[i]), "anomaly_rate": float(n_anom[i] / n[i]) if n[i] else 0.0}
            for i, e in enumerate(Xtr.columns)]
    return pd.DataFrame(rows)


def exclude_blocks(ids: np.ndarray, labels: str) -> np.ndarray:
    """Drop blocks already used in earlier (development) runs, so the final sample is unseen."""
    seen: set[str] = set()
    for lab in [x.strip() for x in (labels or "").split(",") if x.strip()]:
        f = RESULTS / f"llm_candidates_{lab}.csv"
        if f.exists():
            seen |= set(pd.read_csv(f)["BlockId"])
        else:
            print(f"warning: {f.name} not found, nothing excluded for '{lab}'")
    keep = np.array([i for i in ids if i not in seen])
    if seen:
        print(f"excluded {len(ids) - len(keep)} blocks already used in development runs")
    return keep


def lifecycle_stats(ds: "Dataset", templates: dict[str, str]) -> pd.DataFrame:
    """Anomaly rate on TRAIN by number of stored replicas ('blockMap updated' events)."""
    ev = [e for e, t in templates.items() if "blockMap updated" in str(t)]
    if not ev:
        return pd.DataFrame(columns=["bucket", "n_blocks", "n_anomalous", "anomaly_rate"])
    n = ds.X.loc[ds.train_ids, ev[0]].to_numpy()
    y = ds.y.loc[ds.train_ids].to_numpy()
    rows = []
    for lab, mask in (("0", n == 0), ("1", n == 1), ("2", n == 2), ("3", n == 3), ("4+", n >= 4)):
        if mask.sum():
            rows.append({"bucket": lab, "n_blocks": int(mask.sum()), "n_anomalous": int(y[mask].sum()),
                         "anomaly_rate": float(y[mask].mean())})
    return pd.DataFrame(rows)


def resolve_prompt_config(a, templates: dict[str, str]):
    """Return (hints, drop_events).

    hints: False (ablation) / data-driven text if results/template_stats.csv exists / static.
    drop_events: routine events removed from the LLM input = frequent (>=1000 train blocks), low
    anomaly rate (<10%), and NOT part of the core lifecycle (present in >=95% of blocks).
    """
    if a.no_hints:
        print("prompt: NO hints, all events kept (ablation)")
        return False, set()
    f = RESULTS / "template_stats.csv"
    if not f.exists():
        print("prompt: static hints (run 'python -m src.pipeline stats' for data-driven ones)")
        return True, set()
    st = pd.read_csv(f)
    lf = RESULTS / "lifecycle_stats.csv"
    life = pd.read_csv(lf, dtype={"bucket": str}).to_dict("records") if lf.exists() else None
    hints = prompts.build_data_hints(st.to_dict("records"), lifecycle=life)
    drop: set[str] = set()
    if not a.keep_all_events:
        top = st["n_blocks"].max()
        drop = set(st.loc[(st.n_blocks >= 1000) & (st.anomaly_rate < 0.10)
                          & (st.n_blocks < 0.95 * top), "event"])
    print(f"prompt: data-driven hints; routine events removed from input: {sorted(drop)}")
    return hints, drop


def block_templates(event_ids: list[str], templates: dict[str, str]) -> list[str]:
    """Event ids -> masked template strings (the LLM input)."""
    return [_clean_template(templates.get(e, e)) for e in event_ids]


def run_llm(client, block_ids, traces: dict[str, list[str]], templates: dict[str, str],
            few_shot: bool = True, cache_path: Path | None = None, hints=True,
            drop: set[str] | None = None) -> pd.DataFrame:
    """Run the LLM on each block. Resumable through a JSONL cache."""
    drop = drop or set()
    # The cache is only valid for the SAME prompt configuration (system prompt, few-shot, dropped events).
    ph = hashlib.md5((prompts.system_prompt(hints) + str(few_shot) + str(sorted(drop))
                      + getattr(client, "model", "")).encode()).hexdigest()[:8]
    done: dict[str, dict] = {}
    if cache_path and cache_path.exists():
        for line in cache_path.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("prompt_hash") == ph:
                done[rec["BlockId"]] = rec
    rows = []
    fh = open(cache_path, "a") if cache_path else None
    try:
        for i, bid in enumerate(block_ids, 1):
            if bid in done:
                rows.append(done[bid])
                continue
            seq = block_templates([e for e in traces[bid] if e not in drop], templates)
            msgs = prompts.build_messages(seq, few_shot=few_shot, hints=hints)
            t0 = time.perf_counter()
            try:
                raw = client.chat(msgs)
            except Exception as exc:  # network / model error: record, keep going
                raw = f"ERROR: {exc}"
            dt = time.perf_counter() - t0
            parsed = prompts.parse_response(raw)
            rec = {"BlockId": bid, "verdict": parsed["verdict"],
                   "explanation": parsed["explanation"], "seconds": dt,
                   "n_events": len(seq), "raw": raw, "prompt_hash": ph}
            rows.append(rec)
            if fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            if i % 25 == 0:
                print(f"  LLM {i}/{len(block_ids)}  ({dt:.1f}s last)")
    finally:
        if fh:
            fh.close()
    return pd.DataFrame(rows)


# ============================================================================
# [5] Evaluation
# ============================================================================
def llm_quality(y_true: np.ndarray, verdicts: pd.Series) -> dict:
    """Quality of the LLM on the blocks it saw. Invalid outputs count as 'normal'."""
    pred = (verdicts == "anomalous").astype(int).to_numpy()
    m = prf(y_true, pred)
    m["invalid_rate"] = float((verdicts == "invalid").mean())
    return m


def extrapolate_hybrid(y_test: np.ndarray, cand_mask: np.ndarray,
                       sample_true: np.ndarray, sample_pred: np.ndarray) -> dict:
    """Estimate the hybrid metrics on the FULL test set from an LLM run on a random
    sample of the candidates (uses the sample's TPR / FPR; an estimate, not a measure).

    Non-candidates are always predicted normal.
    """
    pos_c = int(y_test[cand_mask].sum())
    neg_c = int(cand_mask.sum()) - pos_c
    tpr = float(sample_pred[sample_true == 1].mean()) if (sample_true == 1).any() else 0.0
    fpr = float(sample_pred[sample_true == 0].mean()) if (sample_true == 0).any() else 0.0
    tp, fp = tpr * pos_c, fpr * neg_c
    fn = int(y_test.sum()) - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "sample_tpr": tpr, "sample_fpr": fpr}


def cost_per_million_lines(seconds_per_block: float, lines_per_block: float,
                           usd_per_hour: float) -> dict:
    """Time/cost to push 1M log lines through the LLM, given per-block latency."""
    blocks = 1_000_000 / lines_per_block
    hours = blocks * seconds_per_block / 3600
    return {"blocks_per_million_lines": blocks, "hours": hours, "usd": hours * usd_per_hour}


def log_metric(experiment: str, metric: str, value, notes: str = "",
               path: Path = RESULTS / "metrics.csv") -> None:
    """Write one row to results/metrics.csv (long format). Re-running replaces the same
    (experiment, metric) row instead of duplicating it, so CLI and notebooks can share the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([{"experiment": experiment, "metric": metric, "value": value, "notes": notes}])
    if path.exists() and path.stat().st_size > 0:
        old = pd.read_csv(path)
        old = old[~((old["experiment"] == experiment) & (old["metric"] == metric))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def export_for_rating(llm_df: pd.DataFrame, y: pd.Series, traces, templates, n: int = 30,
                      path: Path = RESULTS / "explanations_rated.csv", seed: int = SEED) -> None:
    """Write a sample of explanations for MANUAL rating (correct/partial/incorrect)."""
    if path.exists():
        prev = pd.read_csv(path)
        if "rating" in prev.columns and prev["rating"].notna().any():
            print(f"{path.name} already holds manual ratings: NOT overwritten.")
            return
    s = llm_df[llm_df["verdict"] != "invalid"].sample(min(n, len(llm_df)), random_state=seed)
    out = pd.DataFrame({
        "BlockId": s["BlockId"],
        "true_label": s["BlockId"].map(lambda b: "anomalous" if y[b] else "normal"),
        "llm_verdict": s["verdict"],
        "explanation": s["explanation"],
        "events_preview": s["BlockId"].map(
            lambda b: " | ".join(block_templates(traces[b], templates)[:12])),
        "rating": "",      # fill by hand: correct / partially correct / incorrect
        "comment": "",
    })
    out.to_csv(path, index=False)


# ============================================================================
# Scalability study
# ============================================================================
def scalability_benchmark(log_path: Path = DATA / "HDFS.log", fractions=(0.1, 0.5, 1.0),
                          repeats: int = 3) -> pd.DataFrame:
    """Runtime of the load + group_by(block_id) stage on 10% / 50% / 100% of the log."""
    total = count_lines(log_path)
    rows = []
    for fr in fractions:
        n = int(total * fr)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            g = group_raw_log(log_path, n_lines=n)
            times.append(time.perf_counter() - t0)
        best = min(times)
        rows.append({"fraction": fr, "lines": n, "blocks": len(g),
                     "seconds_best": best, "seconds_mean": float(np.mean(times)),
                     "lines_per_sec": n / best, "engine": "polars" if pl is not None else "pandas"})
    return pd.DataFrame(rows)


# ============================================================================
# CLI
# ============================================================================
def _stage_check(a) -> None:
    """Validate the downloaded files and print what the pipeline will use."""
    print("data dir:", DATA)
    for p in (DATA / "HDFS.log", PRE / "anomaly_label.csv", PRE / "Event_occurrence_matrix.csv",
              PRE / "Event_traces.csv"):
        print(("OK      " if p.exists() else "MISSING ") + str(p.relative_to(ROOT)))
    tpl = load_templates()
    lab = load_labels()
    X = load_count_matrix()
    tr = load_traces()
    common = X.index.intersection(lab["BlockId"])
    print(f"templates: {len(tpl)} | blocks (matrix): {len(X)} | labels: {len(lab)} | traces: {len(tr)}")
    print(f"blocks in common matrix/labels: {len(common)} | anomalous: {int(lab['y'].sum())} "
          f"({100 * lab['y'].mean():.2f}%)")
    b = next(iter(tr))
    print("example trace:", b, tr[b][:8])
    print("as LLM input:", block_templates(tr[b][:3], tpl))
    if len(common) != len(X):
        print("WARNING: matrix and labels do not cover the same blocks.")


def _stage_stats(a) -> None:
    ds = load_dataset(sample_frac=a.sample_frac)
    st = template_stats(ds, load_templates())
    RESULTS.mkdir(exist_ok=True)
    st.to_csv(RESULTS / "template_stats.csv", index=False)
    pd.set_option("display.max_colwidth", 70); pd.set_option("display.width", 200)
    print(f"train blocks: {len(ds.train_ids)}, anomalous: {int(ds.y.loc[ds.train_ids].sum())}")
    print(st.assign(anomaly_rate=st.anomaly_rate.round(3)).to_string(index=False))
    life = lifecycle_stats(ds, load_templates())
    life.to_csv(RESULTS / "lifecycle_stats.csv", index=False)
    print("\nAnomaly rate by number of stored replicas (train):")
    print(life.assign(anomaly_rate=life.anomaly_rate.round(3)).to_string(index=False))
    # Baseline (c): rule learned on TRAIN ("any strongly anomalous event present"), scored on TEST.
    strong = st.loc[(st.anomaly_rate >= 0.5) & (st.n_blocks >= 1), "event"].tolist()
    Xte, yte = ds.X.loc[ds.test_ids], ds.y.loc[ds.test_ids].to_numpy()
    pred = (Xte[strong].to_numpy() > 0).any(axis=1).astype(int)
    m = prf(yte, pred)
    print(f"\nBaseline (c) rule 'any of {len(strong)} strong events' on TEST: "
          f"P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
          f"(flags {pred.mean():.2%} of blocks; anomalies without any strong event: "
          f"{int(((pred == 0) & (yte == 1)).sum())}/{int(yte.sum())})")
    for k, v in m.items():
        log_metric("baseline_rule", k, v, f"strong events (train rate>=0.5): {len(strong)}")


def _stage_errors(a) -> None:
    """Print the LLM's mistakes for a finished run: python -m src.pipeline errors --label T5"""
    df = pd.read_csv(RESULTS / f"llm_candidates_{a.label}.csv")
    lab = load_labels().set_index("BlockId")["y"]
    traces = load_traces(block_ids=df["BlockId"])
    df["true"] = df["BlockId"].map(lab)
    df["pred"] = (df["verdict"] == "anomalous").astype(int)

    def compact(b):
        c: dict[str, int] = {}
        for e in traces[b]:
            c[e] = c.get(e, 0) + 1
        return " ".join(f"{e}x{n}" for e, n in c.items())

    df["events"] = df["BlockId"].map(compact)
    print(f"run {a.label}: {len(df)} blocks | TP={int(((df.true==1)&(df.pred==1)).sum())} "
          f"FP={int(((df.true==0)&(df.pred==1)).sum())} FN={int(((df.true==1)&(df.pred==0)).sum())} "
          f"TN={int(((df.true==0)&(df.pred==0)).sum())}")
    for name, mask in (("FALSE POSITIVES (normal, called anomalous)", (df.true == 0) & (df.pred == 1)),
                       ("FALSE NEGATIVES (anomalous, called normal)", (df.true == 1) & (df.pred == 0)),
                       ("TRUE POSITIVES (for comparison)", (df.true == 1) & (df.pred == 1))):
        print(f"\n=== {name}: {int(mask.sum())}")
        for _, r in df[mask].head(a.max_rows).iterrows():
            print(f"- events: {r.events}\n  LLM: {r.explanation}")


def _stage_rating_context(a) -> None:
    """Add full event counts / lifecycle counters / strong events to results/explanations_rated.csv
    so that explanations can be checked. Existing ratings and comments are kept."""
    f = RESULTS / "explanations_rated.csv"
    df = pd.read_csv(f, dtype=object)
    for c in ("rating", "comment"):
        if c not in df.columns:
            df[c] = ""
    templates = load_templates()
    traces = load_traces(block_ids=df["BlockId"])
    st = pd.read_csv(RESULTS / "template_stats.csv")
    strong = {r.event: (r.template, r.anomaly_rate) for r in st.itertuples() if r.anomaly_rate >= 0.8}

    def counts(b):
        c: dict[str, int] = {}
        for e in traces[b]:
            c[e] = c.get(e, 0) + 1
        return c

    life_rx = [("allocated", "allocateBlock"), ("receiving", "^Receiving block"),
               ("acknowledged", "terminating"), ("received", r"^Received block <\*> of size"),
               ("stored", "blockMap updated")]

    def life(b):
        tpl = block_templates(traces[b], templates)
        return ", ".join(f"{k}={sum(1 for t in tpl if re.search(rx, t))}" for k, rx in life_rx)

    df["events_counts"] = df["BlockId"].map(lambda b: " ".join(f"{e}x{n}" for e, n in counts(b).items()))
    df["lifecycle_counts"] = df["BlockId"].map(life)
    df["strong_events_present"] = df["BlockId"].map(
        lambda b: " | ".join(f"{e}: {strong[e][0]} ({strong[e][1]:.0%} anomalous in train)"
                             for e in counts(b) if e in strong))
    cols = ["BlockId", "true_label", "llm_verdict", "explanation", "lifecycle_counts",
            "strong_events_present", "events_counts", "rating", "comment"]
    rest = [c for c in df.columns if c not in cols]
    df[cols + rest].to_csv(f, index=False)
    print(f"{len(df)} rows updated in {f.name}; ratings kept: {int(df['rating'].replace('', pd.NA).notna().sum())}")


def _stage_baseline(a) -> None:
    ds = load_dataset(sample_frac=a.sample_frac)
    t0 = time.perf_counter()
    model = fit_isolation_forest(ds.X.loc[ds.train_ids])
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    scores = anomaly_scores(model, ds.X.loc[ds.test_ids])
    score_s = time.perf_counter() - t0
    y_test = ds.y.loc[ds.test_ids].to_numpy()
    table = sweep_top_frac(y_test, scores)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "baseline_isolation_forest.csv", index=False)
    print(table.round(4).to_string(index=False))
    log_metric("baseline_if", "fit_seconds", fit_s)
    log_metric("baseline_if", "score_seconds_test", score_s)
    for _, r in table.iterrows():
        for k in ("precision", "recall", "f1"):
            log_metric(f"baseline_if@{r.top_frac:g}", k, r[k])


def _stage_hybrid(a) -> None:
    ds = load_dataset(sample_frac=a.sample_frac)
    model = fit_isolation_forest(ds.X.loc[ds.train_ids])
    X_te = ds.X.loc[ds.test_ids]
    y_te = ds.y.loc[ds.test_ids].to_numpy()
    cand = select_candidates(anomaly_scores(model, X_te), a.top_frac)
    cand_ids = ds.test_ids[cand]
    rng = np.random.default_rng(a.seed)
    cand_ids = exclude_blocks(cand_ids, a.exclude_labels)
    # Nested samples: with a fixed seed, the first 100 blocks are also the first 100 of a 300 run,
    # so a run can be extended later and the LLM cache reuses the blocks already done.
    sample_ids = cand_ids if a.n_blocks <= 0 else rng.permutation(cand_ids)[:a.n_blocks]

    templates, traces = load_templates(), load_traces(block_ids=sample_ids)
    hints, drop = resolve_prompt_config(a, templates)
    client = make_client(a.backend, a.model)
    RESULTS.mkdir(exist_ok=True)
    llm_df = run_llm(client, list(sample_ids), traces, templates, few_shot=not a.zero_shot, hints=hints, drop=drop,
                     cache_path=RESULTS / f"llm_cache_{a.label}.jsonl")
    llm_df.drop(columns=["raw"]).to_csv(RESULTS / f"llm_candidates_{a.label}.csv", index=False)

    s_true = ds.y.loc[llm_df["BlockId"]].to_numpy()
    s_pred = (llm_df["verdict"] == "anomalous").astype(int).to_numpy()
    q = llm_quality(s_true, llm_df["verdict"])
    est = extrapolate_hybrid(y_te, cand, s_true, s_pred)
    spb = float(llm_df["seconds"].mean())
    mem = client.memory_gb()
    lpb = HDFS_TOTAL_LINES / HDFS_TOTAL_BLOCKS
    # Ties in IF scores can make the candidate set larger than top_frac: use the REAL share.
    real_frac = float(cand.mean())
    cost = cost_per_million_lines(spb * real_frac, lpb, a.usd_per_hour)  # hybrid: only candidates hit the LLM

    exp = f"hybrid_{a.label}_n{len(llm_df)}"
    for k, v in q.items():
        log_metric(exp, f"llm_on_candidates_{k}", v, f"n={len(llm_df)}")
    for k, v in est.items():
        log_metric(exp, f"hybrid_est_{k}", v, "extrapolated from sample")
    log_metric(exp, "seconds_per_block", spb)
    log_metric(exp, "pct_blocks_to_llm", real_frac * 100, f"requested top_frac={a.top_frac}")
    if mem is not None:  # a run served entirely from the cache loads no model: keep the stored value
        log_metric(exp, "memory_gb", mem)
    log_metric(exp, "est_hours_per_million_lines", cost["hours"])
    log_metric(exp, "est_usd_per_million_lines", cost["usd"], f"assumes {a.usd_per_hour} USD/h")
    export_for_rating(llm_df, ds.y, traces, templates, path=RESULTS / f"explanations_to_rate_{a.label}.csv")
    print("LLM on candidates:", {k: round(v, 3) for k, v in q.items()})
    print("Hybrid estimate  :", {k: round(v, 3) for k, v in est.items()})
    print(f"{spb:.2f} s/block, memory={mem}")


def _stage_unfiltered(a) -> None:
    """Baseline (b): LLM on a random sample of ALL test blocks (no filter)."""
    ds = load_dataset(sample_frac=a.sample_frac)
    rng = np.random.default_rng(a.seed)
    ids = rng.permutation(exclude_blocks(ds.test_ids, a.exclude_labels))[:a.n_blocks]
    templates, traces = load_templates(), load_traces(block_ids=ids)
    hints, drop = resolve_prompt_config(a, templates)
    client = make_client(a.backend, a.model)
    llm_df = run_llm(client, list(ids), traces, templates, few_shot=not a.zero_shot, hints=hints, drop=drop,
                     cache_path=RESULTS / f"llm_unfiltered_cache_{a.label}.jsonl")
    spb = float(llm_df["seconds"].mean())
    lpb = HDFS_TOTAL_LINES / HDFS_TOTAL_BLOCKS
    cost = cost_per_million_lines(spb, lpb, a.usd_per_hour)
    q = llm_quality(ds.y.loc[llm_df["BlockId"]].to_numpy(), llm_df["verdict"])
    exp = f"unfiltered_{a.label}_n{len(llm_df)}"
    for k, v in q.items():
        log_metric(exp, k, v, f"n={len(llm_df)} random blocks")
    log_metric(exp, "seconds_per_block", spb)
    log_metric(exp, "est_hours_per_million_lines", cost["hours"])
    log_metric(exp, "est_usd_per_million_lines", cost["usd"], f"assumes {a.usd_per_hour} USD/h")
    print(q, f"{spb:.2f}s/block -> {cost['hours']:.1f} h / M lines")


def _stage_scalability(a) -> None:
    df = scalability_benchmark(repeats=a.repeats)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "scalability.csv", index=False)
    print(df.round(3).to_string(index=False))
    for _, r in df.iterrows():
        log_metric(f"scalability_{r.fraction:g}", "seconds_best", r.seconds_best, r.engine)
        log_metric(f"scalability_{r.fraction:g}", "lines_per_sec", r.lines_per_sec, r.engine)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "stats", "errors", "rating_context", "baseline", "hybrid", "unfiltered", "scalability"])
    ap.add_argument("--backend", default="ollama", choices=["ollama", "llama_cpp", "mock"])
    ap.add_argument("--model", default="phi3:3.8b-mini-4k-instruct-q4_K_M",
                    help="Ollama tag, or GGUF path for llama_cpp")
    ap.add_argument("--label", default="Q4", help="tag for result files (Q4, Q8, FP16 ...)")
    ap.add_argument("--top-frac", type=float, default=0.10, help="share of blocks kept by the filter")
    ap.add_argument("--n-blocks", type=int, default=300, help="LLM sample size (0 = all candidates)")
    ap.add_argument("--seed", type=int, default=SEED, help="seed of the block sample (dev runs: 42)")
    ap.add_argument("--exclude-labels", default="", help="comma list of earlier run labels whose blocks must not be reused")
    ap.add_argument("--zero-shot", action="store_true", help="no few-shot examples")
    ap.add_argument("--keep-all-events", action="store_true", help="do not remove routine events from the LLM input")
    ap.add_argument("--no-hints", action="store_true", help="ablation: drop the HDFS domain hints from the prompt")
    ap.add_argument("--sample-frac", type=float, default=1.0, help="subsample the dataset (dev)")
    ap.add_argument("--usd-per-hour", type=float, default=0.50, help="assumed compute price for cost estimates")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-rows", type=int, default=12, help="rows shown per category by the errors stage")
    a = ap.parse_args(argv)
    {"check": _stage_check, "stats": _stage_stats, "errors": _stage_errors, "rating_context": _stage_rating_context, "baseline": _stage_baseline, "hybrid": _stage_hybrid,
     "unfiltered": _stage_unfiltered, "scalability": _stage_scalability}[a.stage](a)


if __name__ == "__main__":
    main()