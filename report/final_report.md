# LLM-Assisted Anomaly Detection and Explanation on HDFS System Logs

**Course:** Big Data, Group Project - **Final report**
**Group 10:** Thomas Goffin, Alihan Hakan, Woodey Ajavon
**Repository:** https://github.com/goffin-thomas-unilu/bigdata10-llm-log-anomaly

> Numbers come from `results/metrics.csv`

## 1. Problem and research question

Distributed systems emit far more log lines than engineers can read. Classical detectors flag suspicious
activity but do not explain it; LLMs explain well but are too slow and costly to run on every entry.

*Can a fast filter combined with a small quantized LLM detect and explain anomalies in large log collections at a
much lower cost than running the LLM on all the data?*

## 2. Data

Loghub HDFS_v1: 11,175,629 log lines, 575,061 blocks (about 19.4 lines per block), 16,838 anomalous blocks (2.93%).
Stratified 80/20 split at **block** level (seed 42): 460,048 training blocks (13,470 anomalous) and 115,013 test
blocks (3,368 anomalous). The Isolation Forest is trained without labels. All LLM evaluation uses test blocks only.

Environment: laptop with an Intel Core i5-1235U (10 cores, 12 threads), 15.7 GB RAM, Windows. Software: Python 3.11, Polars,
scikit-learn, Ollama 0.40.21 with Phi-3 Mini 3.8B (`phi3:3.8b-mini-4k-instruct-q4_K_M` and `-q8_0`).
Inference ran entirely on the CPU (`ollama ps`: 100% CPU, context 4096, 4.1 GB loaded for Q4).

## 3. Method

1. **Group and count (Polars).** Lines are grouped by `block_id`; features are the Loghub block x template count
   matrix (29 templates).
2. **Filter.** Isolation Forest (200 trees) scores the test blocks; the 10% most suspicious are candidates.
   Because many blocks share identical count vectors, ties make the candidate set 10.19% of the test set
   (11,723 blocks), not exactly 10%.
3. **LLM.** Phi-3 Mini receives a masked summary of each candidate (templates with their counts, plus lifecycle
   counters) and returns `{"verdict", "explanation"}`. Temperature 0, JSON output constrained by a schema,
   four few-shot examples. Final prompt ("v4") contains:
   - the lifecycle of a normal block (1 allocate, 3 receive, 3 acknowledge, 3 received, 3 stored);
   - **hints generated from the training split**: for each template, the share of training blocks containing it that
     were anomalous, and the anomaly rate by number of stored replicas;
   - routine events removed from the input (frequent, under 10% anomalous in training, outside the core lifecycle:
     E2, E3, E4, E21, E23). Without this, the model flagged blocks because of phrases such as
     "Got exception while serving", which appear in normal blocks (2.4% anomalous).
4. **Masking.** Variables are replaced by `<*>` (Loghub templates) and IPs, block ids, paths, hex and numbers are
   masked before any text reaches the model.

**Baselines.** (a) Isolation Forest alone; (b) the LLM on random blocks without the filter;
(c) a rule learned on the training split, "flag a block if it contains any template whose training anomaly rate is
at least 50%" (19 templates). (c) is not in the proposal; we added it because it is the honest reference for a
verdict that depends on training statistics.

**Protocol.** The prompt was developed on development samples (seed 42, runs T2-T7). The final evaluation uses a
different seed (123) and **excludes all blocks used in development**, so the prompt was never tuned on the blocks
reported below. Samples are nested: the 100 first blocks of the 300-block runs are the 100-block runs used for the
ablation. Q4 and Q8 are evaluated on the same 300 candidates; the 30 rated explanations are drawn from the Q4 run.

**Estimated hybrid metrics.** Running the LLM on all 11,723 candidates would take about 37 hours on our CPU
(11,723 blocks x 11.4 s), so we run it on a random sample of 300 candidates and extrapolate: non-candidates are predicted
normal, and the sample's true/false positive rates are applied to the full candidate set. The hybrid F1 is therefore an
**estimate**, not a measurement.

## 4. Results

### 4.1 Filter alone (baseline a), test set

| top-k % | candidates | anomalies captured / 3,368 | precision | recall | F1 |
|---|---|---|---|---|---|
| 1 | 1,450 | 1,437 | 0.991 | 0.427 | 0.597 |
| 2 | 2,315 | 1,917 | 0.828 | 0.569 | **0.675** |
| 3 | 4,054 | 2,036 | 0.502 | 0.605 | 0.549 |
| 5 | 8,220 | 2,319 | 0.282 | 0.689 | 0.400 |
| 7.5 | 10,496 | 2,351 | 0.224 | 0.698 | 0.339 |
| **10** | **11,723** | **3,019** | 0.258 | **0.896** | 0.400 |
| 15 | 17,938 | 3,058 | 0.170 | 0.908 | 0.287 |
| 20 | 39,203 | 3,141 | 0.080 | 0.933 | 0.148 |

Used alone, the filter's best F1 is 0.675 (at 2%). Keeping 5% of the blocks would cap any later stage at 69% recall;
the jump to 90% at 10% is why 10% was chosen as the filter size. A filter keeping 10% sends about 90% of
blocks away from the LLM.

### 4.2 Hybrid vs baselines

| Approach | F1 | Precision | Recall | Blocks sent to LLM | LLM time per M lines | USD per M lines* |
|---|---|---|---|---|---|---|
| (a) Isolation Forest alone, best (2%) | 0.675 | 0.828 | 0.569 | 0% | - | - |
| (a) Isolation Forest alone @10% | 0.400 | 0.258 | 0.896 | 0% | - | - |
| (c) Rule "any strong event" | **0.854** | 0.883 | 0.827 | 0% | - | - |
| (b) LLM on everything (Q4) | n/a (latency only)** | - | - | 100% | 121.6 h | 60.80 |
| **Hybrid IF + Phi-3 Q4** (estimate, 300 candidates) | **0.854** | 0.985 | 0.754 | 10.2% | 16.6 h | 8.32 |
| Hybrid IF + Phi-3 Q8 (estimate, 300 candidates) | 0.847 | 0.984 | 0.743 | 10.2% | 23.4 h | 11.72 |
| Hybrid, no hints (Q4, estimate, 100 candidates) | 0.421 | 0.294 | 0.740 | 10.2% | 19.5 h | 9.73 |

The hybrid F1 is an estimate from 300 candidates; the rule F1 is measured on the full test set.
\* Assumed price of 0.50 USD per CPU hour (an assumption, not a measurement). LLM time only; the filter takes a
few seconds.
\*\* On 100 random blocks (8.51 s per block) precision, recall and F1 are 0. With 2.93% anomalies such a sample holds on average only
about 3 anomalies, so these values say nothing about the LLM alone; the sample is used for the latency.

- **Cost.** The hybrid needs 16.6 h of LLM time per million lines against 121.6 h for the LLM on everything:
  **7.3 times less (86% saving)**. Candidate blocks are slower to process (11.4 s per block vs 8.5 s for random
  blocks) so the saving is smaller than the 90% reduction in blocks.
- **Quality of the LLM on candidates.** On 300 unseen candidates (82 anomalies, 218 normal blocks) Q4 has precision 0.986
  (1 false positive), recall 0.841 (69 of 82) and F1 0.908. 95% Wilson intervals: recall 0.75-0.91, false-positive
  rate 0.001-0.026.
- **Estimated hybrid.** F1 0.854 for Q4. Combining the intervals above gives a plausible range of 0.77 to 0.90 (not a
  formal confidence interval). The estimated recall (0.754) is the filter's recall (0.896) times the LLM's (0.841).
  On the first 100 candidates the estimate was 0.797; the extension to 300 gives 0.854, consistent with sampling
  variation. This assumes the LLM's recall on the filter's true positives is the same as on the 300-candidate sample.
  If the filter's easiest true positives are over-represented among candidates, the real hybrid recall could be lower.
- **Same detection quality as the simple rule, different trade-off.** The hybrid's F1 (0.854) is an estimate; the rule's F1 (0.854) is measured.
  Given the uncertainty on the estimate (0.77–0.90), the two are equivalent, not an exact tie. The hybrid is more precise (0.985 vs 0.883) but finds fewer anomalies (recall 0.754 vs 0.827).
  The LLM does not detect better than the rule; its value is the explanation.

### 4.3 Quantization: Q4 vs Q8 (same 300 candidates)

| | Memory (Ollama, GB) | Seconds per block | LLM precision | LLM recall | LLM F1 | Hybrid F1 (estimate) | Invalid JSON |
|---|---|---|---|---|---|---|---|
| Q4_K_M | 4.09 | 11.42 | 0.986 | 0.841 | 0.908 | 0.854 | 0% |
| Q8_0 | 5.76 | 16.08 | 0.986 | 0.829 | 0.901 | 0.847 | 0% |

Q4 uses 29% less memory and 29% less time per block (Q8 is 41% slower). The quality difference is one anomaly out of 82
(69 against 68 found), far below what 300 blocks can detect: on this sample Q4 shows **no measurable quality loss**,
although a sample of this size can only detect differences of roughly 0.1 in recall. Memory is the value reported by
Ollama (weights plus context cache), not the size of the model file. FP16 was not tested (about 7.6 GB, too large for
15.7 GB of RAM to run comfortably).

### 4.4 Effect of the prompt (ablations and development)

Same 100 candidates (seed 123, Q4):

| Prompt | False-positive rate | Hybrid F1 (estimate) |
|---|---|---|
| Hints from training data + routine events removed (final) | 0% | 0.797 |
| No hints, all events (`--no-hints`) | 69% (53 of 77) | 0.421 |

On the full 300 candidates the final prompt has a false-positive rate of 0.5% (1 of 218) and a hybrid F1 of 0.854.

Development history (seed 42, 50 candidates, so not independent of the prompt; shown to explain the design):

| Run | Change | False-positive rate | Hybrid F1 (estimate) |
|---|---|---|---|
| T5 | first data-driven hints | 43% | 0.491 |
| T5, no hints | ablation | 73% | 0.386 |
| T5, hints but all events kept | ablation | 81% | 0.364 |
| T6 | lifecycle counters, 4 varied examples, strong-evidence threshold 80% | 0% | 0.863 |
| T7 | schema-constrained JSON, anti-copy instruction | 3% | 0.870 |

Two findings shaped the prompt: (i) the model copied the wording of few-shot explanations and flagged normal
blocks that contained error-like words, and (ii) it wrote a wrong JSON key ("explanandom") in 20% of the answers
before the output was constrained.

### 4.5 Scalability (Polars)

| % of log | lines | blocks | seconds | lines per second |
|---|---|---|---|---|
| 10 | 1,117,562 | 74,888 | 0.21 | 5.2 M |
| 50 | 5,587,814 | 271,198 | 0.79 | 7.1 M |
| 100 | 11,175,629 | 575,061 | 1.27 | 8.8 M |

Loading and grouping 11.2 M lines takes about 1.3 s. Ten times more data costs about 6 times more time, so the stage
scales sub-linearly on a single machine. The Isolation Forest fit takes 0.40 s, 0.50 s and 0.69 s on 10%, 50% and
100% of the blocks. These stages are negligible next to the LLM (hours). Memory use was not measured. Beyond one
machine's memory, the same logic would move to Dask or Spark.

### 4.6 Explanation quality (30 ratings)

Rating scale: **correct** = every statement is true given the lifecycle counters and the events of the block;
**partially correct** = the main reason is right but one specific statement is wrong;
**incorrect** = the verdict or the main reason is false. The 30 explanations were drawn at random from the 300 evaluated
candidates (Q4) and checked against the lifecycle counters and strong events added by
`python -m src.pipeline rating_context`. Each rating has a one-line justification in `results/explanations_rated.csv`.

| | correct | partially correct | incorrect |
|---|---|---|---|
| All 30 explanations | **27 (90%)** | 1 (3%) | 2 (7%) |
| of which normal blocks (19) | 19 | 0 | 0 |
| of which anomalous blocks (11) | 8 | 1 | 2 |

The partial case is an anomalous block explained as "Incomplete: ... does not belong to any file": the decisive event
(E28) is right, but the lifecycle is complete (4 stored replicas), so "incomplete" is false. The two incorrect cases are
the two anomalies of the sample that the model missed: it answered "All lifecycle counts are complete (3 stored
replicas)" for blocks with 5 and 7 stored replicas, and ignored the re-replication events present in them (E25, E18,
E16, E6, about 66% anomalous in training).

The 19 explanations of normal blocks are the same sentence, copied from the few-shot example ("All lifecycle counts are
complete (3 stored replicas)..."). They are correct because these blocks really show 3 stored replicas, but they carry
little information. The informative explanations are those of anomalous blocks: short and accurate when a strong event
is present (a deletion error, a write exception, a block that is allocated and received once but never stored), but
formulaic, since the same sentence is repeated for every block with the same event. When the model is wrong, the
explanation repeats the wording of an example that does not fit the block, which is exactly the failure that makes
manual checking necessary.

## 5. Discussion: hypotheses of the proposal

| Hypothesis | Verdict |
|---|---|
| The filter reduces the blocks sent to the LLM by about 90-95% | **Mostly confirmed**: 89.8% reduction at the 10% setting (10.19% sent, because of ties), just below the 90% lower bound. At 5% the reduction is larger but recall drops to 69%, so 5% is not enough. |
| Hybrid F1 comparable or better than Isolation Forest alone | **Confirmed**: 0.854 against 0.675 (best filter setting) and 0.400 (same 10% filter). Equal to the simple rule (0.854), not better. |
| Hybrid much faster and cheaper than the LLM on all data | **Confirmed**: 7.3 times less LLM time (16.6 h vs 121.6 h per M lines). The USD figures depend on an assumed price. |
| Q4 greatly reduces memory with limited quality loss | **Confirmed on 300 candidates**: 29% less memory, 29% less time, F1 0.908 against 0.901 (one anomaly out of 82). |
| The LLM gives explanations that the baseline cannot | **Confirmed in kind** (the baselines give no explanation). Quality: 90% correct, 3% partially correct and 7% incorrect on 30 rated explanations (4.6); the incorrect ones accompany wrong verdicts. |

## 6. Ethics and limitations

- **Hallucinations.** Explanations can be wrong (wrong replica counts, wording copied from examples). They are
  suggestions to be checked and were rated on a sample of 30 (4.6): 2 of 30 were incorrect, for instance a block with
  7 stored replicas described as complete with 3.
- **Privacy.** HDFS_v1 is public and anonymized; IPs, block ids, paths and numbers are still masked before the LLM call.
- **Supervised information.** The prompt hints and the routine-event list come from the labeled training split. The
  LLM is therefore not a zero-shot detector; the no-hints ablation shows its behaviour without this information.
- **Sample size.** LLM results rest on 300 candidate blocks (82 anomalies), within the 200-500 blocks planned in the
  proposal, because of CPU time (about 11-16 s per block). Intervals remain visible (recall 0.75-0.91). The unfiltered
  baseline rests on 100 random blocks and is used only for latency. The ablation without hints uses 100 candidates.
- **Estimates.** Hybrid F1 and the cost per million lines are extrapolations from samples under an assumed hourly price.
- **Generalization.** The prompt and the hints are specific to HDFS_v1 and its labeling; another system needs new statistics.
- **Ties.** Identical count vectors make the candidate set slightly larger than the requested fraction.
- **Hardware.** A single laptop (i5-1235U, 15.7 GB RAM, CPU only); times are specific to it, some runs were very long (~2h).
- **Use of AI tools.** A general-purpose LLM assistant was used for peripheral tasks only:
  - (i) designing the `results/` directory layout and writing the scripts that aggregate per-run metrics into `results/metrics.csv`;
  - (ii) writing utility code (masking functions, JSON parsing, CSV aggregation) and debugging Python and Ollama errors;
  - (iii) language editing and formatting tables from data provided by the group;
  - (iv) explaining concepts (Isolation Forest, quantization levels, Wilson intervals) and looking up command syntax, with all conceptual understanding checked against the primary sources cited in this report;
  - (v) a first-pass rating of the 30 explanations against the lifecycle counters (4.6), reviewed and confirmed by the group.

## 7. Conclusion

A cheap filter followed by a small quantized LLM cuts the LLM workload by about 90% (7.3 times less LLM time) and
reaches an estimated F1 of 0.85 with explanations, against 0.675 for the filter alone. The LLM only works well when
it is given statistics from the training data and a cleaned input; without them it flags most candidates
(69% false positives). A simple rule built from the same statistics reaches the same F1 (0.854), so the contribution of
the LLM here is the explanation and a higher precision (0.985 against 0.883), not a more accurate detection overall.
Q4 quantization saves 29% of memory and of time without a measurable loss on 300 blocks.

## References

1. Zhu, J., He, S., He, P., Liu, J., Lyu, M. R. *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics.* ISSRE 2023.
2. He, P., Zhu, J., Zheng, Z., Lyu, M. R. *Drain: An Online Log Parsing Approach with Fixed Depth Tree.* ICWS 2017.
3. Xu, W., Huang, L., Fox, A., Patterson, D., Jordan, M. *Detecting Large-Scale System Problems by Mining Console Logs.* SOSP 2009.
4. Liu, F. T., Ting, K. M., Zhou, Z.-H. *Isolation Forest.* ICDM 2008.
5. Abdin, M. et al. *Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone.* arXiv:2404.14219, 2024.
