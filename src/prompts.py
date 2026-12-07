"""Prompt construction, PII masking and JSON parsing for the LLM step."""
from __future__ import annotations

import json
import re

# --------------------------------------------------------------------------
# Masking (privacy: IPs and identifiers never reach the LLM)
# --------------------------------------------------------------------------
_IP_PORT = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")
_BLK = re.compile(r"blk_-?\d+")
_HEX = re.compile(r"\b0x[0-9a-fA-F]+\b")
_PATH = re.compile(r"(?<![\w<])/(?:[\w.\-]+/)+[\w.\-]*")
_NUM = re.compile(r"(?<![\w<])-?\d+(?![\w>])")


def mask_text(text: str) -> str:
    """Replace IPs, block ids, hex values, file paths and bare numbers."""
    text = _IP_PORT.sub("<IP>", text)
    text = _BLK.sub("<BLK>", text)
    text = _HEX.sub("<HEX>", text)
    text = _PATH.sub("<PATH>", text)
    text = _NUM.sub("<NUM>", text)
    return text


# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------
_BASE = (
    "You are an expert in Hadoop HDFS. You receive a SUMMARY of the log events of ONE HDFS "
    "block: each line is an event template followed by its number of occurrences (xN), in order "
    "of first appearance. <*> stands for a masked value. Decide whether the block is 'normal' "
    "or 'anomalous'."
)

# Domain hints, written from the 29 Loghub HDFS_v1 templates. They are ASSUMPTIONS to be
# validated on a few blocks; the report should also include a run with --no-hints (ablation).
_HINTS = (
    "\nTypical NORMAL block (replication factor 3): one 'allocateBlock', 3x 'Receiving block', "
    "3x 'PacketResponder ... terminating', 3x 'Received block ... of size', 3x "
    "'addStoredBlock: blockMap updated'. Routine later events such as 'Verification succeeded', "
    "'Served block', 'Deleting block' or 'is added to invalidSet' are NOT anomalies by themselves."
    "\nError-type events (strong evidence of an ANOMALY): "
    "'writeBlock ... received exception', 'PacketResponder ... Interrupted', 'PacketResponder ... "
    "Exception', 'Exception writing block ... to mirror', 'Exception in receiveBlock', 'Failed to "
    "transfer', 'Unexpected error trying to delete block', 'Removing block ... from "
    "neededReplications as it does not belong to any file', 'addStoredBlock request received ... "
    "But it does not belong to any file', 'PendingReplicationMonitor timed out'. Note: 'Got exception while serving' also occurs in many "
    "NORMAL blocks and is NOT sufficient evidence."
    "\nWeaker signals: 'Redundant addStoredBlock', 'Adding an already existing block', "
    "'Receiving empty packet', 'Reopen Block', 'ask ... to replicate', or an incomplete lifecycle "
    "(fewer than 3 stored replicas)."
    "\nRule: answer 'anomalous' if at least one error-type event appears or several weaker "
    "signals combine; otherwise answer 'normal'. A block is NOT anomalous just because it looks "
    "unusual or long."
)

_FORMAT = (
    '\nAnswer ONLY with a JSON object: {"verdict": "normal" | "anomalous", "explanation": '
    '"<at most 25 words>"}. The explanation must describe THIS block: cite its own lifecycle '
    "counts or its decisive event. Do not reuse the wording of the examples."
)

# JSON schema used to constrain the model output (Ollama structured outputs / llama.cpp grammar).
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["normal", "anomalous"]},
                   "explanation": {"type": "string"}},
    "required": ["verdict", "explanation"],
}


def system_prompt(hints: "bool | str" = True) -> str:
    """hints: True = static hints, False = none (ablation), str = custom hint text."""
    body = hints if isinstance(hints, str) else (_HINTS if hints else "")
    return _BASE + body + _FORMAT


SYSTEM_PROMPT = system_prompt(True)

# Lifecycle counters, computed in code so the LLM compares numbers instead of counting events.
_LIFE = [("allocated", r"allocateBlock"), ("receiving", r"^Receiving block"),
         ("acknowledged", r"terminating"), ("received", r"^Received block <\*> of size"),
         ("stored", r"blockMap updated")]


def lifecycle_line(templates: list[str]) -> str:
    counts = {k: sum(1 for t in templates if re.search(rx, t)) for k, rx in _LIFE}
    return ("Lifecycle counts (a complete normal block has allocated=1, receiving=3, "
            "acknowledged=3, received=3, stored=3): "
            + ", ".join(f"{k}={v}" for k, v in counts.items()))


def _life(alloc=1, recv=3, ack=3, rcvd=3, stored=3):
    return (["BLOCK* NameSystem <*> allocateBlock: <*>"] * alloc
            + ["Receiving block <*> src: <*> dest: <*>"] * recv
            + ["PacketResponder <*> for block <*> terminating <*>"] * ack
            + ["Received block <*> of size <*> from <*>"] * rcvd
            + ["BLOCK* NameSystem <*> addStoredBlock: blockMap updated: <*> is added to <*> size <*>"] * stored)


# Illustrative few-shot examples (varied on purpose: a small model copies explanations it sees).
FEW_SHOTS = [
    (_life(), {"verdict": "normal",
               "explanation": "All lifecycle counts are complete (3 stored replicas) and no error event appears."}),
    (_life() + ["Unexpected error trying to delete block <*> BlockInfo not found in volumeMap <*>"],
     {"verdict": "anomalous",
      "explanation": "Strong event: unexpected error deleting a block missing from volumeMap."}),
    (_life(alloc=1, recv=1, ack=0, rcvd=0, stored=0),
     {"verdict": "anomalous",
      "explanation": "Incomplete: block was allocated and received once but never acknowledged or stored."}),
    (_life(alloc=1, recv=2, ack=0, rcvd=0, stored=0) + ["writeBlock <*> received exception <*>"],
     {"verdict": "anomalous",
      "explanation": "writeBlock exception during the write; no replica was stored."}),
]


def format_sequence(templates: list[str], max_lines: int = 25) -> str:
    """Summary of a block: lifecycle counters + distinct templates with counts (xN)."""
    counts: dict[str, int] = {}
    for t in templates:
        counts[t] = counts.get(t, 0) + 1
    items = list(counts.items())
    lines = [f"{i + 1}. {t} (x{n})" for i, (t, n) in enumerate(items[:max_lines])]
    if len(items) > max_lines:
        lines.append(f"... ({len(items) - max_lines} more distinct events omitted)")
    return (f"{len(templates)} events in total.\n{lifecycle_line(templates)}\n"
            "Events:\n" + "\n".join(lines))


def build_data_hints(stats_rows: list[dict], strong: float = 0.8, weak: float = 0.1,
                     min_blocks: int = 30, lifecycle: list[dict] | None = None) -> str:
    """Hints generated from TRAINING-set statistics.

    stats_rows: dicts with keys template (cleaned text), n_blocks, anomaly_rate.
    """
    kw = re.compile(r"exception|error|interrupted|fail|timed out", re.I)
    fmt = lambda r: f"'{r['template']}' ({r['anomaly_rate']:.0%} of {r['n_blocks']} training blocks)"  # noqa: E731
    rows = sorted((r for r in stats_rows if r["n_blocks"] >= min_blocks), key=lambda r: -r["n_blocks"])
    strong_l = [r for r in rows if r["anomaly_rate"] >= strong][:25]
    weak_l = [r for r in rows if weak <= r["anomaly_rate"] < strong]
    misleading = [r for r in rows if r["anomaly_rate"] < weak and kw.search(r["template"])]
    out = (
        "\nTypical NORMAL block (replication factor 3): one 'allocateBlock', 3x 'Receiving block', "
        "3x 'PacketResponder ... terminating', 3x 'Received block ... of size', 3x "
        "'addStoredBlock: blockMap updated'. Routine events that occur in most normal blocks "
        "(verification, serving, deletion) have been removed from the summary."
        "\nBelow, for each event, the share of TRAINING blocks containing it that were anomalous."
    )
    if lifecycle:
        out += ("\nShare of TRAINING blocks that were anomalous, by number of stored replicas "
                "('addStoredBlock: blockMap updated'): "
                + "; ".join(f"{r['bucket']} -> {r['anomaly_rate']:.0%} (n={r['n_blocks']})" for r in lifecycle)
                + ". A block that never stores a replica is incomplete.")
    if strong_l:
        out += "\nStrong evidence of an ANOMALY: " + "; ".join(fmt(r) for r in strong_l) + "."
    if weak_l:
        out += "\nWeak evidence: " + "; ".join(fmt(r) for r in weak_l) + "."
    if misleading:
        out += ("\nLooks like an error but is mostly seen in NORMAL blocks (not sufficient evidence): "
                + "; ".join(fmt(r) for r in misleading) + ".")
    out += ("\nRule: answer 'anomalous' if at least one strong-evidence event appears or several "
            "weak ones combine; otherwise answer 'normal'. Do not invent events that are not listed.")
    return out


def build_messages(templates: list[str], few_shot: bool = True, hints: "bool | str" = True) -> list[dict]:
    """Chat messages (system + optional few-shot + query) for the LLM."""
    msgs = [{"role": "system", "content": system_prompt(hints)}]
    if few_shot:
        for seq, answer in FEW_SHOTS:
            msgs.append({"role": "user", "content": "Block summary:\n" + format_sequence(seq)})
            msgs.append({"role": "assistant", "content": json.dumps(answer)})
    msgs.append({"role": "user", "content": "Block summary:\n" + format_sequence(templates)})
    return msgs


# --------------------------------------------------------------------------
# Output parsing
# --------------------------------------------------------------------------
_JSON_OBJ = re.compile(r"\{.*?\}", re.S)


def parse_response(text: str) -> dict:
    """Extract {verdict, explanation} from raw model text. Never raises.

    On failure, returns verdict='invalid' so callers can count parse errors.
    """
    for m in _JSON_OBJ.finditer(text or ""):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        verdict = str(obj.get("verdict", "")).strip().lower()
        if verdict.startswith("anom"):
            verdict = "anomalous"
        elif verdict.startswith("norm"):
            verdict = "normal"
        else:
            continue
        expl = obj.get("explanation")
        if not isinstance(expl, str) or not expl.strip():
            # small models sometimes misspell the key (e.g. "explanandom"): take any other text value
            expl = next((v for k, v in obj.items() if k != "verdict" and isinstance(v, str)), "")
        return {"verdict": verdict, "explanation": expl.strip()}
    low = (text or "").lower()
    if "anomalous" in low and "normal" not in low:
        return {"verdict": "anomalous", "explanation": (text or "").strip()[:300]}
    return {"verdict": "invalid", "explanation": (text or "").strip()[:300]}