"""Unit tests for src/prompts.py: PII masking, prompt building and JSON parsing.

They need no data and no LLM:  python -m pytest -q
"""
import json

from src import prompts


# --------------------------------------------------------------------------
# Masking (privacy): no identifier may reach the LLM
# --------------------------------------------------------------------------
def test_mask_ip_with_port():
    assert prompts.mask_text("from 10.251.43.21:50010") == "from <IP>"


def test_mask_block_id_negative_and_positive():
    out = prompts.mask_text("blk_-1608999687919862906 and blk_7503483334202473044")
    assert out == "<BLK> and <BLK>"


def test_mask_path_hex_and_numbers():
    out = prompts.mask_text("file /user/root/rand/part-00001 offset 0x1f size 67108864")
    assert out == "file <PATH> offset <HEX> size <NUM>"


def test_mask_keeps_loghub_placeholders():
    template = "Receiving block <*> src: <*> dest: <*>"
    assert prompts.mask_text(template) == template


def test_mask_leaves_no_digits_in_a_raw_line():
    raw = ("081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block "
           "blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010")
    assert not any(ch.isdigit() for ch in prompts.mask_text(raw))


# --------------------------------------------------------------------------
# Prompt building
# --------------------------------------------------------------------------
def test_lifecycle_line_counts_a_complete_block():
    line = prompts.lifecycle_line(prompts._life())
    assert "allocated=1, receiving=3, acknowledged=3, received=3, stored=3" in line


def test_lifecycle_line_counts_an_incomplete_block():
    line = prompts.lifecycle_line(prompts._life(recv=1, ack=0, rcvd=0, stored=0))
    assert line.endswith("allocated=1, receiving=1, acknowledged=0, received=0, stored=0")


def test_format_sequence_groups_repeated_templates():
    out = prompts.format_sequence(["A", "B", "A", "A"])
    assert out.startswith("4 events in total.")
    assert "1. A (x3)" in out and "2. B (x1)" in out


def test_format_sequence_truncates_long_blocks():
    out = prompts.format_sequence([f"T{i}" for i in range(30)], max_lines=25)
    assert "(5 more distinct events omitted)" in out


def test_build_messages_structure():
    msgs = prompts.build_messages(["A"], few_shot=True)
    assert msgs[0]["role"] == "system"
    assert msgs[-1]["role"] == "user" and "Block summary" in msgs[-1]["content"]
    # one user + one assistant message per few-shot example
    assert len(msgs) == 2 + 2 * len(prompts.FEW_SHOTS)
    for answer in (m["content"] for m in msgs if m["role"] == "assistant"):
        assert json.loads(answer)["verdict"] in {"normal", "anomalous"}


def test_no_hints_ablation_removes_hints():
    assert "Error-type events" in prompts.system_prompt(True)
    assert "Error-type events" not in prompts.system_prompt(False)
    assert "CUSTOM HINT" in prompts.system_prompt("CUSTOM HINT")


def test_build_data_hints_sorts_events_into_strong_weak_and_misleading():
    rows = [
        {"template": "Unexpected error deleting", "n_blocks": 100, "anomaly_rate": 0.96},
        {"template": "Redundant addStoredBlock", "n_blocks": 100, "anomaly_rate": 0.30},
        {"template": "Got exception while serving", "n_blocks": 100, "anomaly_rate": 0.02},
        {"template": "Rare event", "n_blocks": 5, "anomaly_rate": 1.0},  # below min_blocks
    ]
    hints = prompts.build_data_hints(rows)
    strong = hints.split("Strong evidence")[1].split("\n")[0]
    assert "Unexpected error deleting" in strong
    assert "Redundant addStoredBlock" in hints.split("Weak evidence")[1]
    assert "Got exception while serving" in hints.split("mostly seen in NORMAL")[1]
    assert "Rare event" not in hints


# --------------------------------------------------------------------------
# Output parsing: never raises, invalid answers are counted
# --------------------------------------------------------------------------
def test_parse_clean_json():
    out = prompts.parse_response('{"verdict": "anomalous", "explanation": "E20 present."}')
    assert out == {"verdict": "anomalous", "explanation": "E20 present."}


def test_parse_json_surrounded_by_text_and_capitals():
    out = prompts.parse_response('Sure! {"verdict": "Normal", "explanation": "ok"} Hope it helps')
    assert out["verdict"] == "normal"


def test_parse_misspelled_explanation_key():
    out = prompts.parse_response('{"verdict": "normal", "explanandom": "complete lifecycle"}')
    assert out == {"verdict": "normal", "explanation": "complete lifecycle"}


def test_parse_skips_broken_json_and_uses_the_next_object():
    out = prompts.parse_response('{verdict: oops} {"verdict": "anomalous", "explanation": "x"}')
    assert out["verdict"] == "anomalous"


def test_parse_garbage_is_invalid():
    assert prompts.parse_response("I am not sure.")["verdict"] == "invalid"
    assert prompts.parse_response("")["verdict"] == "invalid"
    assert prompts.parse_response(None)["verdict"] == "invalid"
