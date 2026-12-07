import ast
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src" / "software" / "predictfpga.py"


def load_alert_functions():
    """Load the pure alert helpers without opening UART or FPGA hardware."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    wanted = {
        "decode_prediction_byte",
        "update_unsafe_count",
        "create_alert_packet",
    }
    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    namespace = {
        "json": json,
        "labels": ["IRRELEVANT", "SAFE", "UNSAFE"],
        "ALERT_THRESHOLD": 5,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SCRIPT), "exec"), namespace)
    return namespace


def test_prediction_bytes_decode_to_expected_classes():
    functions = load_alert_functions()
    decode = functions["decode_prediction_byte"]

    assert decode(bytes([0])) == "IRRELEVANT"
    assert decode(bytes([1])) == "SAFE"
    assert decode(bytes([2])) == "UNSAFE"


def test_invalid_prediction_bytes_are_rejected():
    decode = load_alert_functions()["decode_prediction_byte"]

    with pytest.raises(ValueError):
        decode(b"")
    with pytest.raises(ValueError):
        decode(bytes([3]))
    with pytest.raises(ValueError):
        decode(bytes([2, 1]))


def test_only_five_consecutive_unsafe_predictions_trigger_alert():
    functions = load_alert_functions()
    update = functions["update_unsafe_count"]

    count = 0
    for expected_count in range(1, 5):
        count, should_alert = update("UNSAFE", count)
        assert count == expected_count
        assert should_alert is False

    count, should_alert = update("UNSAFE", count)
    assert count == 5
    assert should_alert is True


def test_safe_and_irrelevant_predictions_reset_the_streak():
    update = load_alert_functions()["update_unsafe_count"]

    count, _ = update("UNSAFE", 3)
    assert count == 4

    count, should_alert = update("SAFE", count)
    assert count == 0
    assert should_alert is False

    count, should_alert = update("IRRELEVANT", 2)
    assert count == 0
    assert should_alert is False


def test_alert_packet_has_the_mobile_server_contract():
    functions = load_alert_functions()
    packet = functions["create_alert_packet"]("UNSAFE", 5)

    assert packet is not None
    decoded = json.loads(packet.decode("utf-8"))
    assert decoded == {
        "type": "BED_ALERT",
        "class_id": 2,
        "label": "UNSAFE",
        "unsafe_count": 5,
    }

    assert functions["create_alert_packet"]("SAFE", 5) is None
    assert functions["create_alert_packet"]("UNSAFE", 4) is None
