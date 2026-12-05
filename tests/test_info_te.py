from pathlib import Path

import yaml

SPEC = Path(__file__).resolve().parents[1] / "src" / "brkraw_dti" / "specs" / "info_spec.yaml"


def test_te_prefers_acq_echo_time_over_pvm_echotime():
    # PV360: PVM_EchoTime is echo spacing, so ACQ_echo_time must win.
    spec = yaml.safe_load(SPEC.read_text())["TE (ms)"]
    sources = [(s["file"], s["key"]) for s in spec["sources"]]
    assert sources == [("acqp", "ACQ_echo_time"), ("method", "PVM_EchoTime")]
    assert spec["transform"] == "convert_to_list"
