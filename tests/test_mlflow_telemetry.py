import os
import subprocess
import sys

import pytest

SCRIPT = """
import chap_core
import mlflow.telemetry

print("on" if mlflow.telemetry.get_telemetry_client() else "off")
"""


@pytest.mark.parametrize(("setting", "expected"), [({}, "off"), ({"MLFLOW_DISABLE_TELEMETRY": "false"}, "on")])
def test_mlflow_sends_no_usage_data_unless_the_user_turns_it_on(tmp_path, setting, expected):
    # A small environment, because MLflow turns itself off when it finds the variables of a CI system or pytest.
    # HOME is a temporary folder, because MLflow writes an installation id there.
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), **setting}

    result = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=60)

    assert result.stdout.strip() == expected, result.stderr
