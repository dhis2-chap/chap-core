import os
import subprocess
import sys


def _run(tmp_path, script: str, **setting: str) -> str:
    # A small environment, because MLflow turns itself off when it finds the variables of a CI system or pytest.
    # HOME is a temporary folder, because MLflow can write an installation id there.
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), **setting}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_mlflow_sends_no_usage_data(tmp_path):
    script = "import chap_core, mlflow.telemetry; print(mlflow.telemetry.get_telemetry_client())"
    assert _run(tmp_path, script) == "None"


def test_a_user_can_turn_the_usage_data_on(tmp_path):
    # MLflow is not loaded here: with this setting it would contact its server.
    script = "import os, chap_core; print(os.environ['MLFLOW_DISABLE_TELEMETRY'])"
    assert _run(tmp_path, script, MLFLOW_DISABLE_TELEMETRY="false") == "false"
