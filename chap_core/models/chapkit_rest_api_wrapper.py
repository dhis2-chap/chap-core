"""Synchronous REST API wrapper for CHAPKit service."""

import contextlib
import logging
import time
from typing import Any, cast

import chapkit
import httpx
import numpy as np
import pandas as pd
from chapkit.api import HealthStatus
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from chap_core.rest_api.services.schemas import MLServiceInfo
from chap_core.time_period.date_util_wrapper import pandas_period_to_string

logger = logging.getLogger(__name__)

# Per-request bounds. Long-running work (train, predict) is asynchronous on the
# chapkit side and polled through wait_for_job, so these only need to cover a
# single request such as a data upload or an artifact download. Same shape as
# the v2 proxy client.
DEFAULT_REQUEST_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=300.0, pool=10.0)

# Consecutive failed status polls tolerated before wait_for_job gives up, so a
# service that is restarting or a single transport blip does not abort a job wait.
MAX_CONSECUTIVE_POLL_ERRORS = 5

# The diagnostic artifact fetch after a failed run is best-effort and sits on the
# failure path, so it must not wait out the full read timeout on a wedged service.
RUN_OUTPUT_TIMEOUT = httpx.Timeout(10.0)

# Upper bound per stream (stdout, stderr) kept from a failed run. chapkit stores the
# complete output; the exception message is persisted in the job metadata and re-sent
# on every logs poll, so it has to stay bounded.
MAX_RUN_OUTPUT_CHARS = 64_000


class RunInfo(BaseModel):
    """Runtime information passed from CHAP to models.

    ``prediction_periods`` is the canonical name for the forecast horizon, and the
    name it is sent under. ``prediction_length`` is accepted as a legacy input alias,
    since that is what CHAP sent before chapkit 2.1.0. Leaving it as ``None`` keeps
    the key out of the request body, so the service falls back to the horizon in its
    stored configuration.
    """

    model_config = ConfigDict(populate_by_name=True)

    prediction_periods: int | None = Field(
        default=None,
        validation_alias=AliasChoices("prediction_periods", "prediction_length"),
        description="Number of periods to predict",
    )
    additional_continuous_covariates: list[str] = Field(
        default_factory=list,
        description="User-specified additional covariates present in the data",
    )
    future_covariate_origin: str | None = Field(
        default=None,
        description="Origin/source of future covariate forecasts",
    )


def _prepare_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Convert a DataFrame to the columns/data format expected by CHAPKit."""
    if "time_period" in df.columns:
        df = df.copy()
        # A dataset repeats the same few periods for every location, so each is converted once.
        strings = {
            period: pandas_period_to_string(period) if hasattr(period, "freqstr") else str(period)
            for period in df["time_period"].unique()
        }
        df["time_period"] = df["time_period"].map(strings)
    df = df.replace({np.nan: None})
    return {"columns": df.columns.tolist(), "data": df.values.tolist()}


def _serialize_geo(geo_features: dict[str, Any] | None) -> dict[str, Any] | None:
    """Serialize geo features, converting Pydantic models to dicts."""
    if not geo_features:
        return None
    return geo_features if isinstance(geo_features, dict) else geo_features.model_dump()


def _describe_error_response(response: httpx.Response) -> str:
    """Summarize an error body: RFC 9457 problem details, the 422 validation shape, or raw text."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:500]
    if isinstance(body, dict):
        parts = [str(body[key]) for key in ("title", "detail", "errors") if body.get(key)]
        if body.get("trace_id"):
            parts.append(f"trace_id={body['trace_id']}")
        if parts:
            return "; ".join(parts)
    return str(body)[:500]


class CHAPKitRestAPIWrapper:
    """Synchronous client for interacting with the CHAPKit REST API."""

    def __init__(
        self,
        base_url: str = "http://localhost:8001",
        timeout: float | httpx.Timeout = DEFAULT_REQUEST_TIMEOUT,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.client = httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
            headers={"Content-Type": "application/json"},
            transport=transport,
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def _request(self, method: str, endpoint: str, **kwargs) -> httpx.Response:
        """Make a synchronous HTTP request.

        A non-2xx response is re-raised as ``httpx.HTTPStatusError`` with the
        service's error detail in the message and the response still attached.
        Transport errors (timeouts, connection failures) propagate unchanged.
        """
        try:
            response = self.client.request(method, endpoint, **kwargs)
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as e:
            raise httpx.HTTPStatusError(
                f"API request failed: {method} {endpoint} returned {e.response.status_code}: "
                f"{_describe_error_response(e.response)}",
                request=e.request,
                response=e.response,
            ) from e

    def close(self):
        """Close the client connection."""
        if self.client:
            self.client.close()

    # Information endpoints

    def health(self) -> HealthStatus:
        """Check service health status."""
        response = self._request("GET", "/health")
        return HealthStatus.model_validate(response.json())

    def info(self) -> MLServiceInfo:
        """Get system information."""
        response = self._request("GET", "/api/v1/info")
        return MLServiceInfo.model_validate(response.json())

    # Configuration management endpoints

    def list_configs(self) -> list[chapkit.ConfigOut]:
        """List all model configurations."""
        response = self._request("GET", "/api/v1/configs")
        return [chapkit.ConfigOut.model_validate(c) for c in response.json()]

    def create_config(self, config: dict[str, Any]) -> chapkit.ConfigOut:
        """Create or replace a model configuration."""
        response = self._request("POST", "/api/v1/configs", json=config)
        return chapkit.ConfigOut.model_validate(response.json())

    def delete_config(self, config_id: str) -> None:
        """Delete a model configuration by id. Silently ignores failures."""
        # Best-effort cleanup for probe configs etc.
        with contextlib.suppress(Exception):
            self._request("DELETE", f"/api/v1/configs/{config_id}")

    def get_config_schema(self) -> dict[str, Any]:
        """Get JSON Schema for model configuration."""
        response = self._request("GET", "/api/v1/configs/$schema")
        return cast("dict[str, Any]", response.json())

    # Job management endpoints

    def get_job(self, job_id: str) -> chapkit.ChapkitJobRecord:
        """Get full job record by ID."""
        response = self._request("GET", f"/api/v1/jobs/{job_id}")
        return chapkit.ChapkitJobRecord.model_validate(response.json())

    # Artifact endpoints

    def get_artifact(self, artifact_id: str) -> chapkit.ArtifactOut:
        """Get a specific artifact by ID."""
        response = self._request("GET", f"/api/v1/artifacts/{artifact_id}")
        return chapkit.ArtifactOut.model_validate(response.json())

    def get_prediction_artifact_dataframe(self, artifact_id: str) -> chapkit.data.DataFrame:
        """Get prediction artifact data as a chapkit DataFrame."""
        response = self.get_artifact(artifact_id)
        data = chapkit.artifact.schemas.MLPredictionArtifactData.model_validate(response.data)
        return chapkit.data.DataFrame(**data.content)

    def get_run_output(self, artifact_id: str) -> str:
        """Return the stdout and stderr chapkit recorded for a model run, or "" when unavailable.

        A failed train or predict run stores the complete script output on a diagnostic
        artifact, while the job error only carries a truncated stderr tail. Best-effort:
        an unreachable or unparseable artifact yields an empty string rather than raising,
        so this never masks the failure it is describing. Each stream is cut to its last
        MAX_RUN_OUTPUT_CHARS characters.
        """
        try:
            response = self._request("GET", f"/api/v1/artifacts/{artifact_id}", timeout=RUN_OUTPUT_TIMEOUT)
            artifact = chapkit.ArtifactOut.model_validate(response.json())
            data = chapkit.artifact.schemas.validate_artifact_data(artifact.data)
        except (httpx.HTTPError, ValueError) as e:
            logger.warning("Could not read run output from artifact %s: %s", artifact_id, e)
            return ""
        metadata = getattr(data, "metadata", None)
        if not isinstance(metadata, chapkit.artifact.schemas.MLMetadata):
            return ""
        sections = []
        for stream in ("stdout", "stderr"):
            text = getattr(metadata, stream)
            if not text:
                continue
            if len(text) > MAX_RUN_OUTPUT_CHARS:
                text = (
                    f"[... {len(text) - MAX_RUN_OUTPUT_CHARS} characters truncated ...]\n"
                    + text[-MAX_RUN_OUTPUT_CHARS:]
                )
            sections.append(f"--- {stream} ---\n{text}")
        return "\n".join(sections)

    # CHAP operation endpoints

    def train(
        self,
        config_id: str,
        data: pd.DataFrame,
        run_info: RunInfo,
        geo_features: dict[str, Any] | None = None,
    ) -> chapkit.TrainResponse:
        """Train a model with data."""
        train_body: dict[str, Any] = {
            "config_id": config_id,
            "data": _prepare_dataframe(data),
            "run_info": run_info.model_dump(exclude_none=True),
        }

        geo = _serialize_geo(geo_features)
        if geo:
            train_body["geo"] = geo

        response = self._request("POST", "/api/v1/ml/$train", json=train_body)
        return chapkit.TrainResponse.model_validate(response.json())

    def predict(
        self,
        artifact_id: str,
        future_data: pd.DataFrame,
        run_info: RunInfo,
        historic_data: pd.DataFrame | None = None,
        geo_features: dict[str, Any] | None = None,
    ) -> chapkit.PredictResponse:
        """Make predictions with a trained model."""
        predict_body: dict[str, Any] = {
            "artifact_id": artifact_id,
            "future": _prepare_dataframe(future_data),
            "run_info": run_info.model_dump(exclude_none=True),
        }

        if historic_data is not None:
            predict_body["historic"] = _prepare_dataframe(historic_data)

        geo = _serialize_geo(geo_features)
        if geo:
            predict_body["geo"] = geo

        response = self._request("POST", "/api/v1/ml/$predict", json=predict_body)
        return chapkit.PredictResponse.model_validate(response.json())

    # Helper methods

    def wait_for_job(
        self, job_id: str, poll_interval: float = 2, timeout: float | None = None
    ) -> chapkit.ChapkitJobRecord:
        """Wait for a job to reach a terminal status (completed, failed or canceled).

        Up to MAX_CONSECUTIVE_POLL_ERRORS consecutive failed status requests are
        tolerated before the last error is raised.
        """
        start_time = time.time()
        consecutive_errors = 0

        while True:
            try:
                job = self.get_job(job_id)
            except httpx.HTTPError as e:
                consecutive_errors += 1
                if consecutive_errors >= MAX_CONSECUTIVE_POLL_ERRORS:
                    raise
                logger.warning(
                    "Polling job %s failed (%d/%d), retrying: %s",
                    job_id,
                    consecutive_errors,
                    MAX_CONSECUTIVE_POLL_ERRORS,
                    e,
                )
            else:
                consecutive_errors = 0
                logger.info(f"Job {job_id} status: {job.status}")
                if job.status in ["completed", "failed", "canceled"]:
                    return job

            if timeout and (time.time() - start_time) > timeout:
                raise TimeoutError(f"Job {job_id} did not complete within {timeout} seconds")

            time.sleep(poll_interval)

    def train_and_wait(
        self,
        config_id: str,
        data: pd.DataFrame,
        run_info: RunInfo,
        geo_features: dict[str, Any] | None = None,
        timeout: float | None = 7200,
    ) -> tuple[chapkit.ChapkitJobRecord, str]:
        """Train a model and wait for completion.

        Returns:
            Tuple of (job record, artifact_id)
        """
        result = self.train(config_id, data, run_info, geo_features)
        job = self.wait_for_job(result.job_id, timeout=timeout)
        return job, result.artifact_id

    def predict_and_wait(
        self,
        artifact_id: str,
        future_data: pd.DataFrame,
        run_info: RunInfo,
        historic_data: pd.DataFrame | None = None,
        geo_features: dict[str, Any] | None = None,
        timeout: float | None = 7200,
    ) -> tuple[chapkit.ChapkitJobRecord, str]:
        """Make predictions and wait for completion.

        Returns:
            Tuple of (job record, artifact_id)
        """
        result = self.predict(artifact_id, future_data, run_info, historic_data, geo_features)
        job = self.wait_for_job(result.job_id, timeout=timeout)
        return job, result.artifact_id
