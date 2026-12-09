"""Resolve reviewed chapkit image pins from the CHAP model marketplace."""

from dataclasses import dataclass
from typing import Any, Literal

import httpx
import yaml
from pydantic import BaseModel, Field

from chap_core.settings import get_settings

# BaseConfig fields chapkit reserves. CHAP supplies them itself at run time, so they are not
# user options of a template and not option values of a configuration.
RESERVED_CONFIG_KEYS = ("prediction_periods", "additional_continuous_covariates")


def registry_url() -> str:
    """Base URL of the marketplace registry, overridable with CHAP_MARKETPLACE_URL."""
    return get_settings().marketplace_url.rstrip("/")


class Registry(BaseModel):
    schema_version: Literal[2]
    models: list[str]


class ModelVersion(BaseModel):
    version: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}$")
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    image_tag: str = Field(pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}$")
    # Content hash of the reviewed image; tags can be moved, a digest cannot.
    image_digest: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    status: str


class ModelSource(BaseModel):
    image: str = Field(pattern=r"^[a-z0-9][a-z0-9._/\-]*$")
    repository: str | None = None


class Attribution(BaseModel):
    author: str | None = None
    organization: str | None = None
    contact: str | None = None
    citation: str | None = None


class Compatibility(BaseModel):
    period_types: list[Literal["weekly", "monthly"]] = []
    min_prediction_periods: int | None = None
    max_prediction_periods: int | None = None
    requires_geo: bool = False


class Covariates(BaseModel):
    required: list[str] = []
    defaults: list[str] = []
    allow_free_additional: bool = False


class Configuration(BaseModel):
    description: str | None = None
    config: dict[str, Any]


class MarketplaceModel(BaseModel):
    schema_version: Literal[2]
    id: str
    service_id: str
    kind: Literal["model", "starter"]
    # Flags the model as a comparison model that other models are compared against on request.
    role: Literal["comparison"] | None = None
    # The authors opt the model in to the marketplace benchmarks.
    benchmarking: bool = False
    display_name: str | None = None
    assessed_status: Literal["gray", "red", "orange", "yellow", "green"] | None = None
    summary: str | None = None
    source: ModelSource
    attribution: Attribution = Attribution()
    compatibility: Compatibility = Compatibility()
    covariates: Covariates = Covariates()
    channels: dict[str, str]
    versions: list[ModelVersion]
    configurations: dict[str, Configuration] = {}


@dataclass(frozen=True)
class ModelPin:
    image: str
    version: str
    commit: str
    entry: MarketplaceModel


def list_models(base_url: str | None = None) -> tuple[list[MarketplaceModel], dict[str, str]]:
    """Every valid entry the registry lists, in registry order, and why each other entry could not be read."""
    base_url = (base_url or registry_url()).rstrip("/")
    entries, invalid = [], {}
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        registry = _fetch_registry(client, base_url)
        for model_file in registry.models:
            try:
                entries.append(_fetch_entry(client, base_url, model_file))
            except (httpx.HTTPError, ValueError, yaml.YAMLError) as error:
                invalid[model_file] = str(error)
    return entries, invalid


def resolve_model(model: str, base_url: str | None = None) -> ModelPin:
    """Return only the registry's verified stable pin, never the latest channel.

    Raises ValueError when the model is not usable, or the registry cannot be reached.
    """
    base_url = (base_url or registry_url()).rstrip("/")
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        try:
            registry = _fetch_registry(client, base_url)
            model_file = f"models/{model}.yaml"
            if model_file not in registry.models:
                raise ValueError(f"Model '{model}' is not listed in the marketplace.")
            entry = _fetch_entry(client, base_url, model_file)
        except httpx.HTTPError as e:
            raise ValueError(f"Could not read the model registry at {base_url}: {e}") from e
    if entry.id != model or entry.service_id != model.replace("_", "-"):
        raise ValueError(f"Marketplace identity does not match '{model}'.")
    return stable_pin(entry)


def _fetch_registry(client: httpx.Client, base_url: str) -> Registry:
    response = client.get(f"{base_url}/registry.yaml")
    response.raise_for_status()
    return Registry.model_validate(yaml.safe_load(response.text))


def _fetch_entry(client: httpx.Client, base_url: str, model_file: str) -> MarketplaceModel:
    response = client.get(f"{base_url}/{model_file}")
    response.raise_for_status()
    return MarketplaceModel.model_validate(yaml.safe_load(response.text))


def stable_pin(entry: MarketplaceModel) -> ModelPin:
    """The verified stable version of an entry, as the image pin to run."""
    model = entry.id
    if entry.kind != "model":
        raise ValueError(f"'{model}' is a starter for model authors, not a forecasting model.")
    stable = entry.channels.get("stable")
    version = next((version for version in entry.versions if version.version == stable), None)
    if version is None or version.status != "verified":
        raise ValueError(f"Model '{model}' has no verified stable version.")
    # The tag must name this version's commit, so the pin stays readable.
    prefix = version.image_tag[4:] if version.image_tag.startswith("sha-") else ""
    if len(prefix) < 7 or not version.commit.startswith(prefix):
        raise ValueError(f"Model '{model}' has an invalid stable image pin; expected a sha-<commit> tag.")
    # Any registry tag can be moved after review, so the image is pulled by its reviewed digest.
    if version.image_digest is None:
        raise ValueError(f"Model '{model}' has no image digest for its stable version.")
    image = f"{entry.source.image}:{version.image_tag}@{version.image_digest}"
    return ModelPin(image=image, version=version.version, commit=version.commit, entry=entry)


def configured_model_requests(pin: ModelPin, model_template_id: int) -> list[dict[str, Any]]:
    """One ``POST /v1/crud/configured-models`` body per verified configuration of the pin.

    A registry ``config`` is the flat object the chapkit service accepts. Its reserved
    BaseConfig keys are split out: the covariate list is stored as such, and the horizon
    is dropped because CHAP sets it per run. An entry without configurations gets one
    ``default`` configuration with the service defaults, so the model can run.
    """
    configurations = {name: dict(c.config) for name, c in pin.entry.configurations.items()} or {"default": {}}
    requests = []
    for name, config in configurations.items():
        covariates = config.pop("additional_continuous_covariates", pin.entry.covariates.defaults)
        for key in RESERVED_CONFIG_KEYS:
            config.pop(key, None)
        requests.append(
            {
                "name": name,
                "model_template_id": model_template_id,
                "user_option_values": config,
                "additional_continuous_covariates": list(covariates),
            }
        )
    return requests
