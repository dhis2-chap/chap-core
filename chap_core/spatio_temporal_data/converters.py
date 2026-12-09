import json
from collections.abc import Sequence

import pandas as pd

from chap_core.api_types import FeatureCollectionModel
from chap_core.database.dataset_tables import DataSet, ObservationBase
from chap_core.datatypes import create_tsdataclass
from chap_core.spatio_temporal_data.temporal_dataclass import DataSet as _DataSet


def observations_to_dataframe(observations) -> pd.DataFrame:
    """Flatten Observation rows into a long DataFrame.

    Columns: ``[location, time_period, feature_name, value]``. Unlike
    :func:`observations_to_dataset` this does not pivot or build a domain object,
    so it works for arbitrary (possibly non-contiguous) period subsets.
    """
    columns = ["location", "time_period", "feature_name", "value"]
    obs_dicts = [obs.model_dump() for obs in observations]
    if not obs_dicts:
        return pd.DataFrame(columns=columns)
    dataframe = pd.DataFrame(obs_dicts).rename(columns={"org_unit": "location", "period": "time_period"})
    return dataframe[columns]


def observations_to_dataset(dataclass, observations, fill_missing=False):
    obs_dicts = [obs.model_dump() for obs in observations]
    dataframe = pd.DataFrame(obs_dicts).rename(columns={"org_unit": "location", "period": "time_period"})
    dataframe = dataframe.set_index(["location", "time_period"])
    pivoted = dataframe.pivot(columns="feature_name", values="value").reset_index()
    new_dataset = _DataSet.from_pandas(pivoted, dataclass, fill_missing=fill_missing)
    return new_dataset


def dataset_model_to_dataset(dataset: DataSet, observations: Sequence[ObservationBase]):
    """Build a ``_DataSet`` from a dataset row and its observations, with the row's polygons."""
    dataclass = create_tsdataclass(dataset.covariates)
    ds = observations_to_dataset(dataclass, observations)
    if dataset.geojson is not None:
        geojson = dataset.geojson
        if isinstance(geojson, str):
            geojson = json.loads(geojson)
        polygons = FeatureCollectionModel.model_validate(geojson)
        ds.set_polygons(polygons)
    return ds
