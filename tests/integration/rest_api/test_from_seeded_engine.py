import json

import altair
import numpy as np
import pandas as pd
import pytest
from sqlmodel import Session, select
from starlette.testclient import TestClient

from chap_core.api_types import DataElement, DataList
from chap_core.database.dataset_manager import DataSetManager
from chap_core.database.dataset_tables import DataSet, DataSetCreateInfo
from chap_core.database.tables import Backtest, BacktestForecast, BacktestRead, Prediction, PredictionSamplesEntry
from chap_core.rest_api.app import app
from chap_core.rest_api.v1.routers.dependencies import get_session


class DirectClient(TestClient):
    def get_json(self, *args, **kwargs):
        response = self.get(*args, **kwargs)
        assert response.status_code == 200, response.json()
        return response.json()

    def get_obj(self, *args, **kwargs):
        model = kwargs.pop("__model__")
        response = self.get_json(*args, **kwargs)
        return model.model_validate(response)


client = DirectClient(app)


def test_dataset(seeded_session: Session):
    dataset = seeded_session.exec(select(DataSet)).all()
    assert dataset[0].data_sources is not None
    assert dataset[0].data_sources[0].covariate == "mean_temperature"
    assert dataset[0].period_type == "month"
    assert len(dataset) == 3
    assert not dataset[1].data_sources
    assert len(DataSetManager(seeded_session).observations(dataset[1].id)) > 0


def test_get_evaluation_entries(override_session):
    params = {"backtestId": 1, "quantiles": [0.1, 0.5, 0.9]}
    evaluation_entries = client.get_json("/v1/analytics/evaluation-entry", params=params)
    assert len(evaluation_entries) > 3


def test_actual_cases(override_session):
    actual_cases = client.get_json("/v1/analytics/actualCases/1")
    assert len(actual_cases) >= 3


def test_actual_cases_dataset(override_session):
    actual_cases = client.get_json("/v1/analytics/actualCases/1?isDatasetId=true")
    assert len(actual_cases) >= 3


def test_actual_cases_all_locations_sums_per_period(override_session, caplog):
    per_location = client.get_json("/v1/analytics/actual-cases/1")
    expected: dict[str, float] = {}
    for entry in per_location["data"]:
        expected[entry["pe"]] = expected.get(entry["pe"], 0.0) + (entry["value"] or 0.0)

    with caplog.at_level("DEBUG"):
        summed = client.get_json("/v1/analytics/actual-cases/1", params={"orgUnits": ["adm0"]})

    assert {entry["ou"] for entry in summed["data"]} == {"adm0"}
    assert [entry["pe"] for entry in summed["data"]] == list(expected)
    assert {entry["pe"]: entry["value"] for entry in summed["data"]} == pytest.approx(expected)
    assert "Observation(" not in caplog.text
    assert "period=" not in caplog.text


def test_actual_cases_filters_org_units(override_session):
    all_rows = client.get_json("/v1/analytics/actual-cases/1")["data"]
    org_unit = all_rows[0]["ou"]
    filtered = client.get_json("/v1/analytics/actual-cases/1", params={"orgUnits": [org_unit]})["data"]
    assert filtered == [row for row in all_rows if row["ou"] == org_unit]


def test_actual_cases_body_matches_the_data_list_model(override_session, seeded_session):
    dataset = seeded_session.exec(select(DataSet).where(DataSet.name == "dataset_with_nans")).one()
    target_rows = DataSetManager(seeded_session).observations(dataset.id, feature_names=[dataset.target_column])
    expected = DataList(
        featureId=dataset.target_column,
        dhis2Id=dataset.target_column,
        data=[
            DataElement(pe=obs.period, ou=obs.org_unit, value=None if obs.value is None else float(obs.value))
            for obs in target_rows
        ],
    )

    response = client.get_json(f"/v1/analytics/actual-cases/{dataset.id}", params={"isDatasetId": True})

    assert response == expected.model_dump()
    assert any(entry["value"] is None for entry in response["data"])


def test_actual_cases_without_observations_is_not_found(override_session):
    response = client.get("/v1/analytics/actual-cases/1", params={"orgUnits": ["unknown-org-unit"]})
    assert response.status_code == 404, response.text


def test_actual_cases_returns_infinite_values_as_null(file_engine, health_population_data):
    location, series = next(iter(health_population_data.items()))
    series.disease_cases[0] = float("inf")
    with Session(file_engine) as session:
        dataset_id = DataSetManager(session).save_dataset(
            DataSetCreateInfo(name="with_infinity"), health_population_data, None
        )

    def get_test_session():
        with Session(file_engine) as session:
            yield session

    app.dependency_overrides[get_session] = get_test_session
    try:
        response = client.get(
            f"/v1/analytics/actual-cases/{dataset_id}", params={"orgUnits": [location], "isDatasetId": True}
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert b"Infinity" not in response.content
    assert response.json()["data"][0] == {"pe": series.time_period[0].id, "ou": location, "value": None}


def _weekly_actual_cases(dataset_id, **params):
    return client.get(f"/v1/analytics/actual-cases/{dataset_id}", params={"isDatasetId": True, **params})


def test_actual_cases_period_range_returns_only_periods_inside_it(override_session, weekly_dataset_id):
    all_rows = _weekly_actual_cases(weekly_dataset_id).json()["data"]

    response = _weekly_actual_cases(weekly_dataset_id, startPeriod="2021W1", endPeriod="2021W10")

    assert response.status_code == 200, response.text
    expected = [row for row in all_rows if "2021W01" <= row["pe"] <= "2021W10"]
    assert response.json()["data"] == expected
    assert {row["pe"] for row in expected} == {f"2021W{week:02d}" for week in range(1, 11)}


@pytest.mark.parametrize(
    ("params", "inside"),
    [
        ({"startPeriod": "2022W50"}, lambda period: period >= "2022W50"),
        ({"endPeriod": "2020W03"}, lambda period: period <= "2020W03"),
    ],
)
def test_actual_cases_period_range_with_one_bound(override_session, weekly_dataset_id, params, inside):
    all_rows = _weekly_actual_cases(weekly_dataset_id).json()["data"]

    data = _weekly_actual_cases(weekly_dataset_id, **params).json()["data"]

    assert data == [row for row in all_rows if inside(row["pe"])]
    assert data


def test_actual_cases_period_range_sums_all_locations_within_range(override_session, weekly_dataset_id):
    rows = _weekly_actual_cases(weekly_dataset_id, startPeriod="2021W05", endPeriod="2021W07").json()["data"]
    expected: dict[str, float] = {}
    for row in rows:
        expected[row["pe"]] = expected.get(row["pe"], 0.0) + row["value"]

    summed = _weekly_actual_cases(
        weekly_dataset_id, orgUnits=["adm0"], startPeriod="2021W05", endPeriod="2021W07"
    ).json()["data"]

    assert {row["pe"]: row["value"] for row in summed} == pytest.approx(expected)
    assert [row["pe"] for row in summed] == ["2021W05", "2021W06", "2021W07"]


def test_actual_cases_period_range_outside_the_data_is_empty(override_session, weekly_dataset_id):
    response = _weekly_actual_cases(weekly_dataset_id, startPeriod="2030W01", endPeriod="2030W10")

    assert response.status_code == 200, response.text
    assert response.json()["data"] == []


@pytest.mark.parametrize(
    "params",
    [
        {"startPeriod": "202101"},
        {"endPeriod": "2021SunW01"},
        {"startPeriod": "not-a-period"},
        {"startPeriod": "2021W10", "endPeriod": "2021W01"},
    ],
)
def test_actual_cases_rejects_bad_period_range(override_session, weekly_dataset_id, params):
    response = _weekly_actual_cases(weekly_dataset_id, **params)

    assert response.status_code == 422, response.text


def test_actual_cases_checks_period_type_of_dataset_without_period_columns(
    override_session, seeded_session, weekly_dataset_id
):
    dataset = seeded_session.get(DataSet, weekly_dataset_id)
    dataset.first_period = dataset.last_period = dataset.period_type = None
    seeded_session.commit()

    assert _weekly_actual_cases(weekly_dataset_id, startPeriod="202101").status_code == 422
    assert _weekly_actual_cases(weekly_dataset_id, startPeriod="2021W01").status_code == 200


def test_actual_cases_alias(override_session):
    actual_cases = client.get_json("/v1/analytics/actual-cases/1")
    assert len(actual_cases) >= 3


def test_get_prediction_entries(override_session):
    params = {"predictionId": 1, "quantiles": [0.0, 0.5, 0.9]}
    prediction_entries = client.get_json("/v1/analytics/prediction-entry", params=params)
    assert len(prediction_entries) > 3


QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]


@pytest.mark.parametrize(
    "url, params",
    [
        ("/v1/analytics/prediction-entry", {"predictionId": 1}),
        ("/v1/analytics/prediction-entry/1", {}),
    ],
)
def test_prediction_entries_are_the_quantiles_of_each_forecast(override_session, seeded_session, url, params):
    forecasts = sorted(seeded_session.get(Prediction, 1).forecasts, key=lambda forecast: forecast.id)
    expected = [
        {
            "orgUnit": f.org_unit,
            "period": f.period,
            "quantile": q,
            "value": pytest.approx(float(np.quantile(f.values, q))),
        }
        for f in forecasts
        for q in QUANTILES
    ]

    response = client.get_json(url, params={**params, "quantiles": QUANTILES})

    assert response == expected


def test_prediction_entries_with_mixed_sample_counts(override_session, seeded_session):
    prediction = seeded_session.get(Prediction, 1)
    first = prediction.forecasts[0]
    for n_samples in [3, 7, 3, 1, 7]:
        prediction.forecasts.append(
            PredictionSamplesEntry(
                org_unit=first.org_unit, period=first.period, values=[float(v) for v in range(n_samples, 0, -1)]
            )
        )
    seeded_session.commit()
    forecasts = sorted(prediction.forecasts, key=lambda forecast: forecast.id)
    assert len({len(f.values) for f in forecasts}) > 2
    expected = [pytest.approx(float(np.quantile(f.values, q))) for f in forecasts for q in QUANTILES]

    response = client.get_json("/v1/analytics/prediction-entry/1", params={"quantiles": QUANTILES})

    assert [entry["value"] for entry in response] == expected


def test_prediction_entries_of_an_unknown_prediction_is_not_found(override_session):
    response = client.get("/v1/analytics/prediction-entry/999", params={"quantiles": QUANTILES})
    assert response.status_code == 404, response.text


def test_evaluation_entries_are_the_quantiles_of_each_forecast(override_session, seeded_session):
    forecasts = seeded_session.exec(
        select(BacktestForecast).where(BacktestForecast.backtest_id == 1).order_by(BacktestForecast.id)
    ).all()
    expected = [
        {
            "orgUnit": f.org_unit,
            "period": f.period,
            "quantile": q,
            "value": pytest.approx(float(np.quantile(f.values, q))),
            "splitPeriod": f.last_seen_period,
        }
        for f in forecasts
        for q in QUANTILES
    ]

    response = client.get_json("/v1/analytics/evaluation-entry", params={"backtestId": 1, "quantiles": QUANTILES})

    assert response == expected


def test_evaluation_entries_for_adm0_are_the_quantiles_of_the_summed_samples(override_session, seeded_session):
    forecasts = seeded_session.exec(
        select(BacktestForecast).where(BacktestForecast.backtest_id == 1).order_by(BacktestForecast.id)
    ).all()
    summed: dict[tuple[str, str], np.ndarray] = {}
    for f in forecasts:
        key = (f.period, f.last_seen_period)
        summed[key] = summed.get(key, np.zeros(len(f.values))) + np.array(f.values)
    expected = [
        {
            "orgUnit": "adm0",
            "period": period,
            "quantile": q,
            "value": pytest.approx(float(np.quantile(samples, q))),
            "splitPeriod": split_period,
        }
        for (period, split_period), samples in summed.items()
        for q in QUANTILES
    ]

    response = client.get_json(
        "/v1/analytics/evaluation-entry", params={"backtestId": 1, "quantiles": QUANTILES, "orgUnits": ["adm0"]}
    )

    assert response == expected


def test_get_backtest(override_session):
    backtest: BacktestRead = client.get_obj("/v1/crud/backtests/1/info", __model__=BacktestRead)
    dataset = backtest.dataset
    assert dataset.data_sources is not None
    assert dataset.data_sources[0].covariate == "mean_temperature"
    assert len(dataset.org_units) == 3, dataset.org_units
    assert dataset.first_period
    assert dataset.last_period


@pytest.mark.parametrize("plot_name", ["standardized-feature-plot", "seasonal-correlation-plot"])
def test_data_plot(override_session, tmp_path, plot_name):
    response = client.get("/v1/visualization/dataset-plots/%s/2" % plot_name)
    assert response.status_code == 200, response.json()
    vega_spec = response.json()
    html_template = wrap_vega_spec(vega_spec)
    # with open(tmp_path/"chap_core_chart.html", "w") as f:
    #    f.write(html_template)


def test_dataset_df(override_session):
    dict_json = client.get_json("/v1/crud/datasets/1/df")
    df = pd.DataFrame(dict_json)
    assert "2022-01" in set(df["time_period"])
    assert len(df) > 10
    # assert "mean_temperature" in df[0], df[0].keys()
    # assert "cases" in df[0], df[0].keys()


def test_deleting_a_dataset_in_use_is_refused_with_its_backtests_and_predictions(override_session, seeded_session):
    backtest_ids = sorted(seeded_session.exec(select(Backtest.id).where(Backtest.dataset_id == 1)).all())
    prediction_ids = sorted(seeded_session.exec(select(Prediction.id).where(Prediction.dataset_id == 1)).all())
    assert backtest_ids and prediction_ids

    response = client.delete("/v1/crud/datasets/1")

    assert response.status_code == 409
    assert f"backtests {backtest_ids}" in response.json()["detail"]
    assert f"predictions {prediction_ids}" in response.json()["detail"]
    assert client.get("/v1/crud/datasets/1").status_code == 200


def test_deleting_an_unused_dataset_removes_it(override_session, seeded_session):
    used = set(seeded_session.exec(select(Backtest.dataset_id)).all()) | set(
        seeded_session.exec(select(Prediction.dataset_id)).all()
    )
    dataset_id = next(id for id in seeded_session.exec(select(DataSet.id)).all() if id not in used)

    assert client.delete(f"/v1/crud/datasets/{dataset_id}").status_code == 200
    assert client.get(f"/v1/crud/datasets/{dataset_id}").status_code == 404


def test_deleting_an_unknown_dataset_is_404(override_session):
    assert client.delete("/v1/crud/datasets/999999").status_code == 404


def test_metrics_csv(override_session):
    response = client.get("/v1/crud/metric/csv", params={"backtestId": 1})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/csv")
    lines = response.text.strip().splitlines()
    assert lines[0] == "metric_id,location,time_period,horizon_distance,metric"
    assert len(lines) > 1
    metric_ids = {line.split(",", 1)[0] for line in lines[1:]}
    assert {"crps", "mae", "rmse"}.issubset(metric_ids)


def test_metrics_csv_missing(override_session):
    response = client.get("/v1/crud/metric/csv", params={"backtestId": 9999})
    assert response.status_code == 404


def test_backtest_plot(override_session, tmp_path):
    response = client.get("/v1/visualization/backtest-plots/evaluation_plot/1")
    assert response.status_code == 200, response.json()
    vega_spec = response.json()
    html_template = wrap_vega_spec(vega_spec)
    # with open(tmp_path/"chap_core_chart.html", "w") as f:
    #    f.write(html_template)


def test_threshold_strategies_discovery(override_session):
    strategies = client.get_json("/v1/analytics/thresholds/strategies")
    ids = {s["id"] for s in strategies}
    assert {"seasonal", "percentile", "c_sum"}.issubset(ids)
    seasonal = next(s for s in strategies if s["id"] == "seasonal")
    assert seasonal["displayName"]
    assert seasonal["description"]


def test_threshold_params_schema_is_discriminated_union():
    """Lock in the tagged union in OpenAPI: sqlmodel.Field on the params field silently drops it."""
    schema = client.get_json("/openapi.json")
    for model in ("ThresholdRequest", "ThresholdResponse"):
        params = schema["components"]["schemas"][model]["properties"]["params"]
        assert "oneOf" in params, params
        assert params["discriminator"]["propertyName"] == "type"
        mapping = params["discriminator"]["mapping"]
        assert set(mapping) == {"seasonal", "percentile", "c_sum"}
        # the discriminator must be required, or generated clients get `type?: string` and cannot narrow the union
        for ref in mapping.values():
            member = schema["components"]["schemas"][ref.rsplit("/", 1)[-1]]
            assert "type" in member.get("required", []), member
    assert schema["components"]["schemas"]["ThresholdResponse"]["properties"]["lines"]["type"] == "array"


def test_weather_provider_discovery(override_session):
    providers = client.get_json("/v1/analytics/weather-providers")
    by_id = {p["id"]: p for p in providers}
    assert {"climatology", "observed"} <= set(by_id)
    assert by_id["climatology"]["displayName"]
    assert by_id["climatology"]["description"]
    assert by_id["climatology"]["leaksFutureData"] is False
    assert by_id["observed"]["leaksFutureData"] is True


def test_compute_thresholds(override_session):
    body = {"dataset_id": 1, "period_ids": ["2023-01", "2023-02"], "params": {"type": "seasonal"}}
    response = client.post("/v1/analytics/thresholds", json=body)
    assert response.status_code == 200, response.json()
    result = response.json()
    # the resolved params echo back the applied defaults
    assert result["params"] == {"type": "seasonal", "stdMultiplier": 2.0}
    assert result["lines"] == [2.0]
    entries = result["entries"]
    # 2 requested periods x 3 locations in the seeded dataset
    assert len(entries) == 6
    assert {e["period"] for e in entries} == {"2023-01", "2023-02"}
    assert {e["location"] for e in entries} == {"loc_1", "loc_2", "loc_3"}
    assert all(len(e["values"]) == 1 and e["values"][0] is not None for e in entries)


def test_compute_thresholds_multi_line(override_session):
    body = {
        "dataset_id": 1,
        "period_ids": ["2023-01"],
        "params": {"type": "percentile", "quantile": [0.25, 0.75], "baselineYears": None},
    }
    response = client.post("/v1/analytics/thresholds", json=body)
    assert response.status_code == 200, response.json()
    result = response.json()
    assert result["params"] == {"type": "percentile", "quantile": [0.25, 0.75], "baselineYears": None}
    assert result["lines"] == [0.25, 0.75]
    for entry in result["entries"]:
        assert len(entry["values"]) == 2
        # values are positional in request order: 25th percentile <= 75th percentile
        assert entry["values"][0] <= entry["values"][1]


def test_compute_thresholds_filters_by_locations(override_session):
    body = {"dataset_id": 1, "period_ids": ["2023-01"], "params": {"type": "seasonal"}, "locations": ["loc_1"]}
    response = client.post("/v1/analytics/thresholds", json=body)
    assert response.status_code == 200, response.json()
    assert {e["location"] for e in response.json()["entries"]} == {"loc_1"}


def test_compute_thresholds_fills_missing_combinations_with_null(override_session):
    """Every requested (period, location) gets an entry in request order, even without data."""
    body = {
        "dataset_id": 1,
        "period_ids": ["2023-02", "2023-01"],
        "params": {"type": "seasonal", "stdMultiplier": [1.0, 2.0]},
        "locations": ["loc_1", "loc_missing"],
    }
    response = client.post("/v1/analytics/thresholds", json=body)
    assert response.status_code == 200, response.json()
    entries = response.json()["entries"]
    assert [(e["period"], e["location"]) for e in entries] == [
        (period, location) for period in ("2023-02", "2023-01") for location in ("loc_1", "loc_missing")
    ]
    for entry in entries:
        assert len(entry["values"]) == 2
        if entry["location"] == "loc_missing":
            assert entry["values"] == [None, None]
        else:
            assert None not in entry["values"]


def test_compute_thresholds_unknown_strategy_type(override_session):
    body = {"dataset_id": 1, "period_ids": ["2023-01"], "params": {"type": "does_not_exist"}}
    response = client.post("/v1/analytics/thresholds", json=body)
    assert response.status_code == 422, response.text


def test_compute_thresholds_invalid_params(override_session):
    body = {"dataset_id": 1, "period_ids": ["2023-01"], "params": {"type": "percentile", "quantile": 1.5}}
    response = client.post("/v1/analytics/thresholds", json=body)
    assert response.status_code == 422, response.text


def test_compute_thresholds_future_period_matches_static_channel(override_session):
    """A period beyond the data gets the same line as an in-range period of the same season."""
    params = {"type": "percentile", "baselineYears": None}
    in_range = client.post(
        "/v1/analytics/thresholds", json={"dataset_id": 1, "period_ids": ["2023-01"], "params": params}
    )
    future = client.post(
        "/v1/analytics/thresholds", json={"dataset_id": 1, "period_ids": ["2050-01"], "params": params}
    )
    assert in_range.status_code == 200, in_range.text
    assert future.status_code == 200, future.text
    by_location = {e["location"]: e["values"] for e in in_range.json()["entries"]}
    assert {e["location"]: e["values"] for e in future.json()["entries"]} == by_location


def test_compute_thresholds_frequency_mismatch_returns_400(override_session):
    body = {"dataset_id": 1, "period_ids": ["2023W01"], "params": {"type": "percentile"}}
    response = client.post("/v1/analytics/thresholds", json=body)
    assert response.status_code == 400, response.text


def test_compute_thresholds_unknown_dataset(override_session):
    body = {"dataset_id": 9999, "period_ids": ["2023-01"], "params": {"type": "seasonal"}}
    response = client.post("/v1/analytics/thresholds", json=body)
    assert response.status_code == 404, response.text


def wrap_vega_spec(vega_spec) -> str:
    html_template = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://cdn.jsdelivr.net/npm/vega@5"></script>
        <script src="https://cdn.jsdelivr.net/npm/vega-embed@6"></script>
    </head>
    <body>
        <div id="vis"></div>
        <script type="text/javascript">
            vegaEmbed('#vis', {json.dumps(vega_spec)});
        </script>
    </body>
    </html>
    """
    return html_template
