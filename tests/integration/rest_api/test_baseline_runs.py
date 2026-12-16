import dataclasses
import datetime

import pytest
from fastapi.testclient import TestClient
from sqlmodel import select

from chap_core.assessment.metrics import get_comparison_description
from chap_core.database.base_tables import utc_now
from chap_core.database.database import SessionWrapper
from chap_core.database.dataset_tables import DataSet
from chap_core.database.model_templates_and_config_tables import ModelConfiguration, ModelTemplateRole
from chap_core.database.tables import (
    Backtest,
    BacktestSpecification,
    Prediction,
    SpecificationBaseline,
    SpecificationBaselineStatus,
)
from chap_core.models.builtin import (
    BaselineNotApplicable,
    builtin_template_config,
    get_builtin_model,
    get_builtin_models,
)
from chap_core.rest_api.app import app
from chap_core.rest_api.baseline_runs import STALE_CLAIM_AFTER, request_baselines, run_baseline
from chap_core.rest_api.celery_tasks import JOB_NAME_KW
from chap_core.rest_api.data_models import BacktestCreate
from chap_core.rest_api.db_worker_functions import run_backtest

client = TestClient(app)
PARAMS = {"n_periods": 3, "n_splits": 2, "stride": 1}


@pytest.fixture
def specification_id(p_seeded_engine):
    with SessionWrapper(p_seeded_engine) as session:
        dataset_id = session.session.exec(select(DataSet.id)).first()
        backtest_id = run_backtest(
            BacktestCreate(name="model", dataset_id=dataset_id, model_id="naive_model"), session=session, **PARAMS
        )
        return session.session.get(Backtest, backtest_id).specification_id


def _run_queued(engine, worker):
    with SessionWrapper(engine) as session:
        for func, (specification_baseline_id,), _ in list(worker.queued):
            assert func is run_baseline
            run_baseline(specification_baseline_id, session=session)


def _rows(engine, specification_id):
    with SessionWrapper(engine) as session:
        rows = session.session.exec(
            select(SpecificationBaseline).where(SpecificationBaseline.specification_id == specification_id)
        ).all()
        return {session.get_configured_model_by_id_or_name(row.configured_model_id).name: row for row in rows}


def test_each_baseline_is_queued_once_per_specification(p_seeded_engine, specification_id, baseline_worker):
    with SessionWrapper(p_seeded_engine) as session:
        baselines = {model.name for model in session.get_baseline_models()}
        first = request_baselines(session, specification_id)
        assert request_baselines(session, specification_id) == []

    assert baselines == {
        "global_median",
        "persistence",
        "recent_mean",
        "seasonal_median",
        "seasonal_shift_persistence",
        "seasonal_shift_recent_mean",
    }
    assert len(first) == len(baseline_worker.queued) == len(baselines)
    assert not any("database_url" in kwargs for _, _, kwargs in baseline_worker.queued)
    rows = _rows(p_seeded_engine, specification_id)
    assert set(rows) == baselines
    assert {row.status for row in rows.values()} == {SpecificationBaselineStatus.pending}


def test_baseline_jobs_are_named_after_their_dataset_and_model(p_seeded_engine, specification_id, baseline_worker):
    with SessionWrapper(p_seeded_engine) as session:
        dataset_name = session.session.get(BacktestSpecification, specification_id).dataset.name
        baselines = {model.name for model in session.get_baseline_models()}
        request_baselines(session, specification_id)

    names = {kwargs[JOB_NAME_KW] for _, _, kwargs in baseline_worker.queued}
    assert names == {f"{dataset_name}/baseline/{baseline}" for baseline in baselines}


def test_baseline_runs_store_their_backtests(p_seeded_engine, specification_id, baseline_worker):
    with SessionWrapper(p_seeded_engine) as session:
        request_baselines(session, specification_id)
    _run_queued(p_seeded_engine, baseline_worker)

    rows = _rows(p_seeded_engine, specification_id)
    with SessionWrapper(p_seeded_engine) as session:
        for name, row in rows.items():
            assert row.status == SpecificationBaselineStatus.done
            backtest = session.session.get(Backtest, row.backtest_id)
            assert (backtest.model_id, backtest.specification_id) == (name, specification_id)
    # Running baselines does not queue more baselines.
    assert len(baseline_worker.queued) == len(rows)


def test_a_failing_baseline_is_not_applicable_and_the_others_still_run(
    p_seeded_engine, specification_id, baseline_worker, monkeypatch
):
    def fail(*args, **kwargs):
        raise BaselineNotApplicable("too little history")

    monkeypatch.setattr(get_builtin_model("seasonal_shift_persistence"), "predict", fail)
    with SessionWrapper(p_seeded_engine) as session:
        request_baselines(session, specification_id)
    _run_queued(p_seeded_engine, baseline_worker)

    rows = _rows(p_seeded_engine, specification_id)
    assert (rows["seasonal_shift_persistence"].status, rows["seasonal_shift_persistence"].backtest_id) == (
        SpecificationBaselineStatus.not_applicable,
        None,
    )
    assert rows["seasonal_shift_persistence"].message == "too little history"
    assert rows["global_median"].status == SpecificationBaselineStatus.done
    # Not applicable is final, so reading the specification again does not retry it.
    with SessionWrapper(p_seeded_engine) as session:
        assert request_baselines(session, specification_id) == []


def test_a_baseline_failing_for_another_reason_fails_its_job_and_is_retried_a_day_later(
    p_seeded_engine, specification_id, baseline_worker, monkeypatch
):
    # A plain ValueError may come from the shared backtest path, so it is not taken as "not applicable".
    def fail(*args, **kwargs):
        raise ValueError("bug in a shared path")

    monkeypatch.setattr(get_builtin_model("seasonal_shift_persistence"), "predict", fail)
    with SessionWrapper(p_seeded_engine) as session:
        request_baselines(session, specification_id)
    with pytest.raises(ValueError, match="bug in a shared path"):
        _run_queued(p_seeded_engine, baseline_worker)

    failed = _rows(p_seeded_engine, specification_id)["seasonal_shift_persistence"]
    assert (failed.status, failed.message) == (SpecificationBaselineStatus.failed, "bug in a shared path")
    with SessionWrapper(p_seeded_engine) as session:
        # A failure that repeats must not queue a job on every trigger.
        assert request_baselines(session, specification_id) == []
        row = session.session.get(SpecificationBaseline, failed.id)
        row.claimed_at = utc_now() - STALE_CLAIM_AFTER - datetime.timedelta(minutes=1)
        session.session.commit()
        assert request_baselines(session, specification_id) == [failed.id]
        assert session.session.get(SpecificationBaseline, failed.id).status == SpecificationBaselineStatus.pending


def test_a_baseline_still_pending_after_a_day_is_queued_again(p_seeded_engine, specification_id, baseline_worker):
    with SessionWrapper(p_seeded_engine) as session:
        first = request_baselines(session, specification_id)
        lost = session.session.get(SpecificationBaseline, first[0])
        lost.claimed_at = utc_now() - STALE_CLAIM_AFTER - datetime.timedelta(minutes=1)
        session.session.commit()

        assert request_baselines(session, specification_id) == [lost.id]
        assert request_baselines(session, specification_id) == []
    assert [args for _, args, _ in baseline_worker.queued[len(first) :]] == [(lost.id,)]


def test_a_new_baseline_version_is_queued_on_an_existing_specification(
    p_seeded_engine, specification_id, baseline_worker
):
    with SessionWrapper(p_seeded_engine) as session:
        request_baselines(session, specification_id)
        current = get_builtin_model("global_median").spec
        spec = dataclasses.replace(current, version=str(int(current.version) + 1))
        template_id = session.add_model_template_from_yaml_config(builtin_template_config(spec))
        session.get_model_template(template_id).role = spec.role
        model_id = session.add_configured_model(
            template_id, ModelConfiguration(additional_continuous_covariates=[], user_option_values={})
        )
        new = request_baselines(session, specification_id)

        assert [session.session.get(SpecificationBaseline, id).configured_model_id for id in new] == [model_id]


def test_a_baseline_that_cannot_be_queued_is_not_claimed(p_seeded_engine, specification_id, monkeypatch):
    from chap_core.rest_api import baseline_runs

    class _BrokerDown:
        def queue_db(self, *args, **kwargs):
            raise ConnectionError("broker down")

    monkeypatch.setattr(baseline_runs, "worker", _BrokerDown())
    with SessionWrapper(p_seeded_engine) as session:
        assert request_baselines(session, specification_id) == []
    assert _rows(p_seeded_engine, specification_id) == {}


def test_a_backtest_from_the_api_queues_the_baselines_of_its_specification(p_seeded_engine, baseline_worker):
    with SessionWrapper(p_seeded_engine) as session:
        dataset_id = session.session.exec(select(DataSet.id)).first()
        backtest_id = run_backtest(
            BacktestCreate(name="model", dataset_id=dataset_id, model_id="naive_model"),
            session=session,
            queue_baselines=True,
            **PARAMS,
        )
        specification_id = session.session.get(Backtest, backtest_id).specification_id

    assert len(baseline_worker.queued) == len(_rows(p_seeded_engine, specification_id)) == len(get_builtin_models())


def test_a_backtest_from_the_api_runs_even_when_requesting_baselines_fails(p_seeded_engine, monkeypatch):
    from chap_core.rest_api import baseline_runs

    def fail(*args, **kwargs):
        raise RuntimeError("database hiccup")

    monkeypatch.setattr(baseline_runs, "request_baselines", fail)
    with SessionWrapper(p_seeded_engine) as session:
        dataset_id = session.session.exec(select(DataSet.id)).first()
        backtest_id = run_backtest(
            BacktestCreate(name="model", dataset_id=dataset_id, model_id="naive_model"),
            session=session,
            queue_baselines=True,
            **PARAMS,
        )
        assert session.session.get(Backtest, backtest_id).forecasts


def test_deleting_a_dataset_whose_only_backtests_are_baselines_is_refused_with_their_ids(
    override_session, p_seeded_engine, baseline_worker
):
    with SessionWrapper(p_seeded_engine) as session:
        dataset_id = session.session.exec(select(DataSet.id)).first()
        backtest_id = run_backtest(
            BacktestCreate(name="model", dataset_id=dataset_id, model_id="naive_model"),
            session=session,
            queue_baselines=True,
            **PARAMS,
        )
    _run_queued(p_seeded_engine, baseline_worker)
    assert client.delete(f"/v1/crud/backtests/{backtest_id}").status_code == 200
    with SessionWrapper(p_seeded_engine) as session:
        # Clear the seeded backtests and predictions so only the hidden baselines are left.
        for row in [
            *session.session.exec(select(Backtest).where(Backtest.name != "baseline")).all(),
            *session.session.exec(select(Prediction)).all(),
        ]:
            session.session.delete(row)
        session.session.commit()
        baseline_ids = sorted(session.session.exec(select(Backtest.id).where(Backtest.dataset_id == dataset_id)).all())
    assert len(baseline_ids) == len(get_builtin_models())
    assert [b["id"] for b in client.get("/v1/crud/backtests").json()] == []

    response = client.delete(f"/v1/crud/datasets/{dataset_id}")

    assert response.status_code == 409
    assert f"backtests {baseline_ids}" in response.json()["detail"]


def test_reading_a_specification_queues_its_missing_baselines(override_session, specification_id, baseline_worker):
    assert client.get(f"/v1/crud/backtest-specifications/{specification_id}").status_code == 200
    assert len(baseline_worker.queued) == len(get_builtin_models())
    assert client.get(f"/v1/crud/backtest-specifications/{specification_id}").status_code == 200
    assert len(baseline_worker.queued) == len(get_builtin_models())


def _leaderboard(specification_id, **params):
    response = client.get(f"/v1/crud/backtest-specifications/{specification_id}", params=params)
    assert response.status_code == 200
    return response.json()


def test_the_leaderboard_lists_baselines_as_pending_until_they_have_run(
    override_session, specification_id, baseline_worker
):
    leaderboard = _leaderboard(specification_id)

    assert {b["configuredModel"]["name"]: b["status"] for b in leaderboard["baselines"]} == {
        "global_median": "pending",
        "persistence": "pending",
        "recent_mean": "pending",
        "seasonal_median": "pending",
        "seasonal_shift_persistence": "pending",
        "seasonal_shift_recent_mean": "pending",
    }
    assert leaderboard["comparisonModels"] is None
    assert all(backtest["comparisons"] == [] for backtest in leaderboard["backtests"])
    metrics = {metric["id"]: metric for metric in leaderboard["metrics"]}
    assert (metrics["mae"]["comparisonOp"], metrics["mae"]["comparisonDescription"]) == (
        "skill_ratio",
        get_comparison_description("skill_ratio"),
    )


def test_the_leaderboard_compares_each_backtest_with_the_baselines(
    override_session, p_seeded_engine, specification_id, baseline_worker, monkeypatch
):
    def fail(*args, **kwargs):
        raise BaselineNotApplicable("too little history")

    monkeypatch.setattr(get_builtin_model("seasonal_shift_recent_mean"), "predict", fail)
    with SessionWrapper(p_seeded_engine) as session:
        request_baselines(session, specification_id)
    _run_queued(p_seeded_engine, baseline_worker)
    # The seeded dataset is too small to score, so the scores are set here.
    with SessionWrapper(p_seeded_engine) as session:
        for row in _rows(p_seeded_engine, specification_id).values():
            if row.backtest_id is not None:
                session.session.get(Backtest, row.backtest_id).aggregate_metrics = {"mae": 4.0}
        model_backtest = session.session.exec(
            select(Backtest).where(Backtest.specification_id == specification_id, Backtest.model_id == "naive_model")
        ).first()
        model_backtest.aggregate_metrics = {"mae": 3.0}
        session.session.commit()
        model_backtest_id = model_backtest.id

    leaderboard = _leaderboard(specification_id)
    baselines = {b["configuredModel"]["name"]: b for b in leaderboard["baselines"]}
    assert (baselines["seasonal_shift_recent_mean"]["status"], baselines["seasonal_shift_recent_mean"]["message"]) == (
        "not_applicable",
        "too little history",
    )
    assert baselines["seasonal_shift_recent_mean"]["aggregateMetrics"] == {}
    done_ids = {b["configuredModel"]["id"] for b in baselines.values() if b["status"] == "done"}
    assert len(done_ids) == len(get_builtin_models()) - 1
    backtest = next(b for b in leaderboard["backtests"] if b["id"] == model_backtest_id)
    assert {c["configuredModelId"]: c["values"] for c in backtest["comparisons"]} == {
        model_id: {"mae": pytest.approx(0.25)} for model_id in done_ids
    }


def test_the_leaderboard_lists_comparison_models_on_request(override_session, p_seeded_engine, specification_id):
    with SessionWrapper(p_seeded_engine) as session:
        dataset_id = session.session.exec(select(DataSet.id)).first()
        newest_id = run_backtest(
            BacktestCreate(name="again", dataset_id=dataset_id, model_id="naive_model"), session=session, **PARAMS
        )
        newest = session.session.get(Backtest, newest_id)
        newest.configured_model.model_template.role = ModelTemplateRole.comparison
        session.session.commit()

    assert _leaderboard(specification_id)["comparisonModels"] is None
    leaderboard = _leaderboard(specification_id, includeComparisonModels=True)
    (comparison_model,) = leaderboard["comparisonModels"]
    assert (comparison_model["status"], comparison_model["backtestId"]) == ("done", newest_id)
    comparison_model_id = comparison_model["configuredModel"]["id"]
    # A backtest is never compared with a run of its own model, including an older one.
    own_runs = [b for b in leaderboard["backtests"] if b["configuredModel"]["id"] == comparison_model_id]
    others = [b for b in leaderboard["backtests"] if b["configuredModel"]["id"] != comparison_model_id]
    assert len(own_runs) == 2 and others
    assert all(b["comparisons"] == [] for b in own_runs)
    assert all([c["configuredModelId"] for c in b["comparisons"]] == [comparison_model_id] for b in others)


def test_the_leaderboard_leaves_out_archived_comparison_models(override_session, p_seeded_engine, specification_id):
    with SessionWrapper(p_seeded_engine) as session:
        backtest = session.session.exec(select(Backtest).where(Backtest.specification_id == specification_id)).first()
        backtest.configured_model.model_template.role = ModelTemplateRole.comparison
        backtest.configured_model.archived = True
        session.session.commit()

    assert _leaderboard(specification_id, includeComparisonModels=True)["comparisonModels"] == []


def test_the_leaderboard_leaves_out_backtests_of_archived_models(override_session, p_seeded_engine, specification_id):
    with SessionWrapper(p_seeded_engine) as session:
        backtest = session.session.exec(select(Backtest).where(Backtest.specification_id == specification_id)).first()
        backtest.configured_model.archived = True
        session.session.commit()
        archived = set(
            session.session.exec(
                select(Backtest.id).where(
                    Backtest.specification_id == specification_id, Backtest.model_db_id == backtest.model_db_id
                )
            ).all()
        )

    leaderboard = _leaderboard(specification_id)
    assert not archived & {b["id"] for b in leaderboard["backtests"]}
    (row,) = [s for s in client.get("/v1/crud/backtest-specifications").json() if s["id"] == specification_id]
    assert row["backtestCount"] == len(leaderboard["backtests"])
    # On request, and in the backtest listing, they are still shown.
    assert archived <= {b["id"] for b in _leaderboard(specification_id, includeArchivedModels=True)["backtests"]}
    assert archived <= {b["id"] for b in client.get("/v1/crud/backtests").json()}


def test_selection_bias_of_an_unknown_specification_is_404(override_session):
    assert client.get("/v1/crud/backtest-specifications/999999/selection-bias").status_code == 404


def test_selection_bias_needs_the_baseline_and_enough_split_points(
    override_session, p_seeded_engine, specification_id, baseline_worker
):
    url = f"/v1/crud/backtest-specifications/{specification_id}/selection-bias"
    response = client.get(url, params={"baseline": "persistence"})
    assert response.status_code == 422
    assert "has not run" in response.json()["detail"]

    with SessionWrapper(p_seeded_engine) as session:
        request_baselines(session, specification_id)
    _run_queued(p_seeded_engine, baseline_worker)
    response = client.get(url, params={"baseline": "persistence"})
    assert response.status_code == 422
    # 3 horizon distances: a left-out split point is only scored when it is more than 2 splits from every drawn one.
    assert "Too few split points" in response.json()["detail"]
    assert "more than 2 splits from every drawn one" in response.json()["detail"]
    response = client.get(url, params={"baseline": "persistence", "horizonDistance": 1})
    assert response.status_code == 422
    assert "Too few split points" in response.json()["detail"]


def test_selection_bias_runs_on_every_split_point(override_session, p_seeded_engine, baseline_worker):
    with SessionWrapper(p_seeded_engine) as session:
        dataset_id = session.session.exec(select(DataSet.id)).first()
        backtest_id = run_backtest(
            BacktestCreate(name="model", dataset_id=dataset_id, model_id="naive_model"),
            session=session,
            n_periods=3,
            n_splits=4,
            stride=1,
        )
        specification_id = session.session.get(Backtest, backtest_id).specification_id
        request_baselines(session, specification_id)
    _run_queued(p_seeded_engine, baseline_worker)
    # A second candidate: the global median baseline's backtest, as an ordinary model.
    with SessionWrapper(p_seeded_engine) as session:
        template = session.get_configured_model_by_id_or_name("global_median").model_template
        template.role = None
        session.session.commit()

    url = f"/v1/crud/backtest-specifications/{specification_id}/selection-bias"
    # By default all 3 horizon distances are scored, and a left-out split point must be more than 2 splits
    # from every drawn one: the split points are too few.
    response = client.get(url, params={"baseline": "persistence", "metric": "mae"})
    assert response.status_code == 422
    assert "Too few split points" in response.json()["detail"]

    response = client.get(url, params={"baseline": "persistence", "metric": "mae", "horizonDistance": 1})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["horizonDistances"] == [1]
    assert data["gapSplits"] == 0
    assert len(data["splitPeriods"]) == 4
    assert {c["modelName"] for c in data["candidates"]} == {"naive_model", "global_median"}
    assert data["selectedBacktestId"] == data["candidates"][0]["backtestId"]
    assert data["estimatedValue"] == pytest.approx(data["validationValue"] - data["estimatedBias"])
    assert data["blockSize"] == 3
    assert 0 < data["nDrawsScored"] <= data["nDraws"]
    assert sum(c["nDrawsPicked"] for c in data["candidates"]) == data["nDrawsScored"]
