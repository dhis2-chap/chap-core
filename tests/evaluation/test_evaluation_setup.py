import pytest

from chap_core.api_types import BacktestParams
from chap_core.assessment.evaluation_setup import EvaluationSetup
from chap_core.database.tables import BacktestSpecification
from chap_core.spatio_temporal_data.temporal_dataclass import DataSet

PARAMS = BacktestParams(n_periods=3, n_splits=4)


def test_resolve_records_the_evaluated_org_units(weekly_full_data):
    dataset, setup = EvaluationSetup.resolve(weekly_full_data, PARAMS)

    assert setup.params == PARAMS
    assert setup.target_column == "disease_cases"
    assert setup.org_units == list(weekly_full_data.locations())
    assert list(setup.apply(weekly_full_data).locations()) == list(dataset.locations())


def test_resolve_rejects_a_missing_target_column(weekly_full_data):
    with pytest.raises(ValueError, match="no target column 'cases'"):
        EvaluationSetup.resolve(weekly_full_data, PARAMS, target_column="cases")


def test_apply_rejects_a_dataset_with_other_org_units(weekly_full_data):
    _, setup = EvaluationSetup.resolve(weekly_full_data, PARAMS)
    locations = list(weekly_full_data.locations())
    fewer = DataSet({location: weekly_full_data[location] for location in locations[1:]})

    with pytest.raises(ValueError, match=f"org units do not match.*in the setup but not evaluated.*{locations[0]}"):
        setup.apply(fewer)


def test_apply_names_org_units_the_setup_does_not_have(weekly_full_data):
    _, setup = EvaluationSetup.resolve(weekly_full_data, PARAMS)
    dropped = setup.org_units[0]
    legacy = setup.model_copy(update={"org_units": setup.org_units[1:]})

    with pytest.raises(ValueError, match=f"evaluated in the dataset but not in the setup.*{dropped}") as error:
        legacy.apply(weekly_full_data)
    assert "in the setup but not evaluated" not in str(error.value)


def test_backtest_specification_gives_its_setup(weekly_full_data):
    _, setup = EvaluationSetup.resolve(weekly_full_data, PARAMS)
    specification = BacktestSpecification(
        dataset_id=1, org_units=setup.org_units, target_column=setup.target_column, **setup.params.model_dump()
    )

    assert specification.setup == setup
