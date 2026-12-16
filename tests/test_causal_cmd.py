import pandas as pd
import pytest

from chap_core.cli_endpoints.causal import causal_cmd


def _write_csvs(tmp_path, original_df, cf_df):
    original_csv = tmp_path / "original.csv"
    cf_csv = tmp_path / "cf.csv"
    original_df.to_csv(original_csv, index=False)
    cf_df.to_csv(cf_csv, index=False)
    return original_csv, cf_csv


def _call_causal_cmd(
    tmp_path, original_csv, cf_csv, columns=None, cf_start_period=None, plot=False, plot_overlayed=False
):
    causal_cmd(
        model_name="nonexistent",
        dataset_csv=str(original_csv),
        counterfactual_csv=str(cf_csv),
        counterfactual_columns=columns or ["rainfall"],
        split_period="2022-01",
        cf_start_period=cf_start_period,
        output_file=tmp_path / "out.nc",
        plot=plot,
        plot_overlayed=plot_overlayed,
    )


def test_validation_different_time_periods(tmp_path, make_test_df):
    original = make_test_df(["A"], ["2022-01", "2022-02"])
    cf = make_test_df(["A"], ["2022-01", "2022-03"])
    cf.loc[cf["time_period"] == "2022-03", "rainfall"] = 2.0
    original_csv, cf_csv = _write_csvs(tmp_path, original, cf)
    with pytest.raises(ValueError, match="same time periods"):
        _call_causal_cmd(tmp_path, original_csv, cf_csv)


def test_validation_missing_column(tmp_path, make_test_df):
    original = make_test_df(["A"], ["2022-01"])
    cf = make_test_df(["A"], ["2022-01"])
    cf.loc[:, "rainfall"] = 2.0
    original_csv, cf_csv = _write_csvs(tmp_path, original, cf)
    with pytest.raises(ValueError, match="not found"):
        _call_causal_cmd(tmp_path, original_csv, cf_csv, columns=["nonexistent_col"])


def test_validation_no_differences(tmp_path, make_test_df):
    original = make_test_df(["A"], ["2022-01", "2022-02"])
    original_csv, cf_csv = _write_csvs(tmp_path, original, original.copy())
    with pytest.raises(ValueError, match="No differences"):
        _call_causal_cmd(tmp_path, original_csv, cf_csv)


def test_validation_no_differences_row_order_independent(tmp_path, make_test_df):
    original = make_test_df(["A"], ["2022-01", "2022-02"])
    cf = original.iloc[::-1].reset_index(drop=True)  # same data, reversed row order
    original_csv, cf_csv = _write_csvs(tmp_path, original, cf)
    with pytest.raises(ValueError, match="No differences"):
        _call_causal_cmd(tmp_path, original_csv, cf_csv)


def test_cf_start_period_at_split_raises(tmp_path, make_test_df):
    original = make_test_df(["A"], ["2021-01", "2022-01", "2022-02"])
    cf = make_test_df(["A"], ["2021-01", "2022-01", "2022-02"], extra_col_val=2.0)
    original_csv, cf_csv = _write_csvs(tmp_path, original, cf)
    with pytest.raises(ValueError, match="strictly before"):
        _call_causal_cmd(tmp_path, original_csv, cf_csv, cf_start_period="2022-01")


def test_cf_start_period_after_split_raises(tmp_path, make_test_df):
    original = make_test_df(["A"], ["2021-01", "2022-01", "2022-02"])
    cf = make_test_df(["A"], ["2021-01", "2022-01", "2022-02"], extra_col_val=2.0)
    original_csv, cf_csv = _write_csvs(tmp_path, original, cf)
    with pytest.raises(ValueError, match="strictly before"):
        _call_causal_cmd(tmp_path, original_csv, cf_csv, cf_start_period="2022-02")


def test_relative_cf_start_period_equal_to_split_raises(tmp_path, make_test_df):
    # split_period="2022-01" (exact) is the last period; cf_start_period="-1" resolves to the
    # same period, so it should fail the "strictly before" check just like the exact-string case.
    original = make_test_df(["A"], ["2021-01", "2022-01"])
    cf = make_test_df(["A"], ["2021-01", "2022-01"], extra_col_val=2.0)
    original_csv, cf_csv = _write_csvs(tmp_path, original, cf)
    with pytest.raises(ValueError, match="strictly before"):
        _call_causal_cmd(tmp_path, original_csv, cf_csv, cf_start_period="-1")


def test_relative_cf_start_period_resolves_before_split(tmp_path, make_test_df):
    # cf_start_period="+1" (first period) is strictly before split_period="2022-01" (last period),
    # so the check passes and execution proceeds past period resolution, into model loading.
    original = make_test_df(["A"], ["2021-11", "2021-12", "2022-01"])
    cf = make_test_df(["A"], ["2021-11", "2021-12", "2022-01"], extra_col_val=2.0)
    original_csv, cf_csv = _write_csvs(tmp_path, original, cf)
    with pytest.raises(Exception, match="nonexistent"):
        _call_causal_cmd(tmp_path, original_csv, cf_csv, cf_start_period="+1")


def test_plot_and_plot_overlayed_mutually_exclusive(tmp_path, make_test_df):
    original = make_test_df(["A"], ["2021-01", "2022-01"])
    cf = make_test_df(["A"], ["2021-01", "2022-01"], extra_col_val=2.0)
    original_csv, cf_csv = _write_csvs(tmp_path, original, cf)
    with pytest.raises(ValueError, match="only one of"):
        _call_causal_cmd(tmp_path, original_csv, cf_csv, plot=True, plot_overlayed=True)


@pytest.mark.slow
def test_causal_cmd_plot_overlayed_integration(tmp_path):
    from chap_core.api_types import RunConfig
    from chap_core.file_io.example_data_set import datasets

    dataset = datasets["hydromet_5_filtered"].load()
    original_csv = tmp_path / "original.csv"
    dataset.to_csv(original_csv)

    df = pd.read_csv(original_csv)
    df["rainfall"] = df["rainfall"] + 10.0
    cf_csv = tmp_path / "counterfactual.csv"
    df.to_csv(cf_csv, index=False)

    periods = sorted(df["time_period"].unique())
    split_period = periods[-3]

    output_file = tmp_path / "causal_out.nc"
    causal_cmd(
        model_name="https://github.com/dhis2-chap/minimalist_example_lag",
        dataset_csv=str(original_csv),
        counterfactual_csv=str(cf_csv),
        counterfactual_columns=["rainfall"],
        split_period=split_period,
        output_file=output_file,
        run_config=RunConfig(),
        plot_overlayed=True,
        plot_title="Rainfall scenario",
        plot_x_label="Month",
        plot_y_label="Cases",
    )

    assert (tmp_path / "causal_out.html").exists(), "Overlaid causal plot not created"


@pytest.mark.slow
def test_causal_cmd_integration(tmp_path):
    from chap_core.api_types import RunConfig
    from chap_core.file_io.example_data_set import datasets

    dataset = datasets["hydromet_5_filtered"].load()
    original_csv = tmp_path / "original.csv"
    dataset.to_csv(original_csv)

    df = pd.read_csv(original_csv)
    df["rainfall"] = df["rainfall"] + 10.0
    cf_csv = tmp_path / "counterfactual.csv"
    df.to_csv(cf_csv, index=False)

    # Leave a small prediction window (last 3 periods); read strings from CSV
    # to avoid dealing with TimePeriod.__str__ giving 'Month(2019-10)' instead of '2019-10'
    periods = sorted(df["time_period"].unique())
    split_period = periods[-3]

    output_file = tmp_path / "causal_out.nc"
    causal_cmd(
        model_name="https://github.com/dhis2-chap/minimalist_example_lag",
        dataset_csv=str(original_csv),
        counterfactual_csv=str(cf_csv),
        counterfactual_columns=["rainfall"],
        split_period=split_period,
        output_file=output_file,
        run_config=RunConfig(),
        plot=True,
    )

    assert output_file.exists(), "Original predictions NetCDF not created"
    cf_output = tmp_path / "causal_out_cf.nc"
    assert cf_output.exists(), "Counterfactual predictions NetCDF not created"
    plot_path = tmp_path / "causal_out.html"
    assert plot_path.exists(), "Causal effect plot not created"


@pytest.mark.slow
def test_causal_cmd_cf_start_period_integration(tmp_path):
    from chap_core.api_types import RunConfig
    from chap_core.file_io.example_data_set import datasets

    dataset = datasets["hydromet_5_filtered"].load()
    original_csv = tmp_path / "original.csv"
    dataset.to_csv(original_csv)

    df = pd.read_csv(original_csv)
    df["rainfall"] = df["rainfall"] + 10.0
    cf_csv = tmp_path / "counterfactual.csv"
    df.to_csv(cf_csv, index=False)

    periods = sorted(df["time_period"].unique())
    split_period = periods[-3]
    cf_start_period = periods[-6]

    output_file = tmp_path / "causal_out.nc"
    causal_cmd(
        model_name="https://github.com/dhis2-chap/minimalist_example_lag",
        dataset_csv=str(original_csv),
        counterfactual_csv=str(cf_csv),
        counterfactual_columns=["rainfall"],
        split_period=split_period,
        cf_start_period=cf_start_period,
        output_file=output_file,
        run_config=RunConfig(),
    )

    assert output_file.exists(), "Original predictions NetCDF not created"
    cf_output = tmp_path / "causal_out_cf.nc"
    assert cf_output.exists(), "Counterfactual predictions NetCDF not created"


def test_validation_no_differences_across_integer_and_decimal_columns(tmp_path, make_test_df):
    original = make_test_df(["A"], ["2022-01", "2022-02"])
    original["rainfall"] = [1, 2]
    cf = original.astype({"rainfall": float})
    original_csv, cf_csv = _write_csvs(tmp_path, original, cf)
    with pytest.raises(ValueError, match="No differences"):
        _call_causal_cmd(tmp_path, original_csv, cf_csv)


def test_validation_compares_text_counterfactual_columns(tmp_path, make_test_df):
    original = make_test_df(["A"], ["2022-01", "2022-02"])
    original["intervention"] = ["no", "no"]
    original_csv, cf_csv = _write_csvs(tmp_path, original, original.copy())
    with pytest.raises(ValueError, match="No differences"):
        _call_causal_cmd(tmp_path, original_csv, cf_csv, columns=["intervention"])
