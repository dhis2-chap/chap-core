from abc import ABC, abstractmethod

import altair as alt
import numpy as np
import pandas as pd
from altair import HConcatChart
from pydantic import BaseModel

from chap_core.i18n import N_, gettext
from chap_core.spatio_temporal_data.converters import dataset_model_to_dataset
from chap_core.spatio_temporal_data.temporal_dataclass import DataSet

# Lift Altair's 5000-row cap so charts embed their full data; vl-convert compiles the
# Vega spec without vegafusion (and therefore without pyarrow).
alt.data_transformers.disable_max_rows()
# alt.renderers.enable("browser")


# alt.renderers.enable('notebook')

# Global registry for dataset plots
_dataset_plots_registry: dict[str, type["DatasetPlot"]] = {}


def temperature_transform(x):
    """
    Transforming function f(x) that:
    - Is low (around 0) until 15
    - Starts growing with highest growth around 25
    - Plateaus at 30

    Uses a sigmoid-like function with shifted center and scaling
    """
    return 1 / (1 + np.exp(-0.5 * (x - 25)))


class DatasetPlot(ABC):
    id: str = ""
    name: str = ""
    description: str = ""

    def __init__(self, df: pd.DataFrame, geojson=None):
        self._df = df
        self._geojson = geojson

    @classmethod
    def from_dataset_model(cls, dataset_model, observations):
        ds = dataset_model_to_dataset(dataset_model, observations)
        return cls.from_dataset(ds)

    @classmethod
    def from_dataset(cls, ds: DataSet, geojson=None):
        df = ds.to_pandas()
        df["time_period"] = df["time_period"].astype(str)
        if geojson is None:
            geojson = ds.polygons
        if isinstance(geojson, BaseModel):
            geojson = geojson.model_dump()
        return cls(df, geojson=geojson)

    @classmethod
    def from_pandas(cls, df: pd.DataFrame, geojson=None):
        ds: DataSet = DataSet.from_pandas(df)
        return cls.from_dataset(ds, geojson=geojson)

    def _get_feature_names(self) -> list:
        return [name for name in self._get_colnames() if name not in ("log1p", "population")]

    def _get_colnames(self) -> list[str]:
        colnames = list(
            filter(
                lambda name: self._df[name].dtype.name in ("float64", "int64", "bool", "int32", "float32"),
                filter(
                    lambda name: (
                        name not in ("disease_cases", "location", "time_period") and not name.startswith("Unnamed")
                    ),
                    self._df.columns,
                ),
            )
        )
        return colnames

    def plot_spec(self):
        return self.plot().to_dict(format="vega")

    @abstractmethod
    def plot(self) -> alt.Chart: ...

    @abstractmethod
    def data(self): ...


def dataset_plot(plot_id: str, name: str, description: str = ""):
    """Decorator to register a dataset plot class."""

    def decorator(cls: type[DatasetPlot]) -> type[DatasetPlot]:
        cls.id = plot_id
        cls.name = name
        cls.description = description
        _dataset_plots_registry[plot_id] = cls
        return cls

    return decorator


def get_dataset_plots_registry() -> dict[str, type[DatasetPlot]]:
    """Get the registry of all registered dataset plots."""
    return _dataset_plots_registry.copy()


def get_dataset_plot(plot_id: str) -> type[DatasetPlot] | None:
    """Get a specific dataset plot class by ID."""
    return _dataset_plots_registry.get(plot_id)


def list_dataset_plots() -> list[dict]:
    """List all registered dataset plots with their metadata."""
    return [
        {"id": cls.id, "name": gettext(cls.name), "description": gettext(cls.description)}
        for cls in _dataset_plots_registry.values()
    ]


def create_plot_from_dataset(plot_id: str, dataset, observations):
    """Create a plot spec from a dataset model and its observations using the registry."""
    plot_cls = get_dataset_plot(plot_id)
    if plot_cls is None:
        available = ", ".join(_dataset_plots_registry.keys())
        raise ValueError(f"Unknown plot type: {plot_id}. Available: {available}")
    plotter = plot_cls.from_dataset_model(dataset, observations)
    return plotter.plot_spec()


def _get_periods_per_year(time_period_strings: pd.Series) -> int:
    """Determine the number of periods per year from time period strings."""
    from chap_core.time_period import TimePeriod

    periods = [TimePeriod.parse(tp) for tp in time_period_strings.iloc[:2]]
    delta = periods[1] - periods[0]
    rd = delta._relative_delta
    if rd.days == 7 or rd.weeks == 1:
        return 52
    elif rd.months == 1:
        return 12
    elif rd.days == 1:
        return 365
    elif rd.years == 1:
        return 1
    return 52


@dataset_plot(
    plot_id="disease-cases-map",
    name=N_("Disease Cases Map"),
    description=N_("Choropleth map showing annual incidence rate per 1000 by location."),
)
class DiseaseCasesMap(DatasetPlot):
    plot_variable: str = "disease_cases"

    def data(self):
        df = self._df.copy()
        if "population" in df.columns:
            periods_per_year = _get_periods_per_year(df["time_period"])
            agg = (
                df.groupby("location")
                .agg(
                    disease_cases=("disease_cases", "mean"),
                    population=("population", "mean"),
                )
                .reset_index()
            )
            agg["annual_incidence_per_1000"] = agg["disease_cases"] * periods_per_year / agg["population"] * 1000
            self.plot_variable = "annual_incidence_per_1000"
            return agg[["location", self.plot_variable]]
        agg = df.groupby("location").agg({self.plot_variable: "mean"}).reset_index()
        return agg

    def plot(self):
        data = self.data()

        if self._geojson is None:
            raise ValueError("GeoJSON data is required for DiseaseCasesMap")

        is_incidence = self.plot_variable == "annual_incidence_per_1000"
        legend_title = gettext("Annual Incidence per 1000") if is_incidence else gettext("Mean Disease Cases")
        chart_title = gettext("Annual Incidence Rate per 1000") if is_incidence else gettext("Disease Cases Map")

        geojson_data = alt.Data(values=self._geojson["features"])

        chart = (
            alt.Chart(geojson_data)
            .mark_geoshape(stroke="white", strokeWidth=0.5)
            .transform_lookup(lookup="id", from_=alt.LookupData(data, "location", [self.plot_variable]))
            .encode(
                color=alt.Color(
                    f"{self.plot_variable}:Q",
                    scale=alt.Scale(scheme="oranges"),
                    legend=alt.Legend(title=legend_title),
                ),
                tooltip=[
                    alt.Tooltip("id:N", title=gettext("Location")),
                    alt.Tooltip(
                        f"{self.plot_variable}:Q",
                        title=legend_title,
                        format=".2f",
                    ),
                ],
            )
            .project(type="equirectangular")
            .properties(width=600, height=400, title=chart_title)
        )

        return chart


@dataset_plot(
    plot_id="standardized-feature-plot",
    name=N_("Standardized Feature Plot"),
    description=N_("Standardized features over time for different locations with interactive selection."),
)
class StandardizedFeaturePlot(DatasetPlot):
    """
    This plot shows standardized(zero mean, unit variance) features over time for different locations.
    It includes a log1p transformation of the disease incidence rate (disease_cases/population)
    This shows how different features correlate over time and location.
    """

    def _standardize(self, col: np.ndarray) -> np.ndarray:
        # Handle NaN values properly
        mean_val = np.nanmean(col)
        std_val = np.nanstd(col)
        if std_val == 0:
            return col - mean_val  # type: ignore[no-any-return]
        return (col - mean_val) / std_val  # type: ignore[no-any-return]

    def data(self) -> pd.DataFrame:
        df = self._df.copy()
        colnames = list(self._get_colnames())
        base_df = df[["time_period", "location"]].copy()

        # Add log1p of disease incidence rate if population column exists
        if "population" in df.columns:
            df["log1p"] = np.log1p(df["disease_cases"] / df["population"])
            colnames.append("log1p")
        else:
            # Fallback to just log1p of disease cases
            df["log1p"] = np.log1p(df["disease_cases"])
            colnames.append("log1p")

        dfs = []
        for colname in colnames:
            if colname in df.columns:
                new_df = base_df.copy()
                new_df["value"] = self._standardize(df[colname].values)  # type: ignore[arg-type]
                new_df["feature"] = colname
                dfs.append(new_df)

        if dfs:
            return pd.concat(dfs, ignore_index=True)
        else:
            # Return empty dataframe with correct structure
            return pd.DataFrame(columns=["time_period", "location", "value", "feature"])

    def plot(self) -> HConcatChart:  # type: ignore[override]
        data = self.data()

        # Filter data based on selected features if specified
        # Convert time_period to proper datetime format
        from chap_core.time_period import TimePeriod

        data["date"] = pd.to_datetime(data["time_period"].apply(lambda tp: TimePeriod.parse(tp).start_timestamp.date))

        checkbox_selection = alt.selection_point(fields=["feature"], toggle="true")

        # Create legend that acts as checkboxes
        legend_chart = (
            alt.Chart(data)
            .mark_circle(size=100)
            .add_params(checkbox_selection)
            .encode(
                y=alt.Y("feature:N", axis=alt.Axis(orient="right", title=gettext("Select Features"))),
                color=alt.condition(checkbox_selection, alt.Color("feature:N", legend=None), alt.value("lightgray")),
                tooltip=["feature:N"],
            )
            .properties(width=100, title=gettext("Click to select/deselect"))
        )

        # Main chart with filtering
        main_chart = (
            alt.Chart(data)
            .add_params(alt.selection_interval(bind="scales", encodings=["x"]))
            .mark_line(point=False, strokeWidth=2)
            .encode(
                x=alt.X("date:T", title=gettext("Date")),
                y=alt.Y("value:Q", title=gettext("Standardized Value")),
                color=alt.Color("feature:N", legend=alt.Legend(title=gettext("Feature"))),
                opacity=alt.condition(checkbox_selection, alt.value(1.0), alt.value(0.1)),
                tooltip=["date:T", "feature:N", "value:Q", "location:N"],
            )
            .facet(facet=alt.Facet("location:N", title=gettext("Location")), columns=3)
            .resolve_scale(y="shared")
        )
        return (  # type: ignore[no-any-return]
            alt.hconcat(legend_chart, main_chart)
            .resolve_legend(color="independent")
            .properties(title=gettext("Multiple Feature Selection (Click legend items to toggle)"))
        )


def _discover_plots():
    """Import plot modules to trigger decorator registration."""
    from chap_core.plotting import season_plot  # noqa: F401


_discover_plots()
