# Dataset files (Parquet)

A dataset can be uploaded as two files instead of JSON:

| File | Format | Holds |
| --- | --- | --- |
| `observations.parquet` | Parquet | One row per location and period: `location`, `time_period`, then one numeric column per feature (`disease_cases`, `population`, `rainfall`, ...) |
| `locations.parquet` | GeoParquet, or GeoJSON | One row per location: `location`, optional `name`, `parent` and `level`, and the geometry |

`location` is the location's id in both files (with DHIS2 data, the organisation unit id). `time_period` is a string such as `2024W12` (week)
or `202403` (month); the other spellings Chap reads, such as `2024-W12` and `2024-03`, are
accepted too. A missing value is a Parquet null. Every column other than `location` and
`time_period` must be numeric.

## Dataset settings in the file metadata

Parquet files carry key-value metadata. Chap reads these keys from the observations file:

| Key | Holds |
| --- | --- |
| `chap.spec_version` | `"1"`; a file with another version is refused |
| `chap.dataset` | JSON: `name`, `target_column` (default `disease_cases`), `masked_ranges` |
| `chap.columns` | JSON, per column: `description`, `unit`, `source`, `dhis2_data_element` |
| `chap.provenance` | JSON: where the data came from, its license, when it was retrieved |

All keys are optional. Without a name, the uploaded file's name is used. `dhis2_data_element`
becomes the dataset's data source for that column. Chap keeps the other column details and
`chap.provenance` in the stored dataset. `GET /v1/crud/datasets/{datasetId}` returns the provenance
as `provenance`, and a download holds both. `chap.provenance` must be a JSON object. Chap refuses
values that are not valid JSON, such as `NaN`, and lists or objects nested more than about 250 levels deep.

The keys are file-level Parquet metadata, so write them with a library that keeps it, such as
pyarrow; pandas drops Parquet metadata when it reads or writes a file.

Example files of every size, including files Chap must reject, can be generated with
[chap-test-data](https://dhis2-chap.github.io/chap-test-data/).

## On the command line

`chap eval`, `chap validate` and the other commands that take `--dataset` (or its longer name,
`--dataset-csv`) read the same files, so one dataset works for both the command line and the
REST API. On the command line, a Parquet dataset is used exactly like a CSV of the same data, so
it can replace a CSV without changing the results:

```console
chap eval --model-name ./my_model --dataset ./laos_observations.parquet --output-file ./eval.nc
```

Chap recognises the observations file by its content, as the upload does. The locations file is
found next to it by replacing `observations` with `locations` in the file name, as
`laos_locations.parquet` and then `laos_locations.geojson`. When it has another name, give it to
`chap eval` or `chap validate` with `--locations`; the other commands only find it by name.
`--locations` also works with a CSV dataset, and takes GeoJSON or GeoParquet.

The `chap.*` settings apply as they do for an upload: the dataset's name, its masked ranges, and
its target column, which the model sees as `disease_cases`. Masked ranges set in the file cannot
also be given with `--data-configuration`.

The files must pass the upload's file checks and limits (see the limits below). A file over a
limit is refused with an error that says which limit; a CSV file of the same data has no such
limit.

An import through the REST API, of files or of JSON from `make-dataset`, also prepares the data
in ways the command line does not, for CSV or Parquet:

| | Command line | REST API import |
| --- | --- | --- |
| One period written two ways (`2010-02` and `201002`) | Error: "Periods must be consecutive" | Read as the same period |
| A period missing for a location | Error: "Periods must be consecutive" | Added with empty values |
| A gap in `population` | Reaches the model as an empty value | Interpolated |
| A location with a gap in a covariate | Kept | Left out and listed as rejected |

So `chap eval` can run on different data than a backtest of the uploaded dataset, and its scores
can differ. `chap validate` reports gaps as errors; run it first to see what an import would
change or leave out.

## Uploading

`POST /v1/crud/datasets/files` takes the two files as a multipart form with the parts
`observations` and `locations`:

```console
curl -X POST "$CHAP_URL/v1/crud/datasets/files?dryRun=true" \
  -F observations=@observations.parquet \
  -F locations=@locations.parquet
```

Chap recognises each file by its content, not by the Content-Type of its part: the observations
must be Parquet (starting with the bytes `PAR1`), and the locations are read as GeoParquet when
they are Parquet and as GeoJSON otherwise. Clients rarely send a useful Content-Type for Parquet
(browsers and curl send `application/octet-stream`), and some DHIS2 versions remove it in routes,
so it is ignored. Sending `application/vnd.apache.parquet` and `application/geo+json` is still good
practice.

It validates and imports the same way as `POST /v1/analytics/make-dataset`, in two steps:

1. **Checking, in the request.** Chap reads both files and checks them before it answers. The
   answer lists the locations that will be imported and those rejected, with the reason. With
   `dryRun=true` the request stops here.
2. **Storing, in the background.** Otherwise the answer also holds the `id` of an import job, and
   a worker stores the dataset after the request has finished. Follow the job at `/v1/jobs/{id}`:
   when its status is `SUCCESS`, its result is the new dataset's id.

```console
curl -s -X POST "$CHAP_URL/v1/crud/datasets/files" \
  -F observations=@observations.parquet \
  -F locations=@locations.parquet
# {"id": "<job id>", "importedCount": 1500, "rejected": [], ...}
curl -s "$CHAP_URL/v1/jobs/<job id>"
# {"status": "SUCCESS", "result": 42, ...} once stored
```

Storing takes longer than checking for large datasets, about a minute at 1,500 locations of
weekly data over 7 years. The request itself does not wait for it.

Limits: each file up to 100 MB, an observations file up to 1 million rows, each file up to 512 MB
in memory once read (counting every repeated value in full), and each `chap.*` metadata key up to
64 KB. Other metadata keys are ignored, including the `pandas` key pandas writes, so a file written
from a DataFrame with an index reads the same as one without. Column names must be unique.

The upload also works through a DHIS2 route. DHIS2 2.42.3 and later forward each file twice
([DHIS2-22596](https://dhis2.atlassian.net/browse/DHIS2-22596)); Chap ignores the extra copies.

## Downloading

`GET /v1/crud/datasets/{datasetId}/files` downloads a stored dataset as one zip,
`dataset_{datasetId}_parquet.zip`, holding `observations.parquet` and `locations.parquet`.
The observations file carries the dataset's name, target column, masked ranges, data sources,
column details and provenance in its `chap.*` metadata, so the two files upload again with `POST /v1/crud/datasets/files` and
give the same dataset, as long as they are within the upload limits above. The download itself has
no such limits, so a larger dataset, such as one imported as JSON, downloads but is refused when
uploaded. The locations file is GeoParquet.

The two files are the stored ones, without changes. The exception is a dataset stored by an older
version, whose file can lack settings such as the data sources: Chap adds them to the download.

The answer has an `ETag`. Send it in the `If-None-Match` header of the next request. If the dataset
has not changed, Chap answers 304 and sends no files.

```console
curl -OJ "$CHAP_URL/v1/crud/datasets/42/files"
unzip dataset_42_parquet.zip
```

The `format` query parameter names the format of the files and defaults to `parquet`, the only
format so far; any other value is refused with 422. The download needs the `export:datasets`
permission.
