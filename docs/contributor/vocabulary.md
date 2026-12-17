# Code vocabulary

This page explains names in chap-core's code: classes, database tables and fields that a contributor meets and needs to place. It covers chap-core only.

It does not define what the Chap team means by a word. Terms such as "model", "modeling package", "evaluation" and "backtest" are defined in one place, [`terminology.yaml`](https://github.com/dhis2-chap/user-stories/blob/main/terminology.yaml) in dhis2-chap/user-stories. chap-core serves a synced copy at `/v1/terminology`, and `/v1/terminology/{name}` looks up one term. To change what a term means, open a pull request there, not here.

## Code names for terms in the terminology

Some names in the code are older than the team's terms, or differ from them. Use the term in docs and other text for people, and the code name only when naming the code.

| In the code | Term in the terminology | Note |
|---|---|---|
| `ModelTemplate`, `ModelTemplateDB`, "model template" | Modeling package | The code keeps the earlier name. |
| `ConfiguredModel`, `ConfiguredModelDB` | Configured model | |
| `Backtest`, `Evaluation` | Backtest, Evaluation | The terminology separates the two: a backtest is one way to evaluate a model. The code uses both names for the same thing, see below. |
| `alarm_threshold` on `SignalLevel` | Signal policy | The chance at which a signal level fires: the share of forecast samples above the level's outbreak threshold must be at least this. |
| `Alert`, `AlertPolicy`, `/v1/crud/alerts`, `alertPolicyId`, `*:alerts` | Signal, Signal policy | Names from before the rename. The REST API and custom tiers still accept them as deprecated aliases (`chap_core/rest_api/v1/routers/legacy_alerts.py`, `RENAMED_PERMISSIONS`). |

## Names that exist only in the code

### `ConfiguredModel`

The abstract class every model in chap-core is run through (`chap_core/models/configured_model.py`). It has `train` and `predict`. `ModelTemplate.get_model` returns one, made from the template and a `ModelConfiguration`.

### `ExternalModel`, `ExternalWebModel` and `ExternalChapkitModel`

The `ConfiguredModel` classes for models developed outside chap-core, for example in R.

- `ExternalModel` (`chap_core/models/external_model.py`) runs the model's own train and predict commands through a runner.
- `ExternalWebModel` (`chap_core/models/external_web_model.py`) calls a model that runs as a web service, at a URL.
- `ExternalChapkitModel` (`chap_core/models/external_chapkit_model.py`) calls a model that runs as a chapkit service, through the chapkit REST API.

### `Runner` and `TrainPredictRunner`

A `Runner` (`chap_core/runners/`) runs a command in some environment. There is one subclass per environment, such as `DockerRunner`, `CondaRunner`, `RenvRunner` and `UvRunner`.

A `TrainPredictRunner` runs a model's train and predict commands. It is what an `ExternalModel` holds, and `ModelTemplate.get_train_predict_runner` returns it.

### `Evaluation` and `Backtest`

Both hold the result of a backtest: forecasts, observations and the parameters of the run.

- `Backtest` (`chap_core/database/tables.py`) is the database table, and the name used in the REST API, as in `/create-backtest` and `backtestId`.
- `Evaluation` (`chap_core/assessment/evaluation.py`) is the class the code works with. It holds the result as arrays or wraps a stored `Backtest`: `Evaluation.from_backtest` reads one from the database and `to_backtest` makes the row to store.

The command that runs a backtest from the command line is `chap eval`.

### `SignalReleaseStatus`

Whether a signal may be passed on (`chap_core/database/signal_tables.py`): `pending` waits for review, `released` clears it and `withheld` keeps it back. `reviewed_by` and `reviewed_at` record who decided and when. Releasing a signal does not verify an outbreak. The review queue is `GET /v1/crud/signals?releaseStatus=pending`, and `POST /v1/crud/signals/$set-release-status` records the decision.

### `split_periods`

A backtest forecasts from several points in the past, called splits in the code. Each split is named by the first period it forecasts, and `split_periods` on `Backtest` lists those periods.

## Adding to this page

Add a name here when it is used across the code and a new contributor cannot tell from the name what it is. If the name is a word the team also uses outside the code, define the word in the terminology and add only a row to the table above.
