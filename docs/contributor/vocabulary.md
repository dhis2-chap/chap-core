# Code vocabulary

This page explains names in chap-core's code: classes, database tables and fields that a contributor meets and needs to place. It covers chap-core only.

It does not define what the Chap team means by a word. Terms such as "model", "modeling package", "evaluation" and "backtest" are defined in one place, [`terminology.yaml`](https://github.com/dhis2-chap/user-stories/blob/main/terminology.yaml) in dhis2-chap/user-stories. chap-core serves a synced copy at `/v1/terminology`, and `/v1/terminology/{name}` looks up one term. To change what a term means, open a pull request there, not here.

## Signals and threshold policies

Chap records a **signal** when a forecast meets a configured threshold level. It
is unverified: WHO EWAR reserves **alert** for an event that has been verified,
risk assessed and requires an intervention. See the glossary in the
[2014 EWAR guide](https://www.who.int/publications/i/item/WHO-HSE-GCR-LYO-2014.4)
and the glossary and signal-event-alert-response framework in
[EWAR in emergencies (2022)](https://www.who.int/publications/i/item/9789240063587)
(published on WHO's website in January 2023).

For forecasts, WHO/TDR dengue EWARS uses **alarm signal** and **alarm threshold**
for the probability cutoff. See section 2.3.8 of the
[2020 second edition](https://www.who.int/publications/i/item/9789240003750),
which updates the 2018 guide. Chap's `Signal` represents this forecast alarm
signal; it does not establish that an outbreak has occurred.

A `ThresholdPolicy` contains ordered `ThresholdLevel` entries. Each level pairs
an outbreak threshold (`threshold_params`) with an `alarm_threshold`, a probability
between 0 and 1. These policy and level names are Chap configuration terms, not
WHO workflow stages. Level names such as `level_1` and `level_2` are user-defined,
ordered from least to most severe. A prediction records at most one signal per
org unit and period, at the most severe level reached.

Chap retains its inclusive probability comparison: the fraction of forecast
samples strictly above the outbreak threshold must be **at least**
`alarm_threshold`. The dengue guide describes a strict `>` probability comparison;
this terminology change does not change Chap's calculation or claim to reproduce
the complete dengue EWARS algorithm.

`SignalReleaseStatus` controls dissemination: `pending` awaits review, `released`
is cleared for dissemination, and `withheld` records a decision not to release.
`reviewed_by` and `reviewed_at` record that decision. Release does not perform
epidemiological verification or risk assessment and does not turn a signal into
a WHO alert.

### API changes from alert terminology

| Previous name | Current name |
| --- | --- |
| `/v1/crud/alerts` | `/v1/crud/signals` |
| `/v1/crud/alert-policies` | `/v1/crud/threshold-policies` |
| `/v1/crud/alerts/$approve` | `/v1/crud/signals/$set-release-status` |
| `alertPolicyId`, `alertPolicy` | `thresholdPolicyId`, `thresholdPolicy` |
| `alerts`, `alertIds` | `signals`, `signalIds` |
| `exceedanceThreshold` | `alarmThreshold` |
| `noAlertOutputCode` | `noSignalOutputCode` |
| `approved`, `approvedBy`, `approvedAt` | `releaseStatus`, `reviewedBy`, `reviewedAt` |
| `approved` / `declined` states | `released` / `withheld` states |

The previous paths and field names are still served, marked as deprecated in the
OpenAPI document, so clients written before the rename keep working:

- The `/v1/crud/alerts` and `/v1/crud/alert-policies` routes translate the old names
  and call the routes that replaced them (`chap_core/rest_api/v1/routers/legacy_alerts.py`).
- Prediction setups accept `alertPolicyId` and also return `alertPolicy`.
  Predictions also return `alertPolicyId`.
- The outbreak metrics endpoint accepts `alertPolicyId` as a query parameter.

New clients should use the current names. The review queue is
`GET /v1/crud/signals?releaseStatus=pending`. The migration preserves IDs, policy
links, level names, output codes and review metadata. Python names use the
corresponding snake case fields and the `signal_tables`, `signal_service` and
`threshold_policy_service` modules.

The permissions are `read:signals`, `write:signals`, `approve:signals` and
`delete:signals`.

Rolling the image back to a release from before the rename needs
`alembic downgrade c7d8e9f0a1b2` first. The older release reads the alert tables
and columns, which no longer exist after the rename.


## Code names for terms in the terminology

Some names in the code are older than the team's terms, or differ from them. Use the term in docs and other text for people, and the code name only when naming the code.

| In the code | Term in the terminology | Note |
|---|---|---|
| `ModelTemplate`, `ModelTemplateDB`, "model template" | Modeling package | The code keeps the earlier name. |
| `ConfiguredModel`, `ConfiguredModelDB` | Configured model | |
| `Backtest`, `Evaluation` | Backtest, Evaluation | The terminology separates the two: a backtest is one way to evaluate a model. The code uses both names for the same thing, see below. |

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

### `split_periods`

A backtest forecasts from several points in the past, called splits in the code. Each split is named by the first period it forecasts, and `split_periods` on `Backtest` lists those periods.

## Adding to this page

Add a name here when it is used across the code and a new contributor cannot tell from the name what it is. If the name is a word the team also uses outside the code, define the word in the terminology and add only a row to the table above.
