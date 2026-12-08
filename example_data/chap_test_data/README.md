# chap-test-data samples

Two ready-made datasets from [chap-test-data](https://github.com/dhis2-chap/chap-test-data)
(synthetic, CC0-1.0, seed 42), copied so the tests do not depend on that repository:

- `01-small-monthly`: 10 locations x 36 months, 4 value columns.
- `07-masked-ranges`: 20 locations x 36 months, with a masked range in the file metadata.

Each folder holds the upload files (`observations.parquet`, `locations.parquet`) and the
`expected.json` chap-test-data writes for them. Regenerate with
`scripts/generate-ready-made.sh --standard-only` in chap-test-data.
