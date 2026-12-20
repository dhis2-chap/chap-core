# Updating to a New Version

Follow these steps if you already have Chap Core installed and want to update to a newer version.

!!! warning
    We highly recommend you to have read the [recommendation for server deployment](running-chap-on-server.md) before reading this guide.

## Prerequisites

- Docker and Docker Compose installed on your system
- Git for cloning the repository

## 1. Backup Your Database (Recommended)

**Important:** Before upgrading, create a backup of your database to prevent data loss in case of issues. It is also the only way back to the previous version.

Chap stores the observations of a dataset as files in the `datasets` volume, and the database holds the rows that point at them. A backup is the database dump and the `datasets` volume taken together: stop the API and the worker first, so that no dataset is added between the two.

```console
# Stop the services that write datasets
docker compose stop chap worker

# Create a backup of the PostgreSQL database
docker compose exec -T postgres sh -c 'pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB"' > backup_$(date +%Y%m%d_%H%M%S).sql

# Create a backup of the dataset files (skip this before upgrading from a version without the datasets volume)
docker compose run --rm --no-deps -T --entrypoint tar worker -C /data -cf - datasets > datasets_$(date +%Y%m%d_%H%M%S).tar
```

!!! note "Datasets stored as files"
    From this version, Chap stores every dataset as Parquet files in a new `datasets` volume, which `compose.yml` mounts at `/data/datasets` in the API and the worker.

    The first time the new version starts, its database migration moves every dataset stored in the database over to files and deletes its rows from the database, which gives their disk space back at once. The files take far less space than the rows did. Each dataset keeps its id, so backtests and predictions keep pointing at it. The API logs its progress, and answers requests only once every dataset has moved. The worker takes no job until then, however long the move takes. A large database can take several minutes. If any dataset cannot be moved, none is: the API logs which ones failed and why, removes the files it wrote and stops, and starting it again tries them all again. Going back to the previous version afterwards means restoring the backup from step 1, so take it before upgrading. Starting the previous image on the upgraded database is not enough: it starts without an error, but finds no observations for any dataset.

    The API refuses to start if it cannot write to the `datasets` volume, or if none of the stored datasets has its folder there, which means the volume or `CHAP_DATA` is not the one they were written to. A dataset whose folder alone is missing is logged as an error at startup.

    The check cannot tell a missing volume from folders deleted outside Chap, so an install with one stored dataset whose folder is lost refuses to start too. To recover, restore the `datasets` volume from the backup. If the folder is gone for good, list the datasets stored as files, clear the file location of the lost one so the API starts, then delete that dataset through the API. If backtests or predictions still use it, the delete names them; delete those first:

    ```console
    docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" "$POSTGRES_DB" -c "SELECT id, name, storage_path FROM dataset WHERE storage_path IS NOT NULL"'
    docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" "$POSTGRES_DB" -c "UPDATE dataset SET storage_path = NULL WHERE id = <id>"'
    ```

!!! note "The worker now runs as user 1000"
    The API and worker images both run as uid and gid 1000, so both can write the volumes they share. The worker ran as 1002 before, so the volumes it created are owned by 1002. With the standard Compose files you need to do nothing: before the API and the worker start, the `volume-owner` service gives every file in the Chap volumes that is not owned by 1000 to 1000. It runs from the worker image, so there is no other image to pull. It changes only who owns each file, not its contents, so even large model caches take seconds. `docker compose logs volume-owner` names each volume it changes.

    Use the new `compose.ghcr.yml` or `compose.yml` from this version. A compose file from an earlier version has no `volume-owner`, so with it the new worker cannot write to its volumes: it stops at startup with an error that names each folder it cannot write to. If you downloaded `compose.ghcr.yml` on its own, download it again before you pull the new images.

    If you mount a writable host folder or volume into the API or the worker yourself, give it to the new user before you start the new version, for example `sudo chown -R 1000:1000 <folder>`.

    To go back to the previous version, give the volumes back to 1002 as well as restoring the database backup. With every container stopped, and while you still have this version's compose file:

    ```console
    docker compose run --rm --no-deps --entrypoint sh volume-owner -c 'chown -hR 1002:1002 /volumes/*'
    ```

## 2. Update the Repository

```console
# Navigate to your chap-core directory
cd chap-core

# Fetch the latest tags and updates
git fetch --tags

# List available versions
git tag -l

# Checkout the new version you want to upgrade to
git checkout [VERSION] #Replace with your desired version, e.g. v2.4.0
```

For latest release go to: [https://github.com/dhis2-chap/chap-core/releases](https://github.com/dhis2-chap/chap-core/releases)

!!! note "New in v1.1.5: Environment file required"
    Starting from version 1.1.5, a `.env` file is required. If you don't already have one, copy it from the example:

        cp .env.example .env

    For production deployments, edit `.env` to set secure values for `POSTGRES_USER`, `POSTGRES_PASSWORD`, and `POSTGRES_DB`.

!!! warning "Upgrading to v1.1.5 with an existing database"
    Versions before 1.1.5 used hard-coded PostgreSQL credentials (`root` / `thisisnotgoingtobeexposed`). The new `.env.example` defaults to different values (`chap` / `chap`). If you have an existing database created with the old credentials, copying `.env.example` as-is will cause a connection failure because PostgreSQL keeps the credentials that were set when the volume was first created.

    To keep your existing database working, set the **old** credentials in your `.env` file:

        POSTGRES_USER=root
        POSTGRES_PASSWORD=thisisnotgoingtobeexposed
        POSTGRES_DB=chap_core

!!! note "New in v1.2.0: Runs volume target changed"
    In version 1.2.0, the runs volume target moved from `/app/runs` to `/data/runs`, controlled by the new `CHAP_RUNS_DIR` environment variable set in `compose.yml`. Existing runs data stored in the Docker volume will be automatically available at the new path since Docker volumes are path-independent, so no manual migration is needed.

!!! note "Service registration key"
    Compose now passes `SERVICEKIT_REGISTRATION_KEY` from `.env` to Chap, so a key already in `.env` is enforced after the upgrade. Model services installed with `chap-admin` already send it. A model service you added by hand needs `SERVICEKIT_REGISTRATION_KEY: ${SERVICEKIT_REGISTRATION_KEY:-}` in its `environment`, or Chap refuses to register it. If `.env` has no key, add one so the service registry is not open:

        echo "SERVICEKIT_REGISTRATION_KEY=$(openssl rand -hex 32)" >> .env

## 3. Upgrade Chap Core

!!! warning "Pass the same `-f` flags you started with"
    Docker Compose has no memory of the overlay files you used last time. If you installed marketplace models with `chap-admin` (as [First-time Setup](fresh-installation.md) instructs) and then upgrade with a bare `docker compose up`, the model services are silently left out and their models stop working.

    The commands below assume `compose.yml` with the `compose.marketplace.yml` file that `chap-admin` writes. Adjust them to match how you started Chap — see the [overlay reference](../webapi/docker-compose-doc.md#compose-file-reference). If you use a `compose.override.yml` file, add `-f compose.override.yml` to every command below — Compose only picks that file up on its own when no `-f` flag is passed at all, so with the flags below it would otherwise be dropped and its services removed on upgrade.

!!! note "Deployments started with `compose.chapkit.yml`"
    Earlier versions started the EWARS model service with the `compose.chapkit.yml` overlay, and Chap created its configurations when the service registered. Chap no longer does that, so a service started this way cannot be run. Stop the stack with the old flags, start it without the overlay, and install the models with `chap-admin` as described in [Install the Models](fresh-installation.md#5-install-the-models):

    ```console
    docker compose -f compose.yml -f compose.chapkit.yml down
    docker compose up --build -d
    uv tool install chap-core==[VERSION] --python 3.13
    chap-admin install-all
    ```

    Install uv first if you do not have it, as described in the [prerequisites](fresh-installation.md#prerequisites). `chap-admin` ships with chap-core 2.4.0 and later. Use only `compose.yml` and `compose.marketplace.yml` from then on. Running both overlays starts two EWARS services under the same id, and Chap sends work to whichever registered last. Backtests made with the old EWARS model are kept.

Stop every container before you start the new version. Do not skip this step: a worker of the previous version still running while the new API moves the datasets to files can save a dataset the old way, and Chap then cannot read that dataset.

```console
# Stop all containers first (required)
docker compose -f compose.yml -f compose.marketplace.yml down

# Spin the containers up with --build to get new changes
docker compose -f compose.yml -f compose.marketplace.yml up --build -d
```

NOTE: There might be issues with cached images. If you encounter problems, try forcing a fresh pull of all images:

```console
docker compose -f compose.yml -f compose.marketplace.yml build --no-cache
docker compose -f compose.yml -f compose.marketplace.yml up -d
```

Docker compose up will:

- Build the chap and worker images from the checked-out source (the first build after an upgrade takes several minutes) and pull the other images
- **Automatically migrate your database** to the new schema
- Start all services with the new version

The database migration happens automatically - you do not need to run any manual migration commands. In the compose.yml file, we pin postgres to a major version (17). Note that between upgrades, there might be minor incompatibilities, such as collation issues. Feel free to handle these by pinning the postgres version further, or handle the database separately.

If you installed models with `chap-admin`, upgrade it to the same version as Chap, so it matches the REST API it talks to:

```console
uv tool install chap-core==[VERSION] --python 3.13
```

## 4. Verify the Upgrade

Check that the upgrade was successful, by checking the health endpoint of chap locally:

```console
curl http://localhost:8000/health
```

## 5. Restore from Backup (If Needed)

If you encounter issues and need to restore from your backup:

```console
# Stop the services
docker compose -f compose.yml -f compose.marketplace.yml down

# Remove the database volume to start fresh
docker compose -f compose.yml -f compose.marketplace.yml down --volumes

# Start only the database
docker compose -f compose.yml -f compose.marketplace.yml up -d postgres

# Wait for postgres to initialize, then restore the backup

cat backup_20241023_120000.sql | docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" "$POSTGRES_DB"'

# Restore the dataset files taken with the same backup
cat datasets_20241023_120000.tar | docker compose -f compose.yml -f compose.marketplace.yml run --rm --no-deps -T --entrypoint tar worker -C /data -xf -

# Start all services
docker compose -f compose.yml -f compose.marketplace.yml up --build
```

---

## Common Operations

### Stopping Chap Core

To stop all services (pass the same `-f` flags used to start them):

```console
docker compose -f compose.yml -f compose.marketplace.yml down
```

This preserves your database data. To start again, run `docker compose -f compose.yml -f compose.marketplace.yml up -d`.

### Viewing Logs

See [Troubleshooting: Viewing Logs](troubleshooting/logs.md) for how to inspect logs from the running services.
