# Setting up Chap REST-API locally

This is a short example for how to setup Chap-core locally as a service using docker-compose.

**Requirements:**

- Docker is installed **and running** on your computer (Installation instructions can be found at [https://docs.docker.com/get-started/get-docker/](https://docs.docker.com/get-started/get-docker/)).

## Step-by-Step Instructions:

1. Clone the Chap core repo by running `git clone https://github.com/dhis2-chap/chap-core.git`

2. Create the environment file with `cp .env.example .env`, and give it a service registration key so only your model services can register with Chap:

   ```console
   cp .env.example .env
   echo "SERVICEKIT_REGISTRATION_KEY=$(openssl rand -hex 32)" >> .env
   ```

   The services read the database credentials and the key from it.

3. Run the docker compose file with `docker compose -f compose.yml up`. The first time you do this, it can take a few minutes to finish. Once it's completed, it should have created the following docker services:

   - `redis` for receiving and queueing job requests
   - `worker` for executing the incoming work requests from queue
   - `chap` containing the main functionality and the rest-api
   - `postgres` for storing chap-related data
   - `volume-owner`, which runs once at each start, before `chap` and `worker`, from the worker image. It gives the files in the Chap volumes to the user `chap` and `worker` run as (uid and gid 1000), then exits

4. Check that the chap rest api works by going to http://localhost:8000/docs

## Compose file reference

The repository ships several compose files. `compose.yml` and `compose.ghcr.yml` are **base** files and are alternatives to each other — never stack them, because both define the `chap` and `worker` services, so the merged file carries both `build` and `image` settings for them and, on older Compose versions, duplicate `security_opt` / `cap_drop` entries that fail validation. Everything else is an overlay layered on top of a base with additional `-f` flags. Both base files keep `redis` and `postgres` on a separate `backend` network; `chap` and `worker` join it alongside the default network, so model services on the default network cannot reach the broker or the database.

| File | Kind | Purpose |
|------|------|---------|
| `compose.yml` | base | Builds `chap` and `worker` from local source. The default for development and for the documented server install. |
| `compose.ghcr.yml` | base | Same services pulled as pre-built images from GHCR. Use *instead of* `compose.yml`. Self-contained: download this one file and run it without a checkout or an `.env`. |
| `compose.marketplace.yml` | overlay | Written by `chap-admin` in the deployment directory. Holds the marketplace model services it installed. Not in the repository. |
| `compose.chapkit.yml` | overlay | Includes `compose.ewars.yml`. Kept for development only; see below. |
| `compose.ewars.yml` | overlay | Starts the EWARS chapkit service directly. The service registers a model template but gets no configurations, so it cannot be run. Deployments install EWARS with `chap-admin` instead, and must not use both. |
| `compose.override.yml.example` | overlay template | Optional extra services (`chtorch`, `ewars_plus`). Copy to `compose.override.yml`. Compose merges that file automatically **only** when no `-f` flag is used; with any `-f` flag you must list it explicitly, last. |
| `compose.dev.yml` | overlay | Bind-mounts local source into `chap`, builds the worker from `Dockerfile.worker`, and exposes the postgres port on the host. |
| `compose.test.yml` | overlay | One-shot pytest container. |
| `compose.integration.test.yml` | overlay | Frontend emulator running the end-to-end database flow. |
| `compose.r-model.integration.test.yml` | overlay | End-to-end flow for an R-based model. |

Common combinations:

```console
# Base only (plus compose.override.yml, if one exists)
docker compose up -d

# With the marketplace models installed by chap-admin (what the installation guide uses)
docker compose -f compose.yml -f compose.marketplace.yml up -d

# Development, with local source bind-mounted
docker compose -f compose.yml -f compose.dev.yml up -d

# Pre-built images instead of a local build
docker compose -f compose.ghcr.yml up -d
```

### Deploying a release without a checkout

`compose.ghcr.yml` is the only file you need on a server. It pulls pre-built
images and every setting has a working default, so it runs exactly as
downloaded -- no checkout, no `.env`, no edits:

```console
curl -O https://raw.githubusercontent.com/dhis2-chap/chap-core/master/compose.ghcr.yml
docker compose -f compose.ghcr.yml up -d
```

#### Available settings

All optional. Put them in an `.env` file beside the compose file rather than
inline on the command line: Compose reads `.env` on every command, so a later
`pull` or `up` keeps the same values, whereas an inline `VAR=x docker compose
...` applies to that one command and silently reverts afterwards.

| Variable | Default | Purpose |
|----------|---------|---------|
| `CHAP_IMAGE_TAG` | `latest` | Tag for both the `chap-core` and `chap-worker` images. `latest` is the newest release, `master` follows the master branch, and a release tag (for example `v1.2.3`) pins a version. The tag must exist in [GHCR](https://github.com/orgs/dhis2-chap/packages); all three are published by the image build workflow. |
| `POSTGRES_USER` | `chap` | Database user. |
| `EWARS_IMAGE_TAG` | a `sha-<commit>` build | Tag of the EWARS model service image in `compose.ewars.yml`. Model overlays pin a specific build so the stack stays reproducible; the model's publish workflow tags every build as `sha-<short commit>` and releases as semver. Set this to move the pin. |
| `POSTGRES_PASSWORD` | `chap` | Database password. Postgres is never published to the host, but override this for anything beyond a local trial. It is interpolated into a database URI, so it must be URL-safe -- no `@`, `:`, `/`, `?`, `#` or `%`. |
| `POSTGRES_DB` | `chap_core` | Database name. |
| `CHAP_DATABASE_URL` | composed from the three above | Full, percent-encoded database URL. Takes precedence, and is how you use a password containing reserved characters. |
| `CHAP_BIND_ADDRESS` | `127.0.0.1` | Host address the API port 8000 is published on. The default only accepts connections from the same machine. To reach Chap from other machines, put a reverse proxy in front of it, or set the host's private IP when DHIS2 runs on another host, VM or LXC container and calls Chap directly. A specific IP replaces `127.0.0.1`: `localhost:8000` on the host then stops answering, so point local health checks or proxies at that IP. Avoid `0.0.0.0` on servers: on Linux, ports published by Docker bypass ufw and other `INPUT` firewall rules, so `0.0.0.0` on a host with a public address exposes Chap even with the firewall on. Do not publish the API on a public interface without `CHAP_API_TOKEN`. |
| `CHAP_ROOT_PATH` | empty | Path prefix when serving behind a reverse proxy. |
| `CHAP_API_TOKEN` | empty | API token. Unset means no authentication. |
| `SERVICEKIT_REGISTRATION_KEY` | empty | Secret chapkit model services register with. Unset leaves the service registry open to anything on the Docker network, so set it on every install (`openssl rand -hex 32`). The model services `chap-admin` installs read the same value. |
| `CHAP_CORS_ORIGINS` | `http://localhost:3000` | Comma-separated browser origins allowed by CORS. Not needed when the Modeling App connects through the DHIS2 Route API. |
| `CHAP_API_WORKERS` | `1` | Number of API worker processes. With one, a slow request, such as a plot of a large backtest, holds up every other request. More workers answer requests side by side, but each heavy request needs its own memory: in a load test one plot request used about 3.3 GB at 500 locations and about 6 GB at 1,500. Choose the number by the server's memory as well as its cores, for example 2 on a small server and more on a large one. |

#### Settings file

chap-core can also read its settings from a YAML file, named by `CHAP_CONFIG` in
the environment of the `chap` and `worker` services. Without `CHAP_CONFIG` no
file is read. Keys are the setting names without the `CHAP_` prefix, in lower
case. An environment variable overrides the same key in the file, and an unknown
key stops chap-core at startup. [`chap-server.example.yml`](https://github.com/dhis2-chap/chap-core/blob/master/chap-server.example.yml)
shows the format:

```yaml
cors_origins:
  - https://dhis2.example.org
```

Keep secrets such as `CHAP_API_TOKEN` in the environment, not in the file.

To use the file with Compose, mount it into the `chap` service and pass the secrets of its
named tokens in a `compose.override.yml` beside the compose file. List that file last in every
`-f` flag set:

```yaml
services:
  chap:
    environment:
      CHAP_CONFIG: /config/chap-server.yml
      CHAP_TOKEN_MODELING_APP: ${CHAP_TOKEN_MODELING_APP}
    volumes:
      - ./chap-server.yml:/config/chap-server.yml:ro
```

Put each secret in `.env`, made with `openssl rand -hex 32`, and keep `.env` and any file
holding a secret out of version control. chap-core refuses to start when a token's variable
is unset or shorter than 32 characters. The tokens, tiers and permissions are described in
the [auth contract](../contributor/auth_contract.md).

Pinning a release and setting a password with reserved characters:

```console
cat > .env <<'EOF'
CHAP_IMAGE_TAG=v1.2.3
POSTGRES_PASSWORD=str@ng/pass
CHAP_DATABASE_URL=postgresql://chap:str%40ng%2Fpass@postgres:5432/chap_core
EOF
docker compose -f compose.ghcr.yml up -d
```

Pass the same `-f compose.ghcr.yml` flag to every later `down`, `pull` and
`logs` command in that stack.

Docker Compose does not remember which overlays you used, so pass the same `-f` flags to every subsequent `down`, `build` and `logs` command in that stack. The `make docker-*` targets (`docker-up`, `docker-down`, `docker-restart`, `docker-reset`) carry the `compose.yml` + `compose.chapkit.yml` pair for development, so EWARS runs there without configurations.

Marketplace models are not started by an overlay in the repository. After the first `docker compose up`, run `chap-admin install-all` from the deployment directory; it starts the model services, registers them with their verified configurations, and writes `compose.marketplace.yml`. See [Running marketplace models](../chap-cli/chap-core-cli-setup.md#running-marketplace-models).

To add a model service of your own, see [Running Your Own Model](../modeling-app/running-your-own-model.md).
