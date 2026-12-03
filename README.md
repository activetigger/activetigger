# Active Tigger

[![License](https://img.shields.io/badge/license-EUPL1.2-blue.svg)](https://github.com/activetigger/activetigger/blob/main/LICENSE.md)
[![Python Version](https://img.shields.io/badge/python-3.13+-blue)](https://www.python.org/downloads/)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688)
![React](https://img.shields.io/badge/React-18.3-blue)
![TypeScript](https://img.shields.io/badge/TypeScript-5.4-3178C6)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
[![Check code sanity](https://github.com/activetigger/activetigger/actions/workflows/check-main.yml/badge.svg?branch=main)](https://github.com/activetigger/activetigger/actions/workflows/check-main.yml)

Hi❗

ActiveTigger[^1] is a collaborative text annotation web tool dedicated to computational social sciences. It is designed to assist exploration and model (BERT) fine-tuning to classify text datasets relying on active learning.

Designed primarily by researchers in social sciences, its use can extend to all users that need to annotate textual data.

> [!IMPORTANT]
> The app is now available in **v1** 🎉.

## How to cite

Schultz, E., Boelaert, J., Morin, A., Bonutti D'Agostini, E., Claesson, A., & Chatelain, A., Ollion, É. (2026). ActiveTigger: An open source collaborative text annotation software for computational social sciences. In Proceedings of the 18th International Conference on Statistical Analysis of Textual Data (JADT 2026 https://jadt2026.unipa.it/), Palermo, Italy, July 8–10, 2026.

## Run the app with Docker (recommended)

:warning: If you don't already have it installed, install docker/docker compose first :whale:. You need the docker daemon running to proceed.

Clone the current repository.

```bash
git clone https://github.com/activetigger/activetigger.git
```

Favor the production branch.

```bash
cd activetigger
git checkout production
```

Then, you can run the app with docker compose. You need to be in the `docker` directory.

```bash
cd docker
docker compose -f docker-compose.yml -f docker-compose.dev.yml -p activetigger up
```

The configuration file is `./docker/.env` to set the environment variables. If you want to change the default `root` password you need to modify it.

> [!WARNING]
> The API container runs as `USER_ID`/`GROUP_ID` from `docker/.env` (default `1000`/`1000`) and writes into the cloned `api/` directory. If the clone is owned by another user (for instance after `sudo git clone`, or if your user id is not 1000). Before the first `up`, set `USER_ID` and `GROUP_ID` in `docker/.env` to the output of `id -u` and `id -g`, or `chown` the clone to `1000:1000`.

Docker will start:

- Postgresql
- Python API (and install all requirements)
- frontend
- a reverse proxy with Nginx

_By default the docker stack is in mode DEV._ This means that both API and FRONTEND are started using the local code in watch mode. You can update the code and the service will be restarted. You can therefore use docker for development.

> [!IMPORTANT]
> If you want to use a GPU inside docker locally you need to first follow the `NVIDIA GPU` section from the [deploy documentation](./DEPLOY.md#nvidia-gpu).

## Install the app without Docker

The app is built on a client/API/Database architecture :

- the server runs an API with FastAPI
- the client is in [React](https://reactjs.org/)
- The database can be either SQLite or Postgresql (if you use Postgresql, you need to install it first). For local non-docker installation, it is recommended to use SQLite.

First, clone the repository

```bash
git clone https://github.com/activetigger/activetigger.git
```

### Redis dependency

Redis database is needed for the task manager.
You'll need one instance.

```bash
sudo apt install redis
sudo systemctl start redis
```

### Install the Python API

We recommend using [uv](https://docs.astral.sh/uv/), a fast Python package and project manager written in Rust. It replaces `pip`, `venv`, and `conda` in a single tool and automatically handles Python version management, virtual environments, and dependency resolution — making setup faster and more reliable.

Install `uv` on macOS / Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

See the [uv installation documentation](https://docs.astral.sh/uv/getting-started/installation/) for more options (Homebrew, pip, etc.).

Then, from the `api/` directory, `uv` will automatically create a virtual environment and install all dependencies (including the correct Python version):

```bash
cd activetigger/api
uv sync
```

Add a specific `config.yaml` file in the api directory if you want to specify the path of the static files and database (you can modify and rename the `config.yaml.sample` or use the default config):

- `path` : path to store files (for instance `./data`)
- `path_models` : path to store the models (for instance `./data/models`)

Launch the server (on 0.0.0.0 port 5000 by default, you can configure exposed port if needed with -p PORTNUM):

```bash
# CPU workers
uv run celery-worker-cpu &

# GPU worker (dev mode)
uv run celery-worker-gpu &

# API
uv run python -m activetigger
```

Tasks (project creation, features, training, prediction) run in celery workers which need a redis broker. Start redis (for instance `docker run -p 6379:6379 redis`) and, from the `api` directory, the two worker pools in separate terminals:

```bash
uv run celery-worker-cpu
uv run celery-worker-gpu
```

The workers read `api/.env` like the API (see `.env.sample`): `REDIS_URL` (default `redis://localhost:6379`), `ORCHESTRATOR_API_URL` (default `http://localhost:5000`, must match the `-p` port of the API), `WORKER_LOGLEVEL` (default `INFO`), `N_WORKERS_CPU`, `N_WORKERS_GPU` and `CALLBACK_RETRY_WINDOW` (seconds a worker retries to deliver a task result to the API, default 3600). The callback routes are protected by a shared secret, `TASK_CALLBACK_TOKEN`, generated in `$DATA_PATH/.task_callback_token` when unset.

Both pools must run with the prefork pool, which is what the two commands above do. Do not start a worker with `--pool=solo`: a solo worker runs the task in its main process and answers no control command until the task ends. The API regularly asks the workers which tasks they hold and cannot tell a silent worker from a dead one, so after a few minutes it would report the task as lost while it is still running, and ignore its result.

#### Check the API

Check that the API is running by going to `http://localhost:5000/api` in your browser.

If you are running the API from online services (like Onyxia), make sure you can access the port 5000. If the url is not `http://localhost:5000/api`, make sure to modify the content of the following files:

- `frontend/.env`: change VITE_API_URL with the url generated by the web service for the port 5000
- `frontend/vite.config.ts`: add the same url to `allowedHosts`, alternatively set the parameter to True instead of the full list

#### Optional: Install GPU Support for UMAP

To enable GPU support, [install RAPIDS cuML](https://docs.rapids.ai/install/). For instance, for CUDA 12

```bash
pip install --extra-index-url https://pypi.nvidia.com cuml-cu12
```

#### Troubleshooting

On Ubuntu, you need to install some drivers for the Postgresql database and the python package psycopg2.

```bash
sudo apt-get install libpq-dev
```

### Install the React frontend

The frontend is written in React/Typescript. To run the dev version and to build the app, you need first to install node.js and npm (version > 20).

For linux :

```bash
sudo apt-get update
sudo apt-get install nodejs npm
```

For mac, you can install brew https://brew.sh/ and

```bash
brew install node
```

Then you can install the npm packages

```bash
cd frontend
npm i
```

You can then run the dev version

```bash
npm run dev
```

If you run the backend on a different port, mind the fact that you need to change the address in the `frontend/.env` file to set the correct port.

To compile

```bash
npm run compile
```

To build

```bash
npm run build
```

You can deploy the app with Github Pages for tests

## Documentation

The documentation is [here](http://activetigger.com/activetigger/)

## Contributing

Contributions are welcome! Please read the [Contributing Guide](CONTRIBUTING.md) before opening a pull request. The short version: **open an issue first** to discuss what you want to change, then submit a focused PR that addresses that single issue.

## Funding

The development of Active Tigger is supported by : [DRARI Île-de-France](https://www.enseignementsup-recherche.gouv.fr/fr/drari-ile-de-france) [ECODEC](https://labex-ecodec.ensae.fr/) [Progedo](https://www.progedo.fr/) [ANR Pantagruel](https://anr.fr/Projet-ANR-23-IAS1-0001)

## AI Disclosure

We use Claude Code to develop part of the code. Nevertheless, all content is reviewed at least by a human, and we try to keep the code auditable.

[^1]: The current version is a refactor of [R Shiny ActiveTigger app (Julien Boelaert & Etienne Ollion)](https://gitlab.univ-lille.fr/julien.boelaert/activetigger). Active Tigger name is a pun that draws on the similarity between the words 'Tagger' and 'Tigger.'
