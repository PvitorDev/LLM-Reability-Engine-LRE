# Installation

LRE supports Python 3.13 and newer. Python 3.12 is not supported or validated.

## Embedded SDK

Install the base package:

```powershell
python -m pip install .
```

Embedded applications supply their own configured provider adapters and call the
same `ReliabilityEngine` used by the Standalone API. The offline example
[`examples/embedded_mock.py`](../examples/embedded_mock.py) demonstrates generation
and streaming without external services or API credentials.

## Standalone API

Install the optional server dependencies and the package:

```powershell
python -m pip install ".[server]"
$env:LRE_OLLAMA_MODEL = "your-configured-model"
lre-server
```

The server binds to `127.0.0.1:8000` by default. Configuration is loaded from
`LRE_`-prefixed environment variables or a local `.env` file. See
[`api.md`](api.md) for authentication and request details.

## Development

```powershell
python -m pip install -e ".[dev,server,observability]"
pytest
ruff check
mypy src
```

## Docker Compose

Docker Compose publishes the host port on loopback only and requires a local file
containing the API Bearer token. Set `LRE_API_AUTH_TOKEN_FILE` to that file's path
before running Compose. The file is mounted as a Docker secret and is not included in
the image. Optional OpenAI credentials are supplied through the external
`LRE_OPENAI_API_KEY` environment variable.

```powershell
docker compose up --build
```

No package or container publication is performed by these commands.

## Build inputs

CI and Docker use `constraints.txt` for pinned dependencies. The public package
keeps its compatibility ranges. To refresh the constraints from PowerShell with
uv and Python 3.13, run the following command and review the diff.

```powershell
'hatchling' | uv pip compile pyproject.toml - --all-extras --universal --python-version 3.13 --only-binary :all: --no-header --no-annotate --upgrade --output-file constraints.txt
```

The workflow pins checkout v4 and setup-python v5 by commit. Docker uses the
multi-platform digest of python:3.13-slim. Review dependency updates together
with the package and container checks before merging.
