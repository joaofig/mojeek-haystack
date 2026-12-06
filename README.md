# mojeek-haystack

A [Mojeek](https://www.mojeek.com) web search component for [Haystack](https://haystack.deepset.ai).

## Installation

```bash
pip install mojeek-haystack
```

Get an API key from [Mojeek](https://www.mojeek.com/services/search/web-search-api/) and set it:

```bash
export MOJEEK_API_KEY=your-key
```

## Usage

### As a pipeline component

```python
from haystack_integrations.components.websearch.mojeek import MojeekWebSearch

search = MojeekWebSearch(top_k=5, search_params={"lb": "EN", "lbb": 100})
result = search.run(query="What is mojeek?")
result["documents"], result["links"]
```

### As an Agent tool

```python
from haystack.components.agents import Agent
from haystack_integrations.components.websearch.mojeek import create_mojeek_search_tool

agent = Agent(chat_generator=..., tools=[create_mojeek_search_tool(top_k=5)])
```

See the [Mojeek API reference](https://www.mojeek.com/support/api/search/request_parameters.html)
for the parameters accepted in `search_params`.

## Development

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest                    # unit tests (mocked HTTP)
uv run pytest -m integration     # live API tests, needs MOJEEK_API_KEY
```

## Releasing

Bump `version` in `pyproject.toml`, then push a matching `vX.Y.Z` tag. The `Release`
workflow checks that the tag matches the project version, builds the distributions, and
publishes to PyPI via [trusted publishing](https://docs.pypi.org/trusted-publishers/).
Before the first release, create a GitHub environment named `pypi` and configure a PyPI
trusted publisher for owner `joaofig`, repository `mojeek-haystack`, workflow file
`.github/workflows/release.yml`, and environment `pypi`.

## License

MIT
