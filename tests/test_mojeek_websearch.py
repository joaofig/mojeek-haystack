import os
from unittest.mock import MagicMock

import pytest
import requests
from haystack.utils import Secret

from haystack_integrations.components.websearch.mojeek import (
    MojeekError,
    MojeekWebSearch,
    create_mojeek_search_tool,
    format_results_for_llm,
)

OK_PAYLOAD = {
    "response": {
        "status": "OK",
        "results": [
            {
                "url": "https://a.com",
                "title": "A",
                "desc": "Alpha",
                "date": "2026-01-01",
            },
            {"url": "", "title": "No URL"},
            {"url": "https://b.com", "title": "B"},
        ],
    }
}


def _search(payload=None, status_code=200, exc=None, **kwargs):
    search = MojeekWebSearch(api_key=Secret.from_token("test-key"), **kwargs)
    response = MagicMock(status_code=status_code, text="error body")
    response.json.return_value = payload if payload is not None else OK_PAYLOAD
    if status_code >= 400:
        response.raise_for_status.side_effect = requests.HTTPError(response=response)
    session = MagicMock()
    session.get.side_effect = exc
    session.get.return_value = response
    search._session = session
    return search, session


def test_run_returns_documents_and_links():
    search, _ = _search()
    result = search.run(query="mojeek")
    assert result["links"] == ["https://a.com", "https://b.com"]


def test_run_maps_result_fields_to_document():
    search, _ = _search()
    doc = search.run(query="mojeek")["documents"][0]
    assert (doc.content, doc.meta["title"], doc.meta["rank"], doc.meta["date"]) == (
        "Alpha",
        "A",
        1,
        "2026-01-01",
    )


def test_run_returns_empty_when_query_blank():
    search, session = _search()
    assert search.run(query="   ") == {"documents": [], "links": []}
    session.get.assert_not_called()


def test_build_params_enforces_query_format_and_filters():
    search, session = _search(
        top_k=3,
        allowed_domains=["a.com", ".b.com"],
        excluded_domains=["c.com"],
        search_params={"lb": "EN", "q": "ignored", "fmt": "xml"},
    )
    search.run(query=" mojeek ", top_k=5)
    params = session.get.call_args.kwargs["params"]
    assert params == {
        "lb": "EN",
        "t": 5,
        "fi": "a.com,.b.com",
        "fe": "c.com",
        "q": "mojeek",
        "fmt": "json",
        "api_key": "test-key",
    }


def test_init_raises_when_too_many_domains():
    with pytest.raises(ValueError, match="at most 25"):
        MojeekWebSearch(
            api_key=Secret.from_token("k"),
            allowed_domains=[f"d{i}.com" for i in range(26)],
        )


def test_run_raises_on_api_error_status():
    search, _ = _search(payload={"response": {"status": "ERROR: Daily Limit Reached"}})
    with pytest.raises(MojeekError, match="Daily Limit Reached"):
        search.run(query="mojeek")


def test_run_raises_on_http_error_without_leaking_key():
    search, _ = _search(status_code=403)
    with pytest.raises(MojeekError) as exc_info:
        search.run(query="mojeek")
    assert "test-key" not in str(exc_info.value)


def test_run_raises_on_timeout():
    search, _ = _search(exc=requests.Timeout())
    with pytest.raises(MojeekError, match="timed out"):
        search.run(query="mojeek")


def test_run_returns_empty_on_failure_when_not_raising():
    search, _ = _search(exc=requests.ConnectionError(), raise_on_failure=False)
    assert search.run(query="mojeek") == {"documents": [], "links": []}


def test_to_dict_from_dict_roundtrip(monkeypatch):
    monkeypatch.setenv("MOJEEK_API_KEY", "env-key")
    search = MojeekWebSearch(
        top_k=4, excluded_domains=["x.com"], search_params={"safe": 1}
    )
    restored = MojeekWebSearch.from_dict(search.to_dict())
    assert restored.to_dict() == search.to_dict()


def test_format_results_for_llm_handles_empty():
    assert format_results_for_llm([]) == "No results found."


def test_format_results_for_llm_renders_results():
    search, _ = _search()
    text = format_results_for_llm(search.run(query="mojeek")["documents"])
    assert text.startswith("[1] A\nURL: https://a.com\nDate: 2026-01-01\nAlpha")


def test_create_mojeek_search_tool_uses_given_name():
    tool = create_mojeek_search_tool(name="mojeek", api_key=Secret.from_token("k"))
    assert tool.name == "mojeek"


@pytest.mark.integration
@pytest.mark.skipif(
    not os.environ.get("MOJEEK_API_KEY"), reason="MOJEEK_API_KEY not set"
)
def test_live_search():
    result = MojeekWebSearch(top_k=3).run(query="haystack framework")
    assert result["documents"]
