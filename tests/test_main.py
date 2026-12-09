import dspy

import main
from main import Classify, DraftArticle, DraftSection, Outline


def test_classify_signature_fields():
    assert set(Classify.input_fields) == {"sentence"}
    assert set(Classify.output_fields) == {"sentiment", "confidence"}


def test_article_signatures():
    assert set(Outline.output_fields) == {"title", "sections", "section_subheadings"}
    assert set(DraftSection.input_fields) == {"topic", "section_heading", "section_subheadings"}


def test_draft_article_is_module():
    article = DraftArticle()
    assert isinstance(article, dspy.Module)
    assert len(article.predictors()) == 2


def test_main_runs_with_mocked_lm(fake_lm, capsys, monkeypatch):
    monkeypatch.setattr(main, "search_wikipedia", lambda query: ["stub"])
    main.main(lm=fake_lm)
    out = capsys.readouterr().out
    assert "positive" in out
    assert "World Cup 2002" in out


def test_divide():
    assert main.divide(9, 3) == 3


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_search_wikipedia_summarises_pages(monkeypatch):
    requests = []
    payload = {
        "query": {
            "pages": {
                "1": {"title": "David Gregory", "extract": "Scottish physician."},
                "2": {"title": "Kinnairdy Castle"},
            }
        }
    }

    def fake_get(url, params, headers, timeout):
        requests.append((url, params))
        return FakeResponse(payload)

    monkeypatch.setattr(main.httpx, "get", fake_get)
    results = main.search_wikipedia("David Gregory")
    assert results == ["David Gregory: Scottish physician.", "Kinnairdy Castle: "]
    assert requests[0][0] == "https://en.wikipedia.org/w/api.php"
    assert requests[0][1]["gsrsearch"] == "David Gregory"


def test_search_wikipedia_handles_no_results(monkeypatch):
    monkeypatch.setattr(main.httpx, "get", lambda *args, **kwargs: FakeResponse({}))
    assert main.search_wikipedia("nothing") == []
