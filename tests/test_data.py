from types import SimpleNamespace

import pytest

import data

GSM8K_ROWS = [{"question": f"Question {i}?", "answer": f"Step one.\nStep two.\n#### {i},000"} for i in range(10)]

BANKING_CLASSES = ["card_arrival", "lost_or_stolen_card", "pin_blocked"]
BANKING_ROWS = [{"text": f"Message {i}", "label": i % 3} for i in range(10)]


class FakeBanking77(list):
    features = {"label": SimpleNamespace(names=BANKING_CLASSES)}


@pytest.fixture
def load_dataset_calls(monkeypatch):
    calls = []

    def fake_load_dataset(path, *args, split):
        calls.append((path, args, split))
        if path == "openai/gsm8k":
            return list(GSM8K_ROWS)
        return FakeBanking77(BANKING_ROWS)

    monkeypatch.setattr(data, "load_dataset", fake_load_dataset)
    return calls


def test_gsm8k_uses_current_hub_name(load_dataset_calls):
    data.load_gsm8k(split="test", n=3)
    assert load_dataset_calls == [("openai/gsm8k", ("main",), "test")]


def test_gsm8k_splits_reasoning_from_answer(load_dataset_calls):
    examples = data.load_gsm8k(n=10)
    by_question = {example.question: example for example in examples}
    example = by_question["Question 7?"]
    assert example.answer == "7000"
    assert example.gold_reasoning == "Step one.\nStep two."
    assert set(example.inputs().keys()) == {"question"}


def test_gsm8k_takes_n_shuffled_reproducibly(load_dataset_calls):
    first = data.load_gsm8k(n=4, seed=1)
    second = data.load_gsm8k(n=4, seed=1)
    assert len(first) == 4
    assert [e.question for e in first] == [e.question for e in second]
    assert [e.question for e in data.load_gsm8k(n=10, seed=1)] != [row["question"] for row in GSM8K_ROWS]


def test_banking77_maps_labels_to_intent_names(load_dataset_calls):
    examples, classes = data.load_banking77(split="test", n=5)
    assert load_dataset_calls == [("PolyAI/banking77", (), "test")]
    assert classes == BANKING_CLASSES
    assert len(examples) == 5
    for example in examples:
        index = int(example.text.split()[-1])
        assert example.label == BANKING_CLASSES[index % 3]
        assert set(example.inputs().keys()) == {"text"}
