import config


def test_local_lm_points_at_ollama():
    lm = config.local_lm()
    assert lm.model == config.MODEL
    assert lm.kwargs["api_base"] == config.API_BASE


def test_reflection_lm_is_stronger_and_exploratory():
    lm = config.reflection_lm()
    assert lm.model == config.REFLECTION_MODEL
    assert lm.model != config.MODEL
    assert lm.kwargs["api_base"] == config.API_BASE
    assert lm.kwargs["temperature"] == 1.0
    assert lm.kwargs["max_tokens"] == 8000
