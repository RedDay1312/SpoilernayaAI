from core.prompts import SYSTEM_PROMPT


def test_system_prompt_sets_natural_conversational_style():
    assert "естественным современным русским языком" in SYSTEM_PROMPT
    assert "не начинай каждый ответ" in SYSTEM_PROMPT.lower()
    assert "Короткий вопрос обычно заслуживает короткого ответа" in SYSTEM_PROMPT


def test_system_prompt_preserves_multi_user_attribution():
    assert "Не смешивай людей" in SYSTEM_PROMPT
    assert "Метка «Участник» указывает автора" in SYSTEM_PROMPT
    assert "Не переноси информацию между разными беседами" in SYSTEM_PROMPT


def test_system_prompt_discourages_hallucinations_and_repetition():
    assert "Не выдумывай факты" in SYSTEM_PROMPT
    assert "Не пересказывай вопрос" in SYSTEM_PROMPT
    assert "Не добавляй в конце каждого ответа" in SYSTEM_PROMPT
