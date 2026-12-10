from __future__ import annotations

import pytest

from nextchap.ingest.master_book import Chapter
from nextchap.memory.summaries import ChapterSummary, summarize_arc, summarize_chapter
from nextchap.pipeline.book import Book
from nextchap.pipeline.engine import Engine
from nextchap.pipeline.humanize import (
    dominant_opener,
    flat_rhythm,
    humanize_findings,
    sentence_lengths,
    sentence_openers,
    tell_hits,
)
from nextchap.prompts import PROMPT_VERSION, raw, render
from tests.fakes import FakeLLM

VARIED = (
    "Rain. The courtyard smelled of wet stone and iron, and Lin Feng counted the guards twice "
    "before he moved. Six. He kept to the wall, counting breaths, while the far gate opened on "
    "oiled hinges that had no business being oiled tonight of all nights. Wait. He froze. "
    "Nothing moved but the lantern shadows that had been moving all evening without ever "
    "bothering anybody, and he let the breath out slowly through his teeth."
)


def test_sentence_lengths_ignores_blank_lines_and_separators() -> None:
    assert sentence_lengths("One two three. Four!\n\n* * *\n\nFive six seven?") == [3, 1, 3]


FLAT = [
    "He walked into the hall and looked around at the guards by the door.",
    "She sat down at the table and opened the heavy book on the table.",
    "They talked about the plan for a while before the evening food came.",
    "The meeting ended with nobody saying the thing that really mattered.",
    "He walked into the hall and looked around at the guards by the door.",
    "She read the page and turned it over without saying a word to him.",
    "They left the building together and stood in the rain for a moment.",
    "The lanterns went out one by one along the wall of the courtyard.",
]


def test_flat_rhythm_flags_a_uniform_paragraph() -> None:
    finding = flat_rhythm(" ".join(FLAT))
    assert finding is not None and "Flat sentence rhythm" in finding


def test_flat_rhythm_accepts_varied_prose() -> None:
    assert flat_rhythm(VARIED) is None


def test_flat_rhythm_ignores_short_text() -> None:
    assert flat_rhythm("One two three. Four five six. Seven eight nine.") is None


def test_tell_hits_and_pivot() -> None:
    assert tell_hits("A testament to his will. It turns out nobody came.") == [
        "a testament to",
        "turns out",
    ]
    assert tell_hits("It was not just anger. Not only fear.") == ["not just / not only"]
    assert tell_hits("The rain fell. He waited.") == []


def test_tell_hits_cover_fiction_words() -> None:
    prose = "She moved with meticulous care through the intricate hall."
    assert tell_hits(prose) == ["meticulous", "intricate"]
    assert tell_hits("A symphony of steel. A labyrinth of corridors.") == [
        "a symphony of",
        "labyrinth of",
    ]


def test_sentence_openers_skips_separators() -> None:
    openers = sentence_openers("Slowly he turned. * * *\n\nQuietly she left.")
    assert openers == ["slowly", "quietly"]


CRUTCH = ["Slowly the door opened."] * 7 + [
    "Rain hit the window.",
    "He counted the guards twice.",
    "Cold air came up the stairwell.",
    "A lantern guttered and died.",
    "Boots sounded somewhere below.",
    "Lin Feng waited.",
    "Nobody called out.",
    "The gate stayed shut.",
    "Somewhere a dog barked.",
    "Steel rang against stone.",
    "Water dripped from the eaves.",
    "Then the bell rang.",
    "Mei said nothing at all.",
]


def test_dominant_opener_flags_the_swapped_in_crutch() -> None:
    finding = dominant_opener(" ".join(CRUTCH))
    assert finding is not None
    assert 'start with "slowly"' in finding


def test_dominant_opener_ignores_short_text_and_function_words() -> None:
    assert dominant_opener("Slowly the door opened. Slowly it shut.") is None
    for first in ("And", "But", "He", "The", "It"):
        prose = " ".join([f"{first} the rain fell on the roof of the old hall."] * 20)
        assert dominant_opener(prose) is None


def test_humanize_findings_ignores_a_pronoun_opener() -> None:
    prose = " ".join(["He looked at the door and then at the window."] * 20)
    assert not any("opener" in f for f in humanize_findings(prose))


def test_humanize_findings_combines_tells_and_rhythm() -> None:
    prose = "It was a testament to his will. " + VARIED
    findings = humanize_findings(prose)
    assert any("a testament to" in f for f in findings)
    assert not any("rhythm" in f for f in findings)


def test_humanize_findings_clean_prose_is_clean() -> None:
    assert humanize_findings(VARIED) == []


def test_humanize_findings_reports_a_repeated_opener() -> None:
    findings = humanize_findings(" ".join(CRUTCH))
    assert any("Repeated sentence opener" in f for f in findings)


def test_writer_system_carries_the_humanize_rules() -> None:
    rules = raw("humanize")
    system = render("writer_system", pov="third", tone="tense", humanize=rules)
    assert "VOICE AND HUMANITY RULES" in system
    assert "Never typos" in system


def test_humanize_prompt_covers_texture_and_over_correction() -> None:
    rules = raw("humanize")
    assert "Vary paragraph length" in rules
    assert "trade one crutch for another" in rules
    assert "over-correct" in rules
    assert "rhetorical question" in rules


def test_humanize_prompt_has_no_placeholders() -> None:
    assert PROMPT_VERSION == "2.3.0"
    assert "$" not in raw("humanize")
    assert "$" not in raw("humanize_summary")


def test_humanize_summary_prompt_covers_humanizer_rules() -> None:
    rules = raw("humanize_summary")
    assert "SUMMARY HUMANIZER RULES" in rules
    assert "em dashes" in rules
    assert "shallow" in rules
    assert "not X but Y" in rules


def test_tell_hits_catches_expanded_ai_tells() -> None:
    prose = "This was not merely a pivotal moment; it stands as a crucial showcase."
    hits = tell_hits(prose)
    assert "pivotal" in hits
    assert "crucial" in hits
    assert "showcase" in hits
    assert "stands as a" in hits
    assert "not just / not only" in hits


def test_summarize_chapter_and_arc_apply_humanizer_rules() -> None:
    fake = FakeLLM()
    ch = Chapter(1, "Opening", "Lin Feng walked into the courtyard.")
    summarize_chapter(fake, ch, humanize=True)
    summarize_arc(fake, 0, [ChapterSummary(1, "Opening", "Summary")], humanize=True)
    assert len(fake.prompts) == 2
    assert all("SUMMARY HUMANIZER RULES" in sys for _, sys, _ in fake.prompts)

    fake.prompts.clear()
    summarize_chapter(fake, ch, humanize=False)
    summarize_arc(fake, 0, [ChapterSummary(1, "Opening", "Summary")], humanize=False)
    assert len(fake.prompts) == 2
    assert not any("SUMMARY HUMANIZER RULES" in sys for _, sys, _ in fake.prompts)


def test_generate_sends_humanize_rules_to_the_writer(
    imported: tuple[Engine, FakeLLM, Book],
) -> None:
    engine, fake, _ = imported
    engine.generate(1)
    systems = [s for role, s, _ in fake.prompts if role == "writer"]
    assert systems and all("VOICE AND HUMANITY RULES" in s for s in systems)
    summary_systems = [
        s for role, s, u in fake.prompts if role == "analyst" and "Summarize Chapter" in u
    ]
    assert summary_systems and all("SUMMARY HUMANIZER RULES" in s for s in summary_systems)


def test_humanize_off_drops_the_rules(
    imported: tuple[Engine, FakeLLM, Book], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, fake, _ = imported
    fake.prompts.clear()
    engine.cfg.humanize = False
    engine.generate(1)
    assert not any("VOICE AND HUMANITY RULES" in s for _, s, _ in fake.prompts)
    assert not any("SUMMARY HUMANIZER RULES" in s for _, s, _ in fake.prompts)


def test_humanize_findings_reach_the_critic(
    imported: tuple[Engine, FakeLLM, Book], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, fake, _ = imported
    finding = 'Machine-sounding phrasing: "turns out".'
    monkeypatch.setattr("nextchap.pipeline.engine.humanize_findings", lambda prose: [finding])
    engine.generate(1)
    critic_prompts = [u for role, _, u in fake.prompts if role == "critic"]
    assert critic_prompts and all(finding in u for u in critic_prompts)


def test_scene_brief_converts_bullets_to_prose() -> None:
    from nextchap.pipeline.writer import scene_brief

    block = (
        "Scene 1: Rainy Courtyard\n"
        "Characters: Lin Feng, Elder Mo\n"
        "Purpose: Reveal the forged seal\n"
        "Target words: 500\n"
        "Beats:\n"
        "- Lin Feng confronts Elder Mo\n"
        "- The seal cracks in half\n"
    )
    brief = scene_brief(block)
    assert "Rainy Courtyard" in brief
    assert "Lin Feng, Elder Mo" in brief
    assert "What happens in order:" in brief
    assert "\n-" not in brief


def test_voice_exemplars_and_optional_voice_pass(
    imported: tuple[Engine, FakeLLM, Book],
) -> None:
    from nextchap.pipeline.writer import extract_voice_exemplars

    engine, fake, book = imported
    exemplars = extract_voice_exemplars(book.master().chapters, count=3)
    assert len(exemplars) == 3
    assert all(len(ex_u) > 0 and len(ex_a) > 50 for ex_u, ex_a in exemplars)

    fake.few_shots.clear()
    engine.cfg.voice_pass = True
    engine.generate(1)
    assert any(lbl.startswith("write:") and len(fs) == 3 for lbl, fs in fake.few_shots)
    assert len(fake.labels("voice:")) == 3
