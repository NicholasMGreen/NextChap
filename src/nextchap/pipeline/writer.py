"""Scene-by-scene chapter writing with streaming previews and few-shot voice anchoring."""

from __future__ import annotations

import re
from collections.abc import Callable

from nextchap.ingest.master_book import Chapter
from nextchap.llm.base import LLM
from nextchap.pipeline.plan import PlanDoc
from nextchap.prompts import render
from nextchap.retrieval.context import fit_text

_LEADING_LABEL_RE = re.compile(
    r"^\s*(?:\*\*|#+\s*)?(?:scene\s+\d+|chapter\s+\d+)\b[^\n]*\n+", re.IGNORECASE
)
_PREAMBLE_RE = re.compile(
    r"^\s*(?:here(?:'s| is) (?:the|scene|chapter)[^\n]*|sure[,!][^\n]*)\n+", re.IGNORECASE
)
_TRAILER_RE = re.compile(
    r"\n+\s*(?:-{3,}|\*{3,}|\(?end of (?:scene|chapter)[^\n]*)\s*$", re.IGNORECASE
)
_SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")


def clean_prose(text: str) -> str:
    s = text.strip()
    for _ in range(2):
        s = _PREAMBLE_RE.sub("", s)
        s = _LEADING_LABEL_RE.sub("", s)
    s = _TRAILER_RE.sub("", s)
    lines = [ln for ln in s.splitlines() if not re.match(r"^\s*#{1,6}\s", ln)]
    return "\n".join(lines).strip()


def word_count(text: str) -> int:
    return len(text.split())


def scene_words(plan: PlanDoc, index: int, target_total: int) -> int:
    planned = plan.scene_words[index] if index < len(plan.scene_words) else None
    return planned or max(200, target_total // max(1, len(plan.scenes)))


def join_scenes(scenes: list[str], separator: str) -> str:
    sep = f"\n\n{separator}\n\n" if separator else "\n\n"
    return sep.join(s.strip() for s in scenes if s.strip())


def scene_brief(scene_block: str) -> str:
    """Turn a structured bullet scene plan into flowing plain-prose direction."""
    lines = [ln.strip() for ln in scene_block.splitlines() if ln.strip()]
    if not lines:
        return scene_block
    location = ""
    characters = ""
    purpose = ""
    beats: list[str] = []
    other: list[str] = []
    in_beats = False
    for i, ln in enumerate(lines):
        low = ln.lower()
        if i == 0 and low.startswith("scene"):
            _, _, rest = ln.partition(":")
            location = rest.strip()
        elif low.startswith("characters:"):
            characters = ln.partition(":")[2].strip()
        elif low.startswith("purpose:"):
            purpose = ln.partition(":")[2].strip()
        elif low.startswith("target words:"):
            continue
        elif low.startswith("beats:"):
            in_beats = True
        elif in_beats and ln.startswith(("-", "*")):
            beat = ln.lstrip("-* ").strip().rstrip(".")
            if beat:
                beats.append(beat)
        else:
            other.append(ln)
    parts: list[str] = []
    if location and characters:
        parts.append(f"Setting: {location}, with {characters}.")
    elif location:
        parts.append(f"Setting: {location}.")
    elif characters:
        parts.append(f"Characters present: {characters}.")
    if purpose:
        parts.append(purpose if purpose.endswith((".", "!", "?")) else f"{purpose}.")
    if beats:
        parts.append("What happens in order: " + ". ".join(beats) + ".")
    if other and not parts:
        return "\n".join(other)
    return " ".join(parts) if parts else scene_block


def _excerpt_windows(chapter: Chapter, target_words: int) -> list[tuple[int, str]]:
    """Slice a chapter into non-overlapping ~target_words paragraph windows."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", chapter.content) if p.strip()]
    windows: list[tuple[int, str]] = []
    buf: list[str] = []
    words = 0
    for p in paras:
        pw = word_count(p)
        if words >= target_words * 0.7 and words + pw > target_words * 1.35:
            windows.append((chapter.number, "\n\n".join(buf)))
            buf = [p]
            words = pw
        else:
            buf.append(p)
            words += pw
            if words >= target_words:
                windows.append((chapter.number, "\n\n".join(buf)))
                buf = []
                words = 0
    if buf and words >= max(60, target_words // 3):
        windows.append((chapter.number, "\n\n".join(buf)))
    return windows


def _dialogue_density(text: str) -> float:
    quotes = text.count('"') + text.count("“") + text.count("”")
    return quotes / max(1, word_count(text))


def _avg_sentence_len(text: str) -> float:
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    if not sents:
        return 999.0
    return sum(word_count(s) for s in sents) / len(sents)


def extract_voice_exemplars(
    chapters: list[Chapter], *, count: int = 3, target_words: int = 240
) -> list[tuple[str, str]]:
    """Pick varied verbatim excerpts from the book for multi-turn assistant voice anchoring."""
    if count <= 0 or not chapters:
        return []
    # Sample from up to the 12 most recent chapters so extraction stays fast on huge books.
    pool = chapters[-12:]
    candidates: list[tuple[int, str]] = []
    for ch in pool:
        candidates.extend(_excerpt_windows(ch, target_words))
    if not candidates:
        return []

    chosen: list[tuple[int, str]] = []
    used_idx: set[int] = set()
    used_chapters: set[int] = set()

    def pick(key_fn: Callable[[tuple[int, str]], float], *, reverse: bool = True) -> None:
        if len(chosen) >= count:
            return
        remaining = [i for i in range(len(candidates)) if i not in used_idx]
        if not remaining:
            return
        # Prefer a chapter we haven't sampled yet for broader voice coverage.
        fresh = [i for i in remaining if candidates[i][0] not in used_chapters]
        ranked = sorted(fresh or remaining, key=lambda i: key_fn(candidates[i]), reverse=reverse)
        best = ranked[0]
        used_idx.add(best)
        used_chapters.add(candidates[best][0])
        chosen.append(candidates[best])

    # 1. Dialogue-heavy excerpt; 2. Punchy short-sentence excerpt; 3. Narrative excerpt.
    pick(lambda item: _dialogue_density(item[1]), reverse=True)
    pick(lambda item: _avg_sentence_len(item[1]), reverse=False)
    while len(chosen) < count and len(used_idx) < len(candidates):
        pick(lambda item: -abs(word_count(item[1]) - target_words), reverse=True)

    return [
        (f"Write a short passage in this book's exact voice (reference from Chapter {num}).", text)
        for num, text in chosen
    ]


def write_scene(
    llm: LLM,
    *,
    chapter: int,
    plan: PlanDoc,
    index: int,
    system: str,
    prefix: str,
    rag: str,
    so_far: str,
    so_far_tokens: int,
    target_total: int,
    last_hook: str,
    few_shot: list[tuple[str, str]] | None = None,
    on_preview: Callable[[str], None] | None = None,
) -> str:
    n = len(plan.scenes)
    if index == 0:
        position = (
            f"Open in-scene, continuing directly from the last chapter's hook: "
            f"{last_hook or '(see direction)'}"
        )
    elif index == n - 1:
        position = f"This is the final scene: end the chapter on this hook: {plan.ending_hook or '(see direction)'}"
    else:
        position = "Continue the chapter; do not wrap it up yet."
    user = render(
        "writer_scene",
        chapter=chapter,
        title=plan.title,
        scene_number=index + 1,
        scene_count=n,
        scene_words=scene_words(plan, index, target_total),
        position=position,
        scene=scene_brief(plan.scenes[index]),
        rag=rag or "(none)",
        so_far=fit_text(so_far, so_far_tokens, keep="tail")
        if so_far
        else "(opening of the chapter)",
    )
    comp = llm.text(
        "writer",
        system,
        user,
        prefix=prefix,
        few_shot=few_shot,
        label=f"write:ch{chapter}:s{index + 1}",
        on_delta=on_preview,
    )
    return clean_prose(comp.text)


def extend_chapter(
    llm: LLM,
    *,
    chapter: int,
    plan: PlanDoc,
    system: str,
    prefix: str,
    prose: str,
    min_words: int,
    few_shot: list[tuple[str, str]] | None = None,
    on_preview: Callable[[str], None] | None = None,
) -> str:
    user = render(
        "writer_extend",
        chapter=chapter,
        title=plan.title,
        words=word_count(prose),
        min_words=min_words,
        ending_hook=plan.ending_hook or "(see plan)",
        tail=fit_text(prose, 1500, keep="tail"),
    )
    comp = llm.text(
        "writer",
        system,
        user,
        prefix=prefix,
        few_shot=few_shot,
        label=f"extend:ch{chapter}",
        on_delta=on_preview,
    )
    return clean_prose(comp.text)


def rewrite_scene(
    llm: LLM,
    *,
    chapter: int,
    plan: PlanDoc,
    index: int,
    scenes: list[str],
    issues: list[str],
    system: str,
    prefix: str,
    target_total: int,
    few_shot: list[tuple[str, str]] | None = None,
) -> str:
    user = render(
        "rewrite_scene",
        chapter=chapter,
        title=plan.title,
        scene_number=index + 1,
        issues="\n".join(f"- {i}" for i in issues),
        scene=scene_brief(plan.scenes[min(index, len(plan.scenes) - 1)]),
        scene_words=scene_words(plan, index, target_total),
        before=fit_text(scenes[index - 1], 800, keep="tail") if index > 0 else "(chapter start)",
        current=scenes[index],
        after=fit_text(scenes[index + 1], 800, keep="head")
        if index + 1 < len(scenes)
        else "(chapter end)",
    )
    comp = llm.text(
        "writer",
        system,
        user,
        prefix=prefix,
        few_shot=few_shot,
        label=f"rewrite:ch{chapter}:s{index + 1}",
    )
    return clean_prose(comp.text)


def voice_transfer_scene(
    llm: LLM,
    *,
    chapter: int,
    plan: PlanDoc,
    index: int,
    scenes: list[str],
    system: str,
    prefix: str,
    target_total: int,
    few_shot: list[tuple[str, str]] | None = None,
) -> str:
    """Optional voice-only rewrite pass anchored on the book's verbatim exemplars."""
    user = render(
        "voice_pass",
        chapter=chapter,
        title=plan.title,
        scene_words=scene_words(plan, index, target_total),
        before=fit_text(scenes[index - 1], 600, keep="tail") if index > 0 else "(chapter start)",
        current=scenes[index],
    )
    comp = llm.text(
        "writer",
        system,
        user,
        prefix=prefix,
        few_shot=few_shot,
        label=f"voice:ch{chapter}:s{index + 1}",
    )
    return clean_prose(comp.text)
