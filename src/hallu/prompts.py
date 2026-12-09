"""Prompt templates. The exact strings are part of the experimental setup - do not edit them
after results are produced; add a new name instead."""
from __future__ import annotations

SUFFIX = " Please answer yes or no."

PROMPTS = {
    "plain": "{question}" + SUFFIX,
    "conservative": (
        "Answer \"Yes\" only if you can clearly see the object in the image. "
        "If you are not sure, answer \"No\".\n{question}" + SUFFIX
    ),
    # two_stage: the model's own short caption is placed in the dialogue before the question.
    "two_stage": "{question}" + SUFFIX,
}
CAPTION_PROMPT = "Describe this image briefly in one or two sentences."


def caption_messages() -> list[dict]:
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": CAPTION_PROMPT}]}]


def question_messages(question: str, prompt: str = "plain", caption: str | None = None) -> list[dict]:
    """Chat messages with one image placeholder; the PIL image is passed to the processor separately."""
    if prompt not in PROMPTS:
        raise ValueError(f"unknown prompt {prompt!r}; choose from {list(PROMPTS)}")
    text = PROMPTS[prompt].format(question=question.strip())
    if prompt == "two_stage":
        if caption is None:
            raise ValueError("two_stage needs a caption")
        return caption_messages() + [
            {"role": "assistant", "content": [{"type": "text", "text": caption.strip()}]},
            {"role": "user", "content": [{"type": "text", "text": text}]},
        ]
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
