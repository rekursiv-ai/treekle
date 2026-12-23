"""Read what a person typed, such as a command-line override.

``parse(text, T)`` is lenient about syntax and strict about type: it accepts
JSON, falls back to the bare word, and lets ``T`` decide, so
``parse("123", str)`` is ``"123"``. The result then passes through
``from_plain``, so text that does not fit ``T`` raises :class:`ReadError`, never
a default.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from datetime import datetime
from pathlib import PurePath
from typing import TYPE_CHECKING, cast, overload
from uuid import UUID

import json
import math

from treekle.deserialize import from_plain
from treekle.types import ReadError


if TYPE_CHECKING:
    from treekle.types import MutablePlainTree


__all__ = ["parse"]


@overload
def parse[T](text: str, target: type[T], *, allow_imports: bool = False) -> T: ...


@overload
def parse(text: str, target: object, *, allow_imports: bool = False) -> object: ...


def parse(text: str, target: object, *, allow_imports: bool = False) -> object:
    """Read typed ``text`` as ``target``, accepting JSON or the bare word.

    Args:
      text: What a person typed, e.g. ``3e-4``, ``run_a``, or ``[1, 2]``.
      target: The type to produce.
      allow_imports: Whether a tag in ``text`` may import the class it names, as
        :func:`~treekle.deserialize.from_plain` reads it; then a bare word
        that reads no other way, such as ``pkg.mod.Model``, is that class built
        with its defaults.

    Returns:
      value: ``text`` as a ``target``.

    Raises:
      ReadError: ``text`` does not read as ``target``.

    """
    plain = _text_to_plain(text, target)
    try:
        return from_plain(plain, target, allow_imports=allow_imports)
    except ReadError as error:
        # JSON text falls back to the bare word, and a bare word to the class it
        # names; when the fallback fails too, the first reading's error says more
        # about what the person meant.
        with suppress(ReadError):
            if plain != text:
                return from_plain(text, target)
            if allow_imports:
                built = from_plain({"py/object": text}, target, allow_imports=True)
                # A mapping ``target`` reads the tag as a key, so it names no class.
                if not isinstance(built, Mapping):
                    return built
        raise error from None


def _text_to_plain(text: str, target: object) -> MutablePlainTree:
    """Turn ``text`` into a plain tree the way ``target`` reads it."""
    if _is_verbatim(target):
        loaded = _loads_or_word(text)
        # Only a quoted string unwraps: ``"5"`` read as a UUID is the text ``5``,
        # so a failure names the text the person typed.
        return loaded if isinstance(loaded, str) else text
    return _typed_text(text)


def _typed_text(text: str) -> MutablePlainTree:
    """Turn ``text`` into the JSON value it spells, or the bare word."""
    number = _non_finite(text)
    if number is not None:
        return number
    loaded = _loads_or_word(text)
    # Quoting is syntax: ``count="7"`` reads the quoted text as typed.
    if isinstance(loaded, str) and loaded != text:
        return _typed_text(loaded)
    return loaded


def _is_verbatim(target: object) -> bool:
    """Return whether ``target`` reads the raw text, e.g. str, Path, or UUID."""
    return isinstance(target, type) and issubclass(
        target,
        (str, PurePath, UUID, datetime),
    )


def _loads_or_word(text: str) -> MutablePlainTree:
    """Return ``text`` as JSON, or the bare word when it is not JSON."""
    try:
        return cast("MutablePlainTree", json.loads(text))
    except json.JSONDecodeError:
        return text


def _non_finite(text: str) -> float | None:
    """Return the float ``inf``, ``-inf``, or ``nan`` spells, else ``None``."""
    try:
        number = float(text.strip())
    except ValueError:
        return None
    return None if math.isfinite(number) else number
