"""Packaged NovaCloud demo corpus and idempotent RLS seeder."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from scoperag.demo.seed import DemoSeedSummary, load_demo_corpus, seed_demo_corpus

__all__ = ["DemoSeedSummary", "load_demo_corpus", "seed_demo_corpus"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from scoperag.demo import seed

        return getattr(seed, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
