"""Instrument definitions and helpers for the Signal Bot."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Sequence

SUPPORTED_QUOTES: Sequence[str] = ("USDT", "USDC", "USD")


@dataclass(frozen=True)
class Instrument:
    """Represents a tradable instrument supported by the analysis pipeline."""

    pair: str
    symbol: str
    display_name: str
    quote: str = "USDT"
    aliases: tuple[str, ...] = ()

    def with_quote(self, quote: str) -> "Instrument":
        return Instrument(
            pair=f"{self.symbol}{quote}",
            symbol=self.symbol,
            display_name=self.display_name,
            quote=quote,
            aliases=self.aliases,
        )


_FALLBACK_INSTRUMENTS: Sequence[Instrument] = (
    Instrument("XRPUSDT", "XRP", "XRP", aliases=("RIPPLE",)),
    Instrument("BTCUSDT", "BTC", "BTC", aliases=("BITCOIN",)),
    Instrument("ETHUSDT", "ETH", "ETH", aliases=("ETHEREUM", "ETHER")),
    Instrument("SOLUSDT", "SOL", "SOL", aliases=("SOLANA",)),
)
_DEFAULT_SYMBOLS = ("XRP", "BTC", "ETH", "SOL")


def _catalog_path() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "exchange_pairs.json"


def _load_catalog() -> List[Instrument]:
    try:
        payload = json.loads(_catalog_path().read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return list(_FALLBACK_INSTRUMENTS)
    instruments: List[Instrument] = []
    for item in payload if isinstance(payload, list) else []:
        if not isinstance(item, dict):
            continue
        pair = str(item.get("pair") or "").upper()
        symbol = str(item.get("symbol") or "").upper()
        name = str(item.get("name") or symbol)
        if not pair or not symbol:
            continue
        quote = pair[len(symbol) :] if pair.startswith(symbol) else "USDT"
        if quote not in SUPPORTED_QUOTES:
            continue
        aliases = tuple(
            str(alias).upper() for alias in item.get("aliases", []) if str(alias).strip()
        )
        instruments.append(
            Instrument(
                pair=pair,
                symbol=symbol,
                display_name=name,
                quote=quote,
                aliases=aliases,
            )
        )
    return instruments or list(_FALLBACK_INSTRUMENTS)


@lru_cache(maxsize=1)
def get_supported_instruments() -> List[Instrument]:
    """Return the list of base instruments supported by the analysis pipeline."""

    return _load_catalog()


@lru_cache(maxsize=1)
def get_default_pairs() -> List[str]:
    """Return the canonical default instrument pairs for broadcasts."""

    by_symbol = {inst.symbol: inst.pair for inst in get_supported_instruments()}
    return [by_symbol[symbol] for symbol in _DEFAULT_SYMBOLS if symbol in by_symbol]


def _build_alias_index() -> dict[str, Instrument]:
    mapping: dict[str, Instrument] = {}
    for inst in get_supported_instruments():
        mapping[inst.symbol.upper()] = inst
        mapping[inst.display_name.upper()] = inst
        for alias in inst.aliases:
            mapping[alias.upper()] = inst
    return mapping


@lru_cache(maxsize=1)
def _alias_index() -> dict[str, Instrument]:
    return _build_alias_index()


def list_alias_tokens() -> List[str]:
    return list(_alias_index().keys())


def get_instrument_by_symbol(symbol: str) -> Instrument | None:
    return _alias_index().get(symbol.upper())


def get_instrument_by_pair(pair: str) -> Instrument | None:
    pair_up = pair.upper()
    base_index = {inst.symbol.upper(): inst for inst in get_supported_instruments()}
    direct = next(
        (inst for inst in get_supported_instruments() if inst.pair.upper() == pair_up), None
    )
    if direct:
        return direct

    for symbol, inst in base_index.items():
        if not pair_up.startswith(symbol):
            continue
        quote = pair_up[len(symbol) :]
        if not quote:
            return inst
        if quote not in SUPPORTED_QUOTES:
            continue
        return inst.with_quote(quote)

    for quote in sorted(SUPPORTED_QUOTES, key=len, reverse=True):
        if not pair_up.endswith(quote):
            continue
        symbol = pair_up[: -len(quote)]
        if 2 <= len(symbol) <= 15 and symbol.isalnum():
            return Instrument(
                pair=pair_up,
                symbol=symbol,
                display_name=symbol,
                quote=quote,
            )
    return None


def iter_supported_pairs() -> Iterable[str]:
    for inst in get_supported_instruments():
        yield inst.pair
