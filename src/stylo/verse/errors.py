"""Исключения подсистемы проверки стихотворной формы."""
from __future__ import annotations


class VerseContractError(ValueError):
    """Нарушение контракта входного файла, каталога панели или параметров проверки."""


class VerseScreenError(RuntimeError):
    """Отказ CLI по политике --fail-on или --fail-on-abstain."""
