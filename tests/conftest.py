"""Regras comuns a todos os testes."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))


@pytest.fixture(autouse=True)
def _sem_rede(monkeypatch):
    """Nenhum teste chama a API da OpenF1."""
    monkeypatch.setenv("OPENF1_OFFLINE", "1")
