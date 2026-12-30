"""
src/f1_prediction/data/manifest.py
==================================
Responsabilidade única: registrar de onde veio cada arquivo baixado.

``data/manifest.json`` tem uma linha por arquivo, com fonte, endereço, data e
impressão digital. A impressão digital ignora o fim de linha, que muda entre
Windows e Linux.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.f1_prediction.data.race_table import RAIZ

MANIFESTO = RAIZ / "data" / "manifest.json"


def impressao_digital(arquivo: Path) -> str:
    """SHA-256 do conteúdo, com fim de linha LF."""
    return hashlib.sha256(arquivo.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def ler_manifesto(manifesto: Path = MANIFESTO) -> dict[str, dict]:
    """Origem de cada arquivo. A chave é o caminho dentro de ``data/``."""
    return json.loads(manifesto.read_text(encoding="utf-8")) if manifesto.exists() else {}


def registrar_origem(origens: dict[Path, dict], manifesto: Path = MANIFESTO) -> None:
    """Grava ou troca a origem dos arquivos dados e mantém as outras linhas."""
    entradas = ler_manifesto(manifesto)
    for arquivo, origem in origens.items():
        caminho = arquivo.relative_to(manifesto.parent).as_posix()
        entradas[caminho] = origem | {"sha256": impressao_digital(arquivo)}
    linhas = [f"  {json.dumps(c, ensure_ascii=False)}: {json.dumps(entradas[c], ensure_ascii=False)}" for c in sorted(entradas)]
    manifesto.write_text("{\n" + ",\n".join(linhas) + "\n}\n", encoding="utf-8", newline="\n")
