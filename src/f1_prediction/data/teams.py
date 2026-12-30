"""
src/f1_prediction/data/teams.py
===============================
Responsabilidade única: dar a cada equipe um nome só em cada temporada.

As fontes juntam patrocinador e motor ao nome, e isso muda de um ano para outro:
"Haas Ferrari", "Haas F1 Team", "Racing Point BWT Mercedes".
"""

from __future__ import annotations

# Começo do nome nas fontes -> nome na tabela.
EQUIPES: dict[str, str] = {
    "Red Bull": "Red Bull", "Ferrari": "Ferrari", "Mercedes": "Mercedes", "McLaren": "McLaren",
    "Williams": "Williams", "Haas": "Haas", "Alfa Romeo": "Alfa Romeo", "Kick Sauber": "Kick Sauber",
    "Racing Point": "Racing Point", "Aston Martin": "Aston Martin", "Renault": "Renault", "Alpine": "Alpine",
    "Scuderia Toro Rosso": "Toro Rosso", "AlphaTauri": "AlphaTauri", "RB ": "RB", "Racing Bulls": "Racing Bulls",
}

# Equipes que mudaram de nome entre 2019 e 2025. As outras seis mantiveram o mesmo.
NOME_EM_2025: dict[str, str] = {
    "Toro Rosso": "Racing Bulls", "AlphaTauri": "Racing Bulls", "RB": "Racing Bulls",
    "Racing Point": "Aston Martin", "Renault": "Alpine", "Alfa Romeo": "Kick Sauber",
}


def nome_da_equipe(texto: str) -> str:
    """Nome curto da equipe naquele ano. Nome desconhecido interrompe a leitura."""
    for comeco, nome in EQUIPES.items():
        if texto.startswith(comeco):
            return nome
    raise ValueError(f"Equipe sem nome na tabela: {texto}")
