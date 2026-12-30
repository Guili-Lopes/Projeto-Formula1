"""Coleta da OpenF1: conferências antes de gravar, registro da origem e anos reservados. Sem internet."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.f1_prediction.data import openf1
from src.f1_prediction.data.manifest import impressao_digital, ler_manifesto
from src.f1_prediction.data.race_table import ErroDeDados


def temporada(ano: int = 2024) -> dict[str, list[dict]]:
    """Um evento com classificação e corrida, dois pilotos e uma sessão cancelada."""
    sessao = lambda chave, nome, tipo, dia, cancelada=False: {
        "session_key": chave, "meeting_key": 10, "session_name": nome, "session_type": tipo,
        "date_start": f"{ano}-11-{dia}T15:00:00+00:00", "location": "São Paulo", "year": ano, "is_cancelled": cancelada,
    }
    linha = lambda chave, numero, **campos: {"session_key": chave, "meeting_key": 10, "driver_number": numero} | campos
    return {
        "meetings": [{"meeting_key": 10, "meeting_name": "São Paulo Grand Prix", "date_start": f"{ano}-11-01T00:00:00+00:00", "year": ano}],
        "sessions": [
            sessao(102, "Race", "Race", "03"),
            sessao(101, "Qualifying", "Qualifying", "02"),
            sessao(100, "Practice 3", "Practice", "01", cancelada=True),
        ],
        "drivers": [linha(s, n, name_acronym=sigla) for s in (102, 101) for n, sigla in ((1, "VER"), (4, "NOR"))],
        "session_result": [
            linha(102, 1, position=1, gap_to_leader=0), linha(102, 4, position=None, gap_to_leader="+1 LAP"),
            linha(101, 4, position=1, gap_to_leader=[0, 0.1, 0]), linha(101, 1, position=2, gap_to_leader=[0.2, 0, None]),
        ],
        "starting_grid": [linha(101, 4, position=1), linha(101, 1, position=2)],
        "race_control": [linha(102, None, message="SAFETY CAR DEPLOYED")],
    }


def baixar(pasta: Path, dados: dict[str, list[dict]], ano: int = 2024) -> list[str]:
    """Baixa de uma API falsa. Devolve os endereços pedidos."""
    pedidos = []

    def pedir(endereco: str) -> list[dict]:
        pedidos.append(endereco)
        return dados[endereco.removeprefix(openf1.API + "/").partition("?")[0]]

    openf1.baixar_ano(ano, pasta / "openf1", pasta / "manifest.json", pedir)
    return pedidos


def ler(pasta: Path, tipo: str, ano: int = 2024) -> list[dict]:
    with (pasta / "openf1" / str(ano) / f"{tipo}.csv").open(encoding="utf-8", newline="") as arquivo:
        return list(csv.DictReader(arquivo))


# -- arquivos gravados ------------------------------------------------------

def test_grava_um_arquivo_por_tipo_sem_mudar_os_valores(tmp_path):
    baixar(tmp_path, temporada())
    assert sorted(p.name for p in (tmp_path / "openf1" / "2024").iterdir()) == sorted(f"{t}.csv" for t in openf1.TIPOS)
    assert ler(tmp_path, "meetings")[0]["meeting_name"] == "São Paulo Grand Prix"
    # Agrupado por sessão, em ordem cronológica: a classificação vem antes da corrida.
    resultado = ler(tmp_path, "session_result")
    assert [(l["session_key"], l["driver_number"]) for l in resultado] == [("101", "4"), ("101", "1"), ("102", "1"), ("102", "4")]
    assert [l["position"] for l in resultado] == ["1", "2", "1", ""]
    assert [l["gap_to_leader"] for l in resultado] == ["[0, 0.1, 0]", "[0.2, 0, null]", "0", "+1 LAP"]


def test_registra_a_origem_e_mantem_as_outras_entradas(tmp_path):
    (tmp_path / "manifest.json").write_text('{"outra/pasta.csv": {"fonte": "Outra"}}', encoding="utf-8")
    baixar(tmp_path, temporada())
    manifesto = ler_manifesto(tmp_path / "manifest.json")
    assert manifesto["outra/pasta.csv"] == {"fonte": "Outra"}
    origem = manifesto["openf1/2024/drivers.csv"]
    assert origem["fonte"] == "OpenF1" and origem["linhas"] == 4
    assert origem["enderecos"] == [f"{openf1.API}/drivers?meeting_key>=10&meeting_key<=10"]
    assert origem["sha256"] == impressao_digital(tmp_path / "openf1" / "2024" / "drivers.csv")


def test_impressao_digital_ignora_o_fim_de_linha(tmp_path):
    (tmp_path / "linux.csv").write_bytes(b"a,b\n1,2\n")
    (tmp_path / "windows.csv").write_bytes(b"a,b\r\n1,2\r\n")
    assert impressao_digital(tmp_path / "linux.csv") == impressao_digital(tmp_path / "windows.csv")


# -- conferências -----------------------------------------------------------

@pytest.mark.parametrize("defeito, mensagem", [
    (lambda d: d["session_result"].__delitem__(slice(0, 2)), "sessões sem dados"),
    (lambda d: d["drivers"].append(d["drivers"][0]), "piloto repetido"),
    (lambda d: d["race_control"].append({"session_key": 999, "meeting_key": 10}), "não são do ano"),
    (lambda d: d["race_control"].append({"session_key": 102, "meeting_key": 99}), "não são do ano"),
    (lambda d: d["sessions"][0].update(year=2026), "outra temporada"),
])
def test_temporada_com_defeito_nao_e_gravada(tmp_path, defeito, mensagem):
    dados = temporada()
    defeito(dados)
    with pytest.raises(ErroDeDados, match=mensagem):
        baixar(tmp_path, dados)
    assert not list(tmp_path.iterdir())


def test_grid_que_a_api_nao_tem_fica_registrado(tmp_path):
    dados = temporada() | {"starting_grid": []}
    dados["starting_grid"] = [{"session_key": 102, "meeting_key": 10, "driver_number": 1, "position": 1}]
    baixar(tmp_path, dados)
    assert ler_manifesto(tmp_path / "manifest.json")["openf1/2024/starting_grid.csv"]["sem_dados"] == ["São Paulo, Qualifying"]


# -- anos -------------------------------------------------------------------

def test_2026_e_recusado_antes_de_qualquer_pedido(tmp_path):
    def nao_pode(endereco: str) -> list[dict]:
        raise AssertionError(f"Pediu {endereco}")

    # Falha de propósito quando 2026 for liberado no registro: aí o teste muda junto.
    with pytest.raises(PermissionError, match="2026"):
        openf1.baixar_ano(2026, tmp_path, tmp_path / "manifest.json", nao_pode)
    with pytest.raises(ValueError, match="começa em 2023"):
        openf1.baixar_ano(2022, tmp_path, tmp_path / "manifest.json", nao_pode)


def test_o_pedido_nao_inclui_evento_de_outra_temporada(tmp_path):
    assert openf1.blocos_seguidos([1208, 1140, 1141, 1207]) == [(1140, 1141), (1207, 1208)]
    dados = temporada()
    dados["meetings"].append(dados["meetings"][0] | {"meeting_key": 12})
    pedidos = [p for p in baixar_sem_conferir(tmp_path, dados) if "/drivers?" in p]
    assert pedidos == [f"{openf1.API}/drivers?meeting_key>={k}&meeting_key<={k}" for k in (10, 12)]


def baixar_sem_conferir(pasta: Path, dados: dict[str, list[dict]]) -> list[str]:
    """Cada intervalo devolve só as linhas do primeiro evento, para não repetir piloto."""
    pedidos = []

    def pedir(endereco: str) -> list[dict]:
        pedidos.append(endereco)
        return [] if ">=12" in endereco else dados[endereco.removeprefix(openf1.API + "/").partition("?")[0]]

    openf1.baixar_ano(2024, pasta / "openf1", pasta / "manifest.json", pedir)
    return pedidos


# -- pedidos ----------------------------------------------------------------

class Resposta:
    def __init__(self, status_code: int, corpo: list | None = None) -> None:
        self.status_code, self._corpo = status_code, corpo

    def json(self) -> list | None:
        return self._corpo


def respostas(monkeypatch, *status: int) -> list[int]:
    """Troca a internet por uma fila de respostas. Devolve a lista das que foram usadas."""
    fila, usadas = list(status), []
    monkeypatch.setattr(openf1.time, "sleep", lambda segundos: None)
    monkeypatch.setattr(openf1.requests, "get", lambda *a, **k: usadas.append(fila[0]) or Resposta(fila.pop(0), [{"ok": 1}]))
    return usadas


def test_insiste_quando_o_servidor_esta_ocupado(monkeypatch):
    usadas = respostas(monkeypatch, 429, 503, 200)
    assert openf1.pedir("endereco") == [{"ok": 1}]
    assert usadas == [429, 503, 200]


def test_para_com_erro_quando_a_api_nao_responde(monkeypatch):
    usadas = respostas(monkeypatch, *[500] * openf1.TENTATIVAS)
    with pytest.raises(ErroDeDados, match="HTTP 500"):
        openf1.pedir("endereco")
    assert len(usadas) == openf1.TENTATIVAS
    usadas = respostas(monkeypatch, 404, 200)
    with pytest.raises(ErroDeDados, match="HTTP 404"):
        openf1.pedir("endereco")
    assert usadas == [404]
