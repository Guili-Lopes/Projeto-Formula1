"""Camada OpenF1: nomes de corrida, cliente sem rede, sincronização e leitura por ano."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.f1_prediction.data.openf1 import cache, client, feature_builder, sync
from src.f1_prediction.data.openf1.race_mapping import canonical_race_key

SIGLAS = ["VER", "PER", "HAM", "RUS", "LEC", "SAI"]


def make_openf1_flat_cache(raw_dir: Path, *, year: int = 3050) -> dict:
    """
    Cache plano mínimo da OpenF1 (formato antigo) com um meeting e uma
    corrida, para exercitar o sincronizador em modo --from-local-cache.
    Inclui gap_to_leader com tipos mistos (float e '+1 LAP') de propósito.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    meeting_key, session_key = 9001, 9101
    n_drivers = len(SIGLAS)

    (raw_dir / f"meetings_{year}.csv").write_text(
        "meeting_key,meeting_name,circuit_short_name,location,year\n"
        f"{meeting_key},Testville Grand Prix,Testville,Testville,{year}\n",
        encoding="utf-8",
    )
    (raw_dir / f"sessions_meeting_{meeting_key}.csv").write_text(
        "session_key,meeting_key,session_name,date_start,year\n"
        f"{session_key},{meeting_key},Race,{year}-03-01T15:00:00+00:00,{year}\n",
        encoding="utf-8",
    )
    drv_lines = ["driver_number,name_acronym,full_name,team_name,"
                 "session_key,meeting_key"]
    for i, ab in enumerate(SIGLAS, start=1):
        drv_lines.append(f"{i},{ab},Piloto {ab},Equipe {ab},"
                         f"{session_key},{meeting_key}")
    (raw_dir / f"drivers_session_{session_key}.csv").write_text(
        "\n".join(drv_lines) + "\n", encoding="utf-8")

    res_lines = ["position,driver_number,number_of_laps,points,dnf,dns,dsq,"
                 "gap_to_leader,session_key,meeting_key"]
    n_classified = n_drivers - 2
    for pos in range(1, n_classified + 1):
        gap = "0.0" if pos == 1 else (f"{pos * 3.5}" if pos < n_classified
                                      else "+1 LAP")
        res_lines.append(f"{pos},{pos},50,{10 - pos},False,False,False,"
                         f"{gap},{session_key},{meeting_key}")
    # dois não classificados: um DNF (mais voltas) e um DNS
    res_lines.append(f",{n_classified + 1},31,0,True,False,False,,"
                     f"{session_key},{meeting_key}")
    res_lines.append(f",{n_classified + 2},0,0,False,True,False,,"
                     f"{session_key},{meeting_key}")
    (raw_dir / f"session_result_{session_key}.csv").write_text(
        "\n".join(res_lines) + "\n", encoding="utf-8")

    grid_lines = ["position,driver_number,session_key,meeting_key"]
    for pos, i in enumerate(range(1, n_drivers + 1), start=1):
        grid_lines.append(f"{pos},{i},{session_key},{meeting_key}")
    (raw_dir / f"starting_grid_{session_key}.csv").write_text(
        "\n".join(grid_lines) + "\n", encoding="utf-8")

    (raw_dir / f"race_control_{session_key}.csv").write_text(
        "category,flag,message,session_key,meeting_key\n"
        f"SafetyCar,,SAFETY CAR DEPLOYED,{session_key},{meeting_key}\n"
        f"Flag,YELLOW,YELLOW IN SECTOR 2,{session_key},{meeting_key}\n"
        f"Flag,CLEAR,SAFETY CAR IN THIS LAP,{session_key},{meeting_key}\n",
        encoding="utf-8",
    )

    return {
        "year": year,
        "meeting_key": meeting_key,
        "session_key": session_key,
        "n_classified": n_classified,
    }


def _patched_sync_dirs(monkeypatch, tmp_path):
    raw = tmp_path / "openf1" / "raw"
    processed = tmp_path / "openf1" / "processed"
    manifests = tmp_path / "openf1" / "manifests"
    monkeypatch.setattr(sync, "RAW_DIR", raw)
    monkeypatch.setattr(sync, "PROCESSED_DIR", processed)
    monkeypatch.setattr(sync, "MANIFESTS_DIR", manifests)
    return raw, processed, manifests


def test_canonical_race_key_unifies_aliases():
    assert canonical_race_key("Bahrain") == canonical_race_key("Sakhir")
    assert canonical_race_key("Great Britain") == canonical_race_key("Silverstone")
    assert canonical_race_key("  MONACO ") == canonical_race_key("Monaco")


def test_client_blocks_network_when_offline(monkeypatch):
    monkeypatch.setenv("OPENF1_OFFLINE", "1")
    df = client.fetch_meetings(2099)
    assert df.empty
    assert df.attrs.get("openf1_offline_blocked") is True


def test_sync_from_local_cache_builds_processed_and_manifest(
        monkeypatch, tmp_path):
    raw, processed, manifests = _patched_sync_dirs(monkeypatch, tmp_path)
    info = make_openf1_flat_cache(raw)
    year = info["year"]

    manifest = sync.sync_year(year, profile="core", from_local_cache=True)

    # layout novo por ano criado a partir do cache plano
    assert (raw / str(year) / "meetings" / f"meetings_{year}.csv").exists()
    assert (raw / str(year) / "session_result" /
            f"session_result_{info['session_key']}.csv").exists()

    # tabela processada com siglas, status e tipos mistos tratados
    rr = pd.read_parquet(
        processed / "race_results" / f"race_results_{year}.parquet")
    assert rr["session_key"].nunique() == 1
    assert set(rr["driver"]) == set(SIGLAS)
    assert rr["classified"].sum() == info["n_classified"]
    assert rr["dnf"].sum() == 1 and rr["dns"].sum() == 1
    assert (rr["team_name"] != "").all()

    # resumo de race control com a semântica de contagem do projeto
    rc = pd.read_parquet(
        processed / "race_control_summary" /
        f"race_control_summary_{year}.parquet")
    row = rc.iloc[0]
    assert row["sc_count"] == 1        # 'IN THIS LAP' não conta como deploy
    assert row["yellow_flag_count"] == 1
    assert row["vsc_count"] == 0

    # manifest com campos do plano
    saved = json.loads(
        (manifests / f"sync_{year}.json").read_text(encoding="utf-8"))
    for key in ("year", "mode", "profile", "records_by_endpoint",
                "races_found", "races_with_results", "files_created",
                "empty_responses", "errors", "status", "processed_tables"):
        assert key in saved
    assert saved["mode"] == "from_local_cache"
    assert saved["races_found"] == 1
    assert saved["races_with_results"] == 1
    assert manifest["races_with_results"] == 1


def test_context_reads_the_year_folders_without_network(monkeypatch, tmp_path):
    """Sem os arquivos soltos, o contexto sai das pastas por ano, e não da API."""
    raw, processed, _ = _patched_sync_dirs(monkeypatch, tmp_path)
    info = make_openf1_flat_cache(raw)
    year = info["year"]
    sync.sync_year(year, profile="core", from_local_cache=True)
    for loose in raw.glob("*.csv"):
        loose.unlink()

    monkeypatch.setattr(cache, "_CACHE_DIR", raw)
    monkeypatch.setattr(feature_builder, "_PROCESSED_DIR", processed)
    assert len(cache.get_drivers(info["session_key"])) == len(SIGLAS)

    contexto = feature_builder.build_race_context([year])
    assert len(contexto) == 1
    corrida = contexto.iloc[0]
    assert corrida["session_key"] == info["session_key"]
    assert corrida["sc_count"] == 1
    assert corrida["dnf_driver_count"] == len(SIGLAS)
    assert [corrida[f"dnf_{sigla}"] for sigla in SIGLAS] == [0, 0, 0, 0, 1, 1]


def test_sync_profiles_are_consistent():
    assert set(sync.PROFILES["core"]) <= set(sync.PROFILES["full"])
    for endpoint in sync.PROFILES["full"]:
        assert endpoint in sync._SESSION_FETCHERS
