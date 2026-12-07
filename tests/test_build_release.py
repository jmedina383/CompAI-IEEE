"""
    Este archivo implementa las pruebas del ZIP de entrega: solo archivos de la aplicación
    y un manifiesto SHA-256 válido.

    @authors
    Alvin Rivera Fantauzzi
    ID: S01539354
    Danyael Quiñones Díaz
    ID: S01405974
    Jovan Medina Canals
    ID: S01536054
    Yean G. Bobet Torres
    ID: S01539279
"""
import hashlib
import json
import zipfile
from tools.build_release import build_archive


def test_release_contains_only_app_files_and_valid_manifest(tmp_path):
    path, count = build_archive(tmp_path / "compai.zip")
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        assert "streamlit_app.py" in names
        assert "core/engine.py" in names
        assert "safety/support_bank.json" in names
        assert "requirements.txt" in names
        assert {"voice/stt.py", "voice/tts.py", "requirements-voice.txt"} <= names
        assert not any(p.startswith("models/") for p in names)
        assert {"assets/compai_mark.png", "assets/style.css", ".streamlit/config.toml"} <= names
        assert "release_manifest.json" in names
        assert count == len(names) - 1
        assert not any(p.startswith(("tests/", "docs/", "tools/", "resultados/"))
                       for p in names)
        assert "main.py" not in names
        assert "evaluate_scenarios.py" not in names
        assert ".env" not in names
        manifest = json.loads(archive.read("release_manifest.json"))
        assert set(manifest["files"]) == names - {"release_manifest.json"}
        for name, digest in manifest["files"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
