"""
@file tools/build_release.py
@brief Packaging of the prototype delivery.

Builds the ZIP from an allow list of application files, with a SHA-256
manifest. It never includes .env, results, tests or tools.

Usage:
    python tools/build_release.py
    python tools/build_release.py --output dist/CompAI_Prototipo1.zip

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
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]  ##< Project root folder.

## Single files at the project root that go into the ZIP.
APP_FILES = (
    ".env.example",
    "README.md",
    "requirements.txt",
    "requirements-voice.txt",
    "streamlit_app.py",
)
ASSET_PATTERNS = ("*.png", "*.css")  ##< File patterns taken from the assets folder.

## Folders whose .py files go into the ZIP.
APP_DIRECTORIES = (
    "conversation",
    "core",
    "distress",
    "llm",
    "safety",
    "techniques",
    "voice",
)


def allowed_files():
    """
    @brief List the files that go into the ZIP.

    @return The sorted list of file paths, without repeats.
    @throws FileNotFoundError If any required file is missing.
    """
    # Start with the single files at the root
    files = [ROOT / name for name in APP_FILES]

    # Add the Python files of each application folder
    for directory in APP_DIRECTORIES:
        folder = ROOT / directory
        files.extend(sorted(folder.glob("*.py")))

    # Add the data, the Streamlit config and the assets
    files.append(ROOT / "safety" / "support_bank.json")
    files.append(ROOT / ".streamlit" / "config.toml")
    for pattern in ASSET_PATTERNS:
        files.extend(sorted((ROOT / "assets").glob(pattern)))

    # Stop if any file is missing
    missing = [str(p.relative_to(ROOT)) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("Faltan archivos necesarios: " + ", ".join(missing))

    return sorted(set(files))


def current_commit():
    """
    @brief Get the current git commit.

    @return The short commit hash, or "unknown" if git is not available.
    """
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_archive(destination):
    """
    @brief Create the ZIP and its manifest.

    Creates the destination folder if needed.

    @param destination Path of the ZIP file to create.
    @return A tuple (ZIP path, number of files).
    """
    # Prepare the destination folder and the file list
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    files = allowed_files()

    # Manifest with the project info and one hash per file
    manifest = {
        "project": "CompAI",
        "edition": "prototype-v1",
        "git_commit": current_commit(),
        "files": {},
    }

    # Write each file into the ZIP and record its SHA-256
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            relative = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            archive.writestr(relative, data)
            manifest["files"][relative] = hashlib.sha256(data).hexdigest()

        # Add the manifest at the end
        archive.writestr("release_manifest.json",
                         json.dumps(manifest, indent=2, ensure_ascii=False))

    return destination, len(files)


def main():
    """
    @brief Read --output and build the package.
    """
    # Read the output path
    parser = argparse.ArgumentParser(description="Empaquetar prototipo de CompAI")
    parser.add_argument("--output", default="dist/CompAI_Prototipo1.zip")
    args = parser.parse_args()

    # Build the ZIP and print a summary
    output, count = build_archive(ROOT / args.output)
    print(f"Paquete creado: {output}")
    print(f"Archivos de aplicación: {count} + manifiesto")
    print("Excluidos: tests/, docs/, tools/, main.py, evaluate_scenarios.py, resultados/, .env")


if __name__ == "__main__":
    main()
