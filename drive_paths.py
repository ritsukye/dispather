"""Find (and create if needed) the Dispather data folder in Google Drive."""
import os
import unicodedata

MOUNT = "/content/drive"


def _norm(name):
    # Treat en/em dashes like hyphens and ignore case/extra spaces when matching folder names.
    name = unicodedata.normalize("NFC", name).replace("–", "-").replace("—", "-")
    return " ".join(name.lower().split())


def _find_child(parent, wanted):
    """Exact folder name if present, else one whose name matches ignoring dash style/case."""
    if os.path.isdir(os.path.join(parent, wanted)):
        return wanted
    matches = [d for d in os.listdir(parent)
               if os.path.isdir(os.path.join(parent, d)) and _norm(d) == _norm(wanted)]
    return matches[0] if len(matches) == 1 else None


def resolve_drive_dir(drive_root, project_folder, data_subdir="data"):
    """Return <MyDrive>/<project_folder>/<data_subdir>, creating only the last parts.

    project_folder is relative to MyDrive, e.g. "Fall 2026 Quarter/CSEN240 – Machine Learning/dispather".
    Folders you already have (the quarter and course folders) must exist, so a
    typo never silently creates a duplicate folder tree. The final "dispather"
    folder and the data subfolder are created if missing.
    """
    parts = [p for p in project_folder.replace("\\", "/").split("/") if p]
    path = drive_root
    for i, part in enumerate(parts):
        found = _find_child(path, part)
        if found is None:
            if i < len(parts) - 1:
                here = sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)))
                raise FileNotFoundError(
                    f"Couldn't find the folder {part!r} inside {path!r}.\n"
                    f"Folders there: {here}\n"
                    "Fix drive.project_folder in config.yaml to match your Drive exactly.")
            found = part
        path = os.path.join(path, found)
    path = os.path.join(path, data_subdir)
    os.makedirs(path, exist_ok=True)
    return path
