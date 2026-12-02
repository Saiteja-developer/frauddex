"""Run once from the project folder:   python make_ui_folders.py
Creates the folders for the web app (front-end) and the empty __init__.py files Python needs."""
from pathlib import Path

FOLDERS = ["src/services", "ui/pages", ".streamlit"]
PACKAGES = ["src/services", "ui"]

for f in FOLDERS:
    Path(f).mkdir(parents=True, exist_ok=True)
for p in PACKAGES:
    (Path(p) / "__init__.py").touch()

print("Folders created:")
for f in FOLDERS:
    print("  ", f)
print("Now copy the files one by one into the places shown in the chat.")