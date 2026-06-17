# main.py
import sys
import os
import platform
from datetime import datetime
from pathlib import Path
from PyQt5.QtWidgets import QApplication
from gui_main import ExcelReaderWindow
from app_controller import ExcelAppController

# Write startup environment info so we can diagnose which Python/ENV launches the GUI
try:
    log_dir = Path(__file__).resolve().parent / 'tools'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / 'gui_startup.log'
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"\n--- {datetime.now().isoformat()} GUI START ---\n")
        f.write(f"python: {sys.executable}\n")
        f.write(f"platform: {platform.platform()}\n")
        f.write(f"cwd: {os.getcwd()}\n")
        f.write('sys.path:\n')
        for p in sys.path:
            f.write(f"  {p}\n")
        f.write('PATH env start\n')
        f.write(os.environ.get('PATH', '') + '\n')
        f.write('PATH env end\n')
except Exception:
    pass

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ExcelReaderWindow()
    controller = ExcelAppController(window)
    window.show()
    sys.exit(app.exec_())