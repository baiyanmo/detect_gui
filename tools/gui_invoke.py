from PyQt5.QtWidgets import QApplication
from pathlib import Path
import sys

# ensure project root is on sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from gui_main import ExcelReaderWindow
from app_controller import ExcelAppController

# This script creates a QApplication and calls the controller.handle_image
# to reproduce the GUI pipeline behavior and capture logs written by the controller.

def main():
    app = QApplication(sys.argv)
    window = ExcelReaderWindow()
    controller = ExcelAppController(window)

    test_image = Path(__file__).resolve().parent.parent / 'licence_plate' / 'crops_data' / 'train' / '6f9a3ddf461842d5b75264cd8b05fa16_jpg.rf.e3fcb7ab3962637ed3f4f522ac371702_plate1.jpg'
    if not test_image.exists():
        print('Test image not found:', test_image)
        return

    # Call the same handler the GUI uses
    controller.handle_image(str(test_image))

    # quit app
    app.quit()

if __name__ == '__main__':
    main()
