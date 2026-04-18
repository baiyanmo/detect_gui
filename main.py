# main.py
import sys
from PyQt5.QtWidgets import QApplication
from gui_main import detectReaderWindow
from app_controller import detectAppController
import sys, os
print('EXE:', sys.executable)
print('PATH[0]:', sys.path[0])
print('ENV PATH contains torch:', any('torch' in p.lower() for p in os.environ.get('PATH','').split(os.pathsep)))

if __name__ == "__main__":
    # 1. 创建PyQt应用实例
    app = QApplication(sys.argv)

    # 2. 创建界面窗口实例
    window = detectReaderWindow()

    # 3. 创建控制器实例（衔接界面与核心逻辑）
    controller = detectAppController(window)

    # 4. 显示窗口
    window.show()

    # 5. 运行应用主循环
    sys.exit(app.exec_())