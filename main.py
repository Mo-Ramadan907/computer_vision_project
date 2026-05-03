import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

from main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Traffic Sign Analyzer")
    app.setOrganizationName("TrafficAI")

    app.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    font = QFont("Segoe UI", 10)
    app.setFont(font)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
