import sys
import os
import numpy as np
import pydicom

from pydicom.uid import generate_uid

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QPushButton,
    QFileDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QRadioButton,
    QSlider,
)

from PySide6.QtCore import Qt

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure


# ============================================================
# CANVAS
# ============================================================

class DicomCanvas(FigureCanvasQTAgg):

    def __init__(self):

        self.figure = Figure()

        super().__init__(self.figure)

        self.ax = self.figure.add_subplot(111)

        self.image = None

        self.window_width = None
        self.window_level = None

        self.dragging = False

        self.last_x = None
        self.last_y = None

        self.status_callback = None

        self.mpl_connect(
            "motion_notify_event",
            self.mouse_move
        )

        self.mpl_connect(
            "button_press_event",
            self.mouse_press
        )

        self.mpl_connect(
            "button_release_event",
            self.mouse_release
        )

    # --------------------------------------------------------

    def display_image(self, image):

        self.image = image

        if self.window_width is None:

            self.window_width = (
                np.max(image) - np.min(image)
            )

            if self.window_width < 1:
                self.window_width = 1

        if self.window_level is None:

            self.window_level = np.mean(image)

        low = self.window_level - self.window_width / 2
        high = self.window_level + self.window_width / 2

        self.ax.clear()

        self.ax.imshow(
            image,
            cmap="gray",
            vmin=low,
            vmax=high
        )

        self.ax.set_axis_off()

        self.draw()

    # --------------------------------------------------------

    def mouse_press(self, event):

        if event.button == 3:

            self.dragging = True

            self.last_x = event.x
            self.last_y = event.y

    # --------------------------------------------------------

    def mouse_release(self, event):

        self.dragging = False

    # --------------------------------------------------------

    def mouse_move(self, event):

        if self.image is None:
            return

        if event.xdata is not None and event.ydata is not None:

            x = int(event.xdata)
            y = int(event.ydata)

            if (
                x >= 0
                and y >= 0
                and x < self.image.shape[1]
                and y < self.image.shape[0]
            ):

                value = self.image[y, x]

                if self.status_callback:

                    self.status_callback(
                        x,
                        y,
                        value
                    )

        if self.dragging:

            dx = event.x - self.last_x
            dy = event.y - self.last_y

            self.window_level += dx

            self.window_width -= dy

            if self.window_width < 1:
                self.window_width = 1

            self.last_x = event.x
            self.last_y = event.y

            self.display_image(
                self.image
            )


# ============================================================
# MAIN WINDOW
# ============================================================

class MainWindow(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "DICOM Sum Viewer"
        )

        self.resize(
            1200,
            900
        )

        self.ds1 = None
        self.ds2 = None

        self.img1 = None
        self.img2 = None

        self.build_ui()

    # --------------------------------------------------------

    def build_ui(self):

        central = QWidget()

        self.setCentralWidget(
            central
        )

        layout = QVBoxLayout(
            central
        )

        # ====================================================
        # FICHEROS
        # ====================================================

        files = QGroupBox("DICOM")

        files_layout = QVBoxLayout()

        files.setLayout(
            files_layout
        )

        # DICOM1

        row1 = QHBoxLayout()

        self.dicom1_edit = QLineEdit()

        btn1 = QPushButton("Abrir DICOM 1")

        btn1.clicked.connect(
            self.load_dicom1
        )

        row1.addWidget(
            self.dicom1_edit
        )

        row1.addWidget(btn1)

        # DICOM2

        row2 = QHBoxLayout()

        self.dicom2_edit = QLineEdit()

        btn2 = QPushButton("Abrir DICOM 2")

        btn2.clicked.connect(
            self.load_dicom2
        )

        row2.addWidget(
            self.dicom2_edit
        )

        row2.addWidget(btn2)

        files_layout.addLayout(
            row1
        )

        files_layout.addLayout(
            row2
        )

        layout.addWidget(files)

        # ====================================================
        # SALIDA
        # ====================================================

        save_row = QHBoxLayout()

        save_row.addWidget(
            QLabel("Nombre suma")
        )

        self.output_name = QLineEdit(
            "suma.dcm"
        )

        save_row.addWidget(
            self.output_name
        )

        save_button = QPushButton(
            "Guardar SUMA"
        )

        save_button.clicked.connect(
            self.save_sum
        )

        save_row.addWidget(
            save_button
        )

        layout.addLayout(
            save_row
        )

        # ====================================================
        # MODOS
        # ====================================================

        mode_box = QGroupBox(
            "Visualización"
        )

        mode_layout = QHBoxLayout()

        mode_box.setLayout(
            mode_layout
        )

        self.rb1 = QRadioButton(
            "DICOM1"
        )

        self.rb2 = QRadioButton(
            "DICOM2"
        )

        self.rbs = QRadioButton(
            "SUMA"
        )

        self.rb1.setChecked(True)

        for rb in (
            self.rb1,
            self.rb2,
            self.rbs,
        ):
            rb.toggled.connect(
                self.update_display
            )
            mode_layout.addWidget(
                rb
            )

        layout.addWidget(
            mode_box
        )

        # ====================================================
        # VISOR
        # ====================================================

        self.canvas = DicomCanvas()

        self.canvas.status_callback = (
            self.update_status
        )

        layout.addWidget(
            self.canvas
        )

        self.status = QLabel(
            "X=- Y=- Valor=-"
        )

        layout.addWidget(
            self.status
        )

    # --------------------------------------------------------

    def validate(self):

        if (
            self.ds1 is None
            or
            self.ds2 is None
        ):
            return False

        if (
            self.img1.shape
            !=
            self.img2.shape
        ):

            QMessageBox.warning(
                self,
                "Error",
                "Dimensiones distintas"
            )

            return False

        spacing1 = getattr(
            self.ds1,
            "PixelSpacing",
            None
        )

        spacing2 = getattr(
            self.ds2,
            "PixelSpacing",
            None
        )

        if (
            spacing1 is not None
            and spacing2 is not None
            and list(spacing1) != list(spacing2)
        ):

            QMessageBox.warning(
                self,
                "Error",
                f"PixelSpacing distinto\n"
                f"{spacing1}\n"
                f"{spacing2}"
            )

            return False

        orientation1 = getattr(
            self.ds1,
            "ImageOrientationPatient",
            None
        )

        orientation2 = getattr(
            self.ds2,
            "ImageOrientationPatient",
            None
        )

        if (
            orientation1 is not None
            and orientation2 is not None
            and list(orientation1)
            != list(orientation2)
        ):

            QMessageBox.warning(
                self,
                "Error",
                "Orientación distinta"
            )

            return False

        return True

    # --------------------------------------------------------

    def load_dicom1(self):

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Abrir DICOM"
        )

        if not path:
            return

        self.ds1 = pydicom.dcmread(path)

        self.img1 = (
            self.ds1.pixel_array
            .astype(np.float32)
        )

        self.dicom1_edit.setText(
            path
        )

        self.update_display()

    # --------------------------------------------------------

    def load_dicom2(self):

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Abrir DICOM"
        )

        if not path:
            return

        self.ds2 = pydicom.dcmread(path)

        self.img2 = (
            self.ds2.pixel_array
            .astype(np.float32)
        )

        self.dicom2_edit.setText(
            path
        )

        self.update_display()

    # --------------------------------------------------------

    @staticmethod
    def normalize_contrast(img, contraste_objetivo):

        fondo = np.max(img)

        contraste_actual = (
            fondo - np.min(img)
        )

        factor = (
            contraste_objetivo /
            contraste_actual
        )

        img_corr = fondo - factor * (
            fondo - img
        )

        return img_corr

    def sum_image(self):

        contraste1 = (
            np.max(self.img1)
            -
            np.min(self.img1)
        )

        contraste2 = (
            np.max(self.img2)
            -
            np.min(self.img2)
        )

        contraste_obj = min(
            contraste1,
            contraste2
        )

        img1n = MainWindow.normalize_contrast(
            self.img1,
            contraste_obj
        )

        img2n = MainWindow.normalize_contrast(
            self.img2,
            contraste_obj
        )

        resultado = np.minimum(
            img1n,
            img2n
            )

        return resultado

    # --------------------------------------------------------

    def update_display(self):

        if (
            self.img1 is None
            or
            self.img2 is None
        ):
            return

        if not self.validate():
            return

        if self.rb1.isChecked():

            image = self.img1

        elif self.rb2.isChecked():

            image = self.img2

        else:

            image = self.sum_image()

        self.canvas.display_image(
            image
        )

    # --------------------------------------------------------

    def update_status(
        self,
        x,
        y,
        value
    ):

        self.status.setText(
            f"X={x} "
            f"Y={y} "
            f"Valor={value:.1f}"
        )

    # --------------------------------------------------------

    def save_sum(self):

        if not self.validate():
            return

        output = self.sum_image()

        dtype = (
            self.ds1.pixel_array.dtype
        )

        if np.issubdtype(
            dtype,
            np.integer
        ):

            info = np.iinfo(dtype)

            output = np.clip(
                output,
                info.min,
                info.max
            )

            output = output.astype(
                dtype
            )

        ds_out = self.ds1.copy()

        ds_out.Rows = output.shape[0]
        ds_out.Columns = output.shape[1]

        ds_out.BitsAllocated = (
            output.dtype.itemsize * 8
        )

        ds_out.BitsStored = (
            output.dtype.itemsize * 8
        )

        ds_out.HighBit = (
            ds_out.BitsStored - 1
        )

        ds_out.PixelRepresentation = (
            1 if np.issubdtype(
                output.dtype,
                np.signedinteger
            )
            else 0
        )

        ds_out.SOPInstanceUID = (
            generate_uid()
        )

        ds_out.PixelData = (
            output.tobytes()
        )

        folder = os.path.dirname(
            self.dicom1_edit.text()
        )

        filename = (
            self.output_name.text()
        )

        path = os.path.join(
            folder,
            filename
        )

        ds_out.save_as(path)

        QMessageBox.information(
            self,
            "Correcto",
            f"Guardado:\n{path}"
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = MainWindow()

    window.show()

    sys.exit(app.exec())
