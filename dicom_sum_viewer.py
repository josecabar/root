import sys
import os
import numpy as np
import pydicom

from pydicom.uid import generate_uid

# Reemplazamos PySide6 por Tkinter (nativo de Python)
import tkinter as tk
from tkinter import filedialog, messagebox

# Integración de Matplotlib con Tkinter
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


# ============================================================
# CANVAS DE VISUALIZACIÓN
# ============================================================

class DicomCanvas:

    def __init__(self, master):

        self.figure = Figure(figsize=(6, 5), dpi=100)

        self.ax = self.figure.add_subplot(111)

        self.canvas = FigureCanvasTkAgg(self.figure, master=master)

        self.widget = self.canvas.get_tk_widget()

        self.image = None

        self.window_width = None
        self.window_level = None

        self.dragging = False

        self.last_x = None

        self.last_y = None

        self.status_callback = None

        # Eventos del ratón en Matplotlib
        self.figure.canvas.mpl_connect(
            "motion_notify_event",
            self.mouse_move
        )

        self.figure.canvas.mpl_connect(
            "button_press_event",
            self.mouse_press
        )

        self.figure.canvas.mpl_connect(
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

        self.canvas.draw()

    # --------------------------------------------------------

    def mouse_press(self, event):

        if event.button == 3:  # Botón derecho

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

        if self.dragging and event.x is not None and event.y is not None:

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
# VENTANA PRINCIPAL (TKINTER)
# ============================================================

class MainWindow:

    def __init__(self, root):

        self.root = root

        self.root.title("DICOM Sum & Viewer")

        self.root.geometry("1000x800")

        self.ds1 = None
        self.ds2 = None

        self.img1 = None
        self.img2 = None

        self.view_mode = tk.StringVar(value="DICOM1")

        self.build_ui()

    # --------------------------------------------------------

    def build_ui(self):

        # Contenedor de controles
        controls_frame = tk.Frame(
            self.root,
            padx=10,
            pady=10
        )

        controls_frame.pack(
            side=tk.TOP,
            fill=tk.X
        )

        # DICOM 1 Row
        row1 = tk.Frame(controls_frame, pady=2)

        row1.pack(fill=tk.X)

        self.dicom1_edit = tk.Entry(row1)

        self.dicom1_edit.pack(
            side=tk.LEFT,
            fill=tk.X,
            expand=True,
            padx=(0, 5)
        )

        btn1 = tk.Button(
            row1,
            text="Abrir DICOM 1",
            command=self.load_dicom1
        )

        btn1.pack(side=tk.RIGHT)

        # DICOM 2 Row
        row2 = tk.Frame(controls_frame, pady=2)

        row2.pack(fill=tk.X)

        self.dicom2_edit = tk.Entry(row2)

        self.dicom2_edit.pack(
            side=tk.LEFT,
            fill=tk.X,
            expand=True,
            padx=(0, 5)
        )

        btn2 = tk.Button(
            row2,
            text="Abrir DICOM 2",
            command=self.load_dicom2
        )

        btn2.pack(side=tk.RIGHT)

        # Salida Row
        row3 = tk.Frame(controls_frame, pady=5)

        row3.pack(fill=tk.X)

        tk.Label(
            row3,
            text="Nombre suma:"
        ).pack(side=tk.LEFT)

        self.output_name = tk.Entry(row3)

        self.output_name.insert(0, "suma.dcm")

        self.output_name.pack(
            side=tk.LEFT,
            padx=5
        )

        save_button = tk.Button(
            row3,
            text="Guardar SUMA",
            command=self.save_sum
        )

        save_button.pack(side=tk.LEFT, padx=5)

        # Modos de Visualización (RadioButtons)
        row4 = tk.LabelFrame(
            controls_frame,
            text="Visualización",
            padx=5,
            pady=5
        )

        row4.pack(
            fill=tk.X,
            pady=5
        )

        modes = [("DICOM1", "DICOM1"), ("DICOM2", "DICOM2"), ("SUMA", "SUMA")]

        for text, mode in modes:

            tk.Radiobutton(
                row4,
                text=text,
                variable=self.view_mode,
                value=mode,
                command=self.update_display
            ).pack(side=tk.LEFT, padx=15)

        # Visor Gráfico
        self.canvas = DicomCanvas(self.root)

        self.canvas.widget.pack(
            side=tk.TOP,
            fill=tk.BOTH,
            expand=True
        )

        self.canvas.status_callback = self.update_status

        # Barra de estado
        self.status = tk.Label(
            self.root,
            text="X=- Y=- Valor=-",
            bd=1,
            relief=tk.SUNKEN,
            anchor=tk.W
        )

        self.status.pack(
            side=tk.BOTTOM,
            fill=tk.X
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

            messagebox.showwarning(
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

            messagebox.showwarning(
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

            messagebox.showwarning(
                "Error",
                "Orientación distinta"
            )

            return False

        return True

    # --------------------------------------------------------

    def load_dicom1(self):

        path = filedialog.askopenfilename(
            title="Abrir DICOM 1"
        )

        if not path:
            return

        self.ds1 = pydicom.dcmread(path)

        self.img1 = (
            self.ds1.pixel_array
            .astype(np.float32)
        )

        self.dicom1_edit.delete(0, tk.END)

        self.dicom1_edit.insert(0, path)

        self.update_display()

    # --------------------------------------------------------

    def load_dicom2(self):

        path = filedialog.askopenfilename(
            title="Abrir DICOM 2"
        )

        if not path:
            return

        self.ds2 = pydicom.dcmread(path)

        self.img2 = (
            self.ds2.pixel_array
            .astype(np.float32)
        )

        self.dicom2_edit.delete(0, tk.END)

        self.dicom2_edit.insert(0, path)

        self.update_display()

    # --------------------------------------------------------

    @staticmethod
    def normalize_contrast(img, contraste_objetivo):

        fondo = np.max(img)

        contraste_actual = (
            fondo - np.min(img)
        )

        if contraste_actual == 0:
            return img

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

        mode = self.view_mode.get()

        if mode == "DICOM1":

            image = self.img1

        elif mode == "DICOM2":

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

        self.status.config(
            text=f"X={x} "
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
            self.dicom1_edit.get()
        )

        filename = (
            self.output_name.get()
        )

        path = os.path.join(
            folder,
            filename
        )

        ds_out.save_as(path)

        messagebox.showinfo(
            "Correcto",
            f"Guardado:\n{path}"
        )


# ============================================================
# INICIO DE LA APLICACIÓN
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = MainWindow(root)

    root.mainloop()
