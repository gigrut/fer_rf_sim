"""Controls for the scientific comparison figures."""

import numpy as np
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QPushButton, QVBoxLayout, QWidget,
)

from .plotly_host import PlotlyHost
from .real_data import load_real_data


class SciencePanel:
    def __init__(self, window, web_engine_view):
        self.window = window
        self.page, layout = window._page("Scientific plots")
        self.view = QComboBox()
        self.view.addItems(["Peak branches vs setpoint", "RF maps and residual", "Aligned Z, dZ/dV and lock-in"])
        layout.addWidget(self.view)
        self.controls = []
        for _ in range(3):
            box = QWidget()
            form = QFormLayout(box)
            form.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(box)
            self.controls.append(form)
        self.rf = QComboBox()
        self.controls[0].addRow("Simulated RF", self.rf)
        limits = QHBoxLayout()
        self.low = QLineEdit("1e-10")
        self.high = QLineEdit("1e-8")
        limits.addWidget(self.low)
        limits.addWidget(QLabel("to"))
        limits.addWidget(self.high)
        self.controls[0].addRow("Setpoint range (model units)", limits)
        self.bias = QDoubleSpinBox()
        self.bias.setRange(-1000., 1000.)
        self.bias.setSuffix(" V")
        self.controls[0].addRow("Minimum peak bias", self.bias)

        self.method = QComboBox()
        self.method.addItems(["Fixed-height current from RF-off sweep", "Imported lock-in prediction"])
        self.controls[1].addRow("Prediction", self.method)
        self.choose = QPushButton("Select measured sweeps")
        self.choose.clicked.connect(self._choose_sweeps)
        self.import_button = QPushButton("Open prediction folder")
        self.import_button.clicked.connect(self._import_prediction)
        buttons = QHBoxLayout()
        buttons.addWidget(self.choose)
        buttons.addWidget(self.import_button)
        self.controls[1].addRow("RF series", buttons)
        self.predictions = None
        self.selection = None

        self.aligned_rf = QComboBox()
        self.target = QLineEdit("1e-9")
        self.measured = QComboBox()
        self.controls[2].addRow("Simulated RF", self.aligned_rf)
        self.controls[2].addRow("Setpoint (model units)", self.target)
        self.controls[2].addRow("Measured spectrum", self.measured)
        self.draw = QPushButton("Plot")
        self.draw.setProperty("role", "primary")
        self.draw.clicked.connect(self.render)
        layout.addWidget(self.draw)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.host = None
        if web_engine_view is None:
            layout.addWidget(QLabel("Qt WebEngine is unavailable."), stretch=1)
        else:
            canvas = web_engine_view()
            self.host = PlotlyHost(canvas, window.plot_document, lazy=True)
            layout.addWidget(canvas, stretch=1)
        self._inputs = None
        for combo in (self.view, self.rf, self.aligned_rf, self.measured, self.method):
            combo.currentIndexChanged.connect(self._changed)
        for editor in (self.low, self.high, self.target):
            editor.textChanged.connect(self._changed)
        self.bias.valueChanged.connect(self._changed)
        self._changed()

    def _changed(self, *_):
        for index, form in enumerate(self.controls):
            form.parentWidget().setVisible(index == self.view.currentIndex())
        self.import_button.setVisible(self.method.currentIndex() == 1)
        self.status.setText("")
        if self.host is not None and self.host.started:
            import plotly.graph_objects as go
            self.host.update(go.Figure())

    def sync(self):
        data = self.window.simulated_data
        spectra = self.window.real_spectra
        key = (id(data), tuple((id(item), item.rf_amplitude) for item in spectra))
        if self._inputs == key:
            return
        if self._inputs is None or self._inputs[0] != key[0]:
            for combo in (self.rf, self.aligned_rf):
                combo.clear()
                if data is not None:
                    combo.addItems([f"{value:.6g} V peak" for value in data.rf_amplitude])
                    combo.setCurrentIndex(self.window.simulated_rf_slider.value())
            if data is not None:
                self.bias.setValue(.8 * float(data.metadata.get('phi_samp', 0.)))
                self.target.setText(f"{self.window.constant_current_targets[self.window.simulated_current_slider.value()]:.8g}")
        if self._inputs is None or self._inputs[1] != key[1]:
            self.measured.clear()
            self.measured.addItems([item.path.name for item in spectra])
            self.measured.setCurrentIndex(self.window.real_spectrum_slider.value())
            self.selection = None
            self.choose.setText(f"Select measured sweeps ({len(spectra)} loaded)")
        self._inputs = key
        self._changed()

    def _choose_sweeps(self):
        dialog = QDialog(self.page)
        dialog.setWindowTitle("Measured sweeps at matching junction conditions")
        layout = QVBoxLayout(dialog)
        listing = QListWidget()
        listing.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        for index, item in enumerate(self.window.real_spectra):
            rf = 'unknown' if item.rf_amplitude is None else f'{item.rf_amplitude:g} V peak'
            listing.addItem(f"{item.path.name} | RF {rf}")
            listing.item(index).setSelected(self.selection is None or index in self.selection)
        layout.addWidget(listing)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        actions.accepted.connect(dialog.accept)
        actions.rejected.connect(dialog.reject)
        layout.addWidget(actions)
        if dialog.exec():
            self.selection = [index.row() for index in listing.selectedIndexes()]
            self.choose.setText(f"Select measured sweeps ({len(self.selection)} selected)")
            self._changed()

    def _import_prediction(self):
        path = QFileDialog.getExistingDirectory(self.page, "Lock-in prediction CSV folder")
        if not path:
            return
        self._changed()
        self.predictions = None
        self.import_button.setToolTip("")
        try:
            self.predictions = load_real_data(path)
        except (OSError, ValueError) as error:
            self.status.setText(str(error))
            return
        self.import_button.setToolTip(path)
        self.status.setText(f"Loaded {len(self.predictions)} predictions from {path}")

    def render(self):
        from .science_plots import aligned_figure, rf_map_figure, setpoint_figure
        self.sync()
        self._changed()
        data = self.window.simulated_data
        spectra = self.window.real_spectra
        view = self.view.currentIndex()
        try:
            if view != 1 and data is None:
                raise ValueError("Open a simulation HDF5 in Simulated Data first.")
            if view == 0:
                low, high = float(self.low.text()), float(self.high.text())
                if not 0 < low < high or not np.isfinite(high):
                    raise ValueError("Enter increasing, positive, finite setpoint limits.")
                figure = setpoint_figure(data, self.window.current_array, self.rf.currentIndex(),
                                         np.geomspace(low, high, 11), self.bias.value())
                caption = f"{data.path.name} | RF {self.rf.currentText()} | Ranks assume consecutive peaks above the cutoff. Fits require at least three peaks."
            elif view == 1:
                selected = spectra if self.selection is None else [spectra[index] for index in self.selection]
                if not selected:
                    raise ValueError("Load a folder in Real Data and select measured sweeps.")
                imported = self.method.currentIndex() == 1
                if imported and self.predictions is None:
                    raise ValueError("Open a prediction folder with RF-labeled lock-in spectra first.")
                figure = rf_map_figure(selected, self.predictions if imported else None)
                caption = f"{len(selected)} measured sweeps | {self.method.currentText()} | " + (
                    self.import_button.toolTip() if imported else "Valid only for sweeps acquired at the same fixed height.")
            else:
                if not spectra:
                    raise ValueError("Open a measured CSV or folder in Real Data first.")
                target = float(self.target.text())
                if not np.isfinite(target) or target <= 0:
                    raise ValueError("Enter a positive finite setpoint.")
                figure = aligned_figure(data, self.window.current_array, self.aligned_rf.currentIndex(),
                                        target, spectra[self.measured.currentIndex()])
                caption = f"{data.path.name} | Simulated RF {self.aligned_rf.currentText()} | Setpoint {target:g} (model units)"
        except (ValueError, OSError) as error:
            self.status.setText(str(error))
            return
        figure.update_layout(template="plotly_dark", paper_bgcolor="#202426", plot_bgcolor="#191d1e", margin=dict(l=55, r=30, t=38, b=45),
                             legend=dict(orientation="h", y=-.16))
        self.status.setText(caption)
        if self.host is not None:
            self.host.update(figure)