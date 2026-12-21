"""PySide6 desktop shell for the FER simulation and analysis services."""

from __future__ import annotations

import os
import re
from pathlib import Path
from threading import Event

import numpy as np
from fer_rf_sim.analysis import build_current_array, constant_current_slice
from fer_rf_sim.legacy_config import REAL_DATA_CSV_PATH, REAL_DATA_RF_MAPPING
from fer_rf_sim.real_data import RealSpectrum, load_real_data
from fer_rf_sim.repository import SimulationData, load_simulation
from fer_rf_sim.service import SimulationConfig, SimulationRunner
from .config import load_config
from .math_reference import MATH_SECTIONS, math_reference_html
from .peak_widgets import PeakAnalysisPanel
from .science_widgets import SciencePanel
from .peaks import _finite_gradient
from .plotly_host import PlotlyDocument, PlotlyHost
from .quadrature import chebyshev_phases
from .transmission_plotting import requested_transmission_grid, simulation_transmission_source
from dataclasses import replace
from collections import OrderedDict


TAB_NAMES = (
    "Config + Run",
    "Simulated Data",
    "Real Data",
    "Peak Extraction",
    "RF Dependence",
    "Scientific Plots",
    "Math Reference",
)


from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtGui import QDoubleValidator, QFont
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QGridLayout, QGroupBox, QMainWindow, QPushButton, QScrollArea, QSlider,
    QSpinBox, QDoubleSpinBox, QStyle, QTabWidget, QTextBrowser, QTextEdit, QToolButton,
    QProgressBar, QSplitter,
    QVBoxLayout, QWidget,
)
try:
    from PySide6.QtWebEngineWidgets import QWebEngineView
except ImportError:
    QWebEngineView = None

class SimulationWorker(QObject):
    completed = Signal(str)
    failed = Signal(str)
    cancelled = Signal()
    progress = Signal(str, int, int)
    finished = Signal()

    def __init__(self, config: SimulationConfig, cancel_event: Event):
        super().__init__()
        self.config = config
        self.cancel_event = cancel_event

    @Slot()
    def run(self):
        try:
            artifact = SimulationRunner().run(
                self.config, progress_callback=self.progress.emit,
                cancel_event=self.cancel_event,
            )
        except InterruptedError:
            self.cancelled.emit()
        except Exception as error:  # pragma: no cover - Qt callback boundary
            self.failed.emit(str(error))
        else:
            self.completed.emit(str(artifact))
        finally:
            self.finished.emit()


class MainWindow(QMainWindow):
    def __init__(self, *, config=None, web_engine_view=QWebEngineView, auto_load_real_data=True):
        super().__init__()
        self.config = config or load_config()
        self.auto_load_real_data = auto_load_real_data
        self._close_requested = False
        self.plot_document = PlotlyDocument() if web_engine_view is not None else None
        self.simulated_host = None
        self.real_host = None
        self.current_array = None
        self.setWindowTitle("FER RF STM Simulation")
        self.resize(1100, 740)
        self.setMinimumSize(760, 520)
        self.setFont(QFont("Segoe UI", 10))
        self.setStyleSheet("""
            QMainWindow, QDialog { background: #191c1e; }
            QWidget { color: #edf2ef; background-color: #202426; }
            QLabel, QCheckBox { background: transparent; }
            QWidget:disabled { color: #9aaba6; }
            QTabWidget::pane { border: 0; background: #202426; }
            QTabBar::tab {
                background: #191c1e; color: #b8c4bf;
                padding: 10px 14px; border: 0;
                border-bottom: 3px solid transparent;
            }
            QTabBar::tab:selected {
                background: #262c2d; color: #8ee4c6;
                border-bottom-color: #67cba8;
            }
            QTabBar::tab:hover:!selected { background: #323938; }
            QLabel[role="title"] { font-size: 22px; font-weight: 600; }
            QLabel[role="section"] { font-size: 14px; font-weight: 600; }
            QLabel[role="muted"] { color: #bac7c1; }
            QLabel[role="value"] {
                color: #8ee4c6; font-weight: 600; min-width: 75px;
            }
            QGroupBox {
                background: #262b2d; border: 1px solid #48514f;
                border-radius: 6px; margin-top: 14px; padding: 16px 12px 10px;
                font-weight: 600;
            }
            QGroupBox::title {
                subcontrol-origin: margin; left: 12px;
                padding: 0 6px; color: #d7e1dd;
            }
            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                background: #191d1e; border: 1px solid #55615e;
                border-radius: 4px; padding: 6px 9px;
                min-height: 24px; selection-background-color: #365f51;
                selection-color: #ffffff;
            }
            QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
                border-color: #78dcb6; background: #202a26;
            }
            QComboBox QAbstractItemView {
                background: #252c2a; color: #edf2ef;
                selection-background-color: #365f51; selection-color: #ffffff;
            }
            QPushButton, QToolButton {
                background: #303638; border: 1px solid #56615d;
                border-radius: 4px; padding: 7px 13px; min-height: 20px;
                font-weight: 600;
            }
            QToolButton { padding: 0; }
            QPushButton:hover, QToolButton:hover {
                background: #3a4340; border-color: #7fb69e;
            }
            QPushButton:pressed, QToolButton:pressed { background: #394b43; }
            QPushButton:focus, QToolButton:focus { border-color: #8ee4c6; }
            QPushButton[role="primary"] {
                background: #8ee4c6; color: #112a20; border-color: #8ee4c6;
            }
            QPushButton[role="primary"]:hover { background: #a4ecd4; }
            QPushButton[role="primary"]:pressed { background: #6ccba6; }
            QPushButton:disabled, QToolButton:disabled {
                background: #292d2e; color: #97a39e; border-color: #3c4441;
            }
            QSlider::groove:horizontal {
                height: 4px; background: #49524e; border-radius: 2px;
            }
            QSlider::sub-page:horizontal { background: #63bc9e; border-radius: 2px; }
            QSlider::handle:horizontal {
                background: #98e3c6; border: 2px solid #202426;
                width: 14px; height: 14px; margin: -7px 0; border-radius: 8px;
            }
            QSlider::handle:horizontal:hover { background: #b5f1da; }
            QProgressBar {
                min-height: 8px; max-height: 8px;
                border: 0; background: #49524e; border-radius: 4px;
            }
            QProgressBar::chunk { background: #74cba8; border-radius: 4px; }
            QTextEdit {
                background: #191d1e; border: 1px solid #48514f;
                border-radius: 4px; padding: 8px; color: #d7e1dd;
            }
            QScrollArea { border: 0; }
            QScrollBar { background: #191d1e; border: none; }
            QScrollBar:vertical { width: 12px; }
            QScrollBar:horizontal { height: 12px; }
            QScrollBar::handle { background: #66746d; border-radius: 4px; margin: 2px; }
            QScrollBar::handle:vertical { min-height: 24px; }
            QScrollBar::handle:horizontal { min-width: 24px; }
            QScrollBar::handle:hover { background: #91ab9f; }
            QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
            QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
            QTableView, QListView { background: #202426; alternate-background-color: #292e30;
                gridline-color: #424a47; selection-background-color: #365f51; selection-color: white; }
            QHeaderView::section { background: #303638; color: #dbe6e0; padding: 5px; border: 1px solid #454d49; }
            QSplitter::handle { background: #4e5d56; border-radius: 3px; margin: 1px; }
            QSplitter::handle:hover, QSplitter::handle:pressed { background: #8ee4c6; }
            QToolTip {
                background: #242d30; color: #ffffff;
                border: 0; padding: 5px 8px;
            }
        """)
        self.thread = None
        self.worker = None
        self.current_artifact = None
        self.simulated_data: SimulationData | None = None
        self.simulated_plot_view = None
        self.simulated_status = None
        self.simulated_plot_type = None
        self.constant_current_cache = OrderedDict()
        self.constant_current_cache_limit = 16
        self.constant_current_targets = np.array([], dtype=np.float64)
        self.real_data_path: Path | None = None
        self.real_spectra: list[RealSpectrum] = []
        self.real_plot_view = None

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.setCentralWidget(self.tabs)
        self._build_config_tab()
        self._build_simulated_data_tab(web_engine_view)
        self._build_real_data_tab(web_engine_view)
        self._render_simulated_plot()
        self.peak_analysis = PeakAnalysisPanel(self, web_engine_view)
        self.tabs.addTab(self.peak_analysis.peak_page, "Peak Extraction")
        self.tabs.addTab(self.peak_analysis.rf_page, "RF Dependence")
        self.science = SciencePanel(self, web_engine_view)
        self.tabs.addTab(self.science.page, "Scientific Plots")
        self.tabs.currentChanged.connect(lambda _: self.science.sync() if self.tabs.currentWidget() == self.science.page else None)
        self._build_math_tab()

    @staticmethod
    def _page(title):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)
        heading = QLabel(title)
        heading.setProperty("role", "title")
        layout.addWidget(heading)
        return page, layout

    def _build_config_tab(self):
        page, layout = self._page("Simulation setup")

        self.use_lut = QComboBox()
        self.use_lut.setAccessibleName("Transmission evaluation")
        self.use_lut.addItem("Direct", False)
        self.use_lut.addItem("LUT", True)
        self.use_lut.setCurrentIndex(int(self.config.use_lut))
        self.dc_table = QComboBox()
        self.dc_table.setAccessibleName("RF averaging")
        self.dc_table.addItem("Full phase evaluation", False)
        self.dc_table.addItem("Adaptive DC-current table", True)
        self.dc_table.setCurrentIndex(int(self.config.dc_table))
        methods = QGroupBox("Methods")
        methods_form = QFormLayout(methods)
        methods_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        methods_form.addRow("Transmission evaluation", self.use_lut)
        methods_form.addRow("RF averaging", self.dc_table)
        layout.addWidget(methods)

        self.n_E = self._integer_field(self.config.n_E)
        self.n_V = self._integer_field(self.config.n_V)
        self.n_Z = self._integer_field(self.config.n_Z)
        self.n_A = self._integer_field(self.config.n_A)
        self.n_cheb = self._integer_field(self.config.n_cheb)
        self.E_min = self._number_field(self.config.E_min)
        self.E_max = self._number_field(self.config.E_max)
        self.v_min = self._number_field(self.config.v_min)
        self.v_max = self._number_field(self.config.v_max)
        self.z_min = self._number_field(self.config.z_min)
        self.z_max = self._number_field(self.config.z_max)
        self.A_min = self._number_field(self.config.A_min)
        self.A_max = self._number_field(self.config.A_max)
        self.phi_tip = self._number_field(self.config.phi_tip)
        self.phi_samp = self._number_field(self.config.phi_samp)
        self.E_F_tip = self._number_field(self.config.E_F_tip)
        self.E_F_samp = self._number_field(self.config.E_F_samp)
        for field in (self.E_F_tip, self.E_F_samp):
            field.setToolTip("Fermi energy above this electrode's band bottom; must lie within the energy range")
        self.output = QLineEdit(str(self.config.out))
        self._initial_values = {name: getattr(self, name).value() for name in (
            "n_E", "n_V", "n_Z", "n_A", "n_cheb", "E_min", "E_max", "v_min", "v_max",
            "z_min", "z_max", "A_min", "A_max", "phi_tip", "phi_samp", "E_F_tip", "E_F_samp",
        )}
        self._initial_values["out"] = self.output.text()
        self._initial_values.update(use_lut=self.config.use_lut, dc_table=self.config.dc_table)

        groups = QGridLayout()
        groups.setHorizontalSpacing(20)
        groups.setVerticalSpacing(12)
        groups.setColumnStretch(0, 1)
        groups.setColumnStretch(1, 1)
        sections = (
            ("Sampling", 0, 0, 1, (
                ("Energy points", self.n_E),
                ("Voltage points", self.n_V),
                ("Height points", self.n_Z),
                ("RF amplitude points", self.n_A),
                ("RF quadrature points", self.n_cheb),
            )),
            ("Work functions", 1, 0, 1, (
                ("Tip (eV)", self.phi_tip),
                ("Sample (eV)", self.phi_samp),
            )),
            ("Fermi energies", 2, 0, 1, (
                ("Tip (eV)", self.E_F_tip),
                ("Sample (eV)", self.E_F_samp),
            )),
            ("Sweep ranges", 0, 1, 3, (
                ("Energy minimum (eV)", self.E_min),
                ("Energy maximum (eV)", self.E_max),
                ("Bias minimum (V)", self.v_min),
                ("Bias maximum (V)", self.v_max),
                ("Tip height minimum (nm)", self.z_min),
                ("Tip height maximum (nm)", self.z_max),
                ("RF amplitude minimum (V)", self.A_min),
                ("RF amplitude maximum (V)", self.A_max),
            )),
        )
        for title, row, column, row_span, fields in sections:
            group = QGroupBox(title)
            form = QFormLayout(group)
            form.setHorizontalSpacing(8)
            form.setVerticalSpacing(8)
            form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            for label, field in fields:
                form.addRow(label, field)
            groups.addWidget(group, row, column, row_span, 1)
        layout.addLayout(groups)

        self._build_simulation_advanced(layout)

        buttons = QHBoxLayout()
        buttons.setSpacing(10)
        buttons.addWidget(QLabel("Output"))
        buttons.addWidget(self.output, stretch=1)
        browse = QToolButton()
        browse.setIcon(self.style().standardIcon(QStyle.SP_DirOpenIcon))
        browse.setToolTip("Choose output directory")
        browse.setAccessibleName("Choose output directory")
        browse.setFixedSize(36, 36)
        browse.clicked.connect(self._choose_output)
        self.run_button = QPushButton("Run simulation")
        self.run_button.setProperty("role", "primary")
        self.run_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.run_button.setMinimumWidth(170)
        self.run_button.clicked.connect(self._run_simulation)
        buttons.addWidget(browse)
        buttons.addWidget(self.run_button)
        layout.addLayout(buttons)

        log_heading = QLabel("Run log")
        log_heading.setProperty("role", "section")
        layout.addWidget(log_heading)
        self.simulation_progress = QProgressBar()
        self.simulation_progress.setRange(0, 0)
        self.simulation_progress.setAccessibleName("Simulation progress")
        self.simulation_progress.setToolTip("Simulation is running")
        self.simulation_progress.setFormat("Preparing simulation...")
        self.simulation_progress.hide()
        self.statusBar().addPermanentWidget(self.simulation_progress, 1)
        self.statusBar().hide()
        self.status = QTextEdit()
        self.status.setReadOnly(True)
        self.status.setPlaceholderText("No simulation runs yet.")
        self.status.setMinimumHeight(90)
        layout.addWidget(self.status, stretch=1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        self.tabs.addTab(scroll, "Config + Run")
        for name in self._initial_values:
            field = self.output if name == "out" else getattr(self, name)
            field.ensurePolished()
            field.setMinimumSize(field.minimumSizeHint())

    @staticmethod
    def _integer_field(value):
        field = QSpinBox()
        field.setRange(1, 100000)
        field.setValue(value)
        return field

    def _build_simulation_advanced(self, layout):
        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setText("Advanced")
        self.advanced_toggle.setAccessibleName("Advanced simulation settings")
        self.advanced_toggle.setToolTip("Advanced simulation settings")
        self.advanced_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.advanced_toggle.setArrowType(Qt.RightArrow)
        self.advanced_toggle.setCheckable(True)
        layout.addWidget(self.advanced_toggle, alignment=Qt.AlignLeft)
        self.advanced_settings = QWidget()
        advanced = QGridLayout(self.advanced_settings)
        advanced.setContentsMargins(0, 0, 0, 0)
        advanced.setHorizontalSpacing(20)
        advanced.setColumnStretch(0, 1)
        advanced.setColumnStretch(1, 1)

        self.upscale = self._integer_field(self.config.upscale)
        for name in ("upscale_z", "upscale_v", "upscale_e"):
            field = self._integer_field(1)
            field.setMinimum(0)
            field.setSpecialValueText("Global")
            field.setValue(getattr(self.config, name) or 0)
            setattr(self, name, field)
        self.force_rebuild_lut = QCheckBox("Force rebuild")
        self.force_rebuild_lut.setChecked(self.config.force_rebuild_lut)
        self.force_rebuild_lut.setToolTip("Rebuild the transmission LUT even if a compatible cache exists")
        self.dc_table_points = self._integer_field(self.config.dc_table_points)
        self.dc_table_points.setMinimum(2)
        self.dc_table_max_points = self._integer_field(self.config.dc_table_max_points)
        self.dc_table_max_points.setMinimum(2)
        self.dc_table_rtol = self._tolerance_field(self.config.dc_table_rtol)
        self.dc_table_rtol.setToolTip("Relative tolerance for sampled DC-current interpolation checks")
        self.dc_table_atol = self._tolerance_field(self.config.dc_table_atol)
        self.dc_table_atol.setToolTip("Absolute tolerance in normalized current units")
        self.threads = self._integer_field(1)
        self.threads.setMinimum(-1)
        self.threads.setSpecialValueText("All CPUs")
        self.threads.setValue(self.config.threads)
        self.threads.setToolTip("All CPUs (-1), or a positive worker count")
        self.amplitude_chunk = self._integer_field(self.config.amplitude_chunk)

        sections = (
            ("lut_options", "LUT", 0, 0, 2, (
                ("Global multiplier", self.upscale),
                ("Height multiplier", self.upscale_z),
                ("Voltage multiplier", self.upscale_v),
                ("Energy multiplier", self.upscale_e),
                ("Cache", self.force_rebuild_lut),
            )),
            ("dc_table_options", "DC-current table", 0, 1, 1, (
                ("Initial table points", self.dc_table_points),
                ("Maximum table points", self.dc_table_max_points),
                ("Relative tolerance", self.dc_table_rtol),
                ("Absolute tolerance", self.dc_table_atol),
            )),
            ("execution_options", "Execution", 1, 1, 1, (
                ("Workers", self.threads),
                ("Amplitude chunk", self.amplitude_chunk),
            )),
        )
        for name, title, row, column, row_span, fields in sections:
            group = QGroupBox(title)
            form = QFormLayout(group)
            form.setHorizontalSpacing(8)
            form.setVerticalSpacing(8)
            form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            for label, field in fields:
                form.addRow(label, field)
            setattr(self, name, group)
            advanced.addWidget(group, row, column, row_span, 1)
        self._initial_values.update(self._advanced_simulation_values())
        layout.addWidget(self.advanced_settings)
        self.advanced_settings.hide()
        self.advanced_toggle.toggled.connect(self._toggle_simulation_advanced)
        self.use_lut.currentIndexChanged.connect(self._update_simulation_methods)
        self.dc_table.currentIndexChanged.connect(self._update_simulation_methods)
        self._update_simulation_methods()

    @staticmethod
    def _tolerance_field(value):
        field = QLineEdit(str(value))
        validator = QDoubleValidator(field)
        validator.setBottom(0)
        validator.setNotation(QDoubleValidator.ScientificNotation)
        field.setValidator(validator)
        return field

    def _toggle_simulation_advanced(self, expanded):
        self.advanced_settings.setVisible(expanded)
        self.advanced_toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)

    def _update_simulation_methods(self):
        self.lut_options.setEnabled(self.use_lut.currentData())
        self.dc_table_options.setEnabled(self.dc_table.currentData())

    def _advanced_simulation_values(self):
        return dict(
            upscale=self.upscale.value(),
            upscale_z=self.upscale_z.value() or None,
            upscale_v=self.upscale_v.value() or None,
            upscale_e=self.upscale_e.value() or None,
            force_rebuild_lut=self.force_rebuild_lut.isChecked(),
            dc_table_points=self.dc_table_points.value(),
            dc_table_max_points=self.dc_table_max_points.value(),
            dc_table_rtol=float(self.dc_table_rtol.text()),
            dc_table_atol=float(self.dc_table_atol.text()),
            threads=self.threads.value(),
            amplitude_chunk=self.amplitude_chunk.value(),
        )

    @staticmethod
    def _number_field(value):
        field = QDoubleSpinBox()
        field.setRange(-1e9, 1e9)
        field.setDecimals(4)
        field.setValue(value)
        return field

    def _build_placeholder_tab(self, title, message):
        page, layout = self._page(title)
        status = QLabel(message)
        status.setProperty("role", "muted")
        status.setWordWrap(True)
        layout.addWidget(status)
        select = QPushButton("Select simulation artifact")
        select.setIcon(self.style().standardIcon(QStyle.SP_DialogOpenButton))
        select.clicked.connect(self._select_artifact)
        layout.addWidget(select, alignment=Qt.AlignLeft)
        layout.addStretch()
        self.tabs.addTab(page, title)

    def _build_math_tab(self):
        page, layout = self._page("Mathematical model")
        topics = QHBoxLayout()
        topics.addWidget(QLabel("Topic"))
        self.math_topics = QComboBox()
        self.math_topics.setAccessibleName("Math reference topic")
        self.math_topics.addItem("Contents", "contents")
        for anchor, title, _ in MATH_SECTIONS:
            self.math_topics.addItem(title, anchor)
        topics.addWidget(self.math_topics, stretch=1)
        layout.addLayout(topics)
        self.math_browser = QTextBrowser()
        self.math_browser.setAccessibleName("Mathematical model reference")
        self.math_browser.setOpenExternalLinks(False)
        self.math_browser.setStyleSheet(
            "QTextBrowser { background: #202426; border: 0; padding: 8px; }"
        )
        self.math_browser.setHtml(math_reference_html())
        self.math_topics.currentIndexChanged.connect(self._scroll_math_topic)
        layout.addWidget(self.math_browser, stretch=1)
        self.tabs.addTab(page, "Math Reference")

    def _scroll_math_topic(self, index):
        anchor = self.math_topics.itemData(index)
        if anchor == "contents":
            self.math_browser.verticalScrollBar().setValue(0)
        else:
            self.math_browser.scrollToAnchor(anchor)

    def _build_real_data_tab(self, web_engine_view):
        page, layout = self._page("Measured spectra")
        self.measured_page = page

        sources = QHBoxLayout()
        select_file = QPushButton("Select real-data CSV")
        select_file.setIcon(self.style().standardIcon(QStyle.SP_FileIcon))
        select_file.clicked.connect(self._select_real_data_file)
        sources.addWidget(select_file)
        select_directory = QPushButton("Select real-data folder")
        select_directory.setIcon(self.style().standardIcon(QStyle.SP_DirOpenIcon))
        select_directory.clicked.connect(self._select_real_data_directory)
        sources.addWidget(select_directory)
        self.compare_button = QPushButton("Compare with simulation")
        self.compare_button.setEnabled(False)
        self.compare_button.clicked.connect(self._compare_with_simulation)
        sources.addWidget(self.compare_button)
        sources.addStretch()
        layout.addLayout(sources)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Spectrum"))
        self.real_spectrum_slider = QSlider(Qt.Horizontal)
        self.real_spectrum_slider.setMinimum(0)
        self.real_spectrum_slider.setMaximum(0)
        self.real_spectrum_slider.valueChanged.connect(self._render_real_plot)
        controls.addWidget(self.real_spectrum_slider, stretch=1)
        self.real_spectrum_index = QSpinBox()
        self.real_spectrum_index.setRange(1, 1)
        self.real_spectrum_index.setKeyboardTracking(False)
        self.real_spectrum_index.setToolTip("Spectrum number")
        self.real_spectrum_index.valueChanged.connect(
            lambda number: self.real_spectrum_slider.setValue(number - 1)
        )
        self.real_spectrum_slider.valueChanged.connect(
            lambda index: self.real_spectrum_index.setValue(index + 1)
        )
        controls.addWidget(self.real_spectrum_index)
        self.real_spectrum_value = QLabel("No spectrum selected")
        self.real_spectrum_value.setProperty("role", "muted")
        self.real_spectrum_value.setWordWrap(True)
        layout.addLayout(controls)
        layout.addWidget(self.real_spectrum_value)

        self.real_data_status = QLabel("No real-data source selected.")
        self.real_data_status.setProperty("role", "muted")
        self.real_data_status.setWordWrap(True)
        self.real_data_status.setToolTip(
            str(Path(os.environ.get("FER_REAL_DATA_CSV", REAL_DATA_CSV_PATH)))
        )
        layout.addWidget(self.real_data_status)
        if web_engine_view is None:
            self.real_plot_view = QLabel(
                "Qt WebEngine is unavailable. Install the complete PySide6 package "
                "to display real-data plots."
            )
            self.real_plot_view.setWordWrap(True)
        else:
            self.real_plot_view = web_engine_view()
            self.real_host = PlotlyHost(self.real_plot_view, self.plot_document)
        layout.addWidget(self.real_plot_view, stretch=1)
        self.tabs.addTab(page, "Real Data")

        configured_source = Path(os.environ.get("FER_REAL_DATA_CSV", REAL_DATA_CSV_PATH))
        if self.auto_load_real_data and configured_source.exists():
            self._load_real_data(configured_source)

    def _set_real_data_path(self, path):
        self.real_data_path = Path(path)
        self.real_data_status.setText(
            f"Selected real-data source:\n{self.real_data_path}"
        )
        self._load_real_data(self.real_data_path)

    def _load_real_data(self, path):
        try:
            self.real_spectra = load_real_data(path, rf_mapping=REAL_DATA_RF_MAPPING)
        except (FileNotFoundError, ValueError, OSError) as error:
            self.real_spectra = []
            self.overlay_spectrum.clear()
            self.compare_button.setEnabled(False)
            self.real_spectrum_value.setText("No spectrum selected")
            if self.real_host is not None:
                import plotly.graph_objects as go
                self.real_host.update(go.Figure())
            self._render_simulated_plot()
            self.real_data_status.setText(f"Could not load real data: {error}")
            if hasattr(self, "peak_analysis"):
                self.peak_analysis.refresh_inputs()
            return
        self.real_data_path = Path(path)
        self.real_spectrum_slider.blockSignals(True)
        self.real_spectrum_slider.setMaximum(len(self.real_spectra) - 1)
        self.real_spectrum_slider.setValue(0)
        self.real_spectrum_slider.blockSignals(False)
        self.real_spectrum_index.blockSignals(True)
        self.real_spectrum_index.setRange(1, max(len(self.real_spectra), 1))
        self.real_spectrum_index.setValue(1)
        self.real_spectrum_index.blockSignals(False)
        self.overlay_spectrum.blockSignals(True)
        self.overlay_spectrum.clear()
        self.overlay_spectrum.addItems([item.path.name for item in self.real_spectra])
        self.overlay_spectrum.blockSignals(False)
        self.compare_button.setEnabled(bool(self.real_spectra))
        self.overlay_enabled.setEnabled(bool(self.real_spectra))
        self.real_data_status.setText(
            f"Loaded {len(self.real_spectra)} real spectra from:\n{path}"
        )
        self._render_real_plot()
        if hasattr(self, "peak_analysis"):
            self.peak_analysis.refresh_inputs()

    def _render_real_plot(self, *_):
        if not self.real_spectra:
            return
        import plotly.graph_objects as go

        spectrum = self.real_spectra[self.real_spectrum_slider.value()]
        self.overlay_spectrum.setCurrentIndex(self.real_spectrum_slider.value())
        if self.overlay_enabled.isChecked() and self.simulated_view_type.currentText().endswith("trace"):
            self._render_simulated_plot()
        data = spectrum.data
        rf_label = "unknown" if spectrum.rf_amplitude is None else f"{spectrum.rf_amplitude:.2f} V peak"
        self.real_spectrum_value.setText(f"{spectrum.path.name} | RF {rf_label}")
        if self.real_host is None:
            return
        figure = go.Figure(go.Scatter(
            x=data["bias (mV)"],
            y=data["lockin-x (mV)"],
            mode="lines",
            line={"color": "#ff9988"},
        ))
        figure.update_layout(
            title=f"Real FER spectrum: {spectrum.path.name}",
            xaxis_title="Bias (mV)",
            yaxis_title="lock-in X (mV)",
        )
        self._style_plot(figure)
        self.real_host.update(figure)

    def _compare_with_simulation(self):
        if self.simulated_data is None:
            self._select_simulation_for_plot()
        if self.simulated_data is None:
            return
        if not self.simulated_view_type.currentText().endswith("trace"):
            self.simulated_view_type.setCurrentText("Constant-current dI/dV trace")
        self.overlay_enabled.setChecked(True)
        self.tabs.setCurrentWidget(self.simulation_page)

    def _select_real_data_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select real-data CSV",
            os.environ.get("FER_REAL_DATA_CSV", REAL_DATA_CSV_PATH),
            "CSV files (*.csv);;All files (*)",
        )
        if path:
            self._set_real_data_path(path)

    def _select_real_data_directory(self):
        path = QFileDialog.getExistingDirectory(
            self,
            "Select folder containing real-data CSV files",
            os.environ.get("FER_REAL_DATA_CSV", REAL_DATA_CSV_PATH),
        )
        if path:
            self._set_real_data_path(path)

    def _build_simulated_data_tab(self, web_engine_view):
        page, page_layout = self._page("Simulated data")
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        page_layout.addWidget(splitter, stretch=1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumHeight(64)
        controls_page = QWidget()
        layout = QVBoxLayout(controls_page)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.setContentsMargins(0, 0, 4, 0)
        scroll.setWidget(controls_page)
        splitter.addWidget(scroll)
        self.simulation_page = page
        controls = QHBoxLayout()

        select = QPushButton("Open simulation HDF5")
        select.setIcon(self.style().standardIcon(QStyle.SP_DialogOpenButton))
        select.clicked.connect(self._select_simulation_for_plot)
        controls.addWidget(select)

        self.simulated_view_type = QComboBox()
        self.simulated_view_type.addItems([
            "Current surface",
            "Current heatmap",
            "Tunneling probability heatmap",
            "Tunneling probability surface",
            "Fixed-height dI/dV heatmap",
            "Constant-current dI/dV heatmap",
            "Constant-current dI/dV trace",
            "Constant-current dZ/dV heatmap",
            "Constant-current dZ/dV trace",
        ])
        self.simulated_view_type.currentTextChanged.connect(self._render_simulated_plot)
        self.simulated_view_type.setMinimumWidth(285)
        controls.addWidget(QLabel("Plot"))
        controls.addWidget(self.simulated_view_type)
        controls.addStretch()
        layout.addLayout(controls)

        self.overlay_controls = QWidget()
        overlay_row = QHBoxLayout(self.overlay_controls)
        overlay_row.setContentsMargins(0, 0, 0, 0)
        self.overlay_enabled = QCheckBox("Overlay measured spectrum")
        self.overlay_enabled.toggled.connect(self._render_simulated_plot)
        overlay_row.addWidget(self.overlay_enabled)
        self.overlay_spectrum = QComboBox()
        self.overlay_spectrum.setAccessibleName("Measured spectrum to overlay")
        self.overlay_spectrum.setPlaceholderText("No measured spectra loaded")
        self.overlay_spectrum.currentIndexChanged.connect(
            lambda index: self.real_spectrum_slider.setValue(index) if index >= 0 else None
        )
        overlay_row.addWidget(self.overlay_spectrum, stretch=1)
        measured = QPushButton("Open Real Data tab")
        measured.clicked.connect(lambda: self.tabs.setCurrentWidget(self.measured_page))
        overlay_row.addWidget(measured)
        layout.addWidget(self.overlay_controls)
        self.overlay_controls.hide()

        self.axis_controls = QWidget()
        axis_controls = QHBoxLayout(self.axis_controls)
        axis_controls.setContentsMargins(0, 0, 0, 0)
        self.simulated_x_axis = QComboBox()
        self.simulated_y_axis = QComboBox()
        for selector in (self.simulated_x_axis, self.simulated_y_axis):
            selector.addItems(["Bias", "Tip height"])
        self.simulated_y_axis.setCurrentText("Tip height")
        self.simulated_x_axis.currentTextChanged.connect(
            lambda _: self._update_simulated_axes(self.simulated_x_axis, self.simulated_y_axis)
        )
        self.simulated_y_axis.currentTextChanged.connect(
            lambda _: self._update_simulated_axes(self.simulated_y_axis, self.simulated_x_axis)
        )
        axis_controls.addWidget(QLabel("X axis"))
        axis_controls.addWidget(self.simulated_x_axis)
        axis_controls.addWidget(QLabel("Y axis"))
        axis_controls.addWidget(self.simulated_y_axis)
        axis_controls.addWidget(QLabel("Color scale"))
        self.simulated_color_scale = QComboBox()
        self.simulated_color_scale.addItems(["Linear", "Log10"])
        self.simulated_color_scale.setCurrentText("Log10")
        self.simulated_color_scale.currentTextChanged.connect(self._render_simulated_plot)
        axis_controls.addWidget(self.simulated_color_scale)
        axis_controls.addWidget(QLabel("Color range"))
        self.simulated_color_range = QComboBox()
        self.simulated_color_range.addItems(["Full", "Clip 1%", "Clip 5%", "Manual"])
        self.simulated_color_range.setToolTip(
            "Clip ignores the given fraction of extreme pixels at each end; "
            "Manual limits are in the plotted (possibly log10) units"
        )
        self.simulated_color_range.currentTextChanged.connect(self._render_simulated_plot)
        axis_controls.addWidget(self.simulated_color_range)
        self.simulated_color_min = QLineEdit()
        self.simulated_color_max = QLineEdit()
        for editor, name in ((self.simulated_color_min, "min"), (self.simulated_color_max, "max")):
            editor.setPlaceholderText(name)
            editor.setFixedWidth(80)
            editor.setValidator(QDoubleValidator())
            editor.editingFinished.connect(self._render_simulated_plot)
            axis_controls.addWidget(editor)
        axis_controls.addStretch()
        layout.addWidget(self.axis_controls)

        rf_controls = QHBoxLayout()
        rf_label = QLabel("RF amplitude")
        rf_label.setMinimumWidth(120)
        rf_controls.addWidget(rf_label)
        self.simulated_rf_slider = QSlider()
        self.simulated_rf_slider.setOrientation(Qt.Horizontal)
        self.simulated_rf_slider.setMinimum(0)
        self.simulated_rf_slider.setMaximum(0)
        self.simulated_rf_slider.setTracking(False)
        self.simulated_rf_slider.valueChanged.connect(self._render_simulated_plot)
        rf_controls.addWidget(self.simulated_rf_slider, stretch=1)
        self.simulated_rf_value = self._slider_value_editor(
            lambda: self._snap_slider_to_value(
                self.simulated_rf_slider, self.simulated_rf_value,
                None if self.simulated_data is None else self.simulated_data.rf_amplitude,
                fmt="{:.4g} V",
            )
        )
        rf_controls.addWidget(self.simulated_rf_value)
        layout.addLayout(rf_controls)

        self.simulated_energy_controls = QWidget()
        energy_controls = QHBoxLayout(self.simulated_energy_controls)
        energy_controls.setContentsMargins(0, 0, 0, 0)
        energy_label = QLabel("Electron energy")
        energy_label.setMinimumWidth(120)
        energy_controls.addWidget(energy_label)
        self.simulated_energy_slider = QSlider(Qt.Orientation.Horizontal)
        self.simulated_energy_slider.setMaximum(0)
        self.simulated_energy_slider.setTracking(False)
        self.simulated_energy_slider.valueChanged.connect(self._render_simulated_plot)
        energy_controls.addWidget(self.simulated_energy_slider, stretch=1)
        self.simulated_energy_value = self._slider_value_editor(
            lambda: self._snap_slider_to_value(
                self.simulated_energy_slider, self.simulated_energy_value,
                None if self.simulated_data is None else self.simulated_data.energy,
                fmt="{:.4g} eV",
            )
        )
        energy_controls.addWidget(self.simulated_energy_value)
        self.simulated_energy_controls.hide()
        layout.addWidget(self.simulated_energy_controls)
        self.transmission_source = None
        self.transmission_slice_cache = None

        self.simulated_setpoint_controls = QWidget()
        setpoint_controls = QHBoxLayout(self.simulated_setpoint_controls)
        setpoint_controls.setContentsMargins(0, 0, 0, 0)
        setpoint_label = QLabel("Current setpoint")
        setpoint_label.setMinimumWidth(120)
        setpoint_controls.addWidget(setpoint_label)
        self.simulated_current_slider = QSlider()
        self.simulated_current_slider.setOrientation(Qt.Horizontal)
        self.simulated_current_slider.setMinimum(0)
        self.simulated_current_slider.setMaximum(0)
        self.simulated_current_slider.valueChanged.connect(
            self._render_simulated_plot
        )
        self.simulated_current_slider.setToolTip(
            "Setpoint |I| from 1e-12 to 1e-6, applied to stored current values "
            "(simulation current is normalized: 1 model unit is shown as 1 A)"
        )
        setpoint_controls.addWidget(self.simulated_current_slider, stretch=1)
        self.simulated_current_value = self._slider_value_editor(
            lambda: self._snap_slider_to_value(
                self.simulated_current_slider, self.simulated_current_value,
                self.constant_current_targets, fmt="{:.3e} A", log=True,
            )
        )
        setpoint_controls.addWidget(self.simulated_current_value)
        layout.addWidget(self.simulated_setpoint_controls)

        self.constant_current_status = QLabel("")
        self.constant_current_status.setProperty("role", "muted")
        self.constant_current_status.setWordWrap(True)
        layout.addWidget(self.constant_current_status)

        self.simulated_status = QLabel("Select a simulation HDF5 file to begin.")
        self.simulated_status.setProperty("role", "muted")
        self.simulated_status.setWordWrap(True)
        layout.addWidget(self.simulated_status)

        if web_engine_view is None:
            self.simulated_plot_view = QLabel(
                "Qt WebEngine is unavailable. Install the complete PySide6 package "
                "to display interactive Plotly plots."
            )
            self.simulated_plot_view.setWordWrap(True)
        else:
            self.simulated_plot_view = web_engine_view()
            self.simulated_host = PlotlyHost(self.simulated_plot_view, self.plot_document)
        self.simulated_plot_view.setMinimumHeight(100)
        splitter.addWidget(self.simulated_plot_view)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([196, 400])
        splitter.handle(1).setToolTip("Drag to resize controls and plot")
        self.tabs.addTab(page, "Simulated Data")

    def _slider_value_editor(self, on_commit):
        editor = QLineEdit("n/a")
        editor.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        editor.setFixedWidth(110)
        # Keep slider rows as short as the former labels so small windows retain plot height.
        editor.setStyleSheet("padding: 1px 6px; min-height: 0px; color: #8ee4c6; font-weight: 600;")
        editor.setToolTip("Type a value and press Enter; snaps to the nearest grid point")
        editor.editingFinished.connect(on_commit)
        return editor

    def _snap_slider_to_value(self, slider, editor, values, fmt, log=False):
        if values is None or not len(values):
            editor.setText("n/a")
            return
        grid = np.asarray(values, dtype=float)
        match = re.match(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", editor.text())
        target = float(match.group(1)) if match else None
        if target is not None and (not log or target > 0):
            distance = np.abs(np.log10(grid) - np.log10(target)) if log else np.abs(grid - target)
            slider.setValue(int(np.nanargmin(distance)))
        editor.setText(fmt.format(grid[slider.value()]))

    def _update_simulated_axes(self, changed, other):
        other.blockSignals(True)
        other.setCurrentText("Tip height" if changed.currentText() == "Bias" else "Bias")
        other.blockSignals(False)
        self._render_simulated_plot()

    def _select_simulation_for_plot(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select simulation artifact", "", "HDF5 files (*.h5)"
        )
        if not path:
            return
        self.load_artifact(path)

    def load_artifact(self, path):
        self.constant_current_cache.clear()
        self.current_array = None
        self.transmission_source = None
        self.transmission_slice_cache = None
        self.constant_current_status.clear()
        self.simulated_energy_value.setText("n/a")
        try:
            self.simulated_data = load_simulation(path)
            self.current_array = build_current_array(self.simulated_data.current, self.simulated_data.voltage)
        except (FileNotFoundError, ValueError, OSError) as error:
            self.simulated_data = None
            self.simulated_status.setText(f"Could not load simulation: {error}")
            self.constant_current_targets = np.array([], dtype=np.float64)
            self.peak_analysis.refresh_inputs()
            return

        self.current_artifact = Path(path)
        self.constant_current_cache.clear()
        self.constant_current_targets = np.logspace(-12, -6, 601)
        self.simulated_current_slider.blockSignals(True)
        self.simulated_current_slider.setMaximum(self.constant_current_targets.size - 1)
        self.simulated_current_slider.setValue(self.constant_current_targets.size // 2)
        self.simulated_current_slider.blockSignals(False)
        self.simulated_rf_slider.blockSignals(True)
        self.simulated_rf_slider.setMaximum(
            self.simulated_data.rf_amplitude.size - 1
        )
        self.simulated_rf_slider.setValue(0)
        self.simulated_rf_slider.blockSignals(False)
        self.simulated_energy_slider.blockSignals(True)
        energy = self.simulated_data.energy
        self.simulated_energy_slider.setMaximum(energy.size - 1 if energy is not None else 0)
        self.simulated_energy_slider.setValue(0)
        self.simulated_energy_slider.blockSignals(False)
        self.simulated_status.setText(
            f"Loaded {self.simulated_data.path.name}: "
            f"{self.simulated_data.current.shape}"
        )
        self._render_simulated_plot()
        self.peak_analysis.refresh_inputs()

    def _render_simulated_plot(self, *_):
        plot_type = self.simulated_view_type.currentText()
        trace_view = plot_type.endswith("trace")
        self.overlay_controls.setVisible(trace_view)
        self.axis_controls.setVisible(not trace_view)
        self.overlay_enabled.setEnabled(bool(self.real_spectra))
        self.overlay_spectrum.setEnabled(bool(self.real_spectra) and self.overlay_enabled.isChecked())
        probability_view = plot_type.startswith("Tunneling probability")
        constant_current_view = plot_type.startswith("Constant-current")
        grid_heatmap = plot_type in (
            "Current heatmap", "Tunneling probability heatmap", "Fixed-height dI/dV heatmap",
        )
        for selector in (self.simulated_x_axis, self.simulated_y_axis):
            selector.setEnabled(grid_heatmap)
        self.simulated_color_scale.setEnabled(not constant_current_view)
        self.simulated_energy_controls.setVisible(probability_view)
        self.simulated_energy_slider.setEnabled(
            probability_view and self.simulated_data is not None and self.simulated_data.energy is not None
        )
        self.simulated_current_slider.setEnabled(constant_current_view)
        color_mapped = "heatmap" in plot_type or "surface" in plot_type
        manual_range = color_mapped and self.simulated_color_range.currentText() == "Manual"
        self.simulated_color_range.setEnabled(color_mapped)
        for editor in (self.simulated_color_min, self.simulated_color_max):
            editor.setEnabled(manual_range)
        self.simulated_setpoint_controls.setVisible(constant_current_view)
        if not constant_current_view:
            self.constant_current_status.clear()
        if self.simulated_data is None:
            return

        import plotly.graph_objects as go

        data = self.simulated_data
        rf_index = self.simulated_rf_slider.value()
        rf_value = data.rf_amplitude[rf_index]
        self.simulated_rf_value.setText(f"{rf_value:.4g} V")
        if self.simulated_host is None:
            return
        constant_quantity = "dZ/dV" if "dZ/dV" in plot_type else "dI/dV"
        constant_label = "dZ/dV (nm/V)" if constant_quantity == "dZ/dV" else "dI/dV"
        if constant_current_view and plot_type.endswith("heatmap"):
            plot_values, title = self._constant_current_heatmap_data(constant_quantity)
            if plot_values is None:
                return
        elif constant_current_view:
            heatmap_values, heatmap_title = self._constant_current_heatmap_data(constant_quantity)
            if heatmap_values is None:
                return
            plot_values = heatmap_values[rf_index]
            title = (
                f"{constant_quantity} vs bias at constant current "
                f"{self.simulated_current_value.text()}"
            )
        else:
            if probability_view:
                try:
                    plot_values, energy, source_label = self._simulated_transmission_data(rf_index)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    self.constant_current_status.setText(f"Tunneling probability unavailable: {error}")
                    figure = go.Figure()
                    figure.update_layout(title="Tunneling probability unavailable")
                    self._style_plot(figure)
                    self.simulated_host.update(figure)
                    return
                self.simulated_energy_value.setText(f"{energy:.4g} eV")
                self.constant_current_status.setText(source_label)
                quantity = "T"
                title = f"RF-averaged T: E={energy:.4g} eV, RF={rf_value:.4g} V"
            elif plot_type == "Fixed-height dI/dV heatmap":
                if self.current_array is None:
                    return
                plot_values = self.current_array[:, :, rf_index, 1]
                quantity = "dI/dV"
                title = f"Fixed-height dI/dV at RF amplitude {rf_value:.4g} V"
            else:
                plot_values = data.current[:, :, rf_index]
                quantity = "I"
                title = f"Current at RF amplitude {rf_value:.4g} V"
            color_label = "T (probability)" if probability_view else quantity
            if self.simulated_color_scale.currentText() == "Log10":
                with np.errstate(divide="ignore", invalid="ignore"):
                    plot_values = np.log10(np.abs(plot_values))
                color_label = f"log10(|{quantity}|)"
            plot_values = np.array(plot_values, dtype=float, copy=True)
            plot_values[~np.isfinite(plot_values)] = np.nan

        if grid_heatmap:
            swapped = self.simulated_x_axis.currentText() == "Tip height"
            figure = go.Figure(go.Heatmap(
                z=plot_values.T if swapped else plot_values,
                x=data.z if swapped else data.voltage,
                y=data.voltage if swapped else data.z,
                colorscale="RdBu_r" if quantity == "dI/dV" else "Viridis",
                colorbar={"title": color_label},
                hoverongaps=False,
            ))
            figure.update_layout(
                xaxis_title="Tip height (nm)" if swapped else "Bias voltage (V)",
                yaxis_title="Bias voltage (V)" if swapped else "Tip height (nm)",
            )
        elif plot_type in ("Current surface", "Tunneling probability surface"):
            figure = go.Figure(go.Surface(
                z=plot_values,
                x=data.voltage,
                y=data.z,
                colorscale="Viridis",
                colorbar={"title": color_label},
            ))
            figure.update_layout(
                scene={
                    "xaxis_title": "Bias voltage (V)",
                    "yaxis_title": "Tip height (nm)",
                    "zaxis_title": color_label,
                }
            )
        elif constant_current_view and plot_type.endswith("heatmap"):
            figure = go.Figure(go.Heatmap(
                z=plot_values,
                x=data.voltage,
                y=data.rf_amplitude,
                colorscale="RdBu_r",
                colorbar={"title": constant_label},
            ))
            figure.update_layout(
                xaxis_title="DC bias (V)",
                yaxis_title="RF amplitude (V)",
            )
        else:
            figure = go.Figure(go.Scatter(
                x=data.voltage,
                y=plot_values,
                mode="lines+markers",
                line={"color": "#79c5ff"},
                marker={"size": 4},
            ))
            figure.update_layout(
                xaxis_title="DC bias (V)",
                yaxis_title=constant_label,
            )
            if self.overlay_enabled.isChecked() and self.real_spectra:
                spectrum = self.real_spectra[self.real_spectrum_slider.value()]
                rf_label = "RF unknown" if spectrum.rf_amplitude is None else f"RF {spectrum.rf_amplitude:.4g} V"
                figure.data[0].name = f"Simulated {constant_quantity} | RF {rf_value:.4g} V"
                figure.add_scatter(x=spectrum.data["bias (V)"], y=spectrum.data["lockin-x (mV)"],
                                   name=f"Measured: {spectrum.path.name} | {rf_label}",
                                   mode="lines", line={"color": "#ff9988"}, yaxis="y2")
                figure.update_layout(yaxis2={"title": "Lock-in X (mV)", "overlaying": "y",
                                             "side": "right", "showgrid": False, "automargin": True},
                                     legend={"orientation": "h", "y": -0.22})
        if color_mapped:
            zmin, zmax = self._simulated_color_limits(plot_values)
            if zmin is not None:
                if plot_type.endswith("surface"):
                    figure.update_traces(cmin=zmin, cmax=zmax)
                else:
                    figure.update_traces(zmin=zmin, zmax=zmax)
        figure.update_layout(title=title)
        if grid_heatmap:
            figure.update_layout(margin={"l": 56, "r": 30, "t": 40, "b": 40})
        self._style_plot(figure)
        self.simulated_host.update(figure)
        self.simulated_plot_type = plot_type

    def _simulated_color_limits(self, values):
        """Return (zmin, zmax) for the selected color range; editors mirror the automatic range."""
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        mode = self.simulated_color_range.currentText()
        if mode == "Manual":
            try:
                zmin = float(self.simulated_color_min.text())
                zmax = float(self.simulated_color_max.text())
            except ValueError:
                return None, None
            return (zmin, zmax) if zmin < zmax else (None, None)
        if not finite.size:
            return None, None
        clip = {"Clip 1%": 1.0, "Clip 5%": 5.0}.get(mode, 0.0)
        zmin, zmax = (float(limit) for limit in np.percentile(finite, [clip, 100 - clip]))
        self.simulated_color_min.setText(f"{zmin:.4g}")
        self.simulated_color_max.setText(f"{zmax:.4g}")
        return (zmin, zmax) if clip and zmin < zmax else (None, None)

    def _simulated_transmission_data(self, rf_index):
        data = self.simulated_data
        if data is None:
            raise ValueError("Load a simulation artifact first")
        if data.energy is None:
            raise ValueError("The artifact has no electron-energy dataset (E)")
        energy_index = self.simulated_energy_slider.value()
        energy = float(data.energy[energy_index])
        if self.transmission_source is None:
            self.transmission_source = simulation_transmission_source(data)
        source, source_label = self.transmission_source
        key = (rf_index, energy_index)
        if self.transmission_slice_cache is None or self.transmission_slice_cache[0] != key:
            nodes = chebyshev_phases(data.metadata.get("n_cheb", 32))
            _, _, values = requested_transmission_grid(
                source, (data.z, data.voltage, data.rf_amplitude, data.energy),
                "V", "Z", {"A": data.rf_amplitude[rf_index], "E": energy}, nodes,
            )
            self.transmission_slice_cache = (key, values)
        return self.transmission_slice_cache[1], energy, source_label

    @staticmethod
    def _style_plot(figure):
        figure.update_layout(
            template="plotly_dark",
            font={"family": "Segoe UI, sans-serif", "size": 13, "color": "#e3ece7"},
            title={"font": {"size": 16}, "x": 0.02, "xanchor": "left"},
            paper_bgcolor="#202426",
            plot_bgcolor="#191d1e",
            margin={"l": 56, "r": 30, "t": 54, "b": 50},
            xaxis={"automargin": True, "gridcolor": "#3c4542", "zerolinecolor": "#58635d"},
            yaxis={"automargin": True, "gridcolor": "#3c4542", "zerolinecolor": "#58635d"},
        )

    def _constant_current_heatmap_data(self, quantity="dI/dV"):
        if self.constant_current_targets.size == 0:
            return None, ""
        index = self.simulated_current_slider.value()
        target = float(self.constant_current_targets[index])
        self.simulated_current_value.setText(f"{target:.3e} A")
        if index not in self.constant_current_cache:
            result = constant_current_slice(
                target, self.simulated_data.z, self.current_array,
            )
            self.constant_current_cache[index] = (
                result[..., 0].T,
                result[..., 1].T,
            )
            if len(self.constant_current_cache) > self.constant_current_cache_limit:
                self.constant_current_cache.popitem(last=False)
        self.constant_current_cache.move_to_end(index)
        height_values, derivative_values = self.constant_current_cache[index]
        valid = np.isfinite(derivative_values)
        finite_heights = height_values[np.isfinite(height_values)]
        height_status = (
            f" Z range: {finite_heights.min():.3f}-{finite_heights.max():.3f} nm."
            if finite_heights.size else ""
        )
        self.constant_current_status.setText(
            f"Valid constant-current cells: {valid.sum()}/{valid.size}."
            + height_status
        )
        if quantity == "dZ/dV":
            voltage = self.simulated_data.voltage
            derivative_values = np.vstack([_finite_gradient(voltage, row) for row in height_values])
        return (
            derivative_values,
            f"{quantity} at constant current {target:.3e}",
        )

    def _choose_output(self):
        directory = QFileDialog.getExistingDirectory(self, "Choose output directory")
        if directory:
            self.output.setText(directory)

    def _select_artifact(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select simulation artifact", "", "HDF5 files (*.h5)"
        )
        if path:
            self.current_artifact = Path(path)
            self.status.append(f"Selected artifact: {path}")

    def _run_simulation(self):
        if self.thread is not None:
            self._cancel_simulation()
            return
        if self._close_requested:
            return
        values = dict(
            n_E=self.n_E.value(),
            n_V=self.n_V.value(),
            n_Z=self.n_Z.value(),
            n_A=self.n_A.value(),
            n_cheb=self.n_cheb.value(),
            E_min=self.E_min.value(),
            E_max=self.E_max.value(),
            v_min=self.v_min.value(),
            v_max=self.v_max.value(),
            z_min=self.z_min.value(),
            z_max=self.z_max.value(),
            A_min=self.A_min.value(),
            A_max=self.A_max.value(),
            phi_tip=self.phi_tip.value(),
            phi_samp=self.phi_samp.value(),
            E_F_tip=self.E_F_tip.value(),
            E_F_samp=self.E_F_samp.value(),
            use_lut=self.use_lut.currentData(),
            dc_table=self.dc_table.currentData(),
            out=self.output.text(),
        )
        try:
            values.update(self._advanced_simulation_values())
            edits = {name: value for name, value in values.items() if value != self._initial_values[name]}
            config = replace(self.config, **edits)
            config.validate()
        except ValueError as error:
            self.status.append(f"Invalid configuration: {error}")
            return
        self.run_button.setEnabled(False)
        self.run_button.setText("Cancel simulation")
        self.run_button.setIcon(self.style().standardIcon(QStyle.SP_MediaStop))
        self.run_button.setEnabled(True)
        self.statusBar().show()
        self.simulation_progress.setRange(0, 0)
        self.simulation_progress.setFormat("Preparing simulation...")
        self.simulation_progress.show()
        self.status.append("Starting simulation...")
        transmission_method = "LUT" if config.use_lut else "Direct"
        rf_method = "Adaptive DC-current table" if config.dc_table else "Full phase evaluation"
        self.status.append(f"Transmission: {transmission_method}. RF averaging: {rf_method}.")
        if config.use_lut:
            self.status.append("LUT cache: compatibility check and automatic build/reuse.")
        self.thread = QThread(self)
        self.worker = SimulationWorker(config, Event())
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.completed.connect(self._simulation_completed)
        self.worker.failed.connect(self._simulation_failed)
        self.worker.cancelled.connect(self._simulation_cancelled)
        self.worker.progress.connect(self._simulation_progress)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self._thread_finished)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def _cancel_simulation(self):
        if self.worker is None or self.worker.cancel_event.is_set():
            return
        self.worker.cancel_event.set()
        self.run_button.setText("Stopping...")
        self.run_button.setEnabled(False)
        self.status.append("Stopping simulation after the active calculation checkpoint...")

    def _simulation_progress(self, stage, completed, total):
        self.simulation_progress.setRange(0, total)
        self.simulation_progress.setValue(completed)
        self.simulation_progress.setFormat(f"{stage}: %v/%m")

    def _simulation_completed(self, artifact):
        self.current_artifact = Path(artifact)
        self.status.append(f"Simulation complete: {artifact}")
        if not self._close_requested:
            self.load_artifact(artifact)
            if self.simulated_data is not None:
                metadata = self.simulated_data.metadata
                cache_status = metadata.get("lut_cache_status")
                if cache_status in ("built", "reused"):
                    self.status.append(f"LUT cache: {cache_status} ({metadata.get('lut_file', '')}).")

    def _simulation_failed(self, message):
        self.status.append(f"Simulation failed: {message}")

    def _simulation_cancelled(self):
        self.status.append("Simulation cancelled.")

    def _thread_finished(self):
        self.simulation_progress.hide()
        self.statusBar().hide()
        self.run_button.setText("Run simulation")
        self.run_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.run_button.setEnabled(not self._close_requested)
        self.worker = None
        self.thread = None
        if self._close_requested:
            self.close()

    def closeEvent(self, event):
        if self.thread is not None and self.thread.isRunning():
            self._close_requested = True
            self.run_button.setEnabled(False)
            self.status.append("Waiting for the simulation to finish before closing.")
            event.ignore()
            return
        self.peak_analysis.close()
        for host in (self.simulated_host, self.real_host, self.science.host):
            if host is not None:
                host.close()
        if self.plot_document is not None:
            self.plot_document.close()
            self.plot_document = None
        super().closeEvent(event)

