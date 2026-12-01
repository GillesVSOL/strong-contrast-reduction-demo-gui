#!/usr/bin/env python3
"""Standalone layer contrast processing explorer (Python 3.10+).

Install: python -m pip install customtkinter matplotlib numpy
Run:     python layer_contrast_gui.py
Check:   python layer_contrast_gui.py --self-test

Plots independent detail-layer response curves, not an image decomposition.
No VSOLImage dependency. No percentile normalization. All magnitudes are raw.
Global sliders SET the corresponding parameter on every active layer.
Vertical sliders are grouped by parameter, with ALL followed by each layer.
Strong Contrast Limit uses StrongContrastLimitStart,
StrongContrastLimitEnd, and StrongContrastLimitMinSlope. Weak Contrast Boost
uses an anchored gain curve defined by peak gain, peak position, and end
position. Both weak-boost position controls are constrained by the strong
limit start for the same layer.
"""

from dataclasses import dataclass, asdict, replace
import argparse
import math
import sys

import numpy as np


@dataclass
class Layer:
    StrongContrastLimitStart: float = 2.0
    StrongContrastLimitEnd: float = 4.0
    StrongContrastLimitMinSlope: float = 0.0
    WeakContrastBoostPeakGain: float = 1.5
    WeakContrastBoostPeakPosition: float = 1.0
    WeakContrastBoostEndPosition: float = 2.0


def layer_gain(x, layer):
    """Return output/input gain by integrating a nonnegative output slope.

    t = clip((abs(x) - StrongContrastLimitStart) /
             (StrongContrastLimitEnd - StrongContrastLimitStart), 0, 1)
    slope = (StrongContrastLimitMinSlope
             + (1 - StrongContrastLimitMinSlope) * (1 - 3*t**2 + 2*t**3))
    Its integral has a linear tail with slope StrongContrastLimitMinSlope and no reversal.
    At zero, gain is defined by its limit, 1. Signed output is x * gain.
    """
    if (not all(math.isfinite(v) for v in (
            layer.StrongContrastLimitStart, layer.StrongContrastLimitEnd,
            layer.StrongContrastLimitMinSlope))
            or not 0 <= layer.StrongContrastLimitStart <= layer.StrongContrastLimitEnd
            or not 0 <= layer.StrongContrastLimitMinSlope <= 1):
        raise ValueError("Require 0 <= start x <= end x and 0 <= minimum slope <= 1, all finite.")
    magnitude = np.abs(np.asarray(x, dtype=np.float64))
    if not np.all(np.isfinite(magnitude)):
        raise ValueError("Detail values must be finite.")
    if layer.StrongContrastLimitStart == layer.StrongContrastLimitEnd:
        ratio = np.divide(
            layer.StrongContrastLimitStart, magnitude, out=np.ones_like(magnitude),
            where=magnitude > layer.StrongContrastLimitStart)
        gain = (layer.StrongContrastLimitMinSlope
                + (1 - layer.StrongContrastLimitMinSlope) * ratio)
        return np.where(magnitude <= layer.StrongContrastLimitStart, 1.0, gain)
    # Clip before division to avoid overflow for huge inputs and narrow spans.
    position = np.clip(magnitude, layer.StrongContrastLimitStart, layer.StrongContrastLimitEnd)
    t = ((position - layer.StrongContrastLimitStart)
         / (layer.StrongContrastLimitEnd - layer.StrongContrastLimitStart))
    # Integral of smoothstep's complement, factored to avoid large powers of x.
    retained = (layer.StrongContrastLimitStart
                + (position - layer.StrongContrastLimitStart) * (1 - t**2 + 0.5 * t**3))
    ratio = np.divide(retained, magnitude, out=np.ones_like(magnitude),
                      where=magnitude > layer.StrongContrastLimitStart)
    gain = (layer.StrongContrastLimitMinSlope
            + (1 - layer.StrongContrastLimitMinSlope) * ratio)
    return np.where(magnitude <= layer.StrongContrastLimitStart, 1.0, gain)


def limit_weak_positions(layer, maximum):
    """Keep weak-boost positions ordered and no greater than the strong start."""
    if maximum <= 0:
        return replace(layer, WeakContrastBoostPeakPosition=0.0,
                       WeakContrastBoostEndPosition=0.0)
    gap = maximum * 1e-4
    end = min(max(layer.WeakContrastBoostEndPosition, 2 * gap), maximum)
    peak = min(max(layer.WeakContrastBoostPeakPosition, gap), end - gap)
    peak_gain = min(layer.WeakContrastBoostPeakGain, math.nextafter(end / peak, 0.0))
    return replace(layer, WeakContrastBoostPeakPosition=peak,
                   WeakContrastBoostEndPosition=end,
                   WeakContrastBoostPeakGain=peak_gain)


def adjust_control(layer, key, value, maximum):
    """Set the floor or endpoint; moving the start may raise the end, not vice versa."""
    if key not in ("StrongContrastLimitStart", "StrongContrastLimitEnd",
                   "StrongContrastLimitMinSlope"):
        raise ValueError("Unknown control.")
    if not math.isfinite(value) or not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("Control and slider maximum must be finite; maximum > 0.")
    if key == "StrongContrastLimitMinSlope":
        adjusted = replace(layer, StrongContrastLimitMinSlope=min(max(value, 0.0), 1.0))
        return limit_weak_positions(adjusted, layer.StrongContrastLimitStart)
    gap = maximum * 1e-4
    start, end = layer.StrongContrastLimitStart, layer.StrongContrastLimitEnd
    if key == "StrongContrastLimitStart":
        start = min(max(value, 0.0), maximum - gap)
        end = max(end, start + gap)
    else:
        end = min(max(value, 0.0), maximum)
        end = max(end, start)
    adjusted = replace(layer, StrongContrastLimitStart=start, StrongContrastLimitEnd=end)
    return limit_weak_positions(adjusted, start)


def weak_boost_gain(x, layer):
    """Return a smooth weak-boost gain anchored at 1 for zero detail."""
    values = np.abs(np.asarray(x, dtype=np.float64))
    parameters = (
        layer.WeakContrastBoostPeakGain,
        layer.WeakContrastBoostPeakPosition,
        layer.WeakContrastBoostEndPosition,
    )
    peak_gain, peak_position, end_position = parameters
    if not all(math.isfinite(value) for value in parameters):
        raise ValueError("Weak boost parameters must be finite.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Detail values must be finite.")
    if peak_gain < 1:
        raise ValueError("Weak boost peak gain must be at least 1.")
    if peak_position == end_position == 0:
        return np.ones_like(values)
    if (not 0 < peak_position < end_position
            or peak_gain * peak_position > end_position):
        raise ValueError("Weak boost positions must be ordered and its peak must rejoin the identity.")

    peak_output = peak_position * peak_gain
    second_secant = (end_position - peak_output) / (end_position - peak_position)
    peak_output_slope = min(peak_gain, 3 * second_secant)
    end_output_slope = min(1.0, 3 * second_secant)

    def hermite(position, x0, x1, y0, y1, slope0, slope1):
        width = x1 - x0
        t = np.clip((position - x0) / width, 0, 1)
        t2, t3 = t * t, t * t * t
        return ((2 * t3 - 3 * t2 + 1) * y0
                + (t3 - 2 * t2 + t) * width * slope0
                + (-2 * t3 + 3 * t2) * y1
                + (t3 - t2) * width * slope1)

    first_output = hermite(values, 0, peak_position, 0, peak_output, 1, peak_gain)
    second_output = hermite(
        values, peak_position, end_position, peak_output, end_position,
        peak_output_slope, end_output_slope)
    output = np.where(values <= peak_position, first_output, second_output)
    output = np.where(values >= end_position, values, output)
    return np.divide(output, values, out=np.ones_like(values), where=values > 0)


def adjust_weak_control(layer, key, value, maximum):
    """Adjust a weak-boost parameter while enforcing its position ceiling."""
    keys = {
        "WeakContrastBoostPeakGain", "WeakContrastBoostPeakPosition",
        "WeakContrastBoostEndPosition",
    }
    if key not in keys:
        raise ValueError("Unknown weak-boost control.")
    if not math.isfinite(value) or not math.isfinite(maximum) or maximum < 0:
        raise ValueError("Control and slider maximum must be finite; maximum >= 0.")
    if key == "WeakContrastBoostPeakGain":
        if layer.WeakContrastBoostPeakPosition == 0:
            return layer
        maximum_gain = min(
            3.0,
            math.nextafter(
                layer.WeakContrastBoostEndPosition / layer.WeakContrastBoostPeakPosition, 0.0))
        return replace(layer, **{
            key: min(max(value, 1.0), maximum_gain),
        })
    if maximum == 0:
        return limit_weak_positions(layer, maximum)

    gap = maximum * 1e-4
    peak = layer.WeakContrastBoostPeakPosition
    end = layer.WeakContrastBoostEndPosition
    if key == "WeakContrastBoostPeakPosition":
        upper = min(maximum - gap, end - gap,
                    math.nextafter(end / layer.WeakContrastBoostPeakGain, 0.0))
        peak = min(max(value, gap), upper)
        return replace(layer, WeakContrastBoostPeakPosition=peak)
    else:
        minimum_end = max(
            peak + gap,
            math.nextafter(peak * layer.WeakContrastBoostPeakGain, math.inf))
        end = min(max(value, minimum_end), maximum)
        return replace(layer, WeakContrastBoostEndPosition=end)


def effective_gain(x, layer, strong_enabled, weak_enabled):
    """Apply weak boosting before strong limiting for the composite response."""
    values = np.asarray(x, dtype=np.float64)
    gain = np.ones_like(values)
    if weak_enabled:
        gain *= weak_boost_gain(values, layer)
    if strong_enabled:
        gain *= layer_gain(np.abs(values) * gain, layer)
    return gain


def create_app():
    # Deferred imports allow --self-test without GUI packages or a display.
    import customtkinter as ctk
    from tkinter import filedialog, messagebox
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.colors import LinearSegmentedColormap

    ctk.set_appearance_mode("dark")
    colors = {
        "background": "#18191c",
        "panel": "#25262b",
        "raised": "#303137",
        "plot": "#202125",
        "text": "#f5f2ee",
        "muted": "#c4c0ba",
        "border": "#606169",
        "track": "#505158",
        "accent": "#4da3ff",
        "hover": "#78b9ff",
        "on_accent": "#071a2d",
        "layer_last": "#d9d9d6",
        "reference": "#a8a8ad",
    }
    layer_palette = LinearSegmentedColormap.from_list(
        "blue_gray", [colors["accent"], colors["layer_last"]])
    scrollbar_colors = {
        "scrollbar_button_color": colors["border"],
        "scrollbar_button_hover_color": colors["muted"],
    }

    class Control(ctk.CTkFrame):
        """Vertical channel strip with a linear parameter scale."""
        def __init__(self, parent, label, value, maximum, command, color=None):
            super().__init__(parent, fg_color="transparent")
            self.command = command
            self.maximum = maximum
            ctk.CTkLabel(self, text=label, width=33, text_color=color or colors["text"],
                         font=ctk.CTkFont(weight="bold")).grid(row=0, column=0)
            options = {"button_color": color or colors["accent"],
                       "progress_color": color or colors["accent"],
                       "button_hover_color": colors["hover"], "fg_color": colors["track"]}
            # CTkSlider needs a nonzero range, so show a placeholder at a zero ceiling.
            self.slider = ctk.CTkSlider(
                self, from_=0, to=maximum if maximum > 0 else 1,
                command=self.changed, orientation="vertical", width=18, height=105,
                state="normal" if maximum > 0 else "disabled", **options)
            self.slider.grid(row=1, column=0, pady=5)
            self.unavailable = ctk.CTkLabel(
                self, text="—", width=18, height=105, text_color=colors["muted"])
            if maximum > 0:
                self.unavailable.grid_remove()
            else:
                self.slider.grid_remove()
                self.unavailable.grid(row=1, column=0, pady=5)
            self.value_label = ctk.CTkLabel(self, text="", width=33, text_color=colors["text"])
            self.value_label.grid(row=2, column=0)
            self.set(value)

        def set(self, value, maximum=None):
            if maximum is not None:
                self.maximum = maximum
                self.slider.configure(to=maximum if maximum > 0 else 1,
                                      state="normal" if maximum > 0 else "disabled")
                if maximum > 0:
                    self.unavailable.grid_remove()
                    self.slider.grid(row=1, column=0, pady=5)
                else:
                    self.slider.grid_remove()
                    self.unavailable.grid(row=1, column=0, pady=5)
            value = round(min(max(float(value), 0.0), self.maximum), 2)
            self.slider.set(value)
            self.value_label.configure(text=f"{value:.2f}")

        def changed(self, value):
            value = round(float(value), 2)
            self.slider.set(value)
            self.value_label.configure(text=f"{value:.2f}")
            self.command(value)

    class App(ctk.CTk):
        def __init__(self):
            super().__init__()
            self.configure(fg_color=colors["background"])
            self.title("Layer contrast · live curve explorer")
            self.geometry("1500x950")
            self.minsize(1200, 750)
            self.layers = [Layer() for _ in range(4)]
            self.global_values = asdict(Layer())
            self.xmax = 4.0
            self.pending = None
            self.global_controls = {"strong": {}, "weak": {}}
            self.layer_controls = {"strong": [{} for _ in self.layers],
                                   "weak": [{} for _ in self.layers]}
            self.grid_columnconfigure(1, weight=1)
            self.grid_rowconfigure(1, weight=1)

            header = ctk.CTkFrame(self, fg_color="transparent")
            header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=20, pady=(16, 8))
            ctk.CTkLabel(header, text="Layer contrast", text_color=colors["text"],
                         font=ctk.CTkFont(size=25, weight="bold")).pack(side="left")
            ctk.CTkLabel(header, text="Raw detail values · no 95th-percentile normalization",
                         text_color=colors["muted"]).pack(side="left", padx=22)

            self.sidebar = ctk.CTkScrollableFrame(self, width=555, fg_color=colors["panel"],
                                                 **scrollbar_colors)
            self.sidebar.grid(row=1, column=0, sticky="nsew", padx=(16, 8), pady=(0, 16))
            self.sidebar.grid_columnconfigure(0, weight=1)
            self.section(self.sidebar, "Layers", 0)
            self.count = ctk.CTkOptionMenu(self.sidebar, values=[str(i) for i in range(1, 17)],
                                         fg_color=colors["raised"], text_color=colors["text"],
                                         button_color=colors["track"], button_hover_color=colors["border"],
                                         dropdown_fg_color=colors["raised"],
                                         dropdown_hover_color=colors["track"],
                                         dropdown_text_color=colors["text"],
                                         command=self.change_count)
            self.count.set("4")
            self.count.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 12))
            ctk.CTkLabel(self.sidebar, text="Each group: ALL sets every layer; L1, L2, … adjust individual layers.\nHigher values are at the top. Scroll sideways for more layers.",
                         justify="left", anchor="w", text_color=colors["muted"]).grid(row=2, column=0, sticky="ew", padx=8)
            self.tabs = ctk.CTkTabview(
                self.sidebar, fg_color=colors["panel"],
                segmented_button_fg_color=colors["raised"],
                segmented_button_selected_color=colors["accent"],
                segmented_button_selected_hover_color=colors["hover"],
                segmented_button_unselected_color=colors["raised"],
                segmented_button_unselected_hover_color=colors["track"],
                text_color=colors["text"])
            self.tabs.grid(row=3, column=0, sticky="ew", pady=5)
            strong_tab = self.tabs.add("Strong Contrast Limit")
            weak_tab = self.tabs.add("Weak Contrast Boost")
            self.parameter_groups = {}
            for name, tab in (("strong", strong_tab), ("weak", weak_tab)):
                tab.grid_columnconfigure(0, weight=1)
                self.parameter_groups[name] = ctk.CTkFrame(tab, fg_color="transparent")
                self.parameter_groups[name].grid(row=1, column=0, sticky="ew", pady=5)
                self.parameter_groups[name].grid_columnconfigure(0, weight=1)
            self.strong_toggle = ctk.CTkSwitch(
                strong_tab, text="Enable Strong Contrast Limit", command=self.toggle_features,
                text_color=colors["text"], progress_color=colors["accent"],
                button_color=colors["text"], button_hover_color=colors["hover"])
            self.strong_toggle.grid(row=0, column=0, sticky="w", padx=8, pady=(8, 0))
            self.strong_toggle.select()
            self.weak_toggle = ctk.CTkSwitch(
                weak_tab, text="Enable Weak Contrast Boost", command=self.toggle_features,
                text_color=colors["text"], progress_color=colors["accent"],
                button_color=colors["text"], button_hover_color=colors["hover"])
            self.weak_toggle.grid(row=0, column=0, sticky="w", padx=8, pady=(8, 0))
            ctk.CTkLabel(
                strong_tab,
                text="Output slope transitions smoothly from 1 to the minimum slope.\n"
                     "Beyond the end point, output continues at the minimum slope.",
                justify="left", anchor="w", text_color=colors["muted"]).grid(
                    row=2, column=0, sticky="ew", padx=8, pady=(0, 8))
            ctk.CTkLabel(
                weak_tab,
                text="Gain stays at 1 for zero detail, rises to the selected peak gain, "
                     "then returns to 1 at the end position. Both position sliders are "
                     "capped at Strong Contrast Limit Start.",
                justify="left", anchor="w", wraplength=480, text_color=colors["muted"]).grid(
                    row=2, column=0, sticky="ew", padx=8, pady=(0, 8))

            right = ctk.CTkFrame(self, fg_color=colors["panel"])
            right.grid(row=1, column=1, sticky="nsew", padx=(0, 16), pady=(0, 16))
            right.grid_columnconfigure(0, weight=1)
            right.grid_rowconfigure(1, weight=1)
            toolbar = ctk.CTkFrame(right, fg_color="transparent")
            toolbar.grid(row=0, column=0, sticky="ew", padx=12, pady=10)
            ctk.CTkLabel(toolbar, text="Plot maximum |detail|", text_color=colors["text"]).pack(side="left")
            self.range_entry = ctk.CTkEntry(toolbar, width=80, fg_color=colors["background"],
                                           border_color=colors["border"], text_color=colors["text"])
            self.range_entry.insert(0, "4.0")
            self.range_entry.pack(side="left", padx=8)
            self.range_entry.bind("<Return>", lambda event: self.apply_range())
            ctk.CTkButton(toolbar, text="Apply", width=65, command=self.apply_range,
                           fg_color=colors["accent"], hover_color=colors["hover"],
                           text_color=colors["on_accent"]).pack(side="left")
            ctk.CTkButton(toolbar, text="Save plot", width=100, command=self.save_plot,
                           fg_color=colors["raised"], hover_color=colors["track"],
                           border_width=1, border_color=colors["border"],
                           text_color=colors["text"]).pack(side="right")
            self.figure = Figure(figsize=(9, 8), dpi=100, facecolor=colors["panel"])
            self.axes = self.figure.subplots(2, 1, sharex=True)
            self.figure.subplots_adjust(left=0.10, right=0.97, top=0.94, bottom=0.09, hspace=0.32)
            self.canvas = FigureCanvasTkAgg(self.figure, master=right)
            self.canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew", padx=8)
            self.status = ctk.CTkLabel(right, text="", text_color=colors["muted"], justify="left", anchor="w", wraplength=750)
            self.status.grid(row=2, column=0, sticky="ew", padx=18, pady=10)
            self.rebuild_groups()
            self.draw_plot()

        @staticmethod
        def section(parent, text, row):
            ctk.CTkLabel(parent, text=text, text_color=colors["text"],
                         font=ctk.CTkFont(size=15, weight="bold"), anchor="w").grid(
                row=row, column=0, sticky="ew", padx=8, pady=(14, 7))

        def slider_maximum(self):
            # Changing the viewing range must not change existing endpoints.
            return max(self.xmax, self.global_values["StrongContrastLimitStart"],
                       self.global_values["StrongContrastLimitEnd"],
                       *(layer.StrongContrastLimitEnd for layer in self.layers))

        @staticmethod
        def specs(feature):
            if feature == "strong":
                return [
                    ("StrongContrastLimitStart", "Strong contrast limit start · slope decrease begins"),
                    ("StrongContrastLimitEnd", "Strong contrast limit end · slope decrease ends"),
                    ("StrongContrastLimitMinSlope", "Strong contrast limit minimum slope · 0 to 1"),
                ]
            return [
                ("WeakContrastBoostPeakPosition", "Weak contrast boost peak position"),
                ("WeakContrastBoostEndPosition", "Weak contrast boost end position"),
                ("WeakContrastBoostPeakGain", "Weak contrast boost peak gain · 1 to 3"),
            ]

        def weak_position_limit(self, index=None):
            if index is not None:
                return self.layers[index].StrongContrastLimitStart
            return min(self.global_values["StrongContrastLimitStart"],
                       *(layer.StrongContrastLimitStart for layer in self.layers))

        def control_maximum_for(self, key, layer=None):
            if key == "StrongContrastLimitMinSlope":
                return 1.0
            if key == "WeakContrastBoostPeakGain":
                return 3.0
            if key in ("WeakContrastBoostPeakPosition", "WeakContrastBoostEndPosition"):
                return (layer.StrongContrastLimitStart if layer is not None
                        else self.weak_position_limit())
            return self.control_maximum

        def refresh_weak_position_controls(self):
            limit = self.weak_position_limit()
            self.global_values = asdict(limit_weak_positions(Layer(**self.global_values), limit))
            for key, control in self.global_controls["weak"].items():
                maximum = (limit if key in ("WeakContrastBoostPeakPosition",
                                            "WeakContrastBoostEndPosition") else None)
                control.set(self.global_values[key], maximum)
            for index, layer in enumerate(self.layers):
                for key in ("WeakContrastBoostPeakPosition", "WeakContrastBoostEndPosition"):
                    self.layer_controls["weak"][index][key].set(
                        getattr(layer, key), layer.StrongContrastLimitStart)

        def color(self, index):
            return layer_palette(index / max(1, len(self.layers) - 1))

        def rebuild_groups(self):
            for groups in self.parameter_groups.values():
                for widget in groups.winfo_children():
                    widget.destroy()
            self.global_controls = {"strong": {}, "weak": {}}
            self.layer_controls = {"strong": [{} for _ in self.layers],
                                   "weak": [{} for _ in self.layers]}
            self.control_maximum = self.slider_maximum()
            self.global_values = asdict(
                limit_weak_positions(Layer(**self.global_values), self.weak_position_limit()))
            for feature in ("strong", "weak"):
                groups = self.parameter_groups[feature]
                for row, (key, label) in enumerate(self.specs(feature)):
                    group = ctk.CTkFrame(groups, fg_color=colors["raised"],
                                         border_width=1, border_color=colors["border"])
                    group.grid(row=row, column=0, sticky="ew", padx=4, pady=5)
                    group.grid_columnconfigure(1, weight=1)
                    ctk.CTkLabel(group, text=label, font=ctk.CTkFont(size=14, weight="bold"),
                                 text_color=colors["text"], anchor="w").grid(
                                     row=0, column=0, columnspan=2, sticky="ew", padx=12, pady=(6, 0))
                    master_maximum = self.control_maximum_for(key)
                    master = Control(group, "ALL", self.global_values[key], master_maximum,
                                     lambda value, k=key: self.set_all(k, value))
                    master.grid(row=1, column=0, sticky="n", padx=(3, 1), pady=(0, 18))
                    self.global_controls[feature][key] = master
                    bank = ctk.CTkScrollableFrame(group, orientation="horizontal", height=175,
                                                  width=420, fg_color="transparent", **scrollbar_colors)
                    bank.grid(row=1, column=1, sticky="ew", padx=(0, 8), pady=(0, 4))
                    for index, layer in enumerate(self.layers):
                        color = "#" + "".join(f"{round(v * 255):02x}" for v in self.color(index)[:3])
                        maximum = self.control_maximum_for(key, layer)
                        control = Control(bank, f"L{index + 1}", getattr(layer, key), maximum,
                                          lambda value, i=index, k=key: self.set_layer(i, k, value),
                                          color=color)
                        control.grid(row=0, column=index, sticky="n", padx=0)
                        self.layer_controls[feature][index][key] = control

        def change_count(self, value):
            count = int(value)
            self.layers = self.layers[:count]
            self.layers.extend(Layer(**self.global_values) for _ in range(count - len(self.layers)))
            self.rebuild_groups()
            self.schedule_plot()

        def set_all(self, key, value):
            if key.startswith("StrongContrastLimit"):
                master = adjust_control(Layer(**self.global_values), key, value, self.control_maximum)
                adjust = adjust_control
            else:
                master = adjust_weak_control(
                    Layer(**self.global_values), key, value, self.control_maximum_for(key))
                adjust = adjust_weak_control
            self.global_values = asdict(master)
            feature = "strong" if key.startswith("StrongContrastLimit") else "weak"
            for endpoint, control in self.global_controls[feature].items():
                control.set(self.global_values[endpoint])
            for index, layer in enumerate(self.layers):
                maximum = (self.control_maximum if key.startswith("StrongContrastLimit")
                           or key not in ("WeakContrastBoostPeakPosition",
                                          "WeakContrastBoostEndPosition")
                           else layer.StrongContrastLimitStart)
                self.layers[index] = adjust(layer, key, value, maximum)
                self.sync_layer_controls(index)
            if key == "StrongContrastLimitStart":
                self.refresh_weak_position_controls()
            self.schedule_plot()

        def set_layer(self, index, key, value):
            if key.startswith("StrongContrastLimit"):
                self.layers[index] = adjust_control(
                    self.layers[index], key, value, self.control_maximum)
            else:
                maximum = (self.layers[index].StrongContrastLimitStart
                           if key in ("WeakContrastBoostPeakPosition",
                                      "WeakContrastBoostEndPosition")
                           else self.control_maximum)
                self.layers[index] = adjust_weak_control(
                    self.layers[index], key, value, maximum)
            self.sync_layer_controls(index)
            if key == "StrongContrastLimitStart":
                self.refresh_weak_position_controls()
            self.schedule_plot()

        def sync_layer_controls(self, index):
            layer = self.layers[index]
            for feature_controls in self.layer_controls.values():
                for key, control in feature_controls[index].items():
                    maximum = (layer.StrongContrastLimitStart
                               if key in ("WeakContrastBoostPeakPosition",
                                          "WeakContrastBoostEndPosition")
                               else None)
                    control.set(getattr(layer, key), maximum)

        def toggle_features(self):
            self.schedule_plot()

        def apply_range(self):
            try:
                value = float(self.range_entry.get())
                if not math.isfinite(value) or not 0 < value <= 1e6:
                    raise ValueError("Plot maximum must be greater than 0 and at most 1,000,000.")
            except ValueError as exc:
                messagebox.showerror("Invalid plot range", str(exc), parent=self)
                return
            self.xmax = value
            self.rebuild_groups()
            self.schedule_plot()

        def schedule_plot(self):
            # Keep one queued redraw while dragging; do not defer until release.
            if self.pending is None:
                self.pending = self.after(25, self.draw_plot)

        def draw_plot(self):
            if self.pending is not None:
                self.after_cancel(self.pending)
                self.pending = None
            # Sample every transition separately, even when it is very narrow.
            strong_enabled = bool(self.strong_toggle.get())
            weak_enabled = bool(self.weak_toggle.get())
            samples = [np.linspace(0, self.xmax, 1600)]
            for layer in self.layers:
                if strong_enabled and layer.StrongContrastLimitStart <= self.xmax:
                    samples.append(np.linspace(layer.StrongContrastLimitStart,
                                               min(layer.StrongContrastLimitEnd, self.xmax), 100))
                if weak_enabled:
                    for position in (layer.WeakContrastBoostPeakPosition,
                                     layer.WeakContrastBoostEndPosition):
                        if 0 < position <= self.xmax:
                            samples.append(np.linspace(max(0, position - self.xmax / 100),
                                                       position, 25))
            x = np.unique(np.concatenate(samples))
            for ax in self.axes:
                ax.clear()
                ax.set_facecolor(colors["plot"])
                ax.tick_params(colors=colors["muted"])
                ax.xaxis.label.set_color(colors["text"])
                ax.yaxis.label.set_color(colors["text"])
                for spine in ax.spines.values():
                    spine.set_color(colors["border"])
                ax.grid(alpha=0.24, color=colors["reference"])
            for index, layer in enumerate(self.layers):
                gain = effective_gain(x, layer, strong_enabled, weak_enabled)
                self.axes[0].plot(x, gain, color=self.color(index), label=f"L{index + 1}", lw=1.8)
                if strong_enabled:
                    endpoints = [layer.StrongContrastLimitStart, layer.StrongContrastLimitEnd]
                    endpoint_gain = effective_gain(endpoints, layer, True, weak_enabled)
                    self.axes[0].plot(endpoints, endpoint_gain, linestyle="none",
                                      marker="o", ms=4, color=self.color(index), clip_on=True)
                    self.axes[1].plot(endpoints, np.asarray(endpoints) * endpoint_gain,
                                      linestyle="none", marker="o", ms=4,
                                      color=self.color(index), clip_on=True)
                if weak_enabled and layer.WeakContrastBoostEndPosition > 0:
                    peak = layer.WeakContrastBoostPeakPosition
                    end = layer.WeakContrastBoostEndPosition
                    weak_points = [peak, end]
                    point_gain = effective_gain(weak_points, layer, strong_enabled, True)
                    self.axes[0].plot([peak], [layer.WeakContrastBoostPeakGain],
                                      linestyle="none", marker="D", ms=5,
                                      color=self.color(index), clip_on=True)
                    self.axes[0].plot([end], [point_gain[1]], linestyle="none",
                                      marker="s", ms=4, color=self.color(index), clip_on=True)
                    self.axes[1].plot(weak_points, np.asarray(weak_points) * point_gain,
                                      linestyle="none", marker="s", ms=4,
                                      color=self.color(index), clip_on=True)
                self.axes[1].plot(x, x * gain, color=self.color(index), lw=1.8)
            self.axes[0].axhline(1, color=colors["reference"], ls="--", lw=1, alpha=0.7)
            self.axes[1].plot([0, self.xmax], [0, self.xmax], color=colors["reference"], ls="--", lw=1, alpha=0.7)
            active = " + ".join(name for enabled, name in (
                (strong_enabled, "Strong Contrast Limit"),
                (weak_enabled, "Weak Contrast Boost")) if enabled) or "No processing"
            title_note = " · diamonds mark weak-boost peak gain" if weak_enabled else ""
            self.axes[0].set_title(f"Effective gain per layer · {active}{title_note}",
                                   loc="left", fontsize=12, color=colors["text"])
            self.axes[0].set_ylabel("Gain · output / input")
            self.axes[0].tick_params(axis="x", labelbottom=True)
            self.axes[0].set_xlabel("Input |detail| · raw units")
            maximum_gain = max(float(np.max(effective_gain(
                x, layer, strong_enabled, weak_enabled))) for layer in self.layers)
            if weak_enabled:
                maximum_gain = max(maximum_gain,
                                   *(layer.WeakContrastBoostPeakGain for layer in self.layers))
            self.axes[0].set_ylim(-0.05, max(1.12, maximum_gain * 1.08))
            self.axes[1].set_title("Output magnitude · dashed line = unchanged",
                                   loc="left", fontsize=12, color=colors["text"])
            self.axes[1].set_ylabel("Output |detail| × gain")
            self.axes[1].set_xlabel("Input |detail| · raw units")
            self.axes[1].set_xlim(0, self.xmax)
            self.axes[1].set_ylim(bottom=0)
            self.axes[0].legend(loc="upper right", ncol=min(4, len(self.layers)), fontsize=8,
                                facecolor=colors["panel"], edgecolor=colors["border"],
                                labelcolor=colors["text"], framealpha=1)
            combination = ("Weak boost is applied before the strong limit. "
                           if strong_enabled and weak_enabled else "")
            self.status.configure(text=f"{len(self.layers)} independent layers · matching curves overlap. "
                                  f"{combination}Output = input × effective gain. "
                                  "Raw magnitudes; no percentile normalization.")
            self.canvas.draw_idle()

        def save_plot(self):
            self.draw_plot()
            path = filedialog.asksaveasfilename(parent=self, defaultextension=".png",
                    initialfile="layer_contrast_curves.png", filetypes=[("PNG image", "*.png"), ("PDF", "*.pdf")])
            if path:
                try:
                    self.figure.savefig(path, dpi=180, facecolor=self.figure.get_facecolor())
                except OSError as exc:
                    messagebox.showerror("Could not save plot", str(exc), parent=self)

    return App()


def self_test():
    """Exercise the numerical behavior without a GUI or VSOLImage."""
    x = np.array([-100., -4., -3., -2., 0., 2., 3., 4., 100.])
    layer = Layer(StrongContrastLimitStart=2, StrongContrastLimitEnd=4)
    gain = layer_gain(x, layer)
    np.testing.assert_allclose(gain, gain[::-1])
    assert np.all(gain[np.abs(x) <= 2] == 1)
    np.testing.assert_allclose(np.abs(x) * gain, [3, 3, 2.8125, 2, 0, 2, 2.8125, 3, 3])
    assert layer_gain(3, layer) == 0.9375
    collapsed = Layer(StrongContrastLimitStart=2, StrongContrastLimitEnd=2,
                      StrongContrastLimitMinSlope=0.25)
    np.testing.assert_allclose(layer_gain([0, 2, 3, 4], collapsed),
                               [1, 1, 0.75, 0.625])
    crossed_end = adjust_control(layer, "StrongContrastLimitEnd", 1, 4)
    assert crossed_end.StrongContrastLimitStart == layer.StrongContrastLimitStart
    assert crossed_end.StrongContrastLimitEnd == crossed_end.StrongContrastLimitStart
    np.testing.assert_allclose(
        np.array([2, 3, 4]) * layer_gain([2, 3, 4], crossed_end), [2, 2, 2])
    weak_layer = Layer()
    weak_values = np.linspace(0, 8, 10001)
    weak_gain = weak_boost_gain(weak_values, weak_layer)
    weak_output = weak_values * weak_gain
    np.testing.assert_allclose(weak_boost_gain([0, 1, 2, 4], weak_layer), [1, 1.5, 1, 1])
    assert set(key for key in asdict(weak_layer) if key.startswith("WeakContrastBoost")) == {
        "WeakContrastBoostPeakGain", "WeakContrastBoostPeakPosition",
        "WeakContrastBoostEndPosition",
    }
    assert weak_gain[0] == 1
    assert weak_gain[np.argmin(np.abs(weak_values - weak_layer.WeakContrastBoostPeakPosition))] == 1.5
    assert np.all(np.diff(weak_output) >= -1e-12)
    np.testing.assert_allclose(weak_output[weak_values >= 2], weak_values[weak_values >= 2])
    capped = adjust_control(weak_layer, "StrongContrastLimitStart", 0.5, 4)
    assert (capped.WeakContrastBoostPeakPosition
            < capped.WeakContrastBoostEndPosition <= capped.StrongContrastLimitStart)
    zero_capped = adjust_control(weak_layer, "StrongContrastLimitStart", 0, 4)
    assert (zero_capped.WeakContrastBoostPeakPosition
            == zero_capped.WeakContrastBoostEndPosition == 0)
    np.testing.assert_array_equal(weak_boost_gain([0, 1, 2], zero_capped), [1, 1, 1])
    moved = adjust_weak_control(
        weak_layer, "WeakContrastBoostEndPosition", 10,
        weak_layer.StrongContrastLimitStart)
    assert moved.WeakContrastBoostEndPosition <= weak_layer.StrongContrastLimitStart
    assert moved.WeakContrastBoostPeakPosition < moved.WeakContrastBoostEndPosition
    anchored_peak = replace(weak_layer, WeakContrastBoostPeakPosition=0.5,
                            WeakContrastBoostPeakGain=2.0)
    shortened = adjust_weak_control(
        anchored_peak, "WeakContrastBoostEndPosition", 0.5,
        anchored_peak.StrongContrastLimitStart)
    assert shortened.WeakContrastBoostPeakPosition == anchored_peak.WeakContrastBoostPeakPosition
    assert shortened.WeakContrastBoostPeakGain == anchored_peak.WeakContrastBoostPeakGain
    assert shortened.WeakContrastBoostEndPosition >= 1.0
    moved_peak = adjust_weak_control(
        anchored_peak, "WeakContrastBoostPeakPosition", 1.5,
        anchored_peak.StrongContrastLimitStart)
    assert moved_peak.WeakContrastBoostEndPosition == anchored_peak.WeakContrastBoostEndPosition
    assert moved_peak.WeakContrastBoostPeakGain == anchored_peak.WeakContrastBoostPeakGain
    np.testing.assert_allclose(
        effective_gain(weak_values, weak_layer, True, True),
        weak_gain * layer_gain(weak_values * weak_gain, weak_layer))
    for start, end in [(0, 1), (2, 4), (0.0001, 0.000101), (1e5, 1e6)]:
        values = np.linspace(0, end * 2, 10001)
        gains = layer_gain(values, Layer(start, end))
        assert np.all((gains >= 0) & (gains <= 1))
        assert np.all(np.diff(gains) <= 1e-14)
        np.testing.assert_allclose(
            layer_gain([start, end], Layer(start, end)), [1, (start + (end - start) / 2) / end])
        output = values * gains
        assert np.all(np.diff(output) >= -end * 1e-14)
        # Output joins the identity with slope 1 and the saturation tail with slope 0.
        h = (end - start) * 1e-6
        np.testing.assert_allclose(
            ((start + h) * layer_gain(start + h, Layer(start, end)) - start) / h, 1, atol=1e-6)
        np.testing.assert_allclose(
            (end * layer_gain(end, Layer(start, end))
             - (end - h) * layer_gain(end - h, Layer(start, end))) / h, 0, atol=1e-6)
    # Fixed raw magnitude has fixed gain regardless of other values in an array.
    np.testing.assert_allclose(layer_gain([3], layer)[0], layer_gain([3, 1e6], layer)[0])
    # Dragging either slider through its partner or to a limit stays valid.
    for maximum in (1e-6, 4, 1e6):
        current = Layer(maximum / 4, maximum * 3 / 4)
        for key in ("StrongContrastLimitStart", "StrongContrastLimitEnd"):
            for value in (0, maximum, maximum / 2, -maximum, maximum * 2):
                current = adjust_control(current, key, value, maximum)
                assert (0 <= current.StrongContrastLimitStart
                        <= current.StrongContrastLimitEnd <= maximum)
                assert current.WeakContrastBoostEndPosition <= current.StrongContrastLimitStart
                if current.StrongContrastLimitStart > 0:
                    assert 0 < current.WeakContrastBoostPeakPosition < current.WeakContrastBoostEndPosition
                else:
                    assert current.WeakContrastBoostPeakPosition == 0
                endpoint_gain = layer_gain(
                    [current.StrongContrastLimitStart, current.StrongContrastLimitEnd], current)
                assert endpoint_gain[0] == 1
                assert 0 < endpoint_gain[1] <= 1
    for invalid in (Layer(4, 2), Layer(-1, 2), Layer(0, math.inf)):
        try:
            layer_gain(x, invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid endpoints were accepted")
    # The selected minimum is the tail slope, not the output/input ratio.
    for floor in (0.0, 0.2, 0.7, 1.0):
        layer = Layer(2, 4, floor)
        values = np.linspace(0, 8, 10001)
        gains = layer_gain(values, layer)
        np.testing.assert_allclose(
            layer_gain([0, 2, 4, 8], layer), [1, 1, floor + (1 - floor) * 0.75,
                                           floor + (1 - floor) * 0.375])
        np.testing.assert_allclose(layer_gain(3, layer), floor + (1 - floor) * 0.9375)
        assert np.all((gains >= floor) & (gains <= 1))
        assert np.all(np.diff(gains) <= 1e-14)
        np.testing.assert_allclose(layer_gain(-values, layer), gains)
        output = values * gains
        slopes = np.diff(output) / np.diff(values)
        assert np.all(slopes >= floor - 1e-10)
        assert np.all(slopes <= 1 + 1e-10)
        assert np.all(np.diff(slopes) <= 1e-9)
        np.testing.assert_allclose(slopes[values[:-1] >= 4], floor, atol=1e-10)
        signed = np.linspace(-8, 8, 20001)
        assert np.all(np.diff(signed * layer_gain(signed, layer)) >= -1e-13)
        h = 1e-5
        np.testing.assert_allclose(
            ((3 + h) * layer_gain(3 + h, layer) - (3 - h) * layer_gain(3 - h, layer)) / (2 * h),
            (1 + floor) / 2, atol=1e-9)
        for key in ("StrongContrastLimitStart", "StrongContrastLimitEnd"):
            assert adjust_control(layer, key, 3, 4).StrongContrastLimitMinSlope == floor
        for new_floor in (-1, 0, 0.4, 1, 2):
            moved = adjust_control(layer, "StrongContrastLimitMinSlope", new_floor, 4)
            assert (moved.StrongContrastLimitStart, moved.StrongContrastLimitEnd) == (2, 4)
            assert moved.StrongContrastLimitMinSlope == min(max(new_floor, 0), 1)
    for floor in (-0.1, 1.1, math.nan, math.inf):
        try:
            layer_gain(x, Layer(2, 4, floor))
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid minimum slope was accepted")
    # Pointwise evaluation is finite and independent of sample order, even at extremes.
    for layer in (Layer(0, 1e-300), Layer(2, 4), Layer(1e308, 1.5e308)):
        values = np.array([0, 1e-300, 3, 1e308, np.finfo(float).max])
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            gains = layer_gain(values, layer)
        assert np.all(np.isfinite(gains))
        assert np.all((gains >= 0) & (gains <= 1))
        np.testing.assert_array_equal(layer_gain(values[::-1], layer), gains[::-1])
    print("PASS: strong and weak curves, fixed gain origin, position ceilings, no reversal, and slider ordering.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true", help="Check gain math without opening a window")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    try:
        app = create_app()
    except ImportError as exc:
        sys.exit(f"Missing dependency: {exc}.\nInstall: python -m pip install customtkinter matplotlib numpy")
    app.mainloop()


if __name__ == "__main__":
    main()
