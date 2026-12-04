"""Every figure flare-mcp draws. Imported only by the worker, never by the server.

Figures plot library outputs only (lightkurve's light curve, AltaiPony's detrended flux,
model, iterative median and flare table) plus the declared peak time from derived.py and the
declared recovery table of completeness_procedure.py. One
style for all of them: the width of one journal column, labeled axes with units, the
Okabe and Ito color-blind-safe palette with every color backed by a marker or line style,
nothing that is only in a title, and each figure saved as a vector PDF and a PNG with the run
id in the file metadata.
"""

import matplotlib

matplotlib.use("Agg")  # before pyplot is imported: never open a window

from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from flare_mcp import failures  # noqa: E402
from flare_mcp.rank_procedure import floor_text  # noqa: E402

MM_PER_INCH = 25.4
# Okabe & Ito (2008)
BLACK, ORANGE, SKY_BLUE, GREEN, BLUE, VERMILLION = "#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00"
GRAY = "#7f7f7f"


@dataclass(frozen=True)
class Journal:
    name: str
    column_width_mm: float
    font_size_pt: float
    line_width_pt: float
    png_dpi: int


# Astronomy & Astrophysics prints one column 88 mm wide; figure text near the 9 pt body text.
JOURNALS = {"aa": Journal("Astronomy & Astrophysics", 88.0, 8.0, 0.6, 300)}
DEFAULT_JOURNAL = "aa"


def _style(journal: Journal) -> dict:
    return {
        "font.size": journal.font_size_pt,
        "axes.labelsize": journal.font_size_pt,
        "legend.fontsize": journal.font_size_pt - 1,
        "xtick.labelsize": journal.font_size_pt - 1,
        "ytick.labelsize": journal.font_size_pt - 1,
        "lines.linewidth": journal.line_width_pt,
        "axes.linewidth": journal.line_width_pt,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,  # TrueType: text stays text in the PDF
    }


def _figure(journal: Journal, height_mm: float, rows: int):
    width = journal.column_width_mm / MM_PER_INCH
    return plt.subplots(rows, 1, figsize=(width, height_mm / MM_PER_INCH), sharex=True, layout="constrained")


# A screen-size copy of a figure for showing in a chat: the same figure at a lower resolution.
PREVIEW_DPI = 150
PREVIEW_SUFFIX = "_preview.png"


def _save(fig, stem: Path, description: str, journal: Journal, preview: bool = False) -> list[Path]:
    """The publishable PDF and PNG, and with ``preview`` a low-resolution PNG for the chat."""
    pdf, png = stem.with_suffix(".pdf"), stem.with_suffix(".png")
    fig.savefig(pdf, metadata={"Title": description, "Subject": description})
    fig.savefig(png, dpi=journal.png_dpi, metadata={"Title": description, "Description": description})
    written = [pdf, png]
    if preview:
        small = stem.with_name(stem.name + PREVIEW_SUFFIX)
        fig.savefig(small, dpi=PREVIEW_DPI, metadata={"Title": description, "Description": description})
        written.append(small)
    plt.close(fig)
    return written


def _label(ax, text: str) -> None:
    """Panel letter and legend in a row above the panel, where they cannot hide data."""
    ax.text(0.0, 1.02, text, transform=ax.transAxes, va="bottom", ha="left")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(
            loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, borderaxespad=0.1, handlelength=1.5, columnspacing=1.0
        )


def overview(
    stem: Path,
    *,
    time: np.ndarray,
    flux: np.ndarray,
    model: np.ndarray,
    detrended: np.ndarray,
    median: np.ndarray,
    flares: list[dict],
    description: str,
    journal: str = DEFAULT_JOURNAL,
) -> list[Path]:
    """(a) the cleaned PDCSAP flux with AltaiPony's detrending model, (b) the detrended flux
    with the iterative median, each detected flare shaded from start to stop and marked at its
    peak. ``flares`` rows carry tstart, tstop and tpeak (BTJD)."""
    preset = JOURNALS[journal]
    with plt.rc_context(_style(preset)):
        fig, (top, bottom) = _figure(preset, 80, 2)
        top.plot(time, flux, ".", ms=1.5, mew=0, color=GRAY, rasterized=True, label="PDCSAP flux")
        top.plot(time, model, "-", color=BLUE, label="detrending model")
        top.set_ylabel(r"Flux (e$^-$ s$^{-1}$)")
        _label(top, "(a)")
        bottom.plot(time, detrended, ".", ms=1.5, mew=0, color=GRAY, rasterized=True, label="detrended flux")
        bottom.plot(time, median, "--", color=BLUE, label="iterative median")
        for row in flares:
            bottom.axvspan(row["tstart"], row["tstop"], color=ORANGE, alpha=0.35, lw=0)
        peaks = [row["tpeak"] for row in flares if row["tpeak"] is not None]
        if peaks:
            top_of_data = np.nanmax(detrended)
            bottom.plot(peaks, np.full(len(peaks), top_of_data), "v", ms=3, mew=0, color=VERMILLION, label="flare peak")
        bottom.set_ylabel("Detrended flux (relative)")
        bottom.set_xlabel("Time (BTJD = BJD - 2457000)")
        _label(bottom, "(b)")
        return _save(fig, stem, description, preset, preview=True)


def closeup(
    stem: Path,
    *,
    time: np.ndarray,
    pdcsap: np.ndarray,
    sap: np.ndarray,
    background: np.ndarray,
    quality: np.ndarray,
    kept: np.ndarray,
    quality_bitmask: int,
    tstart: float,
    tstop: float,
    description: str,
    journal: str = DEFAULT_JOURNAL,
) -> list[Path]:
    """One flare with the data needed to reject an instrument artifact: (a) PDCSAP flux,
    (b) SAP flux, (c) background, (d) quality flags, for every cadence in the file. Cadences
    the cleaning removed (``kept`` False) are drawn as crosses. The flare is shaded."""
    preset = JOURNALS[journal]
    pad = max(3 * (tstop - tstart), 1 / 24)
    near = (time >= tstart - pad) & (time <= tstop + pad)
    t = time[near]
    with plt.rc_context(_style(preset)):
        fig, axes = _figure(preset, 130, 4)
        series = (
            (pdcsap, r"PDCSAP (e$^-$ s$^{-1}$)", BLACK),
            (sap, r"SAP (e$^-$ s$^{-1}$)", BLUE),
            (background, r"Background (e$^-$ s$^{-1}$)", GREEN),
        )
        for ax, (values, label, color) in zip(axes, series):
            v, k = values[near], kept[near]
            ax.plot(t[k], v[k], "o-", ms=1.5, mew=0, color=color, label="kept")
            if (~k).any():
                ax.plot(t[~k], v[~k], "x", ms=3, color=VERMILLION, label="removed by cleaning")
            ax.set_ylabel(label)
        flags = quality[near].astype(np.int64)
        in_mask, other = [], []
        for bit in range(16):
            hit = (flags >> bit) & 1 == 1
            target = in_mask if (quality_bitmask >> bit) & 1 else other
            target.extend((x, bit + 1) for x in t[hit])
        if in_mask:
            axes[3].plot(*zip(*in_mask), "x", ms=3, color=VERMILLION, label="bit in the quality mask")
        if other:
            axes[3].plot(*zip(*other), "o", ms=2, mfc="none", color=BLUE, label="bit not in the mask")
        axes[3].set_ylim(0, 17)
        axes[3].set_ylabel("Quality flag bit")
        axes[3].set_xlabel("Time (BTJD = BJD - 2457000)")
        axes[3].xaxis.set_major_locator(MaxNLocator(4))
        if not (in_mask or other):
            axes[3].text(0.5, 0.5, "no quality flags set", transform=axes[3].transAxes, ha="center", va="center")
        for ax, tag in zip(axes, "abcd"):
            ax.axvspan(tstart, tstop, color=ORANGE, alpha=0.3, lw=0, hatch="//", label="flare" if tag == "a" else None)
            _label(ax, f"({tag})")
        return _save(fig, stem, description, preset)


def attempt(failed: list[str], what: str, stem: Path, draw) -> list[Path]:
    """Draw one figure. If it fails, its files are removed. A failure of the machine (a full disk
    or no memory left, failures.machine_stop) is then raised again: the job fails and can be run
    again, where a run stored without this figure would be reused without it for good. Any other
    error notes the figure's name in ``failed``, and the caller goes on with the other figures."""
    try:
        return draw()
    except Exception as exc:
        for path in (stem.with_suffix(".pdf"), stem.with_suffix(".png"), stem.with_name(stem.name + PREVIEW_SUFFIX)):
            path.unlink(missing_ok=True)
        if failures.machine_stop(exc) or _pillow_out_of_memory(exc):
            raise
        failed.append(what)
        return []


# Pillow, which writes the PNG files, reports an encoder that ran out of memory (its status -9) as
# a plain OSError without an errno, which failures.machine_stop cannot tell from any other error.
# Its text is built in PIL/ImageFile.py (_get_oserror): the status text "out of memory" from
# Pillow's C core, or "out of memory error" from ImageFile.ERRORS where the core gives none, then
# " when writing image file".
_PILLOW_OUT_OF_MEMORY = frozenset(
    {"out of memory when writing image file", "out of memory error when writing image file"}
)


def _pillow_out_of_memory(exc: BaseException) -> bool:
    """True if ``exc``, or an exception reached from it along its causes, is the error Pillow
    raises when its encoder runs out of memory: an OSError with no errno and exactly that text.
    At most failures.CHAIN_MAX exceptions are looked at, each once."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(seen) < failures.CHAIN_MAX:
        seen.add(id(current))
        if (
            type(current) is OSError
            and current.errno is None
            and len(current.args) == 1
            and isinstance(current.args[0], str)
            and current.args[0] in _PILLOW_OUT_OF_MEMORY
        ):
            return True
        current = current.__cause__
    return False


# At most this many stars that were not ranked are named under the ranking plot; the rest are counted.
NAMED_BELOW = 10
# The rate axis is logarithmic when the positive rates span at least this factor and none is zero.
LOG_SPAN = 20


def ranking(
    stem: Path,
    *,
    stars: list[dict],
    not_ranked: list[str],
    min_ed: float,
    description: str,
    preview: bool = False,
    journal: str = DEFAULT_JOURNAL,
) -> list[Path]:
    """rank_flare_rates's ranked stars, one row each, the highest rate at the top: the rate per day
    as a point with its counting interval as a horizontal bar, and the flare count and observing
    days at the right. ``stars`` rows carry target, rate_per_day, rate_low, rate_high, flares_above
    and observing_days, in rank order; ``not_ranked`` names the stars that were not ranked, which
    are listed in a line under the plot."""
    preset = JOURNALS[journal]
    count = len(stars)
    height = min(230.0, 30.0 + 7.0 * max(count, 1))
    with plt.rc_context(_style(preset)):
        fig, ax = _figure(preset, height, 1)
        rates = [s["rate_per_day"] for s in stars]
        positive = [r for r in rates if r > 0]
        log = bool(positive) and len(positive) == len(rates) and max(positive) >= LOG_SPAN * min(positive)
        if stars:
            y = np.arange(count)[::-1]
            below = [s["rate_per_day"] - s["rate_low"] for s in stars]
            above = [s["rate_high"] - s["rate_per_day"] for s in stars]
            ax.errorbar(rates, y, xerr=[np.maximum(below, 0.0), np.maximum(above, 0.0)], fmt="o", ms=3, capsize=1.5,
                        color=BLUE, ecolor=BLUE, label="rate with 1-sigma counting interval")
            ax.set_yticks(y)
            ax.set_yticklabels([s["target"] for s in stars])
            ax.set_ylim(-0.7, count - 0.3)
            for row, star in zip(y, stars):
                ax.text(1.02, row, f"{star['flares_above']} in {star['observing_days']:.1f} d", va="center",
                        ha="left", transform=ax.get_yaxis_transform(), fontsize=preset.font_size_pt - 2)
            if log:
                ax.set_xscale("log")
            else:
                ax.set_xlim(left=0)
        else:
            ax.set_yticks([])
            ax.text(0.5, 0.5, "No star passed the test", transform=ax.transAxes, ha="center", va="center")
        label = f"Flares with measured ED >= {floor_text(min_ed)} s per day"
        if not_ranked:
            import textwrap

            shown = ", ".join(not_ranked[:NAMED_BELOW])
            if len(not_ranked) > NAMED_BELOW:
                shown += f" and {len(not_ranked) - NAMED_BELOW} more"
            # Under the axis label, wrapped to the column, so the layout keeps it inside the figure.
            label += "\n" + "\n".join(textwrap.wrap(f"Not ranked: {shown}", 60))
        ax.set_xlabel(label)
        return _save(fig, stem, description, preset, preview=preview)


# Line styles of the four QPP windows (tau = 0 to 3), so they differ without color.
_WINDOW_STYLES = ("-", "--", "-.", ":")


def qpp_windows(
    stem: Path,
    *,
    time: np.ndarray,
    flux: np.ndarray,
    windows: list[dict],
    description: str,
    preview: bool = False,
    journal: str = DEFAULT_JOURNAL,
) -> list[Path]:
    """The raw PDCSAP flux around a flare, as lightkurve read it with bitmask 175, with the four
    test_qpp windows drawn as bars above the data. ``windows`` rows carry tau, start_btjd,
    end_btjd and verdict."""
    preset = JOURNALS[journal]
    first = min(w["start_btjd"] for w in windows)
    last = max(w["end_btjd"] for w in windows)
    pad = max((last - first) * 0.3, 10 / 1440)
    near = (time >= first - pad) & (time <= last + pad)
    with plt.rc_context(_style(preset)):
        fig, ax = _figure(preset, 60, 1)
        ax.plot(time[near], flux[near], "o-", ms=1.5, mew=0, color=BLACK, label="PDCSAP flux")
        top = np.nanmax(flux[near]) if near.any() else 1.0
        span = (np.nanmax(flux[near]) - np.nanmin(flux[near])) if near.any() else 1.0
        for i, w in enumerate(windows):
            level = top + span * 0.06 * (i + 1)
            ax.plot([w["start_btjd"], w["end_btjd"]], [level, level], _WINDOW_STYLES[i % 4], color=BLUE,
                    label=f"window {w['tau']}: {w['verdict']}")
        ax.set_xlabel("Time (BTJD = BJD - 2457000)")
        ax.set_ylabel(r"PDCSAP flux (e$^-$ s$^{-1}$)")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(axis="x", useOffset=False)
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.1,
                  fontsize=preset.font_size_pt - 2)
        return _save(fig, stem, description, preset, preview=preview)


def qpp_spectrum(
    stem: Path,
    *,
    spectrum: dict,
    tau: int,
    seed: int,
    description: str,
    preview: bool = False,
    journal: str = DEFAULT_JOURNAL,
) -> list[Path]:
    """AFINO's power spectrum of one window and its three fitted models (one seed), all as AFINO
    computes them. ``spectrum`` is detectors.afino.spectrum's output."""
    preset = JOURNALS[journal]
    f = spectrum["frequency_hz"]
    with plt.rc_context(_style(preset)):
        fig, ax = _figure(preset, 60, 1)
        ax.loglog(f, spectrum["power"], "o", ms=2, mew=0, color=GRAY, label="AFINO power")
        ax.loglog(f, spectrum["pow_const"], "--", color=BLUE, label="model 0 (power law)")
        ax.loglog(f, spectrum["pow_const_gauss"], "-", color=VERMILLION, label="model 1 (with bump)")
        ax.loglog(f, spectrum["bpow_const"], ":", color=GREEN, label="model 2 (broken power law)")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Normalized Fourier power")
        ax.text(0.02, 0.04, f"window {tau}, seed {seed}", transform=ax.transAxes, va="bottom", ha="left")
        ax.legend(loc="upper right", fontsize=preset.font_size_pt - 2)
        return _save(fig, stem, description, preset, preview=preview)


# Marker, line style and color of each FWHM bin of the recovery table (up to five at 20 s), so the
# bins differ without color.
_DURATION_STYLES = (("o", "-", BLUE), ("s", "--", VERMILLION), ("^", "-.", GREEN), ("D", ":", ORANGE),
                    ("v", (0, (5, 1, 1, 1, 1, 1)), BLACK))


def recovery(
    stem: Path,
    *,
    table: list[dict],
    fwhm_labels: list[str],
    description: str,
    preview: bool = False,
    journal: str = DEFAULT_JOURNAL,
) -> list[Path]:
    """The fraction of synthetic flares recovered against amplitude over scatter, one line per FWHM
    bin, from estimate_completeness's table (cells with fwhm_lo_min, fwhm_hi_min,
    ampl_over_scatter_lo, ampl_over_scatter_hi, injected, fraction, fraction_low, fraction_high).
    Each point sits at the geometric center of its amplitude bin on a log axis, with astropy's
    interval as error bars; empty cells are left out. ``fwhm_labels`` holds the legend label of
    each FWHM bin, in the order of the table, as the caller names them."""
    preset = JOURNALS[journal]
    durations = list(dict.fromkeys((c["fwhm_lo_min"], c["fwhm_hi_min"]) for c in table))
    edges = sorted({c["ampl_over_scatter_lo"] for c in table} | {c["ampl_over_scatter_hi"] for c in table})
    with plt.rc_context(_style(preset)):
        fig, ax = _figure(preset, 60, 1)
        drawn = False
        for i, (lo, hi) in enumerate(durations):
            cells = [c for c in table if (c["fwhm_lo_min"], c["fwhm_hi_min"]) == (lo, hi) and c["injected"]]
            if not cells:
                continue
            x = [np.sqrt(c["ampl_over_scatter_lo"] * c["ampl_over_scatter_hi"]) for c in cells]
            y = [c["fraction"] for c in cells]
            # Clamped at zero: the interval's ends and the fraction are computed separately, and an
            # error bar cannot have a negative length.
            below = [max(0.0, c["fraction"] - c["fraction_low"]) for c in cells]
            above = [max(0.0, c["fraction_high"] - c["fraction"]) for c in cells]
            marker, line, color = _DURATION_STYLES[i % len(_DURATION_STYLES)]
            ax.errorbar(x, y, yerr=[below, above], marker=marker, linestyle=line, ms=3, capsize=1.5, color=color,
                        label=fwhm_labels[i])
            drawn = True
        ax.set_xscale("log")
        if edges:
            ax.set_xlim(edges[0], edges[-1])
            ax.set_xticks(edges)
            ax.set_xticklabels([f"{e:g}" for e in edges])
            ax.minorticks_off()
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("Amplitude / scatter")
        ax.set_ylabel("Fraction recovered")
        if drawn:
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.1,
                      fontsize=preset.font_size_pt - 2)
        else:
            ax.text(0.5, 0.5, "No scored injections", transform=ax.transAxes, ha="center", va="center")
        return _save(fig, stem, description, preset, preview=preview)
