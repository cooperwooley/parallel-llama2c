#!/usr/bin/env python3
"""Analysis and plotting for the parallel LLaMA-2 inference study.

Reads the CSVs / sysinfo written by the benchmark driver, computes speedup,
efficiency, bandwidth, Amdahl fits and the bandwidth-vs-Amdahl prediction
model, and writes figures (PDF + PNG), LaTeX macros and LaTeX tables.

Usage:
  scripts/plot.py --results results/local --out figures/local \
                  --tex report/generated/local --prefix Desk --clock-ghz 4.5

Optional inputs: <results>/numa/{numa,numa_pages,stream}.csv enable the E6
(NUMA weight placement) figure, macros and table; --l3-per-group-mb with
--cores-per-l3 enable the L3-capacity macros; --l3-note overrides the L3 text.

Cost model (used for every bandwidth / FLOP number below)
---------------------------------------------------------
Per decoded token the matmul parameters touched are
    M = L*(4*dim^2 + 3*dim*hidden) + dim*vocab       (shared classifier)
FLOPs/token  = 2*M + 4*L*dim*avg_pos                 (attention included)
Bytes/token  = 4*M + 2*L*avg_pos*dim*4               (fp32 weights streamed once
                                                      + KV-cache reads)
with avg_pos = 127.5 (256 decode steps).  Arithmetic intensity = FLOPs/bytes.
"""

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import matplotlib.transforms as mtransforms  # noqa: E402

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
MODELS = {
    "stories15M": dict(dim=288, hidden=768, layers=6, heads=6, vocab=32000,
                       seq=256, file=60_816_028, short="15M", word="Fifteen",
                       color="#257de0", marker="o"),
    "stories42M": dict(dim=512, hidden=1376, layers=8, heads=8, vocab=32000,
                       seq=1024, file=167_020_572, short="42M", word="FortyTwo",
                       color="#f47230", marker="s"),
    "stories110M": dict(dim=768, hidden=2048, layers=12, heads=12, vocab=32000,
                        seq=1024, file=438_381_596, short="110M",
                        word="OneTen", color="#00b894", marker="^"),
}
AVG_POS = 127.5
TXT = "#333333"
GRAY = "#8c8c8c"
GRID = "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
IMPL_LS = {"thr": "-", "simd": "--"}
# E6 weight-placement policies, in fixed categorical order
PLACEMENTS = {
    "mmap": dict(word="Mmap", label="mmap", color="#c0392b", marker="o"),
    "interleave": dict(word="Interleave", label="interleave", color="#e0a100",
                       marker="s"),
    "first-touch": dict(word="FirstTouch", label="first-touch",
                        color="#3b4cc0", marker="^"),
}
W1, W2, H, H2 = 3.5, 7.16, 2.4, 2.0
DPI = 300


def model_costs(name):
    c = MODELS[name]
    L, d, h, v = c["layers"], c["dim"], c["hidden"], c["vocab"]
    M = L * (4 * d * d + 3 * d * h) + d * v
    flops = 2 * M + 4 * L * d * AVG_POS
    nbytes = 4 * M + 2 * L * AVG_POS * d * 4
    return dict(M=M, flops=flops, bytes=nbytes, ai=flops / nbytes)


COSTS = {m: model_costs(m) for m in MODELS}


def warn(msg):
    print(f"warning: {msg}", file=sys.stderr)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def read_csv(path):
    if not path.exists():
        warn(f"{path.name} missing; dependent outputs skipped")
        return None
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        warn(f"{path.name} is empty; dependent outputs skipped")
        return None
    return rows


def load_stream(path):
    """STREAM csv -> kernel -> p -> (best, median) GB/s."""
    out = defaultdict(dict)
    for r in read_csv(path) or []:
        out[r["kernel"]][int(r["threads"])] = (
            float(r["best_gbs"]), float(r["median_gbs"]))
    return out


def fmt_l3(raw):
    """lscpu L3 text -> readable.  New lscpu prints '96 MiB (1 instance)';
    old lscpu prints a bare per-instance size such as '16384K'."""
    m = re.fullmatch(r"(\d+)\s*([KMG])i?B?", raw.strip(), re.I)
    if not m:
        return raw
    n, unit = int(m.group(1)), m.group(2).upper()
    if unit == "K" and n % 1024 == 0:
        n, unit = n // 1024, "M"
    if unit == "M" and n % 1024 == 0:
        n, unit = n // 1024, "G"
    return f"{n} {unit}iB (per instance)"


def parse_sysinfo(path):
    info = dict(lscpu={}, sections={})
    if not path.exists():
        warn("sysinfo.txt missing; platform fields will be n/a")
        return info
    sec, body = None, []
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"^== (.*) ==\s*$", line)
        if m:
            if sec is not None:
                info["sections"][sec] = body
            sec, body = m.group(1), []
        elif sec is not None:
            body.append(line)
    if sec is not None:
        info["sections"][sec] = body
    for line in info["sections"].get("lscpu", []):
        if ":" in line:
            k, v = line.split(":", 1)
            info["lscpu"].setdefault(k.strip(), v.strip())
    return info


class Data:
    def __init__(self, rdir, clock_ghz=None, l3_note=None):
        self.e1 = defaultdict(lambda: defaultdict(list))  # (impl,model)->p->[tok/s]
        rows = read_csv(rdir / "e1_scaling.csv")
        # optional GPU run (bench/slurm/gpu.sbatch): same columns, impl = cuda
        if (rdir / "e5_cuda.csv").exists():
            rows = (rows or []) + (read_csv(rdir / "e5_cuda.csv") or [])
        for r in rows or []:
            self.e1[(r["impl"], r["model"])][int(r["threads"])].append(
                float(r["tok_per_s"]))
        self.stream = load_stream(rdir / "stream.csv")  # kernel -> p -> (best, med)
        self.profile = {}  # (impl,model,p) -> dict
        for r in read_csv(rdir / "profile.csv") or []:
            self.profile[(r["impl"], r["model"], int(r["threads"]))] = dict(
                matmul=float(r["matmul_s"]), attn=float(r["attn_s"]),
                serial=float(r["serial_s"]), total=float(r["total_s"]),
                steps=int(r["steps"]))
        self.sync = defaultdict(lambda: defaultdict(list))  # (sync,model)->p->[]
        for r in read_csv(rdir / "sync.csv") or []:
            if r.get("impl", "thr") == "thr":
                self.sync[(r["sync"], r["model"])][int(r["threads"])].append(
                    float(r["tok_per_s"]))
        self.sys = parse_sysinfo(rdir / "sysinfo.txt")
        self._load_numa(rdir / "numa")

        lc = self.sys["lscpu"]

        def toint(key, default):
            m = re.match(r"\d+", lc.get(key, ""))
            return int(m.group()) if m else default

        self.sockets = toint("Socket(s)", 1)
        self.cps = toint("Core(s) per socket", 0)
        self.smt = toint("Thread(s) per core", 1)
        self.cores = self.sockets * self.cps
        if self.cores <= 0:
            all_p = [p for v in self.e1.values() for p in v]
            self.cores = max(all_p) if all_p else 1
            warn(f"physical core count unknown; assuming {self.cores}")
        self.cpu_name = lc.get("Model name", "n/a")
        self.numa_nodes = max(1, toint("NUMA node(s)", 1))
        self.cores_per_node = max(1, self.cores // self.numa_nodes)
        self.l3 = l3_note or fmt_l3(lc.get("L3 cache", "n/a"))
        m = re.match(r"([\d.]+)", lc.get("CPU max MHz", ""))
        if clock_ghz is not None:
            self.clock_src, self.ghz = "cli", clock_ghz
        elif m:
            self.clock_src, self.ghz = "lscpu", float(m.group(1)) / 1000.0
        else:
            self.clock_src, self.ghz = "assumed", 3.0
        self.ghz_assumed = self.clock_src == "assumed"
        self.mem_gb = None
        for line in self.sys["sections"].get("free -g", []):
            if line.startswith("Mem:"):
                self.mem_gb = line.split()[1]
        self.compiler = "n/a"
        for k, body in self.sys["sections"].items():
            if re.search(r"\+\+|gcc|clang|icpx|compiler", k) and body:
                line = body[0].strip()
                ver = re.findall(r"\d+\.\d+\.\d+", line)
                tool = re.match(r"[\w+.-]+", line)
                self.compiler = (f"{tool.group()} {ver[-1]}" if ver and tool
                                 else line)
                break

    # ---- E6 (NUMA weight placement) ----
    def _load_numa(self, nd):
        self.numa = defaultdict(lambda: defaultdict(list))  # key->p->[tok/s]
        self.pages = defaultdict(lambda: defaultdict(int))  # key+(p,)->node->pages
        self.numa_stream = self.stream
        if not (nd / "numa.csv").exists():
            return
        for r in read_csv(nd / "numa.csv") or []:
            self.numa[(r["placement"], r["impl"], r["model"])][
                int(r["threads"])].append(float(r["tok_per_s"]))
        if (nd / "numa_pages.csv").exists():
            for r in read_csv(nd / "numa_pages.csv") or []:
                self.pages[(r["placement"], r["impl"], r["model"],
                            int(r["threads"]))][int(r["node"])] += int(r["pages"])
        if (nd / "stream.csv").exists():
            self.numa_stream = load_stream(nd / "stream.csv")

    def numa_models(self):
        return [m for m in MODELS if any(k[2] == m for k in self.numa)]

    def numa_threads(self):
        return sorted({p for d in self.numa.values() for p in d})

    def numa_ps(self, placement, impl, model):
        return sorted(self.numa.get((placement, impl, model), {}))

    def numa_med(self, placement, impl, model, p):
        v = self.numa.get((placement, impl, model), {}).get(p)
        return float(np.median(v)) if v else None

    def numa_best(self, placement, impl, model):
        ps = self.numa_ps(placement, impl, model)
        if not ps:
            return None, None
        p = max(ps, key=lambda q: self.numa_med(placement, impl, model, q))
        return p, self.numa_med(placement, impl, model, p)

    def numa_ceiling(self, model, p):
        """E6 ceiling: STREAM read (E6 job, else top-level) at p / bytes per token."""
        bw = self.bw_at(p, "read", self.numa_stream)
        return None if bw is None else float(bw) * 1e9 / COSTS[model]["bytes"]

    def page_share(self, placement, model):
        """(impl, p, {node: pages}) at the largest thread count, simd preferred;
        node -1 (unknown) is dropped.  None when no page data."""
        for impl in ("simd", "thr"):
            ps = [k[3] for k in self.pages
                  if k[:3] == (placement, impl, model)]
            if ps:
                p = max(ps)
                nodes = {n: c for n, c in self.pages[(placement, impl, model, p)].items()
                         if n >= 0 and c > 0}
                return impl, p, nodes
        return None

    def one_node_read(self):
        """(p, GB/s): STREAM read at the largest measured thread count that fits
        in NUMA node 0; None on single-node platforms."""
        c = self.bw_curve("read")
        if self.numa_nodes <= 1 or c is None:
            return None
        fit = [i for i, p in enumerate(c[0]) if p <= self.cores_per_node]
        return None if not fit else (int(c[0][fit[-1]]), float(c[1][fit[-1]]))

    def l3_fit_threads(self, model, per_group_mb, cores_per_l3):
        """Smallest measured p whose aggregate L3 (compact pinning) holds the
        per-token bytes, or None."""
        need = COSTS[model]["bytes"] / 1e6
        for p in self.thread_list():
            if per_group_mb * math.ceil(p / cores_per_l3) >= need:
                return p
        return None

    # ---- E1 helpers ----
    def impls(self):
        return sorted({k[0] for k in self.e1})

    def has(self, impl, model):
        return (impl, model) in self.e1 and bool(self.e1[(impl, model)])

    def ps(self, impl, model):
        return sorted(self.e1[(impl, model)]) if self.has(impl, model) else []

    def med(self, impl, model, p):
        v = self.e1.get((impl, model), {}).get(p)
        return float(np.median(v)) if v else None

    def lo_hi(self, impl, model, p):
        v = self.e1[(impl, model)][p]
        return min(v), max(v)

    def best(self, impl, model):
        ps = self.ps(impl, model)
        if not ps:
            return None, None
        p = max(ps, key=lambda q: self.med(impl, model, q))
        return p, self.med(impl, model, p)

    def models(self):
        return [m for m in MODELS if any(k[1] == m for k in self.e1)]

    def thread_list(self):
        return sorted({p for (i, _), d in self.e1.items() if i != "seq"
                       for p in d})

    def speedup(self, impl, model, p):
        s, t = self.med("seq", model, 1), self.med(impl, model, p)
        return t / s if s and t else None

    # ---- STREAM ----
    def bw_curve(self, kernel="read", stream=None):
        d = (self.stream if stream is None else stream).get(kernel)
        if not d:
            return None
        ps = sorted(d)
        return np.array(ps), np.array([d[p][0] for p in ps])

    def bw_at(self, p, kernel="read", stream=None):
        c = self.bw_curve(kernel, stream)
        if c is None:
            return None
        ps, bw = c
        return np.interp(np.log2(p), np.log2(ps), bw)  # flat beyond the ends

    def bw_max(self, kernel="read"):
        c = self.bw_curve(kernel)
        return None if c is None else float(c[1].max())

    # ---- Amdahl ----
    def fmeas(self, model):
        prof = (self.profile.get(("thr", model, 1))
                or self.profile.get(("seq", model, 1)))
        if not prof:
            return None
        return dict(f=prof["serial"] / prof["total"],
                    attn=prof["attn"] / prof["total"],
                    matmul=prof["matmul"] / prof["total"])

    def ffit(self, model, pmax=None):
        num = den = 0.0
        for p in self.ps("thr", model):
            if p <= 1 or (pmax is not None and p > pmax):
                continue
            s = self.speedup("thr", model, p)
            if s is None:
                continue
            u = 1 - 1 / p
            num += (1 / s - 1 / p) * u
            den += u * u
        if den == 0:
            return None
        return float(min(1.0, max(0.0, num / den)))

    def predict(self, impl, model, p):
        """min(Amdahl from 1-thread rate, DRAM ceiling)."""
        t1 = self.med(impl, model, 1)
        fm = self.fmeas(model)
        bw = self.bw_at(p)
        if t1 is None or fm is None or bw is None:
            return None
        p = np.asarray(p, dtype=float)
        f = fm["f"]
        amd = t1 / (f + (1 - f) / p)
        return np.minimum(amd, bw * 1e9 / COSTS[model]["bytes"])

    def ceiling(self, model):
        b = self.bw_max()
        return None if b is None else b * 1e9 / COSTS[model]["bytes"]

    def max_cv(self):
        worst, where = None, None
        for (impl, model), d in self.e1.items():
            for p, v in d.items():
                if len(v) < 2 or np.mean(v) == 0:
                    continue
                cv = float(np.std(v, ddof=1) / np.mean(v))
                if worst is None or cv > worst:
                    worst, where = cv, (impl, model, p)
        return worst, where

    # ---- sync ----
    def sync_ratio(self):
        """spin/cv ratio at the physical-core count (or nearest common)."""
        models = {m for (_, m) in self.sync}
        out = {}
        for m in sorted(models):
            sp, cv = self.sync.get(("spin", m)), self.sync.get(("cv", m))
            if not sp or not cv:
                continue
            common = sorted(set(sp) & set(cv))
            if not common:
                continue
            below = [p for p in common if p <= self.cores]
            pc = below[-1] if below else common[0]
            r = lambda p: float(np.median(sp[p]) / np.median(cv[p]))  # noqa: E731
            out[m] = dict(p_cores=pc, at_cores=r(pc), p_max=common[-1],
                          at_max=r(common[-1]))
        return out


# --------------------------------------------------------------------------
# Plot helpers
# --------------------------------------------------------------------------
def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7,
        "axes.edgecolor": TXT, "axes.labelcolor": TXT,
        "xtick.color": TXT, "ytick.color": TXT, "text.color": TXT,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False, "legend.handlelength": 2.0,
        "legend.borderaxespad": 0.2, "legend.labelspacing": 0.25,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.dpi": 100, "savefig.dpi": DPI,
    })


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03,
                    dpi=DPI, metadata={"CreationDate": None} if ext == "pdf"
                    else None)
    plt.close(fig)


def new_fig(w=W1, ncols=1, **kw):
    h = H if w == W1 else H2
    return plt.subplots(1, ncols, figsize=(w, h), constrained_layout=True, **kw)


def line(ax, x, y, model, ls="-", label=None, filled=True, **kw):
    c = MODELS[model]
    ax.plot(x, y, ls=ls, color=c["color"], marker=c["marker"], lw=1.2,
            ms=4.5, mec="white", mew=0.5, label=label,
            mfc=c["color"] if filled else "white", clip_on=False, **kw)


def ref_line(ax, x, y, ls="--", **kw):
    ax.plot(x, y, ls=ls, color=GRAY, lw=0.8, **kw)


def thread_axis(ax, threads, cores, smt_measured):
    ax.set_xscale("log", base=2)
    ax.set_xticks(threads)
    ax.set_xticklabels([str(t) for t in threads])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(min(threads) / 1.08, max(threads) * 1.08)
    ax.set_xlabel("Threads")
    if smt_measured:
        ax.axvline(cores, color=GRAY, ls=":", lw=0.8, zorder=1)
        ax.text(cores, 1.0, "cores", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=6.5, color=GRAY)


def direct_labels(ax, items, dx=4, minsep=8.0, leader=False, fs=7.5):
    """Label line ends; items = [(x, y, text, color)].  Nudges overlaps (pt)."""
    if not items:
        return
    fig = ax.figure
    ax.get_xlim(), ax.get_ylim()
    ypt = [ax.transData.transform((x, y))[1] * 72 / fig.dpi
           for x, y, _, _ in items]
    order = sorted(range(len(items)), key=lambda i: ypt[i])
    pos = {}
    prev = None
    for i in order:
        pos[i] = ypt[i] if prev is None else max(ypt[i], prev + minsep)
        prev = pos[i]
    # re-center the pushed cluster on its original centroid
    shift = (np.mean([ypt[i] for i in order]) - np.mean(list(pos.values())))
    for i, (x, y, text, col) in enumerate(items):
        ax.annotate(text, (x, y), xytext=(dx, pos[i] + shift - ypt[i]),
                    textcoords="offset points", fontsize=fs, color=TXT,
                    va="center", ha="left", annotation_clip=False,
                    arrowprops=(dict(arrowstyle="-", lw=0.4, color=GRAY,
                                     shrinkA=1, shrinkB=3) if leader
                                else None))


def model_legend(ax, models, extra=(), loc="upper left", **kw):
    h = [Line2D([], [], color=MODELS[m]["color"], marker=MODELS[m]["marker"],
                lw=1.2, ms=4.5, mec="white", mew=0.5, label=MODELS[m]["short"])
         for m in models]
    ax.legend(handles=h + list(extra), loc=loc, **kw)


def fig_legend(fig, handles):
    """Single-row legend above the panels, outside the data areas."""
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles),
               frameon=False, columnspacing=1.6, handletextpad=0.6)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig_speedup(D, out):
    models = [m for m in D.models() if D.has("thr", m) and D.has("seq", m)]
    if not models:
        warn("speedup/efficiency figures skipped (need seq and thr)")
        return
    th = D.thread_list()
    smt = max(th) > D.cores
    fig, ax = new_fig()
    pp = np.geomspace(1, max(th), 100)
    ref_line(ax, pp, pp)
    items = [(max(th), max(th), "ideal", GRAY)]
    for m in models:
        ps = D.ps("thr", m)
        s = [D.speedup("thr", m, p) for p in ps]
        line(ax, ps, s, m)
        f = D.ffit(m)
        if f is not None:
            ax.plot(pp, 1 / (f + (1 - f) / pp), ls=":", lw=0.9,
                    color=MODELS[m]["color"])
        items.append((ps[-1], s[-1], MODELS[m]["short"], TXT))
    thread_axis(ax, th, D.cores, smt)
    ax.set_ylabel("Speedup $S(p)$")
    ax.set_yscale("log", base=2)
    yt = [2 ** k for k in range(math.ceil(math.log2(max(th))) + 1)]
    ax.set_yticks(yt)
    ax.set_yticklabels([str(t) for t in yt])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(0.9, max(th) * 1.1)
    direct_labels(ax, items)
    model_legend(ax, models, [Line2D([], [], color=GRAY, ls="--", lw=0.8,
                                     label="ideal"),
                              Line2D([], [], color=TXT, ls=":", lw=0.9,
                                     label="Amdahl fit (all $p$)")])
    save(fig, out, "speedup")

    fig, ax = new_fig()
    ymax = 1.1
    items = []
    ref_line(ax, [min(th) / 1.08, max(th) * 1.08], [1, 1])
    for m in models:
        ps = D.ps("thr", m)
        e = [D.speedup("thr", m, p) / p for p in ps]
        ymax = max(ymax, max(e) * 1.05)
        line(ax, ps, e, m)
        items.append((ps[-1], e[-1], MODELS[m]["short"], TXT))
    thread_axis(ax, th, D.cores, smt)
    ax.set_ylabel("Efficiency $E(p)=S(p)/p$")
    ax.set_ylim(0, ymax)
    direct_labels(ax, items)
    model_legend(ax, models, loc="lower left")
    save(fig, out, "efficiency")


def eff_bw(D, impl, m, p):
    t = D.med(impl, m, p)
    return None if t is None else t * COSTS[m]["bytes"] / 1e9


def fig_bandwidth(D, out):
    impls = [i for i in ("thr", "simd") if any(D.has(i, m) for m in D.models())]
    if not impls or D.bw_curve() is None:
        warn("bandwidth figure skipped (need STREAM and thr/simd data)")
        return
    th = D.thread_list()
    smt = max(th) > D.cores
    fig, axs = new_fig(W2, len(impls), sharey=True)
    axs = np.atleast_1d(axs)
    pending = []
    allv = []
    one = D.one_node_read()
    for ax, impl, tag in zip(axs, impls, "ab"):
        items, models = [], []
        if one:
            ax.plot([min(th) / 1.08, max(th) * 1.08], [one[1]] * 2, ls=":",
                    lw=1.0, color=GRAY)
            items.append((max(th), one[1], "STREAM read, 1 NUMA node", GRAY))
            allv.append(one[1])
        for kern, ls, lab in (("read", "-", "STREAM read"),
                              ("triad", "--", "STREAM triad")):
            c = D.bw_curve(kern)
            if c is None:
                continue
            ax.plot(c[0], c[1], ls=ls, lw=1.0, color=GRAY)
            items.append((c[0][-1], c[1][-1], lab, GRAY))
            allv += list(c[1])
        for m in D.models():
            ps = D.ps(impl, m)
            if not ps:
                continue
            y = [eff_bw(D, impl, m, p) for p in ps]
            line(ax, ps, y, m)
            items.append((ps[-1], y[-1], MODELS[m]["short"], TXT))
            models.append(m)
            allv += y
        thread_axis(ax, th, D.cores, smt)
        ax.set_title(f"({tag}) {impl}", fontsize=8, loc="left", pad=8)
        pending.append((ax, items, models))
    # log y: cache-resident models exceed DRAM bandwidth by an order of magnitude
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500)
             if min(allv) / 1.6 <= t <= max(allv) * 1.6]
    axs[0].set_yscale("log")
    axs[0].set_ylim(min(allv) / 1.3, max(allv) * 1.3)
    axs[0].set_yticks(ticks)
    axs[0].set_yticklabels([str(t) for t in ticks])
    axs[0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axs[0].set_ylabel("Effective bandwidth (GB/s)")
    fig.canvas.draw()
    for ax, items, models in pending:
        direct_labels(ax, items, dx=8, minsep=8.5, leader=True)
        if ax is axs[0]:
            model_legend(ax, models, loc="upper left")
    save(fig, out, "bandwidth")


def fig_roofline(D, out):
    bwm = D.bw_max()
    models = [m for m in D.models() if D.has("thr", m) or D.has("simd", m)]
    if bwm is None or not models:
        warn("roofline skipped (need STREAM and thr/simd data)")
        return
    fig, ax = new_fig()
    peak = D.cores * D.ghz * 32
    scalar = D.cores * D.ghz * 2
    x0, x1 = 0.05, 50
    xs = np.logspace(math.log10(x0), math.log10(x1), 400)
    ridge = peak / bwm
    ax.plot(xs, np.minimum(bwm * xs, peak), color=GRAY, lw=1.2)
    ax.plot(xs, np.minimum(bwm * xs, scalar), color=GRAY, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ymax_pt = 0
    items = []
    # every model sits at AI ~0.5; offset the markers horizontally so the
    # points stay legible (noted on the chart)
    dodge = dict(zip(models, np.geomspace(0.8, 1.25, len(models))
                     if len(models) > 1 else [1.0]))
    for m in models:
        ai = COSTS[m]["ai"] * dodge[m]
        for impl, filled in (("thr", False), ("simd", True)):
            p, t = D.best(impl, m)
            if t is None:
                continue
            g = t * COSTS[m]["flops"] / 1e9
            c = MODELS[m]
            ax.plot([ai], [g], ls="none", marker=c["marker"], ms=5.5,
                    mec=c["color"], mew=1.0, mfc=c["color"] if filled else "white",
                    clip_on=False, zorder=3)
            items.append((ai, g, f"{c['short']} {impl}", TXT))
            ymax_pt = max(ymax_pt, g)
    lo = min([i[1] for i in items] + [bwm * x0]) / 2
    ax.set_xlim(x0, x1)
    ax.set_ylim(max(lo, 0.5), peak * 2.5)
    ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("Performance (GFLOP/s)")
    ax.grid(True, which="major")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    direct_labels(ax, items, dx=26, minsep=8, leader=True, fs=6.5)
    ais = sorted({round(COSTS[m]["ai"], 2) for m in models})
    ax.text(0.5, 0.02, f"all models: AI $\\approx$ {ais[0]:.2f} FLOP/B "
            "(markers offset for legibility)", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=6, color=GRAY)
    # roof labels
    a = " (assumed clock)" if D.clock_src == "assumed" else ""
    fig.canvas.draw()

    def slope_angle(x_a, x_b):
        pa = ax.transData.transform((x_a, bwm * x_a))
        pb = ax.transData.transform((x_b, bwm * x_b))
        return math.degrees(math.atan2(pb[1] - pa[1], pb[0] - pa[0]))

    ax.text(0.075, bwm * 0.075 * 1.35, f"DRAM roof ({bwm:.0f} GB/s)",
            rotation=slope_angle(0.075, 0.3), rotation_mode="anchor",
            fontsize=6.5, color=GRAY, ha="left", va="bottom")
    ax.text(x1, peak * 1.12,
            f"AVX2 FMA peak {peak:.0f} GFLOP/s @ {D.ghz:.1f} GHz{a}",
            fontsize=6.5,
            color=GRAY, ha="right", va="bottom")
    ax.plot([ridge], [peak], marker="o", ms=2.5, color=GRAY, zorder=2)
    ax.annotate(f"ridge {ridge:.1f}", (ridge, peak), xytext=(3, -8),
                textcoords="offset points", fontsize=6.5, color=GRAY,
                ha="left", va="top")
    ax.text(x1, scalar * 1.12, f"scalar ceiling ~{scalar:.0f}", fontsize=6.5,
            color=GRAY, ha="right", va="bottom")
    ax.legend(handles=[
        Line2D([], [], ls="none", marker="o", ms=5, mec=GRAY, mfc="white",
               label="thr (best)"),
        Line2D([], [], ls="none", marker="o", ms=5, mec=GRAY, mfc=GRAY,
               label="simd (best)")], loc="upper left")
    save(fig, out, "roofline")
    return ridge


def fig_model(D, out):
    models = [m for m in D.models() if D.has("thr", m) or D.has("simd", m)]
    if not models or D.bw_curve() is None:
        warn("model figure skipped (need STREAM, profile and thr/simd data)")
        return
    th = D.thread_list()
    smt = max(th) > D.cores
    fig, axs = new_fig(W2, len(models))
    axs = np.atleast_1d(axs)
    pp = np.geomspace(1, max(th), 100)
    for ax, m, tag in zip(axs, models, "abc"):
        items = []
        for impl in ("thr", "simd"):
            ps = D.ps(impl, m)
            if not ps:
                continue
            y = [D.med(impl, m, p) for p in ps]
            line(ax, ps, y, m, ls=IMPL_LS[impl])
            items.append((ps[-1], y[-1], impl, TXT))
            pr = D.predict(impl, m, pp)
            if pr is not None:
                ax.plot(pp, pr, ls=IMPL_LS[impl], lw=0.8, color=GRAY)
        thread_axis(ax, th, D.cores, smt)
        ax.set_title(f"({tag}) {MODELS[m]['short']}", fontsize=8, loc="left",
                     pad=8)
        ax.set_ylim(bottom=0)
        if ax is axs[0]:
            ax.set_ylabel("Throughput (tok/s)")
        direct_labels(ax, items)
    fig_legend(fig, [
        Line2D([], [], color=TXT, ls="-", lw=1.2, label="thr"),
        Line2D([], [], color=TXT, ls="--", lw=1.2, label="simd"),
        Line2D([], [], color=GRAY, ls="-", lw=0.8, label="model (thr)"),
        Line2D([], [], color=GRAY, ls="--", lw=0.8, label="model (simd)")])
    save(fig, out, "model")


def fig_numa(D, out):
    models = D.numa_models()
    if not models:
        return
    th = D.numa_threads()
    smt = max(th) > D.cores
    fig, axs = new_fig(W2, len(models))
    axs = np.atleast_1d(axs)
    for ax, m, tag in zip(axs, models, "abc"):
        for pl, c in PLACEMENTS.items():
            for impl in ("thr", "simd"):
                ps = D.numa_ps(pl, impl, m)
                if not ps:
                    continue
                ax.plot(ps, [D.numa_med(pl, impl, m, p) for p in ps],
                        ls=IMPL_LS[impl], color=c["color"], marker=c["marker"],
                        lw=1.1, ms=3.8, mec="white", mew=0.4, clip_on=False)
        ceil = [D.numa_ceiling(m, p) for p in th]
        if all(v is not None for v in ceil):
            ref_line(ax, th, ceil, ls="-")
            direct_labels(ax, [(th[-1], ceil[-1], "ceiling", TXT)])
        thread_axis(ax, th, D.cores, smt)
        ax.set_title(f"({tag}) {MODELS[m]['short']}", fontsize=8, loc="left",
                     pad=8)
        ax.set_ylim(bottom=0)
        if ax is axs[0]:
            ax.set_ylabel("Throughput (tok/s)")
    fig_legend(fig, [
        Line2D([], [], color=c["color"], marker=c["marker"], lw=1.1, ms=3.8,
               mec="white", mew=0.4, label=c["label"])
        for c in PLACEMENTS.values()] + [
        Line2D([], [], color=TXT, ls="-", lw=1.1, label="thr"),
        Line2D([], [], color=TXT, ls="--", lw=1.1, label="simd")])
    save(fig, out, "numa")


def fig_sync(D, out):
    key = [(s, m) for (s, m) in D.sync if m == "stories15M"]
    if not any(s == "spin" for s, _ in key) or not any(s == "cv" for s, _ in key):
        warn("sync figure skipped (need spin and cv data)")
        return
    th = sorted(set(D.sync[("spin", "stories15M")]) |
                set(D.sync[("cv", "stories15M")]))
    fig, ax = new_fig()
    items = []
    for s, col, mk, lab in (("spin", BLUE, "o", "spin"),
                            ("cv", ORANGE, "s", "cv")):
        d = D.sync[(s, "stories15M")]
        ps = sorted(d)
        y = [float(np.median(d[p])) for p in ps]
        ax.plot(ps, y, color=col, marker=mk, lw=1.2, ms=4.5, mec="white",
                mew=0.5, label=lab, clip_on=False)
        items.append((ps[-1], y[-1], lab, TXT))
    thread_axis(ax, th, D.cores, max(th) > D.cores)
    ax.set_ylabel("Throughput (tok/s)")
    ax.set_ylim(bottom=0)
    direct_labels(ax, items)
    ax.legend(loc="upper left")
    save(fig, out, "sync")


def fig_e5(D, out):
    models = [m for m in D.models() if D.has("seq", m)]
    if not models:
        warn("e5 figure skipped (no seq data)")
        return
    fig, axs = new_fig(W2, len(models))
    axs = np.atleast_1d(axs)
    for ax, m, tag in zip(axs, models, "abc"):
        cats = [("seq\n(1)", D.med("seq", m, 1))]
        p, t = D.best("thr", m)
        if t is not None:
            cats.append((f"thr\n({p})", t))
        if D.med("simd", m, 1) is not None:
            cats.append(("simd\n(1)", D.med("simd", m, 1)))
        p, t = D.best("simd", m)
        if t is not None:
            cats.append((f"simd\n({p})", t))
        p, t = D.best("cuda", m)
        if t is not None:
            cats.append(("cuda\n(GPU)", t))
        vals = [c[1] for c in cats]
        ax.bar(range(len(cats)), vals, width=0.68, color=BLUE)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.015, f"{v:.0f}", ha="center",
                    va="bottom", fontsize=7)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels([c[0] for c in cats], fontsize=7)
        ax.set_ylim(0, max(vals) * 1.14)
        ax.grid(False, axis="x")
        ax.tick_params(axis="x", length=0)
        ax.set_title(f"({tag}) {MODELS[m]['short']}", fontsize=8, loc="left")
        if ax is axs[0]:
            ax.set_ylabel("Throughput (tok/s)")
    save(fig, out, "e5")


def fig_profile(D, out):
    models = [m for m in MODELS if any(k[1] == m and k[0] == "thr"
                                       for k in D.profile)]
    if not models:
        warn("profile_breakdown skipped (no profile data)")
        return
    m = "stories110M" if "stories110M" in models else models[-1]
    ps = sorted(p for (i, mm, p) in D.profile if i == "thr" and mm == m)
    comp = [("matmul", "matmul", BLUE), ("attn", "attention", ORANGE),
            ("serial", "serial", GRAY)]
    fig, ax = new_fig()
    bottom = np.zeros(len(ps))
    for key, lab, col in comp:
        v = np.array([D.profile[("thr", m, p)][key] /
                      D.profile[("thr", m, p)]["steps"] * 1e3 for p in ps])
        ax.bar(range(len(ps)), v, bottom=bottom, width=0.7, color=col,
               edgecolor="white", linewidth=0.5, label=lab)
        bottom += v
    ax.set_xticks(range(len(ps)))
    ax.set_xticklabels([str(p) for p in ps])
    ax.set_xlabel("Threads")
    ax.set_ylabel(f"Time per token, {MODELS[m]['short']} (ms)")
    ax.grid(False, axis="x")
    ax.legend(loc="upper right")
    save(fig, out, "profile_breakdown")


# --------------------------------------------------------------------------
# Numbers, tables, summary
# --------------------------------------------------------------------------
def tex_escape(s):
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
           "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
           "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in str(s))


def fmt_tok(v):
    return "--" if v is None else (f"{v:.0f}" if v >= 100 else f"{v:.1f}")


def fmt(v, nd=1):
    return "--" if v is None else f"{v:.{nd}f}"


def _pct(v, nd=1):
    return "--" if v is None else f"{100 * v:.{nd}f}\\%"


pct = _pct


class Macros:
    def __init__(self, prefix):
        self.prefix = prefix
        self.items = []  # (name, value, meaning)

    def add(self, name, value, meaning):
        self.items.append((self.prefix + name, value, meaning))

    def per_model(self, name, fn, meaning):
        for m, c in MODELS.items():
            self.add(f"{name}{c['word']}", fn(m), f"{meaning} ({c['short']})")

    def render(self, source):
        lines = ["% produced by scripts/plot.py", f"% source: {source}",
                 "% Macros (value includes \\% where it is a percentage; "
                 "'--' = not available):"]
        for n, _, mean in self.items:
            lines.append(f"%   \\{n}: {mean}")
        lines.append("")
        for n, v, _ in self.items:
            lines.append(f"\\newcommand{{\\{n}}}{{{v}}}")
        return "\n".join(lines) + "\n"


def build_numbers(D):
    mac = Macros(D.prefix)
    A = mac.add
    PM = mac.per_model
    models = D.models()

    def ifm(fn):
        return lambda m: fn(m) if m in models else "--"

    PM("Params", lambda m: fmt(COSTS[m]["M"] / 1e6, 1),
       "matmul parameters touched per token, millions")
    PM("BytesPerTokenMB", lambda m: fmt(COSTS[m]["bytes"] / 1e6, 0),
       "model bytes streamed per token, MB")
    PM("AI", lambda m: fmt(COSTS[m]["ai"], 2), "arithmetic intensity, FLOP/byte")
    PM("SeqToks", ifm(lambda m: fmt_tok(D.med("seq", m, 1))),
       "sequential tok/s")
    PM("ThrOneToks", ifm(lambda m: fmt_tok(D.med("thr", m, 1))),
       "thr tok/s at 1 thread")
    PM("SeqEffBW", ifm(lambda m: fmt(eff_bw(D, "seq", m, 1), 1)),
       "seq effective bandwidth, GB/s (tok/s x bytes per token)")
    PM("SimdOneEffBW", ifm(lambda m: fmt(eff_bw(D, "simd", m, 1), 1)),
       "simd effective bandwidth at 1 thread, GB/s")
    PM("Regions", lambda m: str(8 * MODELS[m]["layers"] + 1),
       "parallel regions per token (8L+1)")
    PM("BestThrToks", ifm(lambda m: fmt_tok(D.best("thr", m)[1])),
       "best thr tok/s")
    PM("BestThrThreads", ifm(lambda m: fmt(D.best("thr", m)[0], 0)),
       "thread count of best thr")
    PM("BestThrSpeedup", ifm(lambda m: fmt(D.speedup("thr", m, D.best("thr", m)[0])
                                           if D.best("thr", m)[0] else None)),
       "best thr speedup over seq")
    PM("EffAtCores", ifm(lambda m: pct(
        (D.speedup("thr", m, D.cores) or 0) / D.cores
        if D.med("thr", m, D.cores) else None, 0)),
       "thr parallel efficiency at physical-core count")
    PM("EffAtMax", ifm(lambda m: pct(
        D.speedup("thr", m, max(D.ps("thr", m))) / max(D.ps("thr", m))
        if D.ps("thr", m) and D.med("seq", m, 1) else None, 0)),
       "thr parallel efficiency at max measured threads")
    PM("SimdOneToks", ifm(lambda m: fmt_tok(D.med("simd", m, 1))),
       "simd tok/s at 1 thread")
    PM("SimdOneSpeedup", ifm(lambda m: fmt(
        D.speedup("simd", m, 1) if D.med("simd", m, 1) else None)),
       "simd@1 speedup over seq")
    PM("BestSimdToks", ifm(lambda m: fmt_tok(D.best("simd", m)[1])),
       "best simd tok/s")
    PM("BestSimdThreads", ifm(lambda m: fmt(D.best("simd", m)[0], 0)),
       "thread count of best simd")
    PM("BestSimdSpeedup", ifm(lambda m: fmt(
        D.speedup("simd", m, D.best("simd", m)[0]) if D.best("simd", m)[0]
        else None)), "best simd speedup over seq")
    PM("BestCudaToks", ifm(lambda m: fmt_tok(D.best("cuda", m)[1])),
       "best cuda tok/s")
    PM("CudaEffBW", ifm(lambda m: fmt(
        eff_bw(D, "cuda", m, D.best("cuda", m)[0]) if D.best("cuda", m)[1]
        else None, 0)), "best cuda effective bandwidth, GB/s")
    PM("CudaOverSimdBest", ifm(lambda m: fmt(
        D.best("cuda", m)[1] / D.best("simd", m)[1]
        if D.best("cuda", m)[1] and D.best("simd", m)[1] else None, 2)),
       "best cuda / best simd")
    PM("SimdOverThrBest", ifm(lambda m: fmt(
        D.best("simd", m)[1] / D.best("thr", m)[1]
        if D.best("simd", m)[1] and D.best("thr", m)[1] else None, 2)),
       "best simd / best thr")
    PM("SimdOverThrOne", ifm(lambda m: fmt(
        D.med("simd", m, 1) / D.med("thr", m, 1)
        if D.med("simd", m, 1) and D.med("thr", m, 1) else None, 2)),
       "simd@1 / thr@1")
    PM("Fmeas", lambda m: pct(D.fmeas(m)["f"] if D.fmeas(m) else None, 2),
       "measured serial fraction (profile, 1 thread)")
    PM("MatmulShare", lambda m: pct(D.fmeas(m)["matmul"] if D.fmeas(m) else None),
       "matmul share of time at 1 thread")
    PM("AttnShare", lambda m: pct(D.fmeas(m)["attn"] if D.fmeas(m) else None),
       "attention share of time at 1 thread")
    PM("Ffit", lambda m: pct(D.ffit(m), 2),
       "Amdahl serial fraction fitted over all p")
    PM("FfitCores", lambda m: pct(D.ffit(m, D.cores), 2),
       "Amdahl serial fraction fitted over p <= cores")
    PM("AmdahlBound", lambda m: fmt(
        1 / D.fmeas(m)["f"] if D.fmeas(m) and D.fmeas(m)["f"] > 0 else None, 0),
       "Amdahl speedup bound 1/f_meas")

    def serial_ms(m, which):
        ps = sorted(p for (i, mm, p) in D.profile if i == "thr" and mm == m)
        if not ps:
            return None
        pr = D.profile[("thr", m, ps[0] if which == 0 else ps[-1])]
        return pr["serial"] / pr["steps"] * 1e3

    for (i, m, p), pr in sorted(D.profile.items()):
        if i == "thr" and p in P_WORDS:
            at = f"At{P_WORDS[p]}{MODELS[m]['word']}"
            A(f"SerialMs{at}", fmt(pr["serial"] / pr["steps"] * 1e3, 3),
              f"thr serial time per token at {p} threads, ms ({MODELS[m]['short']})")
            A(f"AttnMs{at}", fmt(pr["attn"] / pr["steps"] * 1e3, 2),
              f"thr attention time per token at {p} threads, ms ({MODELS[m]['short']})")
    PM("SerialMsOne", lambda m: fmt(serial_ms(m, 0), 3),
       "serial time per token at 1 thread, ms")
    PM("SerialMsMax", lambda m: fmt(serial_ms(m, 1), 3),
       "serial time per token at max profiled threads, ms")
    PM("PredCeilToks", lambda m: fmt_tok(D.ceiling(m)),
       "DRAM ceiling BW_max/bytes-per-token, tok/s")
    PM("PctCeilSimd", ifm(lambda m: pct(
        D.best("simd", m)[1] / D.ceiling(m)
        if D.best("simd", m)[1] and D.ceiling(m) else None, 0)),
       "best simd as % of DRAM ceiling")
    PM("PctCeilThr", ifm(lambda m: pct(
        D.best("thr", m)[1] / D.ceiling(m)
        if D.best("thr", m)[1] and D.ceiling(m) else None, 0)),
       "best thr as % of DRAM ceiling")
    PM("EffBWBestSimd", ifm(lambda m: fmt(
        eff_bw(D, "simd", m, D.best("simd", m)[0]) if D.best("simd", m)[0]
        else None)), "effective GB/s of best simd")
    PM("EffBWBestThr", ifm(lambda m: fmt(
        eff_bw(D, "thr", m, D.best("thr", m)[0]) if D.best("thr", m)[0]
        else None)), "effective GB/s of best thr")

    rd, tr = D.bw_curve("read"), D.bw_curve("triad")
    A("StreamReadMax", fmt(D.bw_max("read")), "STREAM read best, max over threads, GB/s")
    A("StreamReadMaxThreads", fmt(rd[0][int(np.argmax(rd[1]))] if rd else None, 0),
      "thread count at which STREAM read peaks")
    A("StreamReadOne", fmt(rd[1][0] if rd and rd[0][0] == 1 else None),
      "STREAM read best at 1 thread, GB/s")
    A("StreamTriadMax", fmt(D.bw_max("triad")), "STREAM triad best, max over threads, GB/s")
    A("StreamTriadOne", fmt(tr[1][0] if tr and tr[0][0] == 1 else None),
      "STREAM triad best at 1 thread, GB/s")
    A("Cores", str(D.cores), "physical cores (sockets x cores per socket)")
    A("ThreadsMax", str(max(D.thread_list()) if D.thread_list() else "--"),
      "largest thread count measured")
    A("SmtWays", str(D.smt), "hardware threads per core")
    A("CPUName", tex_escape(D.cpu_name), "CPU model name")
    A("LThree", tex_escape(D.l3), "L3 cache size")
    A("NumaNodes", str(D.numa_nodes), "NUMA nodes (lscpu)")
    A("CoresPerNode", str(D.cores_per_node), "physical cores per NUMA node")
    one = D.one_node_read()
    A("StreamReadOneNode", fmt(one[1] if one else None),
      "STREAM read best, GB/s, at the largest measured thread count that fits "
      "in one NUMA node ('--' on single-node platforms)")
    A("StreamReadOneNodeThreads", str(one[0]) if one else "--",
      "thread count used for StreamReadOneNode")
    A("MemGB", tex_escape(D.mem_gb or "n/a"), "installed memory, GB (free -g)")
    A("Compiler", tex_escape(D.compiler), "compiler and version")
    A("ClockGHz", fmt(D.ghz, 2), "clock used for the compute roof, GHz")
    A("ClockAssumed", {"assumed": "assumed", "lscpu": "measured",
                       "cli": "user-specified"}[D.clock_src],
      "clock source: assumed 3.0 GHz, read from lscpu, or user-specified")
    A("AvxPeakGflops", fmt(D.cores * D.ghz * 32, 0), "AVX2 FMA peak, GFLOP/s")
    A("ScalarPeakGflops", fmt(D.cores * D.ghz * 2, 0),
      "scalar ceiling, GFLOP/s")
    if D.l3_group:
        mb, cpl = D.l3_group
        A("LThreePerGroupMB", fmt(mb, 0), "L3 MB per sharing group (--l3-per-group-mb)")
        A("CoresPerLThree", str(cpl), "cores per L3 group (--cores-per-l3)")
        # same bytes-per-token as the DRAM ceiling: weights + average KV reads
        PM("LThreeFitThreads",
           lambda m: str(D.l3_fit_threads(m, mb, cpl) or "never"),
           "smallest measured thread count p with L3_group x ceil(p/cores per "
           "L3) >= bytes per token (weights + average KV-cache reads, as in "
           "the DRAM ceiling), 'never' if none")
        A("LThreeTotalMB", fmt(mb * math.ceil(max(D.thread_list(), default=1) / cpl), 0),
          "aggregate L3, MB, of the groups used at the largest thread count "
          "(compact pinning)")
    cv, where = D.max_cv()
    A("MaxCV", pct(cv, 1), "largest run-to-run coefficient of variation in E1")
    sr = D.sync_ratio().get("stories15M")
    A("SpinOverCvAtCores", fmt(sr["at_cores"], 2) if sr else "--",
      "spin / cv tok/s ratio (15M) at the core count (nearest common <= cores)")
    A("SyncThreadsAtCores", str(sr["p_cores"]) if sr else "--",
      "thread count used for SpinOverCvAtCores")
    A("SpinOverCvAtMax", fmt(sr["at_max"], 2) if sr else "--",
      "spin / cv tok/s ratio (15M) at the largest common thread count")
    A("SyncThreadsMax", str(sr["p_max"]) if sr else "--",
      "thread count used for SpinOverCvAtMax")
    # per-token and per-region cost of the two hand-off modes (15M, sync sweep)
    sp = D.sync.get(("spin", "stories15M"), {})
    cvd = D.sync.get(("cv", "stories15M"), {})
    pmax = sr["p_max"] if sr else None
    regions = 8 * MODELS["stories15M"]["layers"] + 1
    msp = 1e3 / float(np.median(sp[pmax])) if pmax else None
    mcv = 1e3 / float(np.median(cvd[pmax])) if pmax else None
    A("SyncRegionsFifteen", str(regions), "parallel regions per 15M token (8L+1)")
    A("SyncSpinMsMax", fmt(msp, 2), "spin: ms per 15M token at SyncThreadsMax")
    A("SyncCvMsMax", fmt(mcv, 1), "cv: ms per 15M token at SyncThreadsMax")
    A("SyncSpinUsRegionMax", fmt(msp * 1e3 / regions if msp else None, 0),
      "spin: microseconds per region (15M) at SyncThreadsMax")
    A("SyncCvUsRegionMax", fmt(mcv * 1e3 / regions if mcv else None, 0),
      "cv: microseconds per region (15M) at SyncThreadsMax")
    A("SyncExtraUsRegionMax",
      fmt((mcv - msp) * 1e3 / regions if msp and mcv else None, 0),
      "cv minus spin: extra microseconds per region (15M) at SyncThreadsMax")
    A("SyncSpinToksMax", fmt_tok(float(np.median(sp[pmax])) if pmax else None),
      "spin tok/s (15M, sync sweep median) at SyncThreadsMax")
    A("SyncSpinToksMaxLo", fmt_tok(min(sp[pmax]) if pmax else None),
      "slowest spin run (15M, sync sweep) at SyncThreadsMax")
    A("SyncSpinToksMaxHi", fmt_tok(max(sp[pmax]) if pmax else None),
      "fastest spin run (15M, sync sweep) at SyncThreadsMax")
    A("ThrToksAtSyncMaxFifteen",
      fmt_tok(D.med("thr", "stories15M", pmax) if pmax else None),
      "E1 thr tok/s (15M) at SyncThreadsMax, for comparison with the sync sweep")
    add_per_thread_numbers(D, mac)
    add_model_error_numbers(D, mac)
    if D.numa_models():
        add_numa_numbers(D, mac)
    return mac


def add_model_error_numbers(D, mac):
    """How far the min(Amdahl, bandwidth) model is from E1, within one NUMA node and beyond."""
    node = D.cores_per_node
    for impl, word in (("thr", "Thr"), ("simd", "Simd")):
        for m in D.models():
            if not D.has(impl, m):
                continue
            c = MODELS[m]
            ratios = {p: D.predict(impl, m, p) / D.med(impl, m, p)
                      for p in D.ps(impl, m) if D.predict(impl, m, p) and D.med(impl, m, p)}
            inside = [abs(r - 1) for p, r in ratios.items() if p <= node]
            pmax = max(ratios) if ratios else None
            mac.add(f"ModelErrNode{word}{c['word']}", pct(max(inside) if inside else None, 0),
                    f"max |model/measured - 1| for p <= cores per NUMA node, {impl} ({c['short']})")
            mac.add(f"ModelRatioMax{word}{c['word']}", fmt(ratios[pmax] if pmax else None),
                    f"model / measured at the max thread count, {impl} ({c['short']})")


# Thread counts spelled out for macro names (LaTeX names cannot contain digits).
P_WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 6: "Six", 8: "Eight",
           12: "Twelve", 16: "Sixteen", 24: "TwentyFour", 32: "ThirtyTwo",
           48: "FortyEight", 64: "SixtyFour", 96: "NinetySix", 128: "OneTwentyEight"}


def add_per_thread_numbers(D, mac):
    """E1 values at every measured thread count, e.g. \\<P>ThrSpeedupAtEightOneTen."""
    for impl, word in (("thr", "Thr"), ("simd", "Simd")):
        for m in D.models():
            if not D.has(impl, m):
                continue
            c = MODELS[m]
            for p in D.ps(impl, m):
                if p not in P_WORDS:
                    continue
                at = f"At{P_WORDS[p]}{c['word']}"
                s = D.speedup(impl, m, p)
                mac.add(f"{word}Toks{at}", fmt_tok(D.med(impl, m, p)),
                        f"{impl} tok/s at {p} threads ({c['short']})")
                mac.add(f"{word}Speedup{at}", fmt(s), f"{impl} speedup over seq at {p} threads ({c['short']})")
                mac.add(f"{word}Eff{at}", pct(s / p if s else None, 0),
                        f"{impl} speedup over seq / p at {p} threads ({c['short']})")
                mac.add(f"{word}EffBW{at}", fmt(eff_bw(D, impl, m, p), 1),
                        f"{impl} effective bandwidth at {p} threads, GB/s ({c['short']})")


def add_numa_numbers(D, mac):
    """E6 macros (only when <results>/numa/numa.csv exists)."""
    A, PM = mac.add, mac.per_model
    nm = D.numa_models()
    pmax = max(D.numa_threads())

    def ifm(fn):
        return lambda m: fn(m) if m in nm else "--"

    A("NumaThreadsMax", str(pmax), "largest thread count measured in E6")
    # Control on single-node machines: how much do the placements differ for thr
    # at the physical-core count (no SMT oversubscription)?
    spreads = []
    for m in nm:
        v = [D.numa_med(pl, "thr", m, D.cores) for pl in PLACEMENTS]
        if all(v):
            spreads.append(max(v) / min(v) - 1)
    A("NumaThrSpreadAtCores", pct(max(spreads) if spreads else None, 0),
      "E6 thr: largest (max/min - 1) over placements at the physical-core count, over models")
    for impl in ("thr", "simd"):
        I = impl.capitalize()
        for pl, c in PLACEMENTS.items():
            W = c["word"]
            PM(f"Numa{I}{W}Toks",
               ifm(lambda m: fmt_tok(D.numa_med(pl, impl, m, pmax))),
               f"E6 {impl} tok/s, {pl} placement, at NumaThreadsMax")
            PM(f"NumaBest{I}{W}Toks",
               ifm(lambda m: fmt_tok(D.numa_best(pl, impl, m)[1])),
               f"E6 best {impl} tok/s over threads, {pl} placement")
            PM(f"NumaBest{I}{W}Threads",
               ifm(lambda m: fmt(D.numa_best(pl, impl, m)[0], 0)),
               f"thread count of the best E6 {impl} run, {pl} placement")
        for pl in ("first-touch", "interleave"):
            W = PLACEMENTS[pl]["word"]
            PM(f"Numa{I}{W}OverMmap",
               ifm(lambda m: fmt(_ratio(D.numa_med(pl, impl, m, pmax),
                                        D.numa_med("mmap", impl, m, pmax)), 2)),
               f"E6 {impl} tok/s, {pl} / mmap, at NumaThreadsMax")

    def ft_best(m):
        return D.numa_best("first-touch", "simd", m)

    PM("NumaCeilToks", ifm(lambda m: fmt_tok(D.numa_ceiling(m, pmax))),
       "E6 ceiling (STREAM read at NumaThreadsMax / bytes per token), tok/s")
    PM("NumaEffBWBestFirstTouchSimd", ifm(lambda m: fmt(
        ft_best(m)[1] * COSTS[m]["bytes"] / 1e9 if ft_best(m)[1] else None)),
       "effective GB/s of the best E6 first-touch simd run")
    PM("NumaPctCeilBestFirstTouchSimd", ifm(lambda m: pct(
        _ratio(ft_best(m)[1], D.numa_ceiling(m, ft_best(m)[0]))
        if ft_best(m)[0] else None, 0)),
       "best E6 first-touch simd as % of the E6 ceiling at its thread count")
    for pl, c in PLACEMENTS.items():
        W = c["word"]

        def top(m, pl=pl):
            ps = D.page_share(pl, m)
            if not ps or not ps[2]:
                return None
            n = max(ps[2], key=lambda k: (ps[2][k], -k))
            return n, ps[2][n] / sum(ps[2].values())

        PM(f"Numa{W}TopNodePct", ifm(lambda m: pct(top(m)[1] if top(m) else None, 0)),
           f"E6 {pl}: share of weight pages on the most-loaded node (known nodes "
           "only; largest E6 thread count, simd else thr)")
        PM(f"Numa{W}TopNode", ifm(lambda m: str(top(m)[0]) if top(m) else "--"),
           f"E6 {pl}: id of the most-loaded NUMA node")
    PM("NumaFirstTouchNodes", ifm(lambda m: str(len(D.page_share("first-touch", m)[2]))
                                  if D.page_share("first-touch", m) else "--"),
       "E6 first-touch: number of NUMA nodes holding weight pages")
    PM("NumaMmapNodes", ifm(lambda m: str(len(D.page_share("mmap", m)[2]))
                            if D.page_share("mmap", m) else "--"),
       "E6 mmap: number of NUMA nodes holding weight pages")
    add_numa_detail_numbers(D, mac)


def add_numa_detail_numbers(D, mac):
    """E6 values at every measured thread count, the first-touch speedup over seq,
    the best CPU run of any placement against the GPU, and a time budget per token."""
    A = mac.add
    for m in D.numa_models():
        c = MODELS[m]
        M = c["word"]
        seq = D.med("seq", m, 1)
        for impl in ("thr", "simd"):
            I = impl.capitalize()
            for p in D.numa_ps("first-touch", impl, m):
                if p not in P_WORDS:
                    continue
                at = f"At{P_WORDS[p]}{M}"
                for pl, pc in PLACEMENTS.items():
                    A(f"Numa{I}{pc['word']}Toks{at}", fmt_tok(D.numa_med(pl, impl, m, p)),
                      f"E6 {impl} tok/s, {pl}, {p} threads ({c['short']})")
                mm = D.numa_med("mmap", impl, m, p)
                for pl in ("first-touch", "interleave"):
                    A(f"Numa{I}{PLACEMENTS[pl]['word']}OverMmap{at}",
                      fmt(_ratio(D.numa_med(pl, impl, m, p), mm), 2),
                      f"E6 {impl} {pl} / mmap at {p} threads ({c['short']})")
                A(f"NumaPctCeil{I}FirstTouch{at}",
                  pct(_ratio(D.numa_med("first-touch", impl, m, p), D.numa_ceiling(m, p)), 0),
                  f"E6 {impl} first-touch as % of STREAM read({p}) / bytes ({c['short']})")
            p, t = D.numa_best("first-touch", impl, m)
            A(f"Numa{I}FirstTouchSpeedup{M}", fmt(_ratio(t, seq)),
              f"best E6 {impl} first-touch tok/s / E1 seq tok/s ({c['short']})")
            A(f"Numa{I}FirstTouchEff{M}", pct(_ratio(t, seq) / p if t and seq else None, 0),
              f"best E6 {impl} first-touch speedup over seq / p ({c['short']})")
        for p in D.numa_threads():
            if p in P_WORDS:
                A(f"NumaCeilToksAt{P_WORDS[p]}{M}", fmt_tok(D.numa_ceiling(m, p)),
                  f"E6 ceiling STREAM read({p}) / bytes per token ({c['short']})")
        # Best CPU run of any version and placement (E1 + E6), against the GPU.
        cpu = [D.best(i, m)[1] for i in ("thr", "simd")]
        cpu += [D.numa_best(pl, i, m)[1] for pl in PLACEMENTS for i in ("thr", "simd")]
        cpu = max((v for v in cpu if v), default=None)
        A(f"BestCpuToks{M}", fmt_tok(cpu), f"best CPU tok/s over E1 and E6 ({c['short']})")
        A(f"CudaOverBestCpu{M}", fmt(_ratio(D.best("cuda", m)[1], cpu), 2),
          f"best cuda / best CPU over E1 and E6 ({c['short']})")
        # Time per token of the best first-touch simd run, and the time it would
        # take to stream its bytes at the STREAM read rate (only meaningful when the
        # model streams from DRAM, i.e. when streaming takes less than the token).
        p, t = D.numa_best("first-touch", "simd", m)
        ceil = D.numa_ceiling(m, p) if p else None
        if t and ceil and ceil > t:
            A(f"NumaTokenMs{M}", fmt(1e3 / t, 2),
              f"ms per token, best E6 first-touch simd ({c['short']})")
            A(f"NumaStreamMs{M}", fmt(1e3 / ceil, 2),
              f"bytes per token / STREAM read at that thread count, ms ({c['short']})")


def _ratio(a, b):
    return a / b if a is not None and b else None


def build_tables(D, prefix):
    P = prefix
    T = []

    def define(name, body):
        T.append(f"\\newcommand{{\\{P}{name}}}{{%\n{body}}}\n")

    rd, tr = D.bw_curve("read"), D.bw_curve("triad")

    def at_max(c):
        if c is None:
            return "n/a"
        return f"{c[1].max():.1f}~GB/s ({int(c[0][int(np.argmax(c[1]))])}~thr.)"

    rows = [("CPU", tex_escape(D.cpu_name)),
            ("Sockets $\\times$ cores $\\times$ threads",
             f"{D.sockets} $\\times$ {D.cps} $\\times$ {D.smt}"),
            ("NUMA nodes", str(D.numa_nodes)),
            ("L3 cache", tex_escape(D.l3)),
            ("Memory", (tex_escape(D.mem_gb) + "~GB") if D.mem_gb else "n/a"),
            ("STREAM read (max)", at_max(rd)),
            ("STREAM triad (max)", at_max(tr)),
            ("Compiler", tex_escape(D.compiler))]
    body = ("\\begin{tabular}{@{}ll@{}}\n\\toprule\n"
            "Item & Value \\\\\n\\midrule\n" +
            "".join(f"{k} & {v} \\\\\n" for k, v in rows) +
            "\\bottomrule\n\\end{tabular}\n")
    define("PlatformTable", body)

    models = D.models()
    ce = ("\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n"
          "Model & $M$ (M) & MB/tok & AI & Ceiling & thr & simd & "
          "simd/ceil. \\\\\n"
          " & & & & (tok/s) & (tok/s, $p$) & (tok/s, $p$) & \\\\\n\\midrule\n")
    for m in models:
        c = COSTS[m]
        pt, tt = D.best("thr", m)
        ps, ts = D.best("simd", m)
        ceil = D.ceiling(m)
        thr = f"{fmt_tok(tt)} ({pt})" if tt else "--"
        simd = f"{fmt_tok(ts)} ({ps})" if ts else "--"
        pc = pct(ts / ceil, 0) if ts and ceil else "--"
        ce += (f"{MODELS[m]['short']} & {c['M'] / 1e6:.1f} & "
               f"{c['bytes'] / 1e6:.0f} & {c['ai']:.2f} & {fmt_tok(ceil)} & "
               f"{thr} & {simd} & {pc} \\\\\n")
    ce += "\\bottomrule\n\\end{tabular}\n"
    define("CeilingTable", ce)

    # The fit over p <= cores differs from the fit over all p only when thread
    # counts beyond the physical cores (SMT) were measured.
    smt = max(D.thread_list(), default=0) > D.cores
    am = ("\\begin{tabular}{@{}l" + "r" * (6 if smt else 5) + "@{}}\n\\toprule\n"
          "Model & matmul & attn. & serial $f_\\mathrm{meas}$ & "
          + ("$f_\\mathrm{fit}^{\\le c}$ & " if smt else "")
          + "$f_\\mathrm{fit}$ & $1/f_\\mathrm{meas}$ \\\\\n\\midrule\n")
    for m in models:
        fm = D.fmeas(m)
        if fm is None:
            am += f"{MODELS[m]['short']} & " + " & ".join(["--"] * (6 if smt else 5)) + " \\\\\n"
            continue
        am += (f"{MODELS[m]['short']} & {pct(fm['matmul'])} & {pct(fm['attn'])} & "
               f"{pct(fm['f'], 2)} & "
               + (f"{pct(D.ffit(m, D.cores), 2)} & " if smt else "")
               + f"{pct(D.ffit(m), 2)} & "
               f"{fmt(1 / fm['f'] if fm['f'] > 0 else None, 0)} \\\\\n")
    am += "\\bottomrule\n\\end{tabular}\n"
    define("AmdahlTable", am)

    # Parallel efficiency of thr (speedup over seq / p) at every measured p, plus
    # the E6 first-touch runs of the largest model, which streams from DRAM at every p.
    ps = D.thread_list()
    ef = ("\\begin{tabular}{@{}l" + "r" * len(ps) + "@{}}\n\\toprule\n"
          "$p$ & " + " & ".join(str(p) for p in ps) + " \\\\\n\\midrule\n")
    for m in models:
        cells = [pct(D.speedup("thr", m, p) / p, 0) if D.speedup("thr", m, p) else "--"
                 for p in ps]
        ef += f"{MODELS[m]['short']} & " + " & ".join(cells) + " \\\\\n"
    if D.numa_models():
        big = max(D.numa_models(), key=lambda m: COSTS[m]["bytes"])
        seq = D.med("seq", big, 1)
        cells = [pct(D.numa_med("first-touch", "thr", big, p) / seq / p, 0)
                 if seq and D.numa_med("first-touch", "thr", big, p) else "--" for p in ps]
        ef += (f"{MODELS[big]['short']}, first-touch & " + " & ".join(cells)
               + " \\\\\n")
    ef += "\\bottomrule\n\\end{tabular}\n"
    define("EffTable", ef)
    names = (f"\\{P}PlatformTable, \\{P}CeilingTable, \\{P}AmdahlTable, "
             f"\\{P}EffTable")
    nm = D.numa_models()
    if nm:
        pmax = max(D.numa_threads())
        nt = ("\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n"
              f"Model & mmap & interleave & first-touch & first-touch/mmap & "
              f"ceiling \\\\\n & \\multicolumn{{3}}{{c}}{{(tok/s, simd, "
              f"$p={pmax}$)}} & & (tok/s) \\\\\n\\midrule\n")
        for m in nm:
            t = {pl: D.numa_med(pl, "simd", m, pmax) for pl in PLACEMENTS}
            r = _ratio(t["first-touch"], t["mmap"])
            nt += (f"{MODELS[m]['short']} & {fmt_tok(t['mmap'])} & "
                   f"{fmt_tok(t['interleave'])} & {fmt_tok(t['first-touch'])} & "
                   f"{fmt(r, 2) if r else '--'}$\\times$ & "
                   f"{fmt_tok(D.numa_ceiling(m, pmax))} \\\\\n")
        nt += "\\bottomrule\n\\end{tabular}\n"
        define("NumaTable", nt)
        names += f", \\{P}NumaTable"
    return ("% produced by scripts/plot.py\n"
            f"% tabular bodies (booktabs): {names}\n\n" + "\n".join(T))


def print_summary(D, ridge):
    pct = lambda v, nd=1: _pct(v, nd).replace("\\%", "%")  # noqa: E731
    print(f"Platform: {D.cpu_name} | {D.sockets}x{D.cps}x{D.smt} "
          f"(cores={D.cores}) | L3 {D.l3} | mem {D.mem_gb} GB | {D.compiler}")
    print(f"Clock for roofs: {D.ghz:.2f} GHz ({D.clock_src}); AVX2 peak "
          f"{D.cores * D.ghz * 32:.0f} GFLOP/s, scalar "
          f"{D.cores * D.ghz * 2:.0f} GFLOP/s")
    rd, tr = D.bw_max("read"), D.bw_max("triad")
    print(f"STREAM best: read max {fmt(rd)} GB/s, triad max {fmt(tr)} GB/s")
    print("\nModel constants")
    print(f"{'model':<12}{'M (M)':>8}{'MB/tok':>9}{'AI':>7}{'ceil tok/s':>12}")
    for m in D.models():
        c = COSTS[m]
        print(f"{m:<12}{c['M'] / 1e6:>8.2f}{c['bytes'] / 1e6:>9.1f}"
              f"{c['ai']:>7.3f}{fmt_tok(D.ceiling(m)):>12}")
    print("\nE1 (median tok/s)")
    for m in D.models():
        print(f"  {m}")
        for impl in D.impls():
            ps = D.ps(impl, m)
            if not ps:
                continue
            cells = []
            for p in ps:
                s = D.speedup(impl, m, p)
                cells.append(f"p={p}:{fmt_tok(D.med(impl, m, p))}"
                             + (f" (S={s:.2f})" if s and impl != "seq" else ""))
            print(f"    {impl:<5}" + "  ".join(cells))
    print("\nAmdahl")
    print(f"{'model':<12}{'matmul':>8}{'attn':>8}{'serial':>8}"
          f"{'f_fit<=c':>10}{'f_fit':>8}{'bound':>7}")
    for m in D.models():
        fm = D.fmeas(m)
        if not fm:
            continue
        print(f"{m:<12}{pct(fm['matmul']):>8}{pct(fm['attn']):>8}"
              f"{pct(fm['f'], 2):>8}{pct(D.ffit(m, D.cores), 2):>10}"
              f"{pct(D.ffit(m), 2):>8}{1 / fm['f']:>7.0f}")
        ser = [(p, D.profile[("thr", m, p)]) for p in
               sorted(p for (i, mm, p) in D.profile if i == "thr" and mm == m)]
        print("    serial ms/tok vs matmul ms/tok: " + "  ".join(
            f"p={p}:{x['serial'] / x['steps'] * 1e3:.3f}/"
            f"{x['matmul'] / x['steps'] * 1e3:.2f}" for p, x in ser))
    print("\nCeiling comparison")
    for m in D.models():
        ceil = D.ceiling(m)
        pt, tt = D.best("thr", m)
        ps, ts = D.best("simd", m)
        print(f"  {m}: ceiling {fmt_tok(ceil)}; thr {fmt_tok(tt)} (p={pt}); "
              f"simd {fmt_tok(ts)} (p={ps}); simd/ceiling "
              f"{pct(ts / ceil, 0) if ts and ceil else '--'}")
    one = D.one_node_read()
    print(f"\nNUMA: {D.numa_nodes} node(s), {D.cores_per_node} cores/node"
          + (f"; STREAM read at {one[0]} thr (one node) {one[1]:.1f} GB/s"
             if one else ""))
    if D.l3_group:
        mb, cpl = D.l3_group
        print(f"L3 capacity ({mb:g} MB per {cpl} cores): fit threads "
              + ", ".join(f"{MODELS[m]['short']}="
                          f"{D.l3_fit_threads(m, mb, cpl) or 'never'}"
                          for m in D.models()))
    print_numa_summary(D, pct)
    cv, where = D.max_cv()
    if cv is not None:
        print(f"\nMax CV: {100 * cv:.1f}% at {where}")
    for m, r in D.sync_ratio().items():
        print(f"Sync {m}: spin/cv = {r['at_cores']:.2f} at p={r['p_cores']}, "
              f"{r['at_max']:.2f} at p={r['p_max']}")


def print_numa_summary(D, pct):
    nm = D.numa_models()
    if not nm:
        return
    pmax = max(D.numa_threads())
    print(f"\nE6 NUMA weight placement (median tok/s; ceiling = E6 STREAM read "
          f"/ bytes per token; p_max={pmax})")
    for m in nm:
        print(f"  {m}: ceiling@{pmax} {fmt_tok(D.numa_ceiling(m, pmax))}")
        for impl in ("thr", "simd"):
            for pl in PLACEMENTS:
                ps = D.numa_ps(pl, impl, m)
                if not ps:
                    continue
                pb, tb = D.numa_best(pl, impl, m)
                print(f"    {impl:<5}{pl:<12}"
                      + " ".join(f"p={p}:{fmt_tok(D.numa_med(pl, impl, m, p))}"
                                 for p in ps) + f"  best {fmt_tok(tb)} (p={pb})")
        for impl in ("thr", "simd"):
            base = D.numa_med("mmap", impl, m, pmax)
            ft = D.numa_med("first-touch", impl, m, pmax)
            il = D.numa_med("interleave", impl, m, pmax)
            r = lambda v: fmt(_ratio(v, base), 2)  # noqa: E731
            print(f"    {impl} @p={pmax}: first-touch/mmap {r(ft)}x, "
                  f"interleave/mmap {r(il)}x")
        pb, tb = D.numa_best("first-touch", "simd", m)
        if tb:
            bw = tb * COSTS[m]["bytes"] / 1e9
            print(f"    best first-touch simd: {fmt_tok(tb)} tok/s at p={pb} = "
                  f"{bw:.1f} GB/s, "
                  f"{pct(_ratio(tb, D.numa_ceiling(m, pb)), 0)} of ceiling")
        for pl in PLACEMENTS:
            ps = D.page_share(pl, m)
            if not ps:
                continue
            impl, p, nodes = ps
            if nodes:
                n = max(nodes, key=lambda k: (nodes[k], -k))
                print(f"    pages {pl:<12}({impl}, p={p}): top node {n} holds "
                      f"{pct(nodes[n] / sum(nodes.values()), 0)}; "
                      f"{len(nodes)} node(s) populated")
            else:
                print(f"    pages {pl:<12}({impl}, p={p}): node unknown")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tex", required=True, type=Path)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--clock-ghz", type=float, default=None,
                    help="clock for the peak-FLOP roofs (overrides lscpu)")
    ap.add_argument("--l3-note", default=None,
                    help="text replacing the L3 entry, e.g. '16 MB per 4-core "
                    "CCX, 256 MB total'")
    ap.add_argument("--l3-per-group-mb", type=float, default=None,
                    help="L3 MB per sharing group (with --cores-per-l3)")
    ap.add_argument("--cores-per-l3", type=int, default=None,
                    help="cores sharing one L3 (with --l3-per-group-mb)")
    a = ap.parse_args()
    if (a.l3_per_group_mb is None) != (a.cores_per_l3 is None):
        ap.error("--l3-per-group-mb and --cores-per-l3 must be given together")

    setup_style()
    D = Data(a.results, a.clock_ghz, a.l3_note)
    D.prefix = a.prefix
    D.l3_group = ((a.l3_per_group_mb, a.cores_per_l3)
                  if a.l3_per_group_mb is not None else None)
    if not D.e1:
        warn("no E1 data; nothing to plot")
        return 1
    for fn in (fig_speedup, fig_bandwidth, fig_model, fig_numa, fig_sync,
               fig_e5, fig_profile):
        fn(D, a.out)
    ridge = fig_roofline(D, a.out)

    a.tex.mkdir(parents=True, exist_ok=True)
    (a.tex / "numbers.tex").write_text(build_numbers(D).render(str(a.results)))
    (a.tex / "tables.tex").write_text(build_tables(D, a.prefix))
    print_summary(D, ridge)
    return 0


if __name__ == "__main__":
    sys.exit(main())
