"""Static figures: matplotlib charts and a Pillow rendering of a chat transcript."""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SERIES_1 = "#257de0"
SERIES_2 = "#f47230"
SERIES_3 = "#00b894"
BLUES = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def confusion_png(intent_eval: dict, path: Path) -> None:
    labels = intent_eval["labels"]
    cm = intent_eval["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(8.6, 7.4), dpi=130)
    ax.imshow(cm, cmap=BLUES)
    ax.set_xticks(range(len(labels)), labels, rotation=55, ha="right", fontsize=8, color=TEXT_2)
    ax.set_yticks(range(len(labels)), labels, fontsize=8, color=TEXT_2)
    vmax = max(max(r) for r in cm) or 1
    for i, row in enumerate(cm):
        for j, v in enumerate(row):
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if v > vmax * 0.55 else TEXT)
    ax.set_xlabel("Predicted intent (TF-IDF + logistic regression, no fallback)", color=TEXT, fontsize=9)
    ax.set_ylabel("True intent", color=TEXT, fontsize=9)
    ax.set_title(
        f"Held-out intent test set (n={intent_eval['test_size']}, unseen templates)\n"
        f"model accuracy {intent_eval['model_only_accuracy']:.1%}  |  with keyword fallback "
        f"{intent_eval['with_threshold_and_keyword_fallback_accuracy']:.1%}",
        color=TEXT, fontsize=10, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


def simulation_png(sweep: list[dict], path: Path) -> None:
    """sweep: list of simulation summaries (one per noise configuration)."""
    base = sweep[0]
    goals = list(base["by_goal"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=130)

    ax = axes[0]
    turns = [base["by_goal"][g]["avg_turns"] for g in goals]
    bars = ax.bar(goals, turns, color=SERIES_1, width=0.55)
    for b, v in zip(bars, turns):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
    ax.set_ylabel("Average user turns per dialogue", color=TEXT, fontsize=9)
    ax.set_title(f"Turns by goal (typo {base['typo_rate']:.0%}, off-script {base['offscript_rate']:.0%})",
                 color=TEXT, fontsize=10, loc="left")
    _style(ax)

    ax = axes[1]
    names = [f"typo {s['typo_rate']:.0%}\noff-script {s['offscript_rate']:.0%}" for s in sweep]
    rates = [s["fallback_turn_rate"] * 100 for s in sweep]
    bars = ax.bar(names, rates, color=SERIES_1, width=0.5)
    for b, s in zip(bars, sweep):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15,
                f"{s['fallback_turn_rate']:.1%} fallback\n{s['task_success_rate']:.1%} success, {s['avg_turns_all']:.2f} turns",
                ha="center", va="bottom", fontsize=7.8, color=TEXT)
    ax.set_ylabel("Bot turns that were 'didn't understand' (%)", color=TEXT, fontsize=9)
    ax.set_ylim(0, max(rates + [1]) * 1.6)
    ax.set_title(f"Robustness sweep ({base['dialogues']} simulated dialogues each)", color=TEXT, fontsize=10, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


def _font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for base in ("/usr/share/fonts/truetype/dejavu/", ""):
        try:
            return ImageFont.truetype(base + name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def transcript_png(result: dict, path: Path, title: str, width: int = 760) -> None:
    """Render a scripted dialogue as chat bubbles (user right, bot left)."""
    font, small, head = _font(15), _font(12), _font(17, bold=True)
    pad, bubble_max = 18, int(width * 0.68)
    wrap_chars = 52
    items = []
    for turn in result["log"]:
        items.append(("user", turn["user"], ""))
        meta = f"intent={turn['intent']} ({turn['confidence']:.2f}) -> {turn['state']}"
        items.append(("bot", turn["bot"], meta))
        if turn.get("quick_replies"):
            items.append(("qr", "  ".join(f"[{q}]" for q in turn["quick_replies"][:5]), ""))

    def lines_for(text: str) -> list[str]:
        out = []
        for para in text.split("\n"):
            out.extend(textwrap.wrap(para, wrap_chars) or [""])
        return out

    line_h = 21
    heights = []
    for kind, text, meta in items:
        n = len(lines_for(text)) if kind != "qr" else 1
        heights.append(n * line_h + (22 if kind != "qr" else 8) + (16 if meta else 0) + 12)
    total_h = 70 + sum(heights) + pad
    img = Image.new("RGB", (width, total_h), "#f4f5f7")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, width, 56], fill="#1f2a44")
    d.text((pad, 17), title, font=head, fill="#ffffff")
    y = 70
    for (kind, text, meta), h in zip(items, heights):
        if kind == "qr":
            d.text((pad + 12, y), text, font=small, fill=SERIES_1)
            y += h
            continue
        ls = lines_for(text)
        tw = max(d.textlength(line, font=font) for line in ls)
        bw = min(bubble_max, int(tw) + 28)
        bh = len(ls) * line_h + 18
        if kind == "user":
            x0 = width - pad - bw
            fill, color = SERIES_1, "#ffffff"
        else:
            x0 = pad
            fill, color = "#ffffff", TEXT
        d.rounded_rectangle([x0, y, x0 + bw, y + bh], radius=14, fill=fill,
                            outline=None if kind == "user" else "#d9dce1")
        for i, line in enumerate(ls):
            d.text((x0 + 14, y + 9 + i * line_h), line, font=font, fill=color)
        if meta:
            d.text((x0 + 4, y + bh + 3), meta, font=small, fill=TEXT_2)
        y += h
    img.save(path)
