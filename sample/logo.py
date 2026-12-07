"""
Sequence logo and multiple sequence alignment (MSA) computation and visualization.

Calculates column-wise residue frequencies, Shannon information content (entropy and small-sample
correction), consensus sequences, and renders self-contained, responsive SVG sequence logos.
"""
import math
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

#: Normalised SVG letter paths (top-left is (0, 0), bottom-right is (1, 1)).
#: Precomputed vector paths allow SVG logo generation without runtime matplotlib dependency.
GLYPHS: Dict[str, str] = {
    "A": "M 0.693 0.818 L 0.308 0.818 L 0.247 1.000 L 0.000 1.000 L 0.353 0.000 L 0.647 0.000 L 1.000 1.000 L 0.753 1.000 L 0.693 0.818 Z M 0.369 0.632 L 0.631 0.632 L 0.500 0.234 L 0.369 0.632 Z",
    "C": "M 1.000 0.928 Q 0.916 0.964 0.826 0.982 Q 0.735 1.000 0.637 1.000 Q 0.343 1.000 0.172 0.865 Q 0.000 0.731 0.000 0.500 Q 0.000 0.269 0.172 0.135 Q 0.343 0.000 0.637 0.000 Q 0.735 0.000 0.826 0.018 Q 0.916 0.036 1.000 0.072 L 1.000 0.271 Q 0.916 0.224 0.834 0.202 Q 0.752 0.180 0.661 0.180 Q 0.499 0.180 0.406 0.265 Q 0.313 0.351 0.313 0.500 Q 0.313 0.649 0.406 0.735 Q 0.499 0.820 0.661 0.820 Q 0.752 0.820 0.834 0.798 Q 0.916 0.776 1.000 0.729 L 1.000 0.928 Z",
    "D": "M 0.274 0.195 L 0.274 0.805 L 0.372 0.805 Q 0.540 0.805 0.629 0.727 Q 0.718 0.648 0.718 0.499 Q 0.718 0.350 0.629 0.273 Q 0.541 0.195 0.372 0.195 L 0.274 0.195 Z M 0.000 0.000 L 0.289 0.000 Q 0.531 0.000 0.649 0.033 Q 0.768 0.065 0.853 0.143 Q 0.927 0.210 0.964 0.299 Q 1.000 0.387 1.000 0.499 Q 1.000 0.612 0.964 0.701 Q 0.927 0.790 0.853 0.857 Q 0.767 0.935 0.648 0.968 Q 0.528 1.000 0.289 1.000 L 0.000 1.000 L 0.000 0.000 Z",
    "E": "M 0.000 0.000 L 0.979 0.000 L 0.979 0.195 L 0.363 0.195 L 0.363 0.381 L 0.943 0.381 L 0.943 0.576 L 0.363 0.576 L 0.363 0.805 L 1.000 0.805 L 1.000 1.000 L 0.000 1.000 L 0.000 0.000 Z",
    "F": "M 0.000 0.000 L 1.000 0.000 L 1.000 0.195 L 0.371 0.195 L 0.371 0.381 L 0.963 0.381 L 0.963 0.576 L 0.371 0.576 L 0.371 1.000 L 0.000 1.000 L 0.000 0.000 Z",
    "G": "M 1.000 0.910 Q 0.899 0.955 0.791 0.977 Q 0.682 1.000 0.567 1.000 Q 0.305 1.000 0.153 0.865 Q 0.000 0.731 0.000 0.500 Q 0.000 0.267 0.155 0.134 Q 0.311 0.000 0.581 0.000 Q 0.686 0.000 0.781 0.018 Q 0.877 0.036 0.961 0.072 L 0.961 0.271 Q 0.874 0.225 0.788 0.203 Q 0.701 0.180 0.614 0.180 Q 0.453 0.180 0.366 0.263 Q 0.279 0.346 0.279 0.500 Q 0.279 0.653 0.363 0.737 Q 0.447 0.820 0.602 0.820 Q 0.644 0.820 0.680 0.815 Q 0.716 0.810 0.745 0.800 L 0.745 0.613 L 0.580 0.613 L 0.580 0.446 L 1.000 0.446 L 1.000 0.910 Z",
    "H": "M 0.000 0.000 L 0.288 0.000 L 0.288 0.381 L 0.712 0.381 L 0.712 0.000 L 1.000 0.000 L 1.000 1.000 L 0.712 1.000 L 0.712 0.576 L 0.288 0.576 L 0.288 1.000 L 0.000 1.000 L 0.000 0.000 Z",
    "I": "M 0.000 0.000 L 1.000 0.000 L 1.000 1.000 L 0.000 1.000 L 0.000 0.000 Z",
    "K": "M 0.000 0.000 L 0.264 0.000 L 0.264 0.365 L 0.643 0.000 L 0.949 0.000 L 0.457 0.474 L 1.000 1.000 L 0.670 1.000 L 0.264 0.606 L 0.264 1.000 L 0.000 1.000 L 0.000 0.000 Z",
    "L": "M 0.000 0.000 L 0.363 0.000 L 0.363 0.805 L 1.000 0.805 L 1.000 1.000 L 0.000 1.000 L 0.000 0.000 Z",
    "M": "M 0.000 0.000 L 0.295 0.000 L 0.500 0.535 L 0.706 0.000 L 1.000 0.000 L 1.000 1.000 L 0.781 1.000 L 0.781 0.269 L 0.574 0.808 L 0.427 0.808 L 0.220 0.269 L 0.220 1.000 L 0.000 1.000 L 0.000 0.000 Z",
    "N": "M 0.000 0.000 L 0.321 0.000 L 0.727 0.686 L 0.727 0.000 L 1.000 0.000 L 1.000 1.000 L 0.679 1.000 L 0.273 0.314 L 0.273 1.000 L 0.000 1.000 L 0.000 0.000 Z",
    "P": "M 0.000 0.000 L 0.520 0.000 Q 0.752 0.000 0.876 0.085 Q 1.000 0.170 1.000 0.326 Q 1.000 0.484 0.876 0.568 Q 0.752 0.653 0.520 0.653 L 0.313 0.653 L 0.313 1.000 L 0.000 1.000 L 0.000 0.000 Z M 0.313 0.187 L 0.313 0.466 L 0.486 0.466 Q 0.578 0.466 0.627 0.430 Q 0.677 0.393 0.677 0.326 Q 0.677 0.259 0.627 0.223 Q 0.578 0.187 0.486 0.187 L 0.313 0.187 Z",
    "Q": "M 0.527 0.850 L 0.507 0.850 Q 0.267 0.850 0.133 0.738 Q 0.000 0.626 0.000 0.426 Q 0.000 0.226 0.133 0.113 Q 0.266 0.000 0.500 0.000 Q 0.736 0.000 0.868 0.112 Q 1.000 0.224 1.000 0.426 Q 1.000 0.565 0.930 0.665 Q 0.860 0.765 0.729 0.815 L 0.924 1.000 L 0.685 1.000 L 0.527 0.850 Z M 0.500 0.153 Q 0.385 0.153 0.322 0.225 Q 0.259 0.296 0.259 0.426 Q 0.259 0.558 0.321 0.628 Q 0.383 0.698 0.500 0.698 Q 0.615 0.698 0.678 0.627 Q 0.741 0.555 0.741 0.426 Q 0.741 0.296 0.678 0.225 Q 0.615 0.153 0.500 0.153 Z",
    "R": "M 0.406 0.443 Q 0.495 0.443 0.534 0.413 Q 0.573 0.383 0.573 0.314 Q 0.573 0.246 0.534 0.216 Q 0.495 0.187 0.406 0.187 L 0.286 0.187 L 0.286 0.443 L 0.406 0.443 Z M 0.286 0.622 L 0.286 1.000 L 0.000 1.000 L 0.000 0.000 L 0.436 0.000 Q 0.655 0.000 0.757 0.066 Q 0.859 0.133 0.859 0.276 Q 0.859 0.375 0.806 0.439 Q 0.753 0.502 0.646 0.533 Q 0.705 0.545 0.751 0.587 Q 0.797 0.630 0.845 0.716 L 1.000 1.000 L 0.696 1.000 L 0.561 0.752 Q 0.520 0.677 0.478 0.649 Q 0.436 0.622 0.366 0.622 L 0.286 0.622 Z",
    "S": "M 0.917 0.048 L 0.917 0.252 Q 0.812 0.216 0.713 0.198 Q 0.614 0.180 0.526 0.180 Q 0.408 0.180 0.352 0.205 Q 0.296 0.229 0.296 0.281 Q 0.296 0.320 0.334 0.341 Q 0.372 0.363 0.471 0.378 L 0.610 0.400 Q 0.822 0.432 0.911 0.498 Q 1.000 0.564 1.000 0.685 Q 1.000 0.844 0.876 0.922 Q 0.751 1.000 0.496 1.000 Q 0.375 1.000 0.254 0.982 Q 0.133 0.965 0.011 0.931 L 0.011 0.721 Q 0.133 0.770 0.246 0.795 Q 0.359 0.820 0.464 0.820 Q 0.571 0.820 0.628 0.793 Q 0.685 0.766 0.685 0.715 Q 0.685 0.670 0.646 0.646 Q 0.608 0.621 0.492 0.602 L 0.366 0.580 Q 0.176 0.549 0.088 0.482 Q 0.000 0.414 0.000 0.299 Q 0.000 0.155 0.122 0.077 Q 0.244 0.000 0.474 0.000 Q 0.578 0.000 0.688 0.012 Q 0.799 0.024 0.917 0.048 Z",
    "T": "M 0.000 0.000 L 1.000 0.000 L 1.000 0.195 L 0.640 0.195 L 0.640 1.000 L 0.360 1.000 L 0.360 0.195 L 0.000 0.195 L 0.000 0.000 Z",
    "V": "M 0.000 0.000 L 0.247 0.000 L 0.500 0.738 L 0.753 0.000 L 1.000 0.000 L 0.647 1.000 L 0.353 1.000 L 0.000 0.000 Z",
    "W": "M 0.000 0.000 L 0.173 0.000 L 0.294 0.727 L 0.414 0.000 L 0.588 0.000 L 0.708 0.727 L 0.829 0.000 L 1.000 0.000 L 0.835 1.000 L 0.627 1.000 L 0.500 0.240 L 0.374 1.000 L 0.166 1.000 L 0.000 0.000 Z",
    "Y": "M 0.000 0.000 L 0.276 0.000 L 0.500 0.356 L 0.723 0.000 L 1.000 0.000 L 0.626 0.579 L 0.626 1.000 L 0.374 1.000 L 0.374 0.579 L 0.000 0.000 Z",
    "X": "M 0.655 0.490 L 1.000 1.000 L 0.732 1.000 L 0.500 0.658 L 0.269 1.000 L 0.000 1.000 L 0.346 0.490 L 0.013 0.000 L 0.282 0.000 L 0.500 0.322 L 0.717 0.000 L 0.987 0.000 L 0.655 0.490 Z",
}

#: Maximum information entropy for protein alphabet (20 amino acids) in bits.
H_MAX_PROTEIN: float = math.log2(20.0)  # ~4.321928 bits


def amino_acid_class(aa: str) -> str:
    """Classifies an amino acid into biochemical groups for color coding."""
    aa = aa.upper()
    if aa in "AVLIPWFM":
        return "hydrophobic"
    if aa in "DE":
        return "acidic"
    if aa in "KRH":
        return "basic"
    if aa in "GSTYCNQ":
        return "polar"
    return "other"


def amino_acid_hex(aa: str, dark_mode: bool = False) -> str:
    """Fallback inline hex colors for amino acid residue groups."""
    cls = amino_acid_class(aa)
    if cls == "hydrophobic":
        return "#fbbf24" if dark_mode else "#1e293b"
    if cls == "acidic":
        return "#f87171" if dark_mode else "#ef4444"
    if cls == "basic":
        return "#60a5fa" if dark_mode else "#3b82f6"
    if cls == "polar":
        return "#34d399" if dark_mode else "#10b981"
    return "#c084fc" if dark_mode else "#a855f7"


def parse_alignment_file(aln_path: str) -> List[Tuple[str, str]]:
    """
    Parses a FASTA-format multiple sequence alignment file.

    :param aln_path: Path to the `.aln` or FASTA alignment file.
    :returns: List of `(entry_id, aligned_sequence)` tuples.
    """
    if not os.path.exists(aln_path):
        return []

    records: List[Tuple[str, str]] = []
    with open(aln_path, "r", encoding="utf-8") as fh:
        cur_id: Optional[str] = None
        cur_seq: List[str] = []
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    records.append((cur_id, "".join(cur_seq)))
                cur_id = line[1:].split()[0].strip()
                cur_seq = []
            else:
                cur_seq.append(line)
        if cur_id is not None:
            records.append((cur_id, "".join(cur_seq)))

    return records


def compute_logo_data(records: List[Tuple[str, str]]) -> Dict[str, Any]:
    """
    Calculates column-wise conservation and letter heights for a sequence logo.

    Uses standard Shannon entropy with Schneider small-sample correction:
    `H = -sum(p * log2(p))`
    `e_n = (s - 1) / (2 * ln(2) * n)`
    `R = max(0, H_max - H - e_n)`
    `height = p * R`

    :param records: List of `(entry_id, aligned_sequence)`.
    :returns: Dictionary with summary statistics and per-column letter stacks.
    """
    if not records:
        return {
            "num_sequences": 0,
            "aln_length": 0,
            "mean_conservation": 0.0,
            "consensus": "",
            "conservation_string": "",
            "columns": [],
        }

    sequences = [r[1] for r in records]
    num_seqs = len(sequences)
    aln_len = max(len(s) for s in sequences)

    columns: List[Dict[str, Any]] = []
    consensus_chars: List[str] = []
    conservation_symbols: List[str] = []
    total_bits_sum = 0.0

    for pos in range(aln_len):
        chars = [s[pos].upper() for s in sequences if pos < len(s)]
        valid_chars = [c for c in chars if c in GLYPHS]
        n_valid = len(valid_chars)
        gap_count = len(chars) - n_valid

        if n_valid == 0:
            columns.append({
                "pos": pos + 1,
                "total_bits": 0.0,
                "non_gap_count": 0,
                "gap_count": gap_count,
                "total_count": num_seqs,
                "letters": [],
            })
            consensus_chars.append("-")
            conservation_symbols.append(" ")
            continue

        counts = Counter(valid_chars)
        # Shannon entropy
        H = -sum((cnt / n_valid) * math.log2(cnt / n_valid) for cnt in counts.values())
        # Schneider small-sample correction for alphabet size s=20
        e_n = 19.0 / (2.0 * math.log(2.0) * n_valid)
        R = max(0.0, H_MAX_PROTEIN - H - e_n)
        total_bits_sum += R

        # Letters stacked from smallest to largest height (largest letter on top)
        letter_list: List[Dict[str, Any]] = []
        for aa, cnt in counts.items():
            freq = cnt / n_valid
            h = freq * R
            letter_list.append({
                "letter": aa,
                "height": h,
                "freq": freq,
                "count": cnt,
                "color_class": amino_acid_class(aa),
                "hex_color": amino_acid_hex(aa),
            })
        letter_list.sort(key=lambda x: x["height"])

        columns.append({
            "pos": pos + 1,
            "total_bits": R,
            "non_gap_count": n_valid,
            "gap_count": gap_count,
            "total_count": num_seqs,
            "letters": letter_list,
        })

        # Consensus residue & conservation symbol
        most_common_aa, top_count = counts.most_common(1)[0]
        freq_top = top_count / num_seqs
        if freq_top >= 0.5:
            consensus_chars.append(most_common_aa)
        elif (top_count / n_valid) >= 0.5:
            consensus_chars.append(most_common_aa.lower())
        else:
            consensus_chars.append("-")

        if top_count == num_seqs:
            conservation_symbols.append("*")
        elif R >= 2.5:
            conservation_symbols.append(":")
        elif R >= 1.2:
            conservation_symbols.append(".")
        else:
            conservation_symbols.append(" ")

    mean_cons = total_bits_sum / aln_len if aln_len > 0 else 0.0

    return {
        "num_sequences": num_seqs,
        "aln_length": aln_len,
        "mean_conservation": round(mean_cons, 2),
        "consensus": "".join(consensus_chars),
        "conservation_string": "".join(conservation_symbols),
        "columns": columns,
    }


def make_ruler(aln_len: int) -> str:
    """Creates a monospace ruler line marking positions (1, 5, 10, 15...)."""
    if aln_len <= 0:
        return ""
    chars = [" "] * aln_len
    chars[0] = "1"
    for pos in range(5, aln_len + 1, 5):
        s = str(pos)
        idx = pos - 1
        for j, c in enumerate(s):
            if idx + j < aln_len:
                chars[idx + j] = c
    return "".join(chars)


def generate_logo_svg(
    logo_data: Dict[str, Any],
    col_width: float = 24.0,
    plot_height: float = 160.0,
    margin_left: float = 52.0,
    margin_bottom: float = 38.0,
    margin_top: float = 18.0,
    margin_right: float = 20.0,
) -> str:
    """
    Renders an SVG string containing the complete sequence logo.

    :param logo_data: Output of :func:`compute_logo_data`.
    :param col_width: Width of each alignment column in SVG user units.
    :param plot_height: Height of the bit stack area in SVG user units.
    :returns: Standalone SVG element string.
    """
    columns = logo_data.get("columns") or []
    aln_len = len(columns)
    if aln_len == 0:
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 120" width="100%" height="120">'
            '<text x="200" y="60" text-anchor="middle" fill="currentColor" opacity="0.6">'
            'No alignment data available</text></svg>'
        )

    content_width = aln_len * col_width
    total_width = margin_left + content_width + margin_right
    total_height = margin_top + plot_height + margin_bottom
    scale_y = plot_height / H_MAX_PROTEIN
    baseline_y = margin_top + plot_height

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_width:.1f} {total_height:.1f}" '
        f'width="{total_width:.1f}" height="{total_height:.1f}" class="sequence-logo-svg" '
        f'style="max-width: none; font-family: system-ui, -apple-system, sans-serif;">',
        "<defs>",
    ]
    for aa, d in GLYPHS.items():
        lines.append(f'  <path id="logo-{aa}" d="{d}" />')
    lines.append("</defs>")

    # Y-axis grid and ticks
    for bit in [1.0, 2.0, 3.0, 4.0, H_MAX_PROTEIN]:
        y = baseline_y - bit * scale_y
        lbl = f"{bit:.0f}" if bit != H_MAX_PROTEIN else "4.32"
        lines.append(
            f'<line x1="{margin_left:.1f}" y1="{y:.2f}" x2="{margin_left + content_width:.1f}" '
            f'y2="{y:.2f}" stroke="currentColor" stroke-opacity="0.12" stroke-dasharray="3,3" />'
        )
        lines.append(
            f'<line x1="{margin_left - 5:.1f}" y1="{y:.2f}" x2="{margin_left:.1f}" '
            f'y2="{y:.2f}" stroke="currentColor" stroke-width="1.5" stroke-opacity="0.7" />'
        )
        lines.append(
            f'<text x="{margin_left - 8:.1f}" y="{y + 3.5:.2f}" text-anchor="end" font-size="10" '
            f'font-family="monospace" fill="currentColor" opacity="0.75">{lbl}</text>'
        )

    # Y-axis vertical line
    lines.append(
        f'<line x1="{margin_left:.1f}" y1="{margin_top:.1f}" x2="{margin_left:.1f}" '
        f'y2="{baseline_y:.1f}" stroke="currentColor" stroke-width="1.5" stroke-opacity="0.8" />'
    )
    # Y-axis title
    lines.append(
        f'<text transform="rotate(-90)" x="{-baseline_y + plot_height / 2.0:.1f}" y="16" '
        f'text-anchor="middle" font-size="11" font-weight="600" fill="currentColor" opacity="0.85">Bits</text>'
    )
    # X-axis baseline
    lines.append(
        f'<line x1="{margin_left:.1f}" y1="{baseline_y:.1f}" x2="{margin_left + content_width:.1f}" '
        f'y2="{baseline_y:.1f}" stroke="currentColor" stroke-width="1.5" stroke-opacity="0.8" />'
    )

    # Columns
    for i, col in enumerate(columns):
        pos = col["pos"]
        x_col = margin_left + i * col_width
        x_center = x_col + col_width / 2.0

        # Position tick mark
        lines.append(
            f'<line x1="{x_center:.2f}" y1="{baseline_y:.1f}" x2="{x_center:.2f}" '
            f'y2="{baseline_y + 4:.1f}" stroke="currentColor" stroke-width="1" stroke-opacity="0.5" />'
        )
        # Position label
        if pos == 1 or pos % 5 == 0 or pos == aln_len:
            lines.append(
                f'<text x="{x_center:.2f}" y="{baseline_y + 16:.1f}" text-anchor="middle" '
                f'font-size="10" font-family="monospace" fill="currentColor" opacity="0.8">{pos}</text>'
            )

        # Tooltip text
        breakdown_rows = [
            f'{l["letter"]}: {l["freq"] * 100:.1f}% ({l["height"]:.2f} bits)'
            for l in reversed(col["letters"])
        ]
        breakdown_str = "&#10;".join(breakdown_rows)
        tooltip = (
            f"Position {pos}: {col['total_bits']:.2f} bits "
            f"({col['non_gap_count']}/{col['total_count']} non-gap)&#10;{breakdown_str}"
        )

        lines.append(f'<g class="logo-column" data-pos="{pos}">')
        lines.append(f"<title>{tooltip}</title>")
        # Transparent rect for hover target
        lines.append(
            f'<rect x="{x_col:.2f}" y="{margin_top:.1f}" width="{col_width:.2f}" '
            f'height="{plot_height:.1f}" fill="transparent" class="col-hover-rect" />'
        )

        # Stack letters from bottom to top
        y_bottom = baseline_y
        for l in col["letters"]:
            h_px = l["height"] * scale_y
            if h_px < 0.2:
                continue
            y_top = y_bottom - h_px
            w = max(1.0, col_width - 2.0)
            x = x_col + 1.0
            lines.append(
                f'<use href="#logo-{l["letter"]}" transform="translate({x:.2f}, {y_top:.2f}) '
                f'scale({w:.2f}, {h_px:.2f})" class="aa-letter aa-{l["color_class"]}" '
                f'fill="{l["hex_color"]}" />'
            )
            y_bottom = y_top
        lines.append("</g>")

    lines.append("</svg>")
    return "\n".join(lines)
