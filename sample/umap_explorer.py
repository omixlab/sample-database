"""
Interactive UMAP coordinate loader and activity-filtering query helper for ``/analytics``.

Reads the precomputed 2D UMAP projection (``umap_embedding.csv``) once and caches it in memory
keyed by file mtime. Combines those coordinates with live SQLite queries against ``peptides``,
``peptide_names``, and ``activities`` (strictly excluding decoys) so the Analytics dashboard can
render an interactive Plotly.js WebGL scatter plot colored by:

* **Activity type / group** (categorical: antibacterial, anticancer, antifungal, antiviral, ...), or
* **Activity value** (continuous colorscale filtered by target organism, assay metric, unit, and
  display scale: molar potency ``-log10[M]``, ``log10(value)``, or linear reported value).
"""
import csv
import logging
import math
import os
import sqlite3
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("sample.umap_explorer")

_CACHE: Dict[str, Any] = {"path": None, "mtime": None, "coords": {}}

_INVALID_ORGANISMS = {"", "none", "nan", "n/a", "-", "null"}


def find_umap_csv(data_dir: Optional[str] = None) -> Optional[str]:
    """
    Locates ``umap_embedding.csv`` in priority order:
      1. ``SAMPLE_UMAP_CSV`` environment override (used by custom deployments and tests)
      2. ``<data_dir>/sample_final_release/umap_embedding.csv``
      3. ``<repo_root>/paper/umap_embedding.csv``
    """
    override = os.environ.get("SAMPLE_UMAP_CSV", "").strip()
    if override and os.path.isfile(override):
        return override

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_data = data_dir or os.path.join(repo_root, "data")
    candidates = (
        os.path.join(base_data, "sample_final_release", "umap_embedding.csv"),
        os.path.join(repo_root, "paper", "umap_embedding.csv"),
    )
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def load_umap_coords(data_dir: Optional[str] = None) -> Dict[str, Tuple[float, float]]:
    """
    Loads ``{entry_id: (x, y)}`` from ``umap_embedding.csv``, caching by file mtime.
    """
    path = find_umap_csv(data_dir=data_dir)
    if not path:
        return {}
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return {}
    if _CACHE["path"] == path and _CACHE["mtime"] == mtime and _CACHE["coords"]:
        return _CACHE["coords"]

    coords: Dict[str, Tuple[float, float]] = {}
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            eid = (row.get("entry_id") or "").strip()
            if not eid:
                continue
            try:
                x = round(float(row["umap_x"]), 4)
                y = round(float(row["umap_y"]), 4)
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                coords[eid] = (x, y)

    _CACHE["path"] = path
    _CACHE["mtime"] = mtime
    _CACHE["coords"] = coords
    logger.info(f"Loaded {len(coords):,} UMAP coordinates from {path}.")
    return coords


def _open_readonly(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def get_filter_options(db_path: str, data_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Returns available filter values (activity groups, top target organisms, metrics, units)
    plus whether UMAP coordinates are available on disk.
    """
    coords = load_umap_coords(data_dir=data_dir)
    if not os.path.isfile(db_path):
        return {
            "available": bool(coords),
            "total_coords": len(coords),
            "activity_groups": [],
            "top_organisms": [],
            "metrics": [],
            "units": [],
        }

    conn = _open_readonly(db_path)
    try:
        groups = [
            {"value": r[0], "count": int(r[1])}
            for r in conn.execute(
                "SELECT LOWER(TRIM(a.activity_group)) AS g, COUNT(DISTINCT a.entry_id) AS n "
                "FROM activities a "
                "JOIN peptides p ON p.entry_id = a.entry_id "
                "WHERE COALESCE(p.is_decoy, 0) = 0 "
                "  AND a.activity_group IS NOT NULL AND TRIM(a.activity_group) != '' "
                "GROUP BY g ORDER BY n DESC LIMIT 30"
            ).fetchall()
        ]
        organisms = [
            {"value": r[0], "count": int(r[1])}
            for r in conn.execute(
                "SELECT TRIM(a.target_organism) AS org, COUNT(DISTINCT a.entry_id) AS n "
                "FROM activities a "
                "JOIN peptides p ON p.entry_id = a.entry_id "
                "WHERE COALESCE(p.is_decoy, 0) = 0 "
                "  AND a.target_organism IS NOT NULL AND TRIM(a.target_organism) != '' "
                "  AND LOWER(TRIM(a.target_organism)) NOT IN ('none', 'nan', 'n/a', '-') "
                "GROUP BY org ORDER BY n DESC LIMIT 150"
            ).fetchall()
        ]
        metrics = [
            {"value": r[0], "count": int(r[1])}
            for r in conn.execute(
                "SELECT TRIM(a.activity_type) AS m, COUNT(DISTINCT a.entry_id) AS n "
                "FROM activities a "
                "JOIN peptides p ON p.entry_id = a.entry_id "
                "WHERE COALESCE(p.is_decoy, 0) = 0 "
                "  AND a.activity_type IS NOT NULL AND TRIM(a.activity_type) != '' "
                "GROUP BY m ORDER BY n DESC LIMIT 60"
            ).fetchall()
        ]
        units = [
            {"value": r[0], "count": int(r[1])}
            for r in conn.execute(
                "SELECT TRIM(a.unit) AS u, COUNT(DISTINCT a.entry_id) AS n "
                "FROM activities a "
                "JOIN peptides p ON p.entry_id = a.entry_id "
                "WHERE COALESCE(p.is_decoy, 0) = 0 "
                "  AND a.unit IS NOT NULL AND TRIM(a.unit) != '' "
                "GROUP BY u ORDER BY n DESC LIMIT 50"
            ).fetchall()
        ]
    finally:
        conn.close()

    return {
        "available": bool(coords),
        "total_coords": len(coords),
        "activity_groups": groups,
        "top_organisms": organisms,
        "metrics": metrics,
        "units": units,
    }


def _primary_names(conn: sqlite3.Connection) -> Dict[str, str]:
    """Returns one display name per entry_id (first harvested name)."""
    names: Dict[str, str] = {}
    try:
        for eid, name in conn.execute(
            "SELECT entry_id, name FROM peptide_names WHERE name IS NOT NULL AND TRIM(name) != ''"
        ):
            if eid not in names:
                names[eid] = str(name)
    except sqlite3.OperationalError:
        pass
    return names


def _has_potency_column(conn: sqlite3.Connection) -> bool:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(activities)").fetchall()}
    return "potency" in cols


def query_umap_data(
    db_path: str,
    *,
    color_by: str = "activity_group",
    activity_group: str = "",
    target_organism: str = "",
    activity_type: str = "",
    unit: str = "",
    value_scale: str = "potency",
    show_background: bool = True,
    data_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Builds a compact columnar JSON payload for Plotly.js WebGL ``scattergl`` rendering.

    :param db_path: Path to ``sample.db``.
    :param color_by: ``"activity_group"`` (categorical) or ``"activity_value"`` (continuous).
    :param activity_group: Optional filter on ``activities.activity_group`` (case-insensitive).
    :param target_organism: Optional filter on ``activities.target_organism`` (case-insensitive
        substring or exact match).
    :param activity_type: Optional filter on ``activities.activity_type`` (e.g. ``MIC``, ``IC50``).
    :param unit: Optional filter on ``activities.unit`` (e.g. ``uM``, ``ug/mL``).
    :param value_scale: ``"potency"`` (``-log10[M]``), ``"log10"`` (``log10(value)``), or
        ``"linear"`` (reported value).
    :param show_background: Include non-matching peptides as a muted background trace so filtered
        cohorts stay anchored in the full peptide landscape.
    :returns: Dict ready to serialize to JSON for the browser.
    """
    coords = load_umap_coords(data_dir=data_dir)
    if not coords:
        return {
            "available": False,
            "detail": "UMAP coordinates (umap_embedding.csv) were not found on disk.",
        }
    if not os.path.isfile(db_path):
        return {
            "available": False,
            "detail": f"Database not found at {db_path}.",
        }

    clean_color = "activity_value" if color_by == "activity_value" else "activity_group"
    clean_scale = value_scale if value_scale in ("potency", "log10", "linear") else "potency"
    clean_group = (activity_group or "").strip().lower()
    clean_org = (target_organism or "").strip()
    clean_metric = (activity_type or "").strip()
    clean_unit = (unit or "").strip()

    conn = _open_readonly(db_path)
    try:
        # 1. Load real (non-decoy) peptides that have UMAP coordinates.
        peptides: Dict[str, str] = {}
        for eid, seq in conn.execute(
            "SELECT entry_id, sequence FROM peptides WHERE COALESCE(is_decoy, 0) = 0"
        ):
            if eid in coords:
                peptides[eid] = str(seq or "")

        names = _primary_names(conn)

        # 2. Build filtered activity query.
        has_potency = _has_potency_column(conn)
        pot_col = "a.potency" if has_potency else "NULL"
        where = ["COALESCE(p.is_decoy, 0) = 0"]
        params: List[Any] = []
        if clean_group:
            where.append("LOWER(TRIM(a.activity_group)) = ?")
            params.append(clean_group)
        if clean_org:
            where.append("LOWER(TRIM(a.target_organism)) LIKE ?")
            params.append(f"%{clean_org.lower()}%")
        if clean_metric:
            where.append("LOWER(TRIM(a.activity_type)) = ?")
            params.append(clean_metric.lower())
        if clean_unit:
            where.append("LOWER(TRIM(a.unit)) = ?")
            params.append(clean_unit.lower())

        has_any_filter = bool(clean_group or clean_org or clean_metric or clean_unit)

        sql = (
            f"SELECT a.entry_id, LOWER(TRIM(a.activity_group)), a.value, TRIM(a.unit), "
            f"       {pot_col}, TRIM(a.target_organism), TRIM(a.activity_type) "
            f"FROM activities a "
            f"JOIN peptides p ON p.entry_id = a.entry_id "
            f"WHERE {' AND '.join(where)}"
        )

        # Group measurements per peptide.
        entry_groups: Dict[str, Dict[str, int]] = {}
        entry_vals: Dict[str, List[float]] = {}
        entry_raw_vals: Dict[str, List[float]] = {}
        entry_units: Dict[str, set] = {}
        entry_metrics: Dict[str, set] = {}

        for eid, grp, val, u, pot, org, met in conn.execute(sql, params):
            if eid not in peptides:
                continue
            if grp:
                counts = entry_groups.setdefault(eid, {})
                counts[grp] = counts.get(grp, 0) + 1
            if clean_color == "activity_value":
                # Pick numeric value according to requested scale.
                if clean_scale == "potency":
                    if pot is not None and math.isfinite(float(pot)):
                        entry_vals.setdefault(eid, []).append(float(pot))
                elif clean_scale == "log10":
                    if val is not None and float(val) > 0 and math.isfinite(float(val)):
                        entry_vals.setdefault(eid, []).append(math.log10(float(val)))
                else:
                    if val is not None and math.isfinite(float(val)):
                        entry_vals.setdefault(eid, []).append(float(val))
                if val is not None and math.isfinite(float(val)):
                    entry_raw_vals.setdefault(eid, []).append(float(val))
                if u:
                    entry_units.setdefault(eid, set()).add(u)
                if met:
                    entry_metrics.setdefault(eid, set()).add(met)
    finally:
        conn.close()

    def _seq_preview(seq: str) -> str:
        return seq if len(seq) <= 32 else (seq[:29] + "...")

    if clean_color == "activity_group":
        # Partition into categorical traces by dominant activity group (multi-activity noted in detail).
        buckets: Dict[str, Dict[str, List[Any]]] = {}
        background: Dict[str, List[Any]] = {"id": [], "x": [], "y": [], "name": [], "seq": [], "groups": []}

        for eid, seq in peptides.items():
            x, y = coords[eid]
            grp_counts = entry_groups.get(eid)
            if not grp_counts:
                if has_any_filter:
                    if show_background:
                        background["id"].append(eid)
                        background["x"].append(x)
                        background["y"].append(y)
                        background["name"].append(names.get(eid, ""))
                        background["seq"].append(_seq_preview(seq))
                        background["groups"].append("Unmatched")
                    continue
                dominant = "Other / Unannotated"
                all_grps = "Unannotated"
            else:
                sorted_grps = sorted(grp_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                dominant = sorted_grps[0][0].capitalize()
                all_grps = ", ".join(g.capitalize() for g, _ in sorted_grps)

            b = buckets.setdefault(
                dominant, {"id": [], "x": [], "y": [], "name": [], "seq": [], "groups": []}
            )
            b["id"].append(eid)
            b["x"].append(x)
            b["y"].append(y)
            b["name"].append(names.get(eid, ""))
            b["seq"].append(_seq_preview(seq))
            b["groups"].append(all_grps)

        # Sort traces largest-first, keeping Other / Unannotated last.
        ordered_names = sorted(
            buckets.keys(),
            key=lambda k: (k == "Other / Unannotated", -len(buckets[k]["id"]), k),
        )
        traces = [
            {"label": name, "count": len(buckets[name]["id"]), **buckets[name]}
            for name in ordered_names
        ]
        matched_count = sum(t["count"] for t in traces)
        return {
            "available": True,
            "color_by": "activity_group",
            "total_peptides": len(peptides),
            "matched_count": matched_count,
            "background_count": len(background["id"]),
            "traces": traces,
            "background": background if (has_any_filter and show_background and background["id"]) else None,
        }

    # Continuous mode: color_by == "activity_value"
    fg: Dict[str, List[Any]] = {
        "id": [], "x": [], "y": [], "val": [], "raw": [],
        "n": [], "unit": [], "metric": [], "name": [], "seq": [], "groups": [],
    }
    bg: Dict[str, List[Any]] = {"id": [], "x": [], "y": [], "name": [], "seq": [], "groups": []}

    for eid, seq in peptides.items():
        x, y = coords[eid]
        vals = entry_vals.get(eid)
        grp_counts = entry_groups.get(eid) or {}
        all_grps = ", ".join(
            g.capitalize() for g, _ in sorted(grp_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ) or "Unannotated"

        if vals:
            med_val = round(float(median(vals)), 4)
            raw_list = entry_raw_vals.get(eid) or []
            med_raw = round(float(median(raw_list)), 4) if raw_list else None
            u_set = sorted(entry_units.get(eid) or ())
            m_set = sorted(entry_metrics.get(eid) or ())
            fg["id"].append(eid)
            fg["x"].append(x)
            fg["y"].append(y)
            fg["val"].append(med_val)
            fg["raw"].append(med_raw)
            fg["n"].append(len(vals))
            fg["unit"].append(u_set[0] if len(u_set) == 1 else (", ".join(u_set[:3]) if u_set else ""))
            fg["metric"].append(m_set[0] if len(m_set) == 1 else (", ".join(m_set[:3]) if m_set else ""))
            fg["name"].append(names.get(eid, ""))
            fg["seq"].append(_seq_preview(seq))
            fg["groups"].append(all_grps)
        elif show_background:
            bg["id"].append(eid)
            bg["x"].append(x)
            bg["y"].append(y)
            bg["name"].append(names.get(eid, ""))
            bg["seq"].append(_seq_preview(seq))
            bg["groups"].append("No matching measurement")

    if clean_scale == "potency":
        colorbar_title = "Potency (-log10[M])"
    elif clean_scale == "log10":
        colorbar_title = f"log10({clean_unit or 'value'})"
    else:
        colorbar_title = clean_unit or "Reported value"

    unit_warning = None
    if clean_scale in ("linear", "log10") and not clean_unit and fg["id"]:
        distinct_units = {u for u in fg["unit"] if u}
        if len(distinct_units) > 1:
            unit_warning = (
                "Multiple units are mixed in this selection. Select a single Unit or switch "
                "Value Scale to Molar Potency (-log10[M]) for a unit-consistent comparison."
            )

    return {
        "available": True,
        "color_by": "activity_value",
        "value_scale": clean_scale,
        "colorbar_title": colorbar_title,
        "unit_warning": unit_warning,
        "total_peptides": len(peptides),
        "matched_count": len(fg["id"]),
        "background_count": len(bg["id"]),
        "points": fg,
        "background": bg if (show_background and bg["id"]) else None,
    }


_EDA_CACHE: Dict[str, Any] = {"path": None, "mtime": None, "data": None}
_STANDARD_AAS: Tuple[str, ...] = tuple("ACDEFGHIKLMNPQRSTVWY")


def get_eda_data(db_path: str, *, max_scatter: int = 8000) -> Dict[str, Any]:
    """
    Computes interactive Plotly EDA summaries straight from ``sample.db`` (cached by mtime):
      * Sequence length distribution (Curated AMPs vs. Decoys)
      * Net charge distribution (Curated AMPs vs. Decoys)
      * 20-amino-acid residue composition % (Curated AMPs vs. Decoys)
      * Top 20 target organisms by distinct curated peptides
      * Sampled physicochemical space (Molecular Weight vs. LogP, with entry_id for clicks)
      * Anomaly score distribution (when ``descriptors.anomaly_score`` is populated)
    """
    if not os.path.isfile(db_path):
        return {"available": False, "detail": f"Database not found at {db_path}."}
    try:
        mtime = os.path.getmtime(db_path)
    except OSError:
        return {"available": False, "detail": "Could not stat database file."}
    if _EDA_CACHE["path"] == db_path and _EDA_CACHE["mtime"] == mtime and _EDA_CACHE["data"]:
        return _EDA_CACHE["data"]

    conn = _open_readonly(db_path)
    try:
        desc_cols = {r[1] for r in conn.execute("PRAGMA table_info(descriptors)").fetchall()}
        has_anom = "anomaly_score" in desc_cols and "is_anomaly" in desc_cols

        # 1. Length bins (0..150 by 5, plus >150) & Charge bins (-15..+25 by 1)
        len_edges = list(range(0, 155, 5))  # 31 edges -> 30 bins + overflow
        len_labels = [f"{a}-{a+4}" for a in range(0, 150, 5)] + ["150+"]
        len_amp = [0] * len(len_labels)
        len_dec = [0] * len(len_labels)

        chg_vals = list(range(-15, 26))  # -15 .. +25
        chg_amp = [0] * len(chg_vals)
        chg_dec = [0] * len(chg_vals)

        aa_amp = {aa: 0 for aa in _STANDARD_AAS}
        aa_dec = {aa: 0 for aa in _STANDARD_AAS}
        tot_aa_amp = 0
        tot_aa_dec = 0

        # Anomaly score bins (-0.40 .. +0.30 step 0.025)
        anom_edges = [-0.40 + i * 0.025 for i in range(29)]
        anom_labels = [round(e + 0.0125, 3) for e in anom_edges[:-1]]
        anom_normal = [0] * len(anom_labels)
        anom_outlier = [0] * len(anom_labels)
        has_anom_scores = False

        scatter_amp = {"id": [], "mw": [], "logp": [], "charge": [], "len": []}
        scatter_dec = {"id": [], "mw": [], "logp": [], "charge": [], "len": []}
        total_amp = 0
        total_dec = 0

        sel_anom = ", d.anomaly_score, d.is_anomaly" if has_anom else ", NULL, NULL"
        sql = (
            f"SELECT p.entry_id, p.sequence, COALESCE(p.is_decoy, 0), "
            f"       d.sequence_length, d.charge, d.molecular_weight, d.logp{sel_anom} "
            f"FROM peptides p LEFT JOIN descriptors d ON d.entry_id = p.entry_id"
        )
        rows = conn.execute(sql).fetchall()
        n_rows = len(rows)
        stride = max(1, n_rows // max(1, max_scatter))

        for idx, (eid, seq, is_dec, slen, chg, mw, logp, ascore, is_anom) in enumerate(rows):
            seq_s = str(seq or "").upper()
            eff_len = int(slen) if slen is not None else len(seq_s)
            bin_i = min(eff_len // 5, len(len_labels) - 1) if eff_len >= 0 else 0

            if is_dec:
                total_dec += 1
                len_dec[bin_i] += 1
                for ch in seq_s:
                    if ch in aa_dec:
                        aa_dec[ch] += 1
                        tot_aa_dec += 1
            else:
                total_amp += 1
                len_amp[bin_i] += 1
                for ch in seq_s:
                    if ch in aa_amp:
                        aa_amp[ch] += 1
                        tot_aa_amp += 1

            if chg is not None and math.isfinite(float(chg)):
                c_int = int(round(float(chg)))
                if -15 <= c_int <= 25:
                    if is_dec:
                        chg_dec[c_int + 15] += 1
                    else:
                        chg_amp[c_int + 15] += 1

            if ascore is not None and math.isfinite(float(ascore)):
                has_anom_scores = True
                a_bin = int((float(ascore) - anom_edges[0]) / 0.025)
                if 0 <= a_bin < len(anom_labels):
                    if is_anom:
                        anom_outlier[a_bin] += 1
                    else:
                        anom_normal[a_bin] += 1

            if idx % stride == 0 and mw is not None and logp is not None:
                mw_f, lp_f = float(mw), float(logp)
                if math.isfinite(mw_f) and math.isfinite(lp_f) and mw_f <= 20000 and -30 <= lp_f <= 30:
                    target = scatter_dec if is_dec else scatter_amp
                    target["id"].append(eid)
                    target["mw"].append(round(mw_f, 1))
                    target["logp"].append(round(lp_f, 2))
                    target["charge"].append(round(float(chg), 1) if chg is not None else 0.0)
                    target["len"].append(eff_len)

        aa_pct_amp = [
            round(100.0 * aa_amp[aa] / tot_aa_amp, 2) if tot_aa_amp else 0.0
            for aa in _STANDARD_AAS
        ]
        aa_pct_dec = [
            round(100.0 * aa_dec[aa] / tot_aa_dec, 2) if tot_aa_dec else 0.0
            for aa in _STANDARD_AAS
        ]

        top_orgs = conn.execute(
            "SELECT TRIM(a.target_organism) AS org, COUNT(DISTINCT a.entry_id) AS n_pep, "
            "       COUNT(*) AS n_meas "
            "FROM activities a "
            "JOIN peptides p ON p.entry_id = a.entry_id "
            "WHERE COALESCE(p.is_decoy, 0) = 0 "
            "  AND a.target_organism IS NOT NULL AND TRIM(a.target_organism) != '' "
            "  AND LOWER(TRIM(a.target_organism)) NOT IN ('none', 'nan', 'n/a', '-') "
            "GROUP BY org ORDER BY n_meas DESC LIMIT 20"
        ).fetchall()
    finally:
        conn.close()

    data = {
        "available": True,
        "total_amp": total_amp,
        "total_decoy": total_dec,
        "length_dist": {
            "labels": len_labels,
            "amp": len_amp,
            "decoy": len_dec,
        },
        "charge_dist": {
            "labels": chg_vals,
            "amp": chg_amp,
            "decoy": chg_dec,
        },
        "aa_composition": {
            "amino_acids": list(_STANDARD_AAS),
            "amp": aa_pct_amp,
            "decoy": aa_pct_dec,
        },
        "top_organisms": {
            "organisms": [r[0] for r in top_orgs],
            "peptides": [int(r[1]) for r in top_orgs],
            "measurements": [int(r[2]) for r in top_orgs],
        },
        "physicochemical_space": {
            "amp": scatter_amp,
            "decoy": scatter_dec,
        },
        "anomaly_scores": {
            "available": has_anom_scores,
            "centers": anom_labels,
            "normal": anom_normal,
            "anomalous": anom_outlier,
        },
    }
    _EDA_CACHE["path"] = db_path
    _EDA_CACHE["mtime"] = mtime
    _EDA_CACHE["data"] = data
    return data


def _aa_composition_vector(seq: str) -> List[float]:
    """L2-normalized 20-AA frequency vector used only if the ESM-2 kNN index is unavailable."""
    s = "".join(ch for ch in str(seq or "").upper() if ch in _STANDARD_AAS)
    if not s:
        return [0.0] * 20
    counts = [float(s.count(aa)) for aa in _STANDARD_AAS]
    norm = math.sqrt(sum(v * v for v in counts)) or 1.0
    return [v / norm for v in counts]


def project_peptides_to_umap(
    raw_input: str,
    db_path: str,
    *,
    data_dir: Optional[str] = None,
    max_peptides: int = 50,
    k_neighbors: int = 15,
    temperature: float = 0.05,
) -> Dict[str, Any]:
    """
    Projects 1..``max_peptides`` user-supplied peptides onto sAMPle's precomputed 2D UMAP
    landscape using distance-weighted barycentric interpolation over their top-*k* nearest
    neighbors in L2-normalized 320-D ESM-2 embedding space (with an exact-sequence shortcut and
    a graceful 20-AA composition fallback when the ESM-2 index/weights are not present).
    """
    import numpy as np
    from sample.peptide_annotation import parse_peptide_batch

    coords = load_umap_coords(data_dir=data_dir)
    if not coords:
        return {
            "available": False,
            "detail": "UMAP coordinates (umap_embedding.csv) were not found on disk.",
        }
    if not os.path.isfile(db_path):
        return {"available": False, "detail": f"Database not found at {db_path}."}

    parsed = parse_peptide_batch(raw_input, max_peptides=max_peptides)
    if not parsed:
        return {
            "available": False,
            "detail": "No valid peptide sequences supplied (standard 20 amino acids, length 2-500).",
        }

    # Load DB metadata (exact sequences, primary names, activity groups) for real peptides.
    conn = _open_readonly(db_path)
    try:
        seq_to_entry: Dict[str, str] = {}
        entry_to_seq: Dict[str, str] = {}
        for eid, seq in conn.execute(
            "SELECT entry_id, sequence FROM peptides WHERE COALESCE(is_decoy, 0) = 0"
        ):
            if eid in coords:
                clean_s = str(seq or "").strip().upper()
                entry_to_seq[eid] = clean_s
                if clean_s and clean_s not in seq_to_entry:
                    seq_to_entry[clean_s] = eid
        names = _primary_names(conn)
        entry_groups: Dict[str, List[str]] = {}
        for eid, grp in conn.execute(
            "SELECT DISTINCT a.entry_id, LOWER(TRIM(a.activity_group)) "
            "FROM activities a JOIN peptides p ON p.entry_id = a.entry_id "
            "WHERE COALESCE(p.is_decoy, 0) = 0 "
            "  AND a.activity_group IS NOT NULL AND TRIM(a.activity_group) != ''"
        ):
            if eid in coords:
                entry_groups.setdefault(eid, []).append(str(grp).capitalize())
    finally:
        conn.close()

    # Try exact ESM-2 kNN index first; fall back to 20-AA cosine similarity if unavailable.
    projection_method = "esm2_knn_barycentric"
    ref_ids: List[str] = []
    ref_coords: Optional[np.ndarray] = None
    ref_matrix: Optional[np.ndarray] = None
    query_matrix: Optional[np.ndarray] = None

    try:
        from sample.esm_enrichment import compute_esm2_embeddings
        from sample.knn_predictor import load_knn_index

        index_entry_ids, index_embs = load_knn_index()
        if index_entry_ids is not None and index_embs is not None and len(index_entry_ids) > 0:
            q_embs = compute_esm2_embeddings([p["sequence"] for p in parsed])
            if q_embs is not None and len(q_embs) == len(parsed):
                q_arr = np.asarray(q_embs, dtype=np.float32)
                q_norms = np.linalg.norm(q_arr, axis=1, keepdims=True)
                q_norms = np.where(q_norms > 0, q_norms, 1.0)
                query_matrix = q_arr / q_norms

                keep_idx = [i for i, eid in enumerate(index_entry_ids) if eid in coords]
                if keep_idx:
                    ref_ids = [str(index_entry_ids[i]) for i in keep_idx]
                    ref_matrix = np.asarray(index_embs[keep_idx], dtype=np.float32)
                    ref_coords = np.asarray([coords[eid] for eid in ref_ids], dtype=np.float64)
    except Exception as exc:
        logger.info(f"ESM-2 UMAP projection unavailable ({exc}); using composition fallback.")

    if ref_matrix is None or query_matrix is None or ref_coords is None or not ref_ids:
        projection_method = "aa_composition_fallback"
        ref_ids = [eid for eid in entry_to_seq if eid in coords]
        if not ref_ids:
            return {"available": False, "detail": "No reference peptides with UMAP coordinates."}
        ref_matrix = np.asarray(
            [_aa_composition_vector(entry_to_seq[eid]) for eid in ref_ids], dtype=np.float32
        )
        ref_coords = np.asarray([coords[eid] for eid in ref_ids], dtype=np.float64)
        query_matrix = np.asarray(
            [_aa_composition_vector(p["sequence"]) for p in parsed], dtype=np.float32
        )

    sim_matrix = query_matrix @ ref_matrix.T  # shape (n_queries, n_ref)
    k = max(1, min(int(k_neighbors), len(ref_ids)))
    temp = max(1e-3, float(temperature))

    projected: List[Dict[str, Any]] = []
    for idx, item in enumerate(parsed):
        seq = item["sequence"]
        label = item["name"]
        exact_eid = seq_to_entry.get(seq)

        sims = sim_matrix[idx]
        if k < len(ref_ids):
            top_idx = np.argpartition(sims, -k)[-k:]
            top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        else:
            top_idx = np.argsort(sims)[::-1]

        top_sims = sims[top_idx].astype(np.float64)
        best_i = int(top_idx[0])
        nearest_eid = exact_eid or ref_ids[best_i]
        nearest_sim = 1.0 if exact_eid else float(top_sims[0])

        if exact_eid:
            px, py = coords[exact_eid]
            spread = 0.0
        else:
            # Stable softmax weights in cosine-distance space
            d = 1.0 - top_sims
            d_min = float(d.min())
            weights = np.exp(-(d - d_min) / temp)
            w_sum = float(weights.sum()) or 1.0
            weights /= w_sum
            top_xy = ref_coords[top_idx]
            px = float(np.dot(weights, top_xy[:, 0]))
            py = float(np.dot(weights, top_xy[:, 1]))
            diffs = top_xy - np.array([px, py])
            spread = float(np.sqrt(np.dot(weights, np.sum(diffs * diffs, axis=1))))

        n_groups = sorted(set(entry_groups.get(nearest_eid) or []))
        projected.append({
            "name": label,
            "sequence": seq,
            "length": len(seq),
            "x": round(px, 4),
            "y": round(py, 4),
            "exact_match": bool(exact_eid),
            "nearest_entry_id": nearest_eid,
            "nearest_name": names.get(nearest_eid, ""),
            "nearest_similarity": round(nearest_sim, 4),
            "nearest_groups": ", ".join(n_groups) if n_groups else "Unannotated",
            "local_spread": round(spread, 3),
        })

    return {
        "available": True,
        "projection_method": projection_method,
        "count": len(projected),
        "peptides": projected,
    }
