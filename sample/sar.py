"""
Structure-activity summaries for the Biological Targets pages.

For one target and one assay metric, each peptide's measurements are reduced to a median potency
(``-log10[M]``, the convention the release uses for repeats) and set against its physicochemical
descriptors. Everything is rank statistics -- Spearman correlation, quartile medians -- because
these descriptors have long tails (logP runs to -150) that would let a handful of extreme peptides
dominate a Pearson coefficient.

One metric at a time, never pooled: an MIC and an IC50 against the same organism are measurements
on different scales, and a correlation across both would mostly report which assay a peptide
happened to be tested in.
"""
import copy
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sample import db
from sample.descriptors import compute_all_descriptors

#: Fewest peptides a correlation is reported for. Below this, a Spearman coefficient's sampling
#: error is wider than most effects worth reading.
MIN_SAR_PEPTIDES = 10

#: Descriptors in report order, as ``(key, label)``. The first five come from the release
#: database; the rest are computed from the sequence by :func:`_sequence_descriptors`.
SAR_DESCRIPTORS: Tuple[Tuple[str, str], ...] = (
    ("molecular_weight", "Molecular weight (Da)"),
    ("sequence_length", "Length (residues)"),
    ("logp", "logP"),
    ("hydrogen_bond_donors", "H-bond donors"),
    ("hydrogen_bond_acceptors", "H-bond acceptors"),
    ("net_charge_ph74", "Net charge (pH 7.4)"),
    ("isoelectric_point", "Isoelectric point"),
    ("boman_index", "Boman index"),
    ("instability_index", "Instability index"),
    ("aliphatic_index", "Aliphatic index"),
    ("mean_hydrophobicity_kd", "Hydrophobicity (Kyte-Doolittle)"),
    ("hydrophobic_moment_uH", "Hydrophobic moment"),
    ("positive_residue_ratio", "Cationic residue fraction"),
    ("negative_residue_ratio", "Anionic residue fraction"),
    ("hydrophobic_residue_ratio", "Hydrophobic residue fraction"),
)

#: Units whose value falls as activity rises: a concentration. Anything not listed here is read
#: as a response that rises with activity (percent inhibition, percent hemolysis), which is the
#: opposite direction, so the sign of every correlation depends on getting this right.
CONCENTRATION_UNITS = frozenset({
    "um", "µm", "μm", "umol/l", "µmol/l", "nm", "nmol/l", "mm", "mmol/l", "m", "mol/l",
    "ug/ml", "µg/ml", "μg/ml", "mcg/ml", "mg/ml", "mg/l", "ng/ml", "g/l", "pg/ml",
})


@lru_cache(maxsize=65536)
def _sequence_descriptors(sequence: str) -> Tuple[Tuple[str, float], ...]:
    """
    Descriptors computed from the sequence, covering the indices the database does not store.

    Cached because the ``peptides`` indices cost ~0.5 ms each and a large target's report covers
    thousands of peptides.

    :param sequence: One-letter sequence.
    :returns: ``((name, value), ...)``; an index a non-standard residue defeats is absent rather
        than zero.
    """
    values: Dict[str, float] = {k: float(v) for k, v in compute_all_descriptors(sequence).items()
                                if isinstance(v, (int, float))}
    try:
        import peptides
    except ImportError:
        return tuple(values.items())
    try:
        pep = peptides.Peptide(sequence)
    except Exception:
        return tuple(values.items())
    for name, fn in (("instability_index", pep.instability_index),
                     ("aliphatic_index", pep.aliphatic_index),
                     ("isoelectric_point", pep.isoelectric_point)):
        try:
            values[name] = float(fn())
        except Exception:
            continue
    return tuple(values.items())


def _fdr(p_values: List[float]) -> List[float]:
    """
    Benjamini-Hochberg adjusted p-values, in input order.

    Fifteen descriptors are tested per report, so an unadjusted 0.05 would be expected to flag
    one by chance on every target with no real structure-activity relationship at all.

    :param p_values: Raw p-values, one per descriptor.
    :returns: The adjusted values.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1].clip(0.0, 1.0)
    out = np.empty(m)
    out[order] = adjusted
    return out.tolist()




def _is_concentration(unit: str) -> bool:
    """
    :param unit: A reported unit, any spelling.
    :returns: True when a smaller value means a more active peptide.
    """
    return unit.strip().lower() in CONCENTRATION_UNITS


#: How repeat measurements are collapsed into the one row per peptide a correlation needs.
#: ``"sequence"`` merges records that hold the same peptide under different identifiers;
#: ``"entry"`` keeps one row per released record. They differ only where a release registers one
#: sequence more than once -- in the release described here it does not, so the two agree.
GROUP_BY_SEQUENCE = "sequence"
GROUP_BY_ENTRY = "entry"
GROUPINGS: Dict[str, str] = {
    GROUP_BY_SEQUENCE: "Sequence (merge identical peptides)",
    GROUP_BY_ENTRY: "Database record (one row per entry)",
}


def peptide_table(target: str, include_strains: bool = True, activity_group: str = "",
                  metric: str = "", unit: str = "", group_by: str = GROUP_BY_SEQUENCE,
                  exclude_anomalies: bool = False,
                  db_path: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    One row per peptide: its activity against the target, beside its descriptors. Cached; see
    :func:`_peptide_table`.

    :param group_by: A key of :data:`GROUPINGS`.
    :param exclude_anomalies: Exclude sequences flagged as Isolation Forest anomalies.
    :returns: A copy of the cached frame and context, safe for a caller to modify.
    """
    frame, context = _peptide_table(target, include_strains, activity_group, metric, unit,
                                    group_by, bool(exclude_anomalies), db_path)
    return frame.copy(), copy.deepcopy(context)


@lru_cache(maxsize=64)
def _peptide_table(target: str, include_strains: bool, activity_group: str, metric: str,
                   unit: str, group_by: str, exclude_anomalies: bool,
                   db_path: Optional[str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    One row per peptide: its activity against the target, beside its descriptors.

    The activity is built from the — single — reported unit, not from the release's molar
    ``potency`` column, and this is the point of requiring a unit. Converting a mass
    concentration to molarity divides by molecular weight, which varies more than 270-fold
    across this corpus, so a correlation computed on the converted value partly measures the
    conversion: on µg/mL measurements the ratio between molar and reported value spans
    0.048 to 13.3. Ranking within one reported unit removes that term entirely. For µM, where
    the ratio is exactly 1, the two agree.

    Repeat measurements collapse to one row per sequence rather than to a best value, because a
    peptide tested five times would otherwise outrank one tested once on the strength of its
    luckiest assay. They are averaged on the activity scale, which for a concentration is the
    geometric mean of the reported values.

    :param target: A ``target_organism`` value, exactly as stored.
    :param include_strains: Also cover names extending ``target`` by a suffix.
    :param activity_group: Restrict to one activity class.
    :param metric: Restrict to one assay type.
    :param unit: Restrict to one reported unit. Required for a meaningful cohort.
    :param exclude_anomalies: Exclude sequences flagged as Isolation Forest anomalies.
    :param db_path: Database file; the release database when omitted.
    :returns: ``(frame, context)``. The frame has one row per sequence, carrying ``entry_id``,
        ``sequence``, ``value``, ``activity``, ``n_measurements``, ``n_entries`` and one column
        per descriptor, where ``activity`` is ``-log10(value)`` for a concentration and ``value``
        itself for a response unit, so a higher number always means a more active peptide. ``context`` carries ``n_peptides``,
        ``n_activities``, ``n_measured``, ``unit``, ``unit_is_concentration`` and
        ``activity_label``.
    """
    rows, n_activities, _ = db.target_activities(
        target, include_strains=include_strains, activity_group=activity_group, metric=metric,
        unit=unit, sort="entry_id", descending=False, limit=None,
        exclude_anomalies=exclude_anomalies, db_path=db_path)

    concentration = _is_concentration(unit) if unit else True
    label = (f"Activity (−log₁₀ {unit})" if concentration
             else f"Response ({unit})") if unit else "Activity"
    context: Dict[str, Any] = {
        "n_peptides": 0, "n_activities": int(n_activities), "n_measured": 0,
        "unit": unit, "unit_is_concentration": concentration, "activity_label": label,
    }
    if not rows:
        return pd.DataFrame(), context

    frame = pd.DataFrame(rows)
    values = pd.to_numeric(frame["value"], errors="coerce")
    # A concentration must be strictly positive to take a logarithm of; a response need not be.
    usable = values.notna() & (values > 0) if concentration else values.notna()
    measured = frame[usable].assign(_value=values[usable])
    if measured.empty:
        return pd.DataFrame(), context

    measured = measured.assign(
        _activity=(-np.log10(measured["_value"]) if concentration else measured["_value"]))
    # Grouping by sequence merges records that hold the same peptide under different
    # identifiers, so a duplicated peptide carries one point rather than two in a correlation
    # drawn over peptides. Grouping by entry keeps the release's own rows, which is what to use
    # when the question is about records rather than molecules.
    key = "sequence" if group_by == GROUP_BY_SEQUENCE else "entry_id"
    other = "entry_id" if key == "sequence" else "sequence"
    grouped = measured.groupby(key, as_index=False).agg(
        **{other: (other, "first"),
           "value": ("_value", "median"),
           "activity": ("_activity", "mean"),
           "n_measurements": ("_value", "size"),
           "n_entries": ("entry_id", "nunique")})
    # Repeats are averaged on the activity scale, which for a concentration is the geometric
    # mean of the reported values. An arithmetic mean of the concentrations themselves is set by
    # the single weakest measurement whenever a peptide's repeats disagree, and on this corpus
    # they disagree by a median of 3x and by as much as 678,441x.
    if concentration:
        grouped["value"] = 10 ** (-grouped["activity"])

    stored = db.descriptors_for(grouped["entry_id"].tolist(), db_path=db_path)
    records: List[Dict[str, Any]] = []
    for row in grouped.to_dict("records"):
        record = dict(row)
        record.update(stored.get(row["entry_id"], {}))
        record.update(dict(_sequence_descriptors(str(row["sequence"] or ""))))
        records.append(record)

    out = pd.DataFrame(records)
    activity = out["activity"].astype(float)
    mean, sd = float(activity.mean()), float(activity.std(ddof=0))
    out["activity_z"] = (activity - mean) / sd if sd > 0 else 0.0
    context["n_peptides"] = int(len(out))
    context["n_measured"] = int(len(measured))
    context["activity_mean"] = round(mean, 4)
    context["activity_sd"] = round(sd, 4)
    context["group_by"] = group_by
    context["group_by_label"] = GROUPINGS.get(group_by, group_by)
    # How many rows the grouping actually merged: zero means the two groupings agree on this
    # cohort, which is worth saying rather than leaving the reader to wonder.
    context["n_entries"] = int(measured["entry_id"].nunique())
    context["n_merged"] = max(0, context["n_entries"] - int(len(out)))
    return out, context


def sar_report(target: str, include_strains: bool = True, activity_group: str = "",
               metric: str = "", unit: str = "", group_by: str = GROUP_BY_SEQUENCE,
               exclude_anomalies: bool = False,
               db_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Which descriptors track activity against one target, and how strongly. Cached; see
    :func:`_sar_report`.

    :returns: A fresh copy of the cached report, safe for a caller to annotate.
    """
    return copy.deepcopy(
        _sar_report(target, include_strains, activity_group, metric, unit, group_by,
                    bool(exclude_anomalies), db_path))


def clear_cache() -> None:
    """
    Drops the cached reports, cohort tables and sequence descriptors.

    A report is cached for the life of the process, like :func:`sample.db.get_stats`, because the
    release database is rebuilt by a pipeline run rather than edited under a running server. Call
    this after editing the database in place, or a report will keep its pre-edit numbers. Every
    filter is part of the cache key, so changing one recomputes without needing this.
    """
    _sar_report.cache_clear()
    _peptide_table.cache_clear()
    _sequence_descriptors.cache_clear()


@lru_cache(maxsize=256)
def _sar_report(target: str, include_strains: bool, activity_group: str, metric: str, unit: str,
                group_by: str, exclude_anomalies: bool,
                db_path: Optional[str]) -> Dict[str, Any]:
    """
    Which descriptors track activity against one target, and how strongly.

    Each descriptor gets a Spearman correlation against the peptide's median activity, a
    Benjamini-Hochberg adjusted p-value across the descriptor set, and the median descriptor
    value within each activity quartile -- the quartiles being what shows the shape a single
    coefficient hides, such as a descriptor that matters only at the active end.

    A metric and a unit are both required. Pooling assay types compares an MIC against an IC50,
    and pooling units either compares incommensurable numbers or forces the molar conversion
    whose molecular-weight divisor is itself one of the descriptors under test.

    :param target: A ``target_organism`` value, exactly as stored.
    :param include_strains: Also cover names extending ``target`` by a suffix.
    :param activity_group: Restrict to one activity class.
    :param metric: Restrict to one assay type. Required.
    :param unit: Restrict to one reported unit. Required.
    :param exclude_anomalies: Exclude sequences flagged as Isolation Forest anomalies.
    :param db_path: Database file; the release database when omitted.
    :returns: ``{"n_peptides", "n_activities", "rows", "quartiles", "caveats", ...}``. ``rows`` is
        empty, with the reason in ``caveats``, whenever a report cannot be computed.
    """
    from scipy.stats import spearmanr

    frame, context = peptide_table(target, include_strains=include_strains,
                                   activity_group=activity_group, metric=metric, unit=unit,
                                   group_by=group_by, exclude_anomalies=exclude_anomalies,
                                   db_path=db_path)
    report: Dict[str, Any] = {
        "target": target, "activity_group": activity_group, "metric": metric, "unit": unit,
        "exclude_anomalies": bool(exclude_anomalies),
        "rows": [], "quartiles": [], "caveats": [], "ready": False, **context,
    }

    missing = [name for name, value in (("an assay metric", metric), ("a unit", unit))
               if not value.strip()]
    if missing:
        report["caveats"].append(
            "Select " + " and ".join(missing) + " to compute a report. Measurements of "
            "different assays, or in different units, are not on one scale, and correlating "
            "across them would mostly report which assay each peptide happened to be tested in.")
        return report

    if len(frame) < MIN_SAR_PEPTIDES:
        report["caveats"].append(
            f"{len(frame)} peptide{'' if len(frame) == 1 else 's'} carr"
            f"{'ies' if len(frame) == 1 else 'y'} a usable {unit} measurement here; "
            f"{MIN_SAR_PEPTIDES} is the fewest this report is calculated for.")
        return report

    activity = frame["activity"].astype(float)
    quartile = pd.qcut(activity.rank(method="first"), 4,
                       labels=["Q1 (least active)", "Q2", "Q3", "Q4 (most active)"])

    tested: List[Dict[str, Any]] = []
    for key, label in SAR_DESCRIPTORS:
        if key not in frame.columns:
            continue
        values = pd.to_numeric(frame[key], errors="coerce")
        usable = values.notna() & activity.notna()
        if int(usable.sum()) < MIN_SAR_PEPTIDES or values[usable].nunique() < 3:
            continue
        rho, p_value = spearmanr(values[usable], activity[usable])
        if not np.isfinite(rho):
            continue
        tested.append({
            "key": key, "label": label, "n": int(usable.sum()),
            "rho": round(float(rho), 3), "p_value": float(p_value),
            "median": round(float(values[usable].median()), 3),
            "by_quartile": [None if g.empty else round(float(g.median()), 3)
                            for _, g in values[usable].groupby(quartile[usable],
                                                               observed=False)],
        })

    for row, q in zip(tested, _fdr([r["p_value"] for r in tested])):
        row["q_value"] = float(q)
        row["significant"] = bool(q <= 0.05)
    tested.sort(key=lambda r: abs(r["rho"]), reverse=True)

    report["ready"] = True
    report["rows"] = tested
    report["quartiles"] = [
        {"label": str(name), "n": int(len(group)),
         "activity_median": round(float(group.median()), 3),
         "activity_min": round(float(group.min()), 3),
         "activity_max": round(float(group.max()), 3)}
        for name, group in activity.groupby(quartile, observed=False)]
    return report


def descriptor_series(target: str, descriptor: str, include_strains: bool = True,
                      activity_group: str = "", metric: str = "", unit: str = "",
                      group_by: str = GROUP_BY_SEQUENCE,
                      exclude_anomalies: bool = False,
                      db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    One descriptor against activity, as the points and summary a plot needs.

    :param target: A ``target_organism`` value, exactly as stored.
    :param descriptor: A key of :data:`SAR_DESCRIPTORS`.
    :param include_strains: Also cover names extending ``target`` by a suffix.
    :param activity_group: Restrict to one activity class.
    :param metric: Restrict to one assay type.
    :param unit: Restrict to one reported unit.
    :param exclude_anomalies: Exclude sequences flagged as Isolation Forest anomalies.
    :param db_path: Database file; the release database when omitted.
    :returns: ``{"x", "y", "entry_ids", "slope", "intercept", "residuals", "label", "rho",
        "q_value", "quartiles", ...}``, or ``None`` when the report holds no row for this
        descriptor -- which is also the case when
        the cohort is too small or a filter is missing, so a caller need not re-check those.
    """
    report = _sar_report(target, include_strains, activity_group, metric, unit, group_by,
                         bool(exclude_anomalies), db_path)
    row = next((r for r in report["rows"] if r["key"] == descriptor), None)
    if row is None:
        return None

    frame, context = peptide_table(target, include_strains=include_strains,
                                   activity_group=activity_group, metric=metric, unit=unit,
                                   group_by=group_by, exclude_anomalies=exclude_anomalies,
                                   db_path=db_path)
    values = pd.to_numeric(frame[descriptor], errors="coerce")
    activity = frame["activity"].astype(float)
    usable = values.notna() & activity.notna()

    x = values[usable].to_numpy(dtype=float)
    y = activity[usable].to_numpy(dtype=float)

    # A least-squares line through the points, with the residuals it leaves. The correlation
    # reported beside it is a rank statistic and does not assume this line; the line is drawn to
    # show the direction and spread, and the residual distribution is what says whether a
    # straight line was a fair summary of them.
    slope = intercept = None
    residuals: List[float] = []
    if len(x) >= 2 and float(np.ptp(x)) > 0:
        slope, intercept = (float(v) for v in np.polyfit(x, y, 1))
        residuals = (y - (slope * x + intercept)).tolist()

    z = pd.to_numeric(frame.loc[usable, "activity_z"], errors="coerce").to_numpy(dtype=float)

    return {
        "x": x.tolist(),
        "y": y.tolist(),
        "z": z.tolist(),
        "activity_mean": context.get("activity_mean"),
        "activity_sd": context.get("activity_sd"),
        "entry_ids": frame.loc[usable, "entry_id"].tolist(),
        "n_measurements": frame.loc[usable, "n_measurements"].tolist(),
        "slope": slope,
        "intercept": intercept,
        "residuals": residuals,
        "descriptor": descriptor,
        "label": row["label"],
        "rho": row["rho"],
        "p_value": row["p_value"],
        "q_value": row["q_value"],
        "significant": row["significant"],
        "n": row["n"],
        "by_quartile": row["by_quartile"],
        "quartiles": report["quartiles"],
        "activity_label": context["activity_label"],
        "target": target,
        "metric": metric,
        "unit": unit,
    }
