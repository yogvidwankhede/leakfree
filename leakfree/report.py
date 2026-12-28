"""Write the tables in README.md and REPORT.md, and the README figure, from results/*.json.

    python -m leakfree.report

Numbers in those tables and in the figure are never typed by hand, and a test fails if they
drift.
"""
import json
import re
from pathlib import Path

DOCUMENTS = ("README.md", "REPORT.md")
MODEL_NAMES = {"logistic": "Logistic", "boosted_trees": "Boosted trees"}
FIGURE = "docs/inflation.svg"
SERIES = (("logistic", "#2a78d6"), ("boosted_trees", "#eb6834"))
MARKER = re.compile(r"(<!-- results:(\w+) -->\n)(.*?)(<!-- /results:\2 -->)", re.S)


def render(text, tables):
    return MARKER.sub(lambda m: m[1] + tables[m[2]] + "\n" + m[4], text)


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _n(x, digits=4):
    return f"{x:.{digits}f}"


def _d(x):
    return f"{x:+.4f}" if round(x, 4) else "0.0000"


def _ci(pair):
    return f"[{_d(pair[0])}, {_d(pair[1])}]"


def _scenario_rows(leak, names, columns):
    rows = []
    for name in names:
        s = leak["scenarios"][name]
        for model in MODEL_NAMES:
            rows.append([f"`{name}`", MODEL_NAMES[model], *columns(s[model])])
    return rows


LEAKS = ("own_row_and_ties", "ties_only", "same_day", "same_day_no_self", "full_table",
         "leave_one_out", "train_snapshot", "fitted_prior")
PIPELINE = ("daily_refresh", "label_delay_1d", "label_delay_7d")


def tables(results):
    results = Path(results)
    load = lambda name: json.loads((results / f"{name}.json").read_text())
    leak = load("leakage")
    fam, roll = load("families")["results"], load("rolling")["results"]
    det, bench = load("detector"), load("bench")
    data_leak = leak["results"]
    out = {}

    def metrics(r):
        return [_n(r["auc"]["offline"]), _n(r["auc"]["production"]), _n(r["auc"]["fixed"]),
                f"{_d(r['inflation'])} {_ci(r['inflation_ci'])}", f"{_d(r['cost'])} {_ci(r['cost_ci'])}"]

    header = ["Scenario", "Model", "Offline AUC", "Production AUC", "Trained correctly",
              "Inflation (95% CI)", "Cost in production (95% CI)"]
    out["leaks"] = _table(header, _scenario_rows(data_leak, LEAKS, metrics))
    out["pipeline"] = _table(header, _scenario_rows(data_leak, PIPELINE, metrics))
    reduced = load("short_memory/leakage")["results"]["scenarios"]
    out["short_memory"] = _table(
        ["Scenario", "Model", "Inflation, all features", "Inflation without them (95% CI)",
         "Cost without them (95% CI)"],
        [
            [f"`{name}`", MODEL_NAMES[model], _d(data_leak["scenarios"][name][model]["inflation"]),
             f"{_d(reduced[name][model]['inflation'])} {_ci(reduced[name][model]['inflation_ci'])}",
             f"{_d(reduced[name][model]['cost'])} {_ci(reduced[name][model]['cost_ci'])}"]
            for name in PIPELINE for model in MODEL_NAMES])
    out["other_metrics"] = _table(
        ["Scenario", "Model", "Log loss offline", "Log loss production", "Log loss correct",
         "Per-user AUC offline", "Per-user AUC production", "Per-user AUC correct"],
        _scenario_rows(data_leak, LEAKS + PIPELINE, lambda r: [
            _n(r[m][k]) for m in ("log_loss", "gauc") for k in ("offline", "production", "fixed")]))
    out["random_split"] = _table(
        ["Model", "AUC, random row split (95% CI)", "AUC, time split (95% CI)"],
        [[MODEL_NAMES[m], f"{_n(r['auc_random_split'])} [{_n(r['auc_random_split_ci'][0])}, "
          f"{_n(r['auc_random_split_ci'][1])}]",
          f"{_n(r['auc_time_split'])} [{_n(r['auc_time_split_ci'][0])}, "
          f"{_n(r['auc_time_split_ci'][1])}]"] for m, r in data_leak["random_split"].items()])
    units = {"row": "rows", "user": "users", "user_and_item": "users and items"}
    rows = []
    for model, name in MODEL_NAMES.items():
        for unit, label in units.items():
            ci = data_leak["scenarios"]["full_table"][model]["interval_by_unit"][unit][
                "offline-production"]
            rows.append([name, label, _ci(ci), _n(ci[1] - ci[0])])
    out["resampling"] = _table(["Model", "Resampled", "95% CI of full-table inflation", "Width"], rows)
    out["split_sizes"] = (
        f"{data_leak['train_rows']:,} training rows, {data_leak['test_rows']:,} test rows from "
        f"{data_leak['test_users']:,} users, {leak['n_boot']:,} bootstrap draws.")

    out["families"] = _table(
        ["Family"] + [f"{n}: {c}" for n in MODEL_NAMES.values()
                      for c in ("adds when correct (95% CI)", "inflation when it alone leaks")],
        [[f] + [cell for m in MODEL_NAMES for cell in (
            f"{_d(fam['without'][f][m]['adds'])} {_ci(fam['without'][f][m]['adds_ci'])}",
            _d(fam["leaking_only"][f][m]["inflation"]))] for f in fam["without"]])
    out["baselines"] = _table(
        ["Model", "Static attributes only", "All features"],
        [[n, _n(fam["static_only"][m]["auc"]), _n(fam["all"][m]["auc"])] for m, n in MODEL_NAMES.items()])
    out["rolling"] = _table(
        ["Train share"] + [f"{n}: {c}" for n in MODEL_NAMES.values()
                           for c in ("inflation", "cost")],
        [[f"{row['train_fraction']:.0%}"] + [_d(v) for m in MODEL_NAMES for v in (
            row[m]["offline"] - row[m]["production"], row[m]["fixed"] - row[m]["production"])]
         for row in roll])

    s = det["planted"]["summary"]
    scenarios = data_leak["scenarios"]
    inflation = lambda names: [scenarios[n][m]["inflation"] for n in names for m in MODEL_NAMES]
    full = scenarios["full_table"]
    out["headline"] = "\n".join([
        f"- **A whole-table aggregate inflates AUC by {full['boosted_trees']['inflation']:.3f} to "
        f"{full['logistic']['inflation']:.3f}** (boosted trees, logistic regression).",
        f"- **The exact mistake matters:** inflation runs from {min(inflation(['fitted_prior'])):.4f} "
        f"(a fitted smoothing prior) to {max(inflation(['leave_one_out'])):.2f} (leave-one-out, "
        f"perfect offline and chance in production).",
        f"- **No look-ahead needed:** a daily refresh or late labels inflate it by "
        f"{min(inflation(PIPELINE)):.3f} to {max(inflation(PIPELINE)):.3f}.",
        f"- **A perturbation detector** flagged {s['detected']} of {s['leaks']} planted leaks and "
        f"{s['false_positives']} of {s['clean']} correct features (same author wrote both).",
    ])
    out["detector_summary"] = (
        f"On the first {det['planted']['rows']:,} MovieLens ratings with {det['planted']['probes']} "
        f"probes: {s['detected']} of {s['leaks']} planted leaks flagged, "
        f"{s['false_positives']} of {s['clean']} correct features flagged.")
    out["detector_cases"] = _table(
        ["Planted case", "Leak", "Flagged", "Probes that moved it", "First probe", "AUC of the column alone"],
        [[c["name"], "yes" if c["leak"] else "no", "yes" if c["flagged"] else "no",
          ", ".join(f"`{p}`" for p in c["probes_that_moved"]) or "none",
          c["first_probe"] or "", _n(c["univariate_auc"], 3)] for c in det["planted"]["cases"]])
    out["auc_baseline"] = (
        f"The best correct column alone reaches AUC {_n(s['highest_clean_univariate_auc'], 3)}. "
        f"A threshold placed exactly there, which already needs to know which columns are correct, "
        f"catches {s['leaks_above_it']} of {s['leaks']} planted leaks.")
    out["power"] = _table(
        ["Share of rows that leak", "Probes k", "Found within k (measured)", "1-(1-p)^k"],
        [[f"{c['leaking_rows']:.1%}", k, f"{d:.0%}", f"{t:.0%}"] for c in det["power"]
         for k, d, t in zip(c["k"], c["detected"], c["theory"])])
    out["model_features"] = _table(
        ["How the features were built", "Check", "Columns flagged"],
        [[f"`{name}`", r.get("check", "perturbation"), f"{r['flagged']} of {r['columns']}"]
         for name, r in det["model_features"].items()])

    out["bench_offline"] = _table(
        ["Events", "Engine, 5 features (s)", "pandas idiom, same 5 (s)", "Engine, 8 features (s)",
         "Same numbers"],
        [[f"{r['rows']:,}", _n(r["engine"]["seconds"], 2), _n(r["pandas_baseline"]["seconds"], 2),
          _n(r["engine_all_8_features"]["seconds"], 2),
          "yes" if r["pandas_baseline_agrees"] else "NO"] for r in bench["offline"]])
    out["bench_online"] = _table(
        ["Events", "Ingest + read, events/s", "Read p50 (µs)", "Read p99 (µs)", "Keys",
         "State (MB)", "Rows compared with offline", "Largest mismatch share"],
        [[f"{r['events']:,}", f"{r['events_per_second']:,.0f}", _n(r["get_p50_us"], 1),
          _n(r["get_p99_us"], 1), f"{r['keys']:,}", f"{r['state_bytes'] / 1e6:,.0f}",
          f"{r['rows_compared']:,}", f"{r['max_offline_online_mismatch']:g}"]
         for r in bench["online"]])
    env = bench["environment"]
    out["environment"] = (
        f"Python {env['python']}, numpy {env['numpy']}, pandas {env['pandas']}, scikit-learn "
        f"{env['scikit_learn']}, {env['platform']} ({env['machine']}).")
    return out


def figure(results):
    """Horizontal bars of AUC inflation per scenario and model, as a standalone SVG."""
    leak = json.loads((Path(results) / "leakage.json").read_text())["results"]["scenarios"]
    low, high, left, right, width, row = -0.15, 0.55, 190, 24, 760, 30
    x = lambda v: left + (v - low) / (high - low) * (width - left - right)
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    groups = (("Look-ahead leaks", LEAKS), ("No look-ahead: stale store, late labels", PIPELINE))
    body, y = [], 76
    for title, names in groups:
        body.append(f'<text x="16" y="{y + 12}" font-weight="600">{title}</text>')
        y += 22
        for name in sorted(names, key=lambda n: -leak[n]["logistic"]["inflation"]):
            body.append(f'<text x="{left - 12}" y="{y + 17}" text-anchor="end" fill="{muted}">{name}</text>')
            for i, (model, color) in enumerate(SERIES):
                value = leak[name][model]["inflation"]
                top, end = y + 3 + i * 12, x(value)
                length = max(abs(end - x(0)), 1.0)
                radius = min(4.0, length)
                sign = 1 if value >= 0 else -1
                body.append(
                    f'<path class="bar" fill="{color}" d="M{x(0):.1f},{top}h{sign * (length - radius):.1f}'
                    f'q{sign * radius:.1f},0 {sign * radius:.1f},4v2q0,4 {-sign * radius:.1f},4'
                    f'h{-sign * (length - radius):.1f}z"/>')
                if name in ("leave_one_out", "full_table", "train_snapshot"):
                    anchor = "start" if value >= 0 else "end"
                    body.append(f'<text x="{end + sign * 6:.1f}" y="{top + 9}" font-size="11" '
                                f'text-anchor="{anchor}">{value:+.3f}</text>')
            y += row
        y += 10
    axis = []
    for tick in (-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        stroke = muted if tick == 0 else grid
        axis.append(f'<line x1="{x(tick):.1f}" y1="96" x2="{x(tick):.1f}" y2="{y - 6}" stroke="{stroke}"/>')
        label = f"{tick:+.1f}" if tick else "0"
        axis.append(f'<text x="{x(tick):.1f}" y="{y + 10}" text-anchor="middle" fill="{muted}">{label}</text>')
    legend = [f'<rect x="{16 + i * 110}" y="44" width="10" height="10" rx="2" fill="{color}"/>'
              f'<text x="{32 + i * 110}" y="53">{MODEL_NAMES[model]}</text>'
              for i, (model, color) in enumerate(SERIES)]
    height = y + 44
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" font-family="system-ui,-apple-system,Segoe UI,sans-serif" font-size="12" '
        f'fill="{ink}" role="img" aria-label="AUC inflation by leakage scenario and model">',
        f'<rect width="{width}" height="{height}" rx="8" fill="#fcfcfb"/>',
        '<text x="16" y="28" font-size="15" font-weight="600">'
        'How much each mistake inflates offline AUC (MovieLens-1M)</text>',
        *legend, *axis, *body,
        f'<text x="{(left + width - right) / 2:.0f}" y="{y + 30}" text-anchor="middle" fill="{muted}">'
        'offline AUC minus production AUC</text>',
        "</svg>", ""])


def main():
    all_tables = tables("results")
    for name in DOCUMENTS:
        path = Path(name)
        path.write_text(render(path.read_text(), all_tables))
    Path(FIGURE).parent.mkdir(exist_ok=True)
    Path(FIGURE).write_text(figure("results"))


if __name__ == "__main__":
    main()
