"""Render a frozen audit-decisions JSON receipt as a compact Markdown report."""

import argparse
import json
from pathlib import Path
from statistics import mean


def render(report):
    cohorts = report["cohorts"]
    fixtures = report["fixtures"]
    labels = [f"{c['leaf']} G{c['generation']} (`{c['run']}`)" for c in cohorts]
    yield "# Проверка решений на фиксированных позициях"
    yield ""
    yield "Срезы: " + "; ".join(labels) + "."
    yield (f"{report['blocks_per_case']:,} парных блоков на сценарий; "
           f"порог различимости действий {report['simultaneous_95_gap_radius_pp']:.2f} п.п. "
           "по одновременной 95%-й границе. Эталон — заданные диапазоны и доигрывание check/call, не GTO.")
    yield ""
    yield "| Срез | Policy: цена решения | Advantage: цена решения | Policy: масса на худших | Policy ≥95% | Advantage ≥95% |"
    yield "|---|---:|---:|---:|---:|---:|"
    for label, c in zip(labels, cohorts, strict=True):
        d = [d for l in c["lines"] for d in l["decisions"]]
        p = mean(x["policy_decision_loss_pp"] for x in d)
        a = mean(x["advantage_decision_loss_pp"] for x in d)
        m = mean(x["policy_clearly_worse_mass"] for x in d) * 100
        ps = [x["policy_pass"] for x in d if "policy_pass" in x]
        ads = [x["advantage_pass"] for x in d if "advantage_pass" in x]
        yield (f"| {label} | {p:.2f} п.п. | {a:.2f} п.п. | {m:.1f}% | "
               f"{sum(ps)}/{len(ps)} | {sum(ads)}/{len(ads)} |")
    yield ""
    yield "В строках ниже для каждой позиции указана средняя по пяти линиям вероятность эталонного действия."
    yield ""
    yield ("| Позиция | Карты героя | Доска | Первое место по эталону (%) | "
           + " | ".join(label + ": Policy / Advantage" for label in labels) + " |")
    yield "|---|---|---|---|" + "---:|" * len(cohorts)
    for i, f in enumerate(fixtures):
        actions = [f"{a['name']} {a['reference_win_pct']:.1f}" if a["slot"] != f["reference_best_slot"]
                   else f"**{a['name']} {a['reference_win_pct']:.1f}**" for a in f["legal_actions"]]
        best = f["reference_best_slot"]
        cols = []
        for c in cohorts:
            ds = [l["decisions"][i] for l in c["lines"]]
            p = mean(d["policy"][best] for d in ds)
            a = mean(d["advantage_regret_matching"][best] for d in ds)
            cols.append(f"{100*p:.1f}% / {100*a:.1f}%")
        yield (f"| {f['id']} | {' '.join(f['hero_cards'])} | {' '.join(f['board'])} | "
               + ", ".join(actions) + " | " + " | ".join(cols) + " |")
    yield ""
    yield "`Value` не выбирает действия. Ниже сохранённая валидация на отдельных турнирах каждого среза, а не повторный парный замер."
    yield ""
    yield "| Срез | Brier Value ↓ | Brier доли фишек ↓ | Границ раздач |"
    yield "|---|---:|---:|---:|"
    for label, c in zip(labels, cohorts, strict=True):
        q = [l["committed_held_out_value_validation"]["overall"] for l in c["lines"]]
        n = sum(x["boundaries"] for x in q)
        if n:
            v = sum(x["value_brier"] * x["boundaries"] for x in q) / n
            chip = sum(x["chip_share_brier"] * x["boundaries"] for x in q) / n
            yield f"| {label} | {v:.4f} | {chip:.4f} | {n:,} |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print("\n".join(render(json.loads(args.report.read_bytes()))))


if __name__ == "__main__":
    main()
