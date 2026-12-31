"""level_grades.py again with measures that one stray canal piece cannot spoil. No segmentation training, CPU.

    python tools/level_grades_robust.py --study 43=<study43> --study 44=<study44> --output-dir <out>

The first check failed (K0 found 29.6/42.5% of the moved cases, 50 needed) and stays failed. The user then traced
the high alarm limit to a fault of its measures: the five slices were taken by canal area alone and the canal border
from every canal pixel of a slice, so a false canal far away gave distances above 100 mm (SPIDER_108, SPIDER_088).

Changed, all without hidden labels and without looking at which cases become right:
  canal      only the largest connected canal of the case (3D), and per disc only within 45 mm of the disc centre
  slices     the five NEIGHBOURING slices with most canal
  outliers   a measure counts at most 3 robust deviations (median, MAD of the training folds) from the usual one
  folds      scores are the mean over 20 fixed splits into five folds, not one split
  curve      share found for 0 to 10 allowed false alarms; the old point (2.7%, 3 of about 147) stays the main one
Findings, regression, score, controls and moved cases are those of level_grades.py.

A second question in the same run: does it help anything? Slices of a really shifted case disagree, so the start is
the best of -1/0/+1 by log(share of the votes) + score of the findings. No limit and no free number.

Rules fixed on 2026-12-31, before any result of this script. It is the second look at the same patients, after a
trial with a 50 mm cut had shown 61/58%, so repeating the old rules is not enough:
  found      K0, every seed: at least 50% at the old point AND on average over 1 to 7 allowed false alarms
  controls   K0, every seed: at least 20 points above usual, other and levels
  fresh      arm A, whose labels were never used for the findings before: at least 50% at the old point in every seed
  use        K0, every seed: votes + findings correct more cases than they spoil, and at least 0.5 points less of the
             accepted pixels carry a wrong number than with votes alone
All met: compare sentences with the eight numbers next. "use" not met: the findings are an analysis with controls and
nothing more. "found", "controls" or "fresh" not met: gradings are closed for numbering, without a third version.
Still true if all are met: the valid set has no shifted case, and the patients are the ones already looked at.

RESULT (user, 2026-12-31, last.pt): not met, gradings are closed for numbering. K0 finds 66.7/58.2% at the old point
(rules "found" and "controls" hold, and so do the four rules of level_grades.py), but arm A finds only 33.0/55.1%
and "use" fails: 4 and 4 cases corrected, 5 and 4 spoiled, wrong numbers 3.47 -> 3.45% and 3.51 -> 3.76%.
Added after that, not part of the verdict: on best.pt "use" holds in both seeds (3 and 4 corrected, 1 and 1 spoiled,
3.08 -> 2.30% and 3.26 -> 1.86%). best and last correct about as many cases; last spoils more.
Writes robust.{md,json}. Needs the labels level_pseudo.py saved in <out>/pseudo_labels (K0, MT and A).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools._studies import studies_by_seed, study_argument  # noqa: E402
from tools.level_consistency import FAMILY, NUMBERED, derangement, fmt, percent  # noqa: E402
from tools.level_grades import (FINDINGS, FOLDS, MEASURES, MIN_FOUND, MIN_GAIN, SHUFFLES, SLICES, Reader,  # noqa: E402
                                case_findings, disc_measures, grid_images, separability, start_scores, true_start)
from tools.level_grades_why import arrays, found, limit_of  # noqa: E402
from tools.level_order import DISC, place_map, voted_start, with_numbers  # noqa: E402
from tools.level_pseudo import ACCEPTED, checked_runs, grid_labels, teacher_labels  # noqa: E402

NEAR, CLIP, SPLITS, ALLOWED, CURVE, DRAWS = 45.0, 3.0, 20, 10, (1, 7), 1000
MIN_LESS_WRONG = 0.5
CONTROLS = {"usual": "对照：各节段的平均分级", "other": "对照：换成别人的分级", "levels": "对照：打乱本人的节段"}


def largest_piece(mask):
    """The largest connected piece of a [slice, SI, AP] mask."""
    parts, count = ndimage.label(mask, structure=np.ones((3, 3, 3), bool))
    return mask if count < 2 else parts == 1 + np.argmax(np.bincount(parts.ravel())[1:])


def middle_slices(canal):
    """The SLICES neighbouring slices with most canal."""
    area = canal.sum((1, 2))
    width = min(SLICES, len(area))
    first = int(np.argmax(np.convolve(area, np.ones(width), "valid")))
    return range(first, first + width)


def robust_measures(image, label, spacing):
    """(measures as in level_grades.case_measures, voted start, {start: share of votes}); None without a chain."""
    places, chain, tables = place_map(label, spacing)
    if chain is None:
        return None
    disc, canal = FAMILY[label] == DISC, largest_piece(label == 10)
    rows, cols = np.indices(label.shape[1:])
    slices, out = middle_slices(canal), np.full((len(chain.points), MEASURES), np.nan)
    for k, centre in enumerate(chain.points):
        up = chain.points[min(k + 1, len(out) - 1)] - chain.points[max(k - 1, 0)]
        up = up / np.linalg.norm(up)
        near = np.hypot(rows * spacing[1] - centre[0], cols * spacing[2] - centre[1]) <= NEAR
        rows_of = [disc_measures(image[i].astype(float), disc[i] & (places[i] == k + 1), canal[i] & near, centre, up, spacing)
                   for i in slices]
        rows_of = [r for r in rows_of if r is not None]
        if rows_of:
            stack = np.stack(rows_of)
            some = np.isfinite(stack).any(0)
            out[k, some] = np.nanmedian(stack[:, some], 0)
    seen, usual = np.isfinite(out).any(0), np.zeros(MEASURES)
    usual[seen] = np.nanmedian(out[:, seen], 0)
    start = voted_start(chain, tables)
    votes = {s: sum(int(row[p + s]) for (_, p), row in tables.items() if 1 <= p + s <= 9) for s in range(start - 1, start + 2)}
    total = sum(int(row.sum()) for row in tables.values())
    return np.hstack((out, out - usual)), start, {s: (n + 1) / (total + 1) for s, n in votes.items()}


class ClippedReader(Reader):
    """The same regression; no measure can count more than CLIP robust deviations."""

    def __init__(self, x, y):
        seen = np.isfinite(x).any(0)
        self.middle, self.spread = np.zeros(x.shape[1]), np.ones(x.shape[1])
        self.middle[seen] = np.nanmedian(x[:, seen], 0)
        mad = 1.4826 * np.nanmedian(np.abs(x[:, seen] - self.middle[seen]), 0)
        self.spread[seen] = np.where(mad > 1e-9, mad, np.maximum(np.nanstd(x[:, seen], 0), 1e-9))
        super().__init__(self.clip(np.where(seen, x, 0.0)), y)

    def clip(self, x):
        return np.clip((x - self.middle) / self.spread, -CLIP, CLIP)

    def expected(self, x):
        return super().expected(self.clip(x))


def split_scores(measured, findings, cases, donors, orders, split):
    """{variant: {case: {start: score}}} of one split; variants "own", "usual", ("other", i), ("levels", i)."""
    fold = {c: i % FOLDS for i, c in enumerate(np.random.default_rng(split).permutation(cases).tolist())}
    out = {}
    for f in sorted(set(fold.values())):
        train = [(c, k, k + 1 + measured[c][1]) for c in cases if fold[c] != f for k in range(len(measured[c][0]))]
        train = [(c, k, n) for c, k, n in train if n in findings[c] and np.isfinite(measured[c][0][k]).any()]
        if len(train) < 2:
            return None
        y, numbers = np.stack([findings[c][n] for c, _, n in train]), np.array([n for *_, n in train])
        reader = ClippedReader(np.stack([measured[c][0][k] for c, k, _ in train]), y)
        common = {n: np.nanmean(y[numbers == n], 0) for n in np.unique(numbers).tolist()}
        for case in (c for c in cases if fold[c] == f):
            mine, start = measured[case][:2]
            own = findings[case]
            levels = sorted(own)
            texts = {"own": own, "usual": {n: common[n] for n in levels if n in common},
                     **{("other", i): findings[d[case]] for i, d in enumerate(donors)},
                     **{("levels", i): dict(zip(levels, (own[n] for n in o[case]))) for i, o in enumerate(orders)}}
            for name, text in texts.items():
                names = sorted(text)
                scores = reader.scores(mine, np.stack([text[n] for n in names])) if names else np.zeros((len(mine), 0))
                out.setdefault(name, {})[case] = start_scores(scores, names, start)
    return out


def curve(row):
    """Share of moved cases found when 0..ALLOWED rightly numbered cases may raise an alarm."""
    _, margins, moved = arrays(row)
    high = np.append(np.sort(margins)[::-1], -np.inf)
    return [found(moved, max(0.0, float(high[min(k, len(margins))]))) for k in range(ALLOWED + 1)]


def examine(measured, findings, truth):
    cases = sorted(c for c, value in measured.items() if value is not None and findings.get(c))
    if len(cases) < 2:
        return None
    rng = np.random.default_rng(0)
    donors = [derangement(cases, rng) for _ in range(SHUFFLES)]
    orders = [{c: rng.permutation(sorted(findings[c])).tolist() for c in cases} for _ in range(SHUFFLES)]
    splits = [split_scores(measured, findings, cases, donors, orders, i) for i in range(SPLITS)]
    if not all(splits):
        return None
    votes = {c: measured[c][1] for c in cases}
    mean = {name: {c: {s: float(np.mean([x[name][c][s] for x in splits])) for s in splits[0][name][c]} for c in cases}
            for name in splits[0]}
    own = separability(mean["own"], truth, votes)
    if own is None:
        return None
    single = [separability(x["own"], truth, votes)["found"] for x in splits]
    names, margins, moved = arrays(own)
    draws = np.random.default_rng(0).integers(0, len(names), (DRAWS, len(names)))
    points = curve(own)
    chosen = {c: max(sorted(measured[c][2], key=lambda s: abs(s - votes[c])),
                     key=lambda s: np.log(measured[c][2][s]) + mean["own"][c][s]) for c in cases}
    controls = {"usual": separability(mean["usual"], truth, votes)["found"],
                **{n: float(np.mean([separability(mean[n, i], truth, votes)["found"] for i in range(SHUFFLES)]))
                   for n in ("other", "levels")}}
    return {"cases": len(cases), "own": own, "controls": controls, "curve": points,
            "curve_mean": float(np.mean(points[CURVE[0]:CURVE[1] + 1])), "splits": [min(single), float(np.mean(single)), max(single)],
            "interval": np.percentile([found(moved[d], limit_of(margins[d])) for d in draws], (2.5, 97.5)).tolist(), "chosen": chosen}


def start_errors(gt, label, accepted, spacing):
    """(accepted pixels with a level and the right tissue, {start: how many carry a wrong number}) near the voted start."""
    gt, label = gt.astype(np.int64), label.astype(np.int64)
    use = accepted & NUMBERED[gt] & (FAMILY[gt] == FAMILY[label])
    places, chain, tables = place_map(label, spacing)
    if chain is None:
        return int(use.sum()), {None: int((use & (label != gt)).sum())}
    start = voted_start(chain, tables)
    return int(use.sum()), {s: int((use & (with_numbers(label, places, places + s) != gt)).sum()) for s in range(start - 1, start + 2)}


def use_of(row, measured, truth, errors):
    """What choosing the start by votes + findings changes against votes alone."""
    vote = {c: measured[c][1] if measured[c] else None for c in errors}
    start = {c: row["chosen"].get(c, vote[c]) for c in errors}
    pixels = sum(p for p, _ in errors.values())
    changed = [c for c in errors if start[c] != vote[c]]
    return {"fixed": [c for c in changed if start[c] == truth[c]],
            "broken": [c for c in changed if vote[c] == truth[c]],
            "other": [c for c in changed if truth[c] not in (start[c], vote[c])],
            "vote_wrong": percent(sum(e[vote[c]] for c, (_, e) in errors.items()), pixels),
            "text_wrong": percent(sum(e[start[c]] for c, (_, e) in errors.items()), pixels),
            "best_wrong": percent(sum(min(e.values()) for _, e in errors.values()), pixels)}


def verdict(arms, main, fresh):
    def every(arm, test):
        rows = arms.get(arm, {})
        return bool(rows) and all(r is not None and test(r) for r in rows.values())
    return {f"{main} 约 2.7% 误报时至少找回 {MIN_FOUND:.0f}%": every(main, lambda r: r["own"]["found"] >= MIN_FOUND),
            f"{main} 允许 {CURVE[0]}–{CURVE[1]} 例误报时平均至少找回 {MIN_FOUND:.0f}%": every(main, lambda r: r["curve_mean"] >= MIN_FOUND),
            f"{main} 比三个对照都至少高 {MIN_GAIN:.0f} 个百分点": every(
                main, lambda r: r["own"]["found"] - max(r["controls"].values()) >= MIN_GAIN),
            f"{fresh}（此前没有用于分级）约 2.7% 误报时至少找回 {MIN_FOUND:.0f}%": every(fresh, lambda r: r["own"]["found"] >= MIN_FOUND),
            f"用处：{main} 改对的病例多于改错，且错号至少再少 {MIN_LESS_WRONG} 个百分点": every(
                main, lambda r: len(r["use"]["fixed"]) > len(r["use"]["broken"]) and None not in (r["use"]["vote_wrong"], r["use"]["text_wrong"])
                and r["use"]["vote_wrong"] - r["use"]["text_wrong"] >= MIN_LESS_WRONG)}


def report(result, args):
    lines = [f"# 稳健测量后，逐盘分级能不能发现整例偏移（{args.group}，{args.checkpoint}.pt，不训练分割网络）", "",
             "第一版没有通过，这个结论不变。这里修正了椎管选片和局部测量，并对 20 种固定分折取平均。隐藏真值只用来判断对错。", ""]
    if args.limit is not None:
        lines += [f"**只跑了前 {args.limit} 个病例，不能用来判定。**", ""]
    if result["missing_columns"]:
        lines += [f"**分级表里没有这些列：{'、'.join(result['missing_columns'])}，不能用来判定。**", ""]
    rows = [(arm, seed, r) for arm, by_seed in result["arms"].items() for seed, r in by_seed.items() if r]
    lines += ["## 找回人为移动一节的病例", "", "| 方法 | 种子 | 编号正确的病例 | 门槛 | 误报 | 找回 % | 95% 区间 | 单次分折（最低 / 平均 / 最高） | "
              + " | ".join(f"{v} %" for v in CONTROLS.values()) + " | 真实偏移找回 |", "| --- | --- |" + " ---: |" * 4 + " --- | --- |" + " ---: |" * 3 + " --- |"]
    for arm, seed, r in rows:
        real = r["own"]["real"].values()
        lines.append(f"| {arm} | {seed} | {r['own']['right']} | {fmt(r['own']['limit'])} | {r['own']['false']} | {fmt(r['own']['found'], 1)} | "
                     f"{fmt(r['interval'][0], 1)}–{fmt(r['interval'][1], 1)} | {' / '.join(fmt(x, 1) for x in r['splits'])} | "
                     + " | ".join(fmt(r["controls"][c], 1) for c in CONTROLS) + f" | {sum(v['found'] for v in real)} / {len(real)} |")
    lines += ["", "## 允许不同误报数时的找回率（%）", "", "| 方法 | 种子 | " + " | ".join(map(str, range(ALLOWED + 1))) +
              f" | {CURVE[0]}–{CURVE[1]} 的平均 |", "| --- | --- |" + " ---: |" * (ALLOWED + 2)]
    lines += [f"| {arm} | {seed} | " + " | ".join(fmt(x, 1) for x in r["curve"]) + f" | {fmt(r['curve_mean'], 1)} |" for arm, seed, r in rows]
    lines += ["", "## 有没有用：投票加分级定起点", "", "每例在投票起点和上下各一节中，选“得票比例的对数加分级得分”最高的。没有门槛。", "",
              "| 方法 | 种子 | 改对的病例 | 改错的病例 | 仍错的病例 | 投票后错号 % | 加分级后错号 % | 上限错号 % |", "| --- | --- | --- | --- | --- | ---: | ---: | ---: |"]
    short = lambda names: f"{len(names)}" + (f"（{'、'.join(n.split('_')[-1] for n in names)}）" if names else "")
    lines += [f"| {arm} | {seed} | {short(r['use']['fixed'])} | {short(r['use']['broken'])} | {short(r['use']['other'])} | {fmt(r['use']['vote_wrong'])} | "
              f"{fmt(r['use']['text_wrong'])} | {fmt(r['use']['best_wrong'])} |" for arm, seed, r in rows]
    lines += ["", "## 真实偏移的病例和误报最高的病例", "", "| 方法 | 种子 | 病例 | 投票起点差 | 差值 | 按门槛找回 | 误报最高的五例 |", "| --- | --- | --- | ---: | ---: | --- | --- |"]
    for arm, seed, r in rows:
        top = "、".join(f"{c.split('_')[-1]} {m:.1f}" for c, m in sorted(r["own"]["margins"].items(), key=lambda x: -x[1])[:5])
        lines += [f"| {arm} | {seed} | {c} | {v['off']:+d} | {v['margin']:.2f} | {'是' if v['found'] else '否'} | {top} |" for c, v in r["own"]["real"].items()]
    lines += ["", "## 判定（每个种子都要满足）", ""] + [f"- {'通过' if ok else '未通过'}：{name}" for name, ok in result["verdict"]["checks"].items()]
    checks = list(result["verdict"]["checks"].values())
    lines += ["", "**结论：" + ("可以比较医学句子和八个数值。" if result["verdict"]["passed"] else "不能用来判定。" if args.limit is not None or result["missing_columns"]
                             else "分级只作为带对照的分析，不用来改号或训练。" if all(checks[:-1]) else "分级不再用于编号，也不做第三版。") + "**",
              "", "同一批患者已经看过一次，验证集也没有整例偏移，所以即使通过也不是论文的最终证据。"]
    return lines


def run(args, studies):
    arms = list(dict.fromkeys([args.main, args.fresh, *args.arms]))
    configs, names, _ = checked_runs(args, studies, arms)
    names, folders = names[:args.limit], {}
    for arm, seed in configs:
        folder = folders[arm, seed] = args.output_dir / "pseudo_labels" / f"{args.group}-{arm}-{seed}-{args.checkpoint}"
        if not (folder / "source.json").is_file() or not all((folder / f"{c}.npz").is_file() for c in names):
            raise FileNotFoundError(f"{folder} does not hold the labels of all cases. Run tools/level_pseudo.py first")
    config = configs[args.main, next(iter(studies))]
    findings, source, missing = case_findings(config, args, names)
    truth, images = grid_labels(config, names), dict(grid_images(config, names))
    result = {"checkpoint": args.checkpoint, "group": args.group, "limit": args.limit, "gradings": source, "missing_columns": missing,
              "findings": FINDINGS, "arms": {arm: {} for arm in arms}}
    for (arm, seed), folder in folders.items():
        maps = teacher_labels(studies[seed] / args.group / arm, args.checkpoint, None, args.limit, names, folder)
        measured, starts, errors = {}, {}, {}
        for case in names:
            label, accepted, (gt, spacing) = (maps[case] % ACCEPTED).astype(np.int64), maps[case] >= ACCEPTED, truth[case]
            measured[case] = robust_measures(images[case], label, spacing)
            starts[case] = true_start(gt, label, accepted, spacing)
            errors[case] = start_errors(gt, label, accepted, spacing)
        row = result["arms"][arm][seed] = examine(measured, findings, starts)
        if row:
            row["use"] = use_of(row, measured, starts, errors)
        print(f"{arm} seed {seed}: done", flush=True)
    checks = verdict(result["arms"], args.main, args.fresh)
    result["verdict"] = {"passed": all(checks.values()) and args.limit is None and not missing, "checks": checks}
    return result, report(result, args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=study_argument, action="append", required=True, metavar="SEED=DIR")
    parser.add_argument("--group", default="pct10")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--main", default="JOINT-pos-TA-K0", help="fixed-reference LevelKey arm")
    parser.add_argument("--fresh", default="A", help="arm that was not looked at before")
    parser.add_argument("--arms", nargs="*", default=["MT"], help="further arms, reported only")
    parser.add_argument("--gradings", help="radiological_gradings.csv (default: next to the source images)")
    parser.add_argument("--geometry-manifest", type=Path, help="default: the manifest in the run's config")
    parser.add_argument("--limit", type=int, help="first N unlabelled cases only, to try the command")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result, lines = run(args, studies_by_seed(parser, args.study))
    (args.output_dir / "robust.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "robust.json").write_text(json.dumps(result, ensure_ascii=False) + "\n")
    print("\n".join(lines))
    return result


if __name__ == "__main__":
    main()
