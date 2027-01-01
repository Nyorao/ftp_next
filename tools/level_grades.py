"""Can a patient's graded discs tell that a whole case is numbered one level off? No segmentation training.

    python tools/level_grades.py --study 43=<study43> --study 44=<study44> --output-dir <out>

Whole-case numbering by votes cannot see a case in which most slices moved together (tools/level_pseudo.py).
radiological_gradings.csv gives every disc eight findings, so the PATTERN over the discs of one patient may say
where the numbering starts. This check compares the pattern with the image under the starts -1, 0 and +1.

What is compared never contains a predicted number, or an error of the teacher would confirm itself:
  image     the teacher's tissue only -> one chain of discs per case (tools/level_order.py). Per disc, on the five
            slices with most canal: height, length and T2 signal of the disc, the strips and bodies next to it, and
            the canal border behind it. Frozen network features are left out on purpose: they encode the level
  findings  the eight graded columns. A ridge regression from the image to all of them is fitted on other cases
            (five folds by case) with the VOTED numbers, about 3% of which are off. No hidden label is used
  score     how much likelier the findings of level k are given disc i than for any disc, summed over the discs
            matched by a start. A start wins against the present one only by a margin
Hidden labels only judge: which cases are numbered right, and which are really shifted.

The margin is set so that 2.7% of the rightly numbered cases raise an alarm (about 4 of 151, as many as there are
shifted cases). It uses hidden labels, so it describes separability; a method would need its own threshold.
  own        findings of the patient, image of disc and surroundings (main)
  disc       control: image inside the disc only
  pfirrmann  control: the Pfirrmann grade only
  usual      control: the average findings of the other patients at each level. What it finds is the common pattern
             "low discs are worse", not the patient
  other      control: findings of another patient at the same levels (mean of 20 donors)
  levels     control: findings of the patient, levels shuffled (mean of 20)

Rules fixed on 2026-12-31, before any result, for the main arm in every seed:
  power      at that margin, at least 50% of rightly numbered cases moved by one level are found and moved back
  patient    at least 20 points more than the better one of "usual" and "other"
  order      at least 20 points more than "levels"
  real       at least half of the really shifted cases are found, in the right direction
Not met: the gradings do not go into numbering. Met: the next question is whether a sentence does better than the
eight numbers themselves. Neither is evidence for the paper: the really shifted cases are at most a handful, they were
known before this check, and the valid set has none. Gradings are weak labels and exist in training only.

RESULT (user, 2026-12-31, seeds 43/44): not met. K0 finds 29.6/42.5% of the moved cases (needed 50); the other three
rules hold: every control finds at most 1%, and 2 and 3 of 4 really shifted cases are found. So the pattern of a
patient's discs does say something about the level, but too little to act on: 5 and 6 alarms hold 2 and 3 shifted
cases, and moving all of them would fix 2 and 3 cases and break 3 and 3. MT reaches 70.3/51.4%, but it is not the
main arm. Gradings stay out of numbering and training.
FAULT found by the user afterwards: the five slices are taken by canal area without being neighbours, and the canal
border uses every canal pixel of a slice, so a false canal far away gave distances above 100 mm in some rightly numbered
cases and raised the margin. The result above stands; tools/level_grades_robust.py repeats it with repaired measures.
Writes grades.{md,json}. Reads the labels level_pseudo.py saved in <out>/pseudo_labels, so it needs no GPU then.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools._studies import studies_by_seed, study_argument  # noqa: E402
from tools.level_consistency import FAMILY, MIN_PIXELS, NUMBERED, derangement, fmt, read_json  # noqa: E402
from tools.level_order import DISC, place_map, voted_start  # noqa: E402
from tools.level_pseudo import ACCEPTED, checked_runs, grid_labels, teacher_labels, upright_grid  # noqa: E402

SLICES, FOLDS, SHUFFLES, RIDGE, SHRINK = 5, 5, 20, .1, .1
FALSE_ALARMS, MIN_FOUND, MIN_GAIN, MIN_REAL = 2.7, 50.0, 20.0, 50.0
FINDINGS = ("Modic", "UP endplate", "LOW endplate", "Spondylolisthesis", "Disc herniation", "Disc narrowing",
            "Disc bulging", "Pfirrman grade")
PFIRRMANN = FINDINGS.index("Pfirrman grade")
INSIDE = 7           # the first measures come from the disc itself
MEASURES = 19
VARIANTS = {"own": "本人分级，椎间盘加周围（主）", "disc": "对照：只看椎间盘内部", "pfirrmann": "对照：只用 Pfirrmann",
            "usual": "对照：各节段的平均分级", "other": "对照：换成别人的分级", "levels": "对照：打乱本人的节段"}


def disc_measures(image, disc, canal, centre, up, spacing):
    """MEASURES numbers of one disc on one slice, or None. up = unit vector (SI, AP) towards the next disc."""
    if disc.sum() < MIN_PIXELS or canal.sum() < MIN_PIXELS:
        return None
    rows, cols = np.indices(image.shape)
    points = np.stack((rows * spacing[1], cols * spacing[2]), -1) - centre
    back = np.array([-up[1], up[0]])
    if np.median(points[canal] @ back) < 0:
        back = -back
    u, v = points @ up, points @ back
    front, rear = np.percentile(v[disc], (5, 95))
    length = max(rear - front, spacing[2])
    height = disc.sum() * spacing[1] * spacing[2] / length
    u = u - np.median(u[disc])
    column, half = (v >= front) & (v <= rear), height / 2
    fluid = max(float(np.percentile(image[canal], 75)), 1.0)
    signal = image / fluid

    def part(low, high, where=column):
        use = where & (u > low) & (u < high)
        return signal[use] if use.sum() >= 5 else np.full(1, np.nan)
    inside = signal[disc]
    strips = part(half + 1, half + 5), part(-half - 5, -half - 1)
    bodies = part(half + 8, half + 18), part(-half - 18, -half - 8)
    level = float(np.nanmean([b.mean() for b in bodies])) if any(np.isfinite(b).all() for b in bodies) else np.nan

    def border(low, high):
        use = canal & (u > low) & (u < high)
        return np.percentile(v[use], (5, 95)) if use.sum() >= 5 else np.full(2, np.nan)
    here, above, below = border(-half - 1, half + 1), border(half + 4, half + 14), border(-half - 14, -half - 4)
    beside = (above + below) / 2
    return np.array([height, length, height / length, inside.mean(), inside.std(), np.percentile(inside, 90),
                     np.percentile(inside, 10),
                     inside.mean() - level, strips[0].mean() - bodies[0].mean(), strips[1].mean() - bodies[1].mean(),
                     strips[0].std(), strips[1].std(), bodies[0].mean(), bodies[1].mean(),
                     bodies[0].mean() - bodies[1].mean(), above[0] - below[0], beside[0] - here[0], here[1] - here[0],
                     rear - here[0]], float)


def case_measures(image, label, spacing):
    """(measures [disc place, 2 * MEASURES], voted start) of a case; None without a chain. Own values, then the
    difference to the patient's median disc. The predicted numbers are used for the start only."""
    places, chain, tables = place_map(label, spacing)
    if chain is None:
        return None
    disc, canal = FAMILY[label] == DISC, label == 10
    middle = np.sort(np.argsort(-canal.sum((1, 2)), kind="stable")[:SLICES])
    out = np.full((len(chain.points), MEASURES), np.nan)
    for k, centre in enumerate(chain.points):
        up = chain.points[min(k + 1, len(out) - 1)] - chain.points[max(k - 1, 0)]
        up = up / np.linalg.norm(up)
        found = [disc_measures(image[i].astype(float), disc[i] & (places[i] == k + 1), canal[i], centre, up, spacing)
                 for i in middle]
        found = [f for f in found if f is not None]
        if found:
            stack = np.stack(found)
            some = np.isfinite(stack).any(0)
            out[k, some] = np.nanmedian(stack[:, some], 0)
    seen = np.isfinite(out).any(0)
    middle_disc = np.zeros(MEASURES)
    middle_disc[seen] = np.nanmedian(out[:, seen], 0)
    return np.hstack((out, out - middle_disc)), voted_start(chain, tables)


def true_start(gt, label, accepted, spacing):
    """The start that suits the hidden labels best on accepted pixels of the right tissue, or None."""
    gt, label = gt.astype(np.int64), label.astype(np.int64)
    places, chain, _ = place_map(label, spacing)
    use = accepted & NUMBERED[gt] & (FAMILY[gt] == FAMILY[label]) & (places > -90)
    if chain is None or not use.any():
        return None
    values, counts = np.unique((gt - 10 * (gt > 10) - places)[use], return_counts=True)
    return int(values[counts.argmax()])


def findings_table(rows):
    """{level: 8 findings} of a patient as numbers; Modic counts as present or not."""
    out = {}
    for level, row in rows.items():
        values = np.array([np.nan if row.get(c) is None else row[c] for c in FINDINGS], float)
        values[0] = np.where(np.isnan(values[0]), np.nan, values[0] > 0)
        if 1 <= level <= 9 and np.isfinite(values).any():
            out[level] = values
    return out


class Reader:
    """Ridge regression image -> findings with one normal error; scores findings against those of any disc."""

    def __init__(self, x, y):
        self.mx, self.my = np.nanmean(x, 0), np.nanmean(y, 0)
        self.sx, self.sy = np.nanstd(x, 0), np.nanstd(y, 0)
        self.use = self.sy > 1e-9                                   # a finding nobody has says nothing
        a, b = self.scale(x, self.mx, self.sx), self.scale(y, self.my, self.sy)[:, self.use]
        self.weights = np.linalg.solve(a.T @ a + RIDGE * len(a) * np.eye(a.shape[1]), a.T @ b)
        cov = lambda e: (1 - SHRINK) * (e.T @ e / len(e)) + SHRINK * np.eye(e.shape[1])
        (self.near, self.d_near), (self.any, self.d_any) = [(np.linalg.inv(c), np.linalg.slogdet(c)[1])
                                                          for c in (cov(b - a @ self.weights), cov(b))]

    @staticmethod
    def scale(values, mean, std):
        return np.nan_to_num((values - mean) / np.where(std > 1e-9, std, 1), nan=0.0)

    def expected(self, x):
        out = np.zeros((len(x), len(self.my)))
        out[:, self.use] = self.scale(x, self.mx, self.sx) @ self.weights
        return out

    def scores(self, x, y):
        """[disc, row of y]: log-likelihood ratio; 0 for a disc that was not measured."""
        b = self.scale(y, self.my, self.sy)[:, self.use]
        error = b[None] - self.expected(x)[:, None, self.use]
        near = -.5 * (np.einsum("ijk,kl,ijl->ij", error, self.near, error) + self.d_near)
        usual = -.5 * (np.einsum("jk,kl,jl->j", b, self.any, b) + self.d_any)
        return np.where(np.isfinite(x).any(1)[:, None], near - usual, 0.0)


def start_scores(scores, levels, start):
    """{start + d: summed score}, d = -2..2, of one case; row k of scores is disc place k + 1."""
    column = {level: j for j, level in enumerate(levels)}
    return {start + d: float(sum(scores[k, column[k + 1 + start + d]] for k in range(len(scores))
                                 if k + 1 + start + d in column)) for d in range(-2, 3)}


def alarm(scores, start):
    """(margin of the better neighbouring start over the present one, that start)."""
    other = max((start - 1, start + 1), key=lambda s: scores[s])
    return scores[other] - scores[start], other


def separability(by_case, truth, votes):
    """Alarms on the rightly numbered cases, on the same cases moved by one level, and on the really shifted ones."""
    right = [c for c in by_case if truth[c] is not None and votes[c] == truth[c]]
    wrong = [c for c in by_case if truth[c] is not None and abs(votes[c] - truth[c]) == 1]
    if not right:
        return None
    margins = [alarm(by_case[c], votes[c])[0] for c in right]
    limit = max(0.0, float(np.quantile(margins, 1 - FALSE_ALARMS / 100, method="higher")))
    hit = lambda case, start: (lambda a: a[0] > limit and a[1] == truth[case])(alarm(by_case[case], start))
    moved = [hit(c, votes[c] + d) for c in right for d in (-1, 1)]
    return {"right": len(right), "kept": 100 * float(np.mean(np.array(margins) <= 0)), "limit": limit,
            "false": sum(m > limit for m in margins), "found": 100 * float(np.mean(moved)),
            "margins": {c: margins[i] for i, c in enumerate(right)},
            "moved": {c: [(lambda a: a[0] if a[1] == truth[c] else None)(alarm(by_case[c], votes[c] + d)) for d in (-1, 1)]
                      for c in right},
            "real": {c: {"off": votes[c] - truth[c], "margin": alarm(by_case[c], votes[c])[0], "found": hit(c, votes[c])}
                     for c in wrong}}


def auc(score, positive, groups=None):
    """Share of pairs ordered right; with groups, pairs inside one group only."""
    groups = np.zeros(len(score), int) if groups is None else np.asarray(groups)
    good, pairs = 0.0, 0
    for g in np.unique(groups):
        a, b = score[(groups == g) & positive], score[(groups == g) & ~positive]
        good += float((a[:, None] > b).sum() + .5 * (a[:, None] == b).sum())
        pairs += len(a) * len(b)
    return good / pairs if pairs else None


def examine(measured, findings, truth, rng, source=None, controls=True):
    """All variants for one arm and seed. measured: {case: (measures, voted start)}, findings: {case: {level: 8}}.
    source: the measures the readers learn from, if not the same. Without controls: "own" only."""
    source = source or measured
    cases = sorted(c for c, value in measured.items() if value is not None and findings.get(c))
    if len(cases) < 2:
        return None
    votes = {c: measured[c][1] for c in cases}
    fold = {c: i % FOLDS for i, c in enumerate(rng.permutation(cases).tolist())}
    shuffles = SHUFFLES if controls else 0
    donors = [derangement(cases, rng) for _ in range(shuffles)]
    inside = np.r_[:INSIDE, MEASURES:MEASURES + INSIDE]
    everything, all_columns = np.arange(2 * MEASURES), np.arange(len(FINDINGS))
    looks = {"own": (everything, all_columns), "disc": (inside, all_columns), "pfirrmann": (everything, np.array([PFIRRMANN]))}
    looks = looks if controls else {"own": looks["own"]}
    totals = {name: {} for name in (*looks, "usual")}
    shuffled = {name: [{} for _ in range(SHUFFLES)] for name in ("other", "levels")}
    seen = {"level": [], "y": [], "image": [], "number": []}
    for f in sorted(set(fold.values())):
        train = [(c, k, k + 1 + source[c][1]) for c in cases if fold[c] != f and source.get(c) for k in range(len(source[c][0]))]
        train = [(c, k, n) for c, k, n in train if n in findings[c] and np.isfinite(source[c][0][k]).any()]
        if len(train) < 2:
            return None
        x = np.stack([source[c][0][k] for c, k, _ in train])
        y, numbers = np.stack([findings[c][n] for c, _, n in train]), np.array([n for *_, n in train])
        readers = {name: Reader(x[:, a], y[:, b]) for name, (a, b) in looks.items()}
        usual = {n: np.nanmean(y[numbers == n], 0) for n in np.unique(numbers)}
        for case in (c for c in cases if fold[c] == f):
            mine, start = measured[case]
            levels = sorted(findings[case])
            table = np.stack([findings[case][n] for n in levels])
            for name, (a, b) in looks.items():
                totals[name][case] = start_scores(readers[name].scores(mine[:, a], table[:, b]), levels, start)
            common = [n for n in levels if n in usual]
            totals["usual"][case] = start_scores(readers["own"].scores(mine, np.stack([usual[n] for n in common])), common,
                                                 start) if common else dict.fromkeys(range(start - 2, start + 3), 0.0)
            for i in range(shuffles):
                donor = findings[donors[i][case]]
                theirs = sorted(donor)
                for name, rows, names in (("other", np.stack([donor[n] for n in theirs]), theirs),
                                          ("levels", table[rng.permutation(len(table))], levels)):
                    shuffled[name][i][case] = start_scores(readers["own"].scores(mine, rows), names, start)
            guess = readers["own"].expected(mine)
            for k in range(len(mine)):
                n = k + 1 + start
                if n in findings[case] and np.isfinite(mine[k]).any() and n in usual:
                    for key, value in zip(seen, (n, findings[case][n], guess[k], usual[n])):
                        seen[key].append(value)
    out = {name: separability(rows, truth, votes) for name, rows in totals.items()}
    for name, draws in shuffled.items() if controls else ():
        rows = [separability(d, truth, votes) for d in draws]
        if all(rows):
            out[name] = {**{k: float(np.mean([r[k] for r in rows])) for k in ("right", "kept", "false", "found")},
                         "limit": None, "real_found": float(np.mean([sum(v["found"] for v in r["real"].values()) for r in rows]))}
    level, y = np.array(seen["level"]), np.array(seen["y"]).reshape(-1, len(FINDINGS))
    reading = {}
    for j, name in enumerate(FINDINGS):
        known = np.isfinite(y[:, j])
        yes = y[known, j] >= 4 if j == PFIRRMANN else y[known, j] > 0
        image, number = (np.array(seen[k]).reshape(-1, len(FINDINGS))[known, j] for k in ("image", "number"))
        reading[name] = {"discs": int(known.sum()), "positive": int(yes.sum()), "image": auc(image, yes),
                         "number": auc(number, yes), "same_level": auc(image, yes, level[known])}
    return {"cases": len(cases), "variants": out, "reading": reading}


def verdict(by_seed):
    def every(test):
        return bool(by_seed) and all(r is not None and all(r["variants"].get(v) for v in ("own", "usual", "other", "levels"))
                                     and test(r["variants"]) for r in by_seed.values())
    real = lambda v: v["own"]["real"].values()
    return {f"人为移动一节的病例至少找回 {MIN_FOUND:.0f}%": every(lambda v: v["own"]["found"] >= MIN_FOUND),
            f"比平均分级和别人的分级都至少高 {MIN_GAIN:.0f} 个百分点": every(
                lambda v: v["own"]["found"] - max(v["usual"]["found"], v["other"]["found"]) >= MIN_GAIN),
            f"比打乱本人节段至少高 {MIN_GAIN:.0f} 个百分点": every(lambda v: v["own"]["found"] - v["levels"]["found"] >= MIN_GAIN),
            "真实偏移的病例至少一半找到且方向正确": every(
                lambda v: len(real(v)) and 100 * np.mean([r["found"] for r in real(v)]) >= MIN_REAL)}


def grid_images(config, cases):
    """{case: image [slice, SI, AP]} on the training grid."""
    import torch
    from levelkey.data.dataset import SpiderSliceDataset, _read_transposed
    from levelkey.data.volume import group_complete_slices
    from torch.nn import functional as F
    dataset = SpiderSliceDataset(config["root_path"], "train", config["image_size"], augment=False)
    groups = group_complete_slices(dataset.names)
    for case in cases:
        planes = [F.interpolate(_read_transposed(dataset.root / "image" / n, torch.float32)[None, None],
                                size=dataset.image_size, mode="bilinear", align_corners=False)[0, 0].numpy() for n in groups[case]]
        yield case, upright_grid(np.stack(planes))


def case_findings(config, args, cases):
    from tools.grading_gates import find_gradings, read_gradings
    manifest = read_json(args.geometry_manifest or config["context_geometry_manifest"])
    patients = {r["case"]: str(int(r["patient_id"])) for r in manifest["records"] if r["split"] == "train"}
    path = find_gradings(args.gradings, manifest)
    table, _, info = read_gradings(path, {patients[c] for c in cases})
    missing = [c for c in FINDINGS if c not in info["columns"]]
    return {c: findings_table(table.get(patients[c], {})) for c in cases}, str(path), missing


def run(args, studies):
    from levelkey.utils import resolve_device
    device = resolve_device(args.device)
    arms = list(dict.fromkeys([args.main, *args.arms]))
    configs, everyone, _ = checked_runs(args, studies, arms)
    names = everyone[:args.limit]
    config = configs[args.main, next(iter(studies))]
    findings, source, missing = case_findings(config, args, names)
    if missing:
        print(f"columns not found in the gradings: {missing}", flush=True)
    truth, images = grid_labels(config, names), dict(grid_images(config, names))
    result = {"checkpoint": args.checkpoint, "group": args.group, "limit": args.limit, "gradings": source,
              "missing_columns": missing, "arms": {arm: {} for arm in arms}}
    for arm, seed in configs:
        maps = teacher_labels(studies[seed] / args.group / arm, args.checkpoint, device, args.limit, names,
                              args.output_dir / "pseudo_labels" / f"{args.group}-{arm}-{seed}-{args.checkpoint}")
        measured, starts = {}, {}
        for case in names:
            label, (gt, spacing) = (maps[case] % ACCEPTED).astype(np.int64), truth[case]
            measured[case] = case_measures(images[case], label, spacing)
            starts[case] = true_start(gt, label, maps[case] >= ACCEPTED, spacing)
        result["arms"][arm][seed] = examine(measured, findings, starts, np.random.default_rng(0))
        print(f"{arm} seed {seed}: done", flush=True)
    checks = verdict(result["arms"][args.main])
    result["verdict"] = {"passed": all(checks.values()) and args.limit is None and not missing, "checks": checks}
    return result, report(result, args)


def report(result, args):
    lines = [f"# 逐盘分级能不能发现整例偏移一节（{args.group}，{args.checkpoint}.pt 的 EMA 教师，不训练分割网络）", "",
             "影像只用教师的组织划分和原始信号，不用它的编号。读片回归按病例分五折，用投票编号训练。隐藏真值只用来判断对错。", ""]
    if args.limit is not None:
        lines += [f"**只跑了前 {args.limit} 个病例，不能用来判定。**", ""]
    if result["missing_columns"]:
        lines += [f"**分级表里没有这些列：{'、'.join(result['missing_columns'])}，不能用来判定。**", ""]
    lines += ["## 能不能找回偏移", "", f"报警门槛设为：编号正确的病例里约 {FALSE_ALARMS}% 误报。“人为移动”是把编号正确的病例整体上移或下移一节。", "",
              "| 方法 | 种子 | 依据 | 编号正确的病例 | 不设门槛时保持不动 % | 误报 | 人为移动后找回 % | 真实偏移找回 |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for arm, by_seed in result["arms"].items():
        for seed, row in by_seed.items():
            for name, label in VARIANTS.items():
                v = row and row["variants"].get(name)
                if v:
                    real = (f"{sum(r['found'] for r in v['real'].values())} / {len(v['real'])}" if "real" in v
                            else f"平均 {v['real_found']:.1f}")
                    lines.append(f"| {arm} | {seed} | {label} | {v['right']:.0f} | {fmt(v['kept'], 1)} | {v['false']:.1f} | "
                                 f"{fmt(v['found'], 1)} | {real} |")
    lines += ["", "## 真实偏移的病例（本人分级）", "", "差值大于门槛且方向正确才算找回。", "",
              "| 方法 | 种子 | 病例 | 投票起点差 | 差值 | 门槛 | 找回 |", "| --- | --- | --- | ---: | ---: | ---: | --- |"]
    for arm, by_seed in result["arms"].items():
        for seed, row in by_seed.items():
            own = row and row["variants"]["own"]
            for case, r in (own["real"].items() if own else ()):
                lines.append(f"| {arm} | {seed} | {case} | {r['off']:+d} | {r['margin']:.2f} | {own['limit']:.2f} | "
                             f"{'是' if r['found'] else '否'} |")
    lines += ["", f"## 影像能不能读出每项分级（{args.main}）", "", "数值是 AUC，0.5 等于猜。“同一节段内”只比较相同编号的椎间盘，"
              "排除了“低位更容易退变”的影响。Pfirrmann 按 4 级及以上算阳性。", "",
              "| 种子 | 属性 | 椎间盘 | 阳性 | 影像 | 只知道编号 | 影像，同一节段内 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for seed, row in result["arms"][args.main].items():
        for name, r in (row["reading"].items() if row else ()):
            lines.append(f"| {seed} | {name} | {r['discs']} | {r['positive']} | {fmt(r['image'], 3)} | {fmt(r['number'], 3)} | "
                         f"{fmt(r['same_level'], 3)} |")
    lines += ["", f"## 判定（{args.main}，本人分级，每个种子都要满足）", ""]
    lines += [f"- {'通过' if ok else '未通过'}：{name}" for name, ok in result["verdict"]["checks"].items()]
    lines += ["", "**结论：" + ("分级能指出整例偏移。下一步比较医学句子是否好于八个数值。" if result["verdict"]["passed"]
                              else "分级不用于编号定位，也不进入训练。") + "**",
              "", "真实偏移的病例很少，而且事先已知；验证集没有这类病例。因此通过也不是论文证据。"]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=study_argument, action="append", required=True, metavar="SEED=DIR")
    parser.add_argument("--group", default="pct10")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--main", default="JOINT-pos-TA-K0", help="fixed-reference LevelKey arm")
    parser.add_argument("--arms", nargs="*", default=["MT"], help="further arms")
    parser.add_argument("--gradings", help="radiological_gradings.csv (default: next to the source images)")
    parser.add_argument("--geometry-manifest", type=Path, help="default: the manifest in the run's config")
    parser.add_argument("--limit", type=int, help="first N unlabelled cases only, to try the command")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result, lines = run(args, studies_by_seed(parser, args.study))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "grades.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "grades.json").write_text(json.dumps(result, ensure_ascii=False) + "\n")
    print("\n".join(lines))
    return result


if __name__ == "__main__":
    main()
