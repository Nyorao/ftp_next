"""Judge sealed grade tables with hidden labels, and repeat the earlier per-disc diagnosis. CPU, no training.

    python tools/audit_grade_level.py tables  --table <out>/seed43 --table <out>/seed44 [--replay <json> ...] --output-dir <audit>
    python tools/audit_grade_level.py history --study 43=<study43> --study 44=<study44> --labels <pseudo_labels> --output-dir <audit>

This is the only program of the module that opens hidden labels of the training cases. It reads the tables of
scripts/build_grade_cache.py, checks every hash before and after, and never writes beside them, so nothing learnt
here can reach a cache. Three readings that do not replace each other (plan, section 4):

  rules  the four rules of tools/level_grades.py on the pure grading scores, each seed by itself. The alarm limit
         exists only here
  hard   votes + gradings choose the start outright: cases corrected and spoiled, wrong numbers, every split alone
  soft   what the student gets. On all accepted pixels E with the right tissue and a level, y the snapshot's class:
         delta = 100 * sum_E alpha * (1[alt = GT] - 1[y = GT]) / |E|, in points of target mass. Not a Dice

Decision for a first paired training (fixed in the plan before any result): S meets the four rules and has delta > 0
in both seeds, and the replay (tools/replay_grade_level.py) shows real activity. T needs the same and a higher delta
than S and T-shuffle in both seeds. The plan does not ask for it, but delta without the case that adds most is shown
beside it, because three or four cases can carry the whole number and the seeds share them.

`history` measures the saved last/best pseudo labels again with the per-disc slices of the plan. The first runs took
the spacing from label headers; both spacings are shown, and the cases whose header is wrong are listed.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.data.grade_level import SOURCE  # noqa: E402
from levelkey.data.volume import group_complete_slices  # noqa: E402
from levelkey.utils import file_hash, read_json, write_json  # noqa: E402
from scripts.build_grade_cache import grid_spacing, opened  # noqa: E402
from tools import grade_level as gl  # noqa: E402
from tools._studies import study_argument, studies_by_seed  # noqa: E402
from tools.level_consistency import FAMILY, NUMBERED, fmt  # noqa: E402
from tools.level_grades import case_findings, grid_images, separability, true_start, verdict  # noqa: E402
from tools.level_grades_robust import MIN_LESS_WRONG, curve, start_errors, use_of  # noqa: E402
from tools.level_pseudo import ACCEPTED, grid_labels  # noqa: E402

# The user's per-disc diagnosis (plan, section 1): found %, wrong % by votes and with gradings; splits passed in both seeds.
EARLIER = {("last", "43"): (61.2, 3.47, 3.13), ("last", "44"): (45.6, 3.51, 3.69),
           ("best", "43"): (66.4, 3.08, 1.85), ("best", "44"): (70.4, 3.26, 1.75)}
EARLIER_BOTH = {"last": 0, "best": 20}


# ---------------------------------------------------------------- readings ---

def by_start(values, cases, starts):
    """[case, OFFSETS] -> {case: {start: score}}."""
    return {c: {starts[c] + d: float(v) for d, v in zip(gl.OFFSETS, row)} for c, row in zip(cases, values)}


def grading_rules(cases, scores, starts, truth):
    """The four rules of level_grades.py for one seed, from scores averaged over the splits."""
    votes = {c: starts[c] for c in cases}
    judge = lambda values: separability(by_start(values, cases, starts), truth, votes)
    own = judge(scores["own"].mean(0))
    if own is None:
        return None
    variants = {"own": own, "usual": judge(scores["usual"].mean(0)),
                **{name: {"found": float(np.mean([judge(draw)["found"] for draw in scores[name].mean(0)]))} for name in ("other", "levels")}}
    checks = verdict({"seed": {"variants": variants}})
    if not own["real"]:
        checks = {name: ok if i < 3 else None for i, (name, ok) in enumerate(checks.items())}      # nothing to judge
    return {"checks": checks, "passed": all(v is True for v in checks.values()), "found": own["found"], "false": own["false"], "right": own["right"],
            "limit": own["limit"], "controls": {k: variants[k]["found"] for k in ("usual", "other", "levels")},
            "real": own["real"], "curve": curve(own), "splits": [judge(s)["found"] for s in scores["own"]]}


def hard_starts(proposals, starts, truth, errors):
    """Votes + gradings decide the start alone: with the mean of all splits, and with every split by itself."""
    measured = {c: None if start is None else (None, start) for c, start in starts.items()}

    def use(offset):
        chosen = {c: p["start"] + offset(p) for c, p in proposals.items() if "picks" in p}
        row = use_of({"chosen": chosen}, measured, truth, errors)
        gain = None if row["vote_wrong"] is None else row["vote_wrong"] - row["text_wrong"]
        return dict(row, passed=gain is not None and gain >= MIN_LESS_WRONG and len(row["fixed"]) > len(row["broken"]))
    count = max((len(p["picks"]) for p in proposals.values() if "picks" in p), default=0)
    return dict(use(lambda p: p["offset"]), splits_passed=[use(lambda p, i=i: p["picks"][i] or 0)["passed"] for i in range(count)])


def soft_target(rows):
    """delta and its parts from {case: dict(pixels, right, wrong, neither, opposite)}; sums of alpha per case."""
    pixels = sum(r["pixels"] for r in rows.values())
    share = lambda key, skip=None: 100 * sum(r[key] for c, r in rows.items() if c != skip) / max(1, pixels - (rows[skip]["pixels"] if skip else 0))
    delta = lambda skip=None: share("right", skip) - share("wrong", skip)
    active = {c: r for c, r in rows.items() if r["right"] + r["wrong"] + r["neither"] > 0}
    own = {c: 100 * (r["right"] - r["wrong"]) / r["pixels"] for c, r in active.items()}
    best = max(sorted(active), key=lambda c: active[c]["right"] - active[c]["wrong"]) if active else None
    worst = min(sorted(own), key=own.get) if own else None
    return {"pixels": pixels, "delta": delta(), "to_right": share("right"), "to_wrong": share("wrong"), "both_wrong": share("neither"),
            "opposite": share("opposite") - share("wrong"), "cases": len(active), "per_case": own, "top_case": best,
            "without_top": delta(best) if best else 0.0, "worst_case": worst, "worst_change": own.get(worst),
            "helped": sum(v > 0 for v in own.values()), "harmed": sum(v < 0 for v in own.values())}


def soft_rows(folder, manifest, cases, gt, label, accepted):
    """Where the sealed maps put target mass, on pixels that training accepts. Maps are [AP, SI] per file."""
    rows, groups = {}, group_complete_slices(manifest["unlabeled_files"])
    for case in cases:
        use = accepted[case] & NUMBERED[gt[case]] & (FAMILY[gt[case]] == FAMILY[label[case]])
        row = dict(pixels=int(use.sum()), right=0.0, wrong=0.0, neither=0.0, opposite=0.0)
        for i, name in enumerate(groups[case]):
            if manifest["slices"][name] is None:
                continue
            with np.load(folder / "maps" / f"{name}.npz") as saved:
                base, alt, alpha = (saved[k].T.astype(float) for k in ("base", "alt", "alpha"))
            if (base != label[case][i])[alpha > 0].any():
                raise ValueError(f"{name}: the map does not carry the snapshot's own classes")
            weight, truth, y = alpha * use[i], gt[case][i], label[case][i]
            right, wrong = truth == alt, truth == y
            for key, where in (("right", right), ("wrong", wrong), ("neither", ~right & ~wrong), ("opposite", truth == 2 * y - alt)):
                row[key] += float(weight[where].sum())
        rows[case] = row
    return rows


# ------------------------------------------------------------------ tables ---

def audit_seed(folder):
    """All three readings of every table of one seed."""
    image = opened(folder / "image")
    cases, table = image["cases"], read_json(folder / "image/cases.json")
    label, accepted = {}, {}
    for case in cases:
        with np.load(folder / "image/labels" / f"{case}.npz") as saved:
            label[case], accepted[case] = (saved["labels"] % ACCEPTED).astype(np.int64), saved["labels"] >= ACCEPTED
    hidden = grid_labels(dict(root_path=image["root_path"], image_size=image["image_size"][0]), cases)
    gt = {c: hidden[c][0].astype(np.int64) for c in cases}
    spacing = {c: np.array(table[c]["spacing_mm"]) for c in cases}
    truth = {c: true_start(gt[c], label[c], accepted[c], spacing[c]) for c in cases}
    errors = {c: start_errors(gt[c], label[c], accepted[c], spacing[c]) for c in cases}
    starts = {c: table[c]["start"] for c in cases}
    if any(starts[c] is not None and starts[c] not in errors[c][1] for c in cases):
        raise ValueError("The chain of a case differs from the sealed one")
    out = {"seed": image["seed"], "snapshot": image["snapshot"], "cases": len(cases), "tables": {}, "manifests": {},
           "shifted": {c: starts[c] - truth[c] for c in cases if None not in (starts[c], truth[c]) and starts[c] != truth[c]},
           "header_spacing_wrong": [c for c in cases if not np.allclose(hidden[c][1], spacing[c], rtol=.01)]}
    for path in sorted(p.parent for p in folder.glob("*/scores.npz")):
        manifest, saved = opened(path), read_json(path / "proposals.json")
        proposals = saved["proposals"]
        row = {"soft": soft_target(soft_rows(path, manifest, cases, gt, label, accepted)),
               "hard": hard_starts(proposals, starts, truth, errors)}
        if "shuffle" not in path.name:
            with np.load(path / "scores.npz") as scores:
                row["rules"] = grading_rules(saved["cases"], {k: scores[k] for k in scores.files}, starts, truth)
        out["tables"][path.name] = row
        out["manifests"][path.name] = file_hash(path / "manifest.json")
    return out


def decide(seeds, replays):
    """The conditions of the plan for a first paired training; None = not known yet."""
    value = lambda kind, get: [get(s["tables"][kind]) if kind in s["tables"] else None for s in seeds.values()]
    every = lambda rows, test: None if len(rows) < 2 or None in rows else all(test(r) for r in rows)
    out = {}
    for kind in ("S", "T"):
        rules = value(kind, lambda t: bool(t["rules"] and t["rules"]["passed"]))
        delta = value(kind, lambda t: t["soft"]["delta"])
        active = [replays.get((seed, kind)) for seed in seeds]
        checks = {"原四项在两个种子上都满足": every(rules, bool), "软目标 Δ 在两个种子上都为正": every(delta, lambda d: d > 0),
                  "回放中确有干预（两个种子）": every(active, lambda n: n > 0)}
        if kind == "T":
            for other in ("S", "T-shuffle"):
                pairs = [None if None in p else p for p in zip(delta, value(other, lambda t: t["soft"]["delta"]))]
                checks[f"Δ 在两个种子上都高于 {other}"] = every(pairs, lambda p: p[0] > p[1])
        out[kind] = checks
    return out


def say(ok):
    return "不可判" if ok is None else "满足" if ok else "不满足"


def names(cases):
    return "、".join(c.split("_")[-1] for c in cases) or "无"


def tables_report(seeds, decision):
    lines = ["# 逐盘分级候选表的评价", "", "隐藏标签只在这里使用。三套读数回答不同的问题，不能互相代替。", ""]
    for seed, s in seeds.items():
        lines += [f"- 种子 {seed}：快照第 {s['snapshot']['step']} 步，无标注病例 {s['cases']} 例。投票起点真实偏移："
                  + ("、".join(f"{c.split('_')[-1]}（{d:+d}）" for c, d in s["shifted"].items()) or "无")
                  + f"。标签头间距与核实的影像间距不同：{names(s['header_spacing_wrong'])}。"]
    lines += ["", "## 1. 原四项（只看分级分数，门槛只用于评价）", "",
              "| 表 | 种子 | 人为移动后找回 % | 误报 | 平均分级 % | 他人分级 % | 本人节段乱序 % | 真实偏移找回 | 单次分折 %（最低 / 平均 / 最高） | 判定 |",
              "| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- | --- |"]
    ruled = [(kind, seed, t["rules"]) for seed, s in seeds.items() for kind, t in s["tables"].items() if t.get("rules")]
    for kind, seed, r in ruled:
        real = [v["found"] for v in r["real"].values()]
        lines.append(f"| {kind} | {seed} | {fmt(r['found'], 1)} | {r['false']} / {r['right']} | " + " | ".join(fmt(v, 1) for v in r["controls"].values())
                     + f" | {sum(real)} / {len(real)} | {fmt(min(r['splits']), 1)} / {fmt(float(np.mean(r['splits'])), 1)} / {fmt(max(r['splits']), 1)} | "
                     + "；".join(say(v) for v in r["checks"].values()) + " |")
    if ruled:
        lines += ["", "判定依次为：" + "；".join(ruled[0][2]["checks"]) + "。", "", "允许 0–10 例误报时的找回率（%）：", "",
                  "| 表 | 种子 | " + " | ".join(map(str, range(11))) + " |", "| --- | --- |" + " ---: |" * 11]
        lines += [f"| {kind} | {seed} | " + " | ".join(fmt(v, 1) for v in r["curve"]) + " |" for kind, seed, r in ruled]
    lines += ["", "## 2. 投票加分级硬选起点（不进入训练）", "",
              "| 表 | 种子 | 改对的病例 | 改错的病例 | 仍错的病例 | 投票错号 % | 加分级错号 % | 最好起点错号 % | 单次分折通过 |",
              "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |"]
    for seed, s in seeds.items():
        for kind, t in s["tables"].items():
            h = t["hard"]
            lines.append(f"| {kind} | {seed} | {names(h['fixed'])} | {names(h['broken'])} | {names(h['other'])} | {fmt(h['vote_wrong'])} | "
                         f"{fmt(h['text_wrong'])} | {fmt(h['best_wrong'])} | {sum(h['splits_passed'])} / {len(h['splits_passed'])} |")
    if len(seeds) == 2:
        for kind in set.intersection(*(set(s["tables"]) for s in seeds.values())):
            both = [all(x) for x in zip(*(s["tables"][kind]["hard"]["splits_passed"] for s in seeds.values()))]
            lines.append(f"\n{kind}：两个种子在同一套分折里同时通过 {sum(both)} / {len(both)} 次。")
    lines += ["", "## 3. 真正送入学生的软目标", "", "Δ 为正表示给正确编号的目标质量净增加，单位是百分点，不是 Dice。“去掉最大病例”不在原定条件里，但病例很少，应一起看。", "",
              "| 表 | 种子 | Δ | 给对 | 给错 | 两者都错 | 去掉最大病例 | 方向反过来的 Δ | 病例（受益 / 受损） | 受损最重 |",
              "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |"]
    for seed, s in seeds.items():
        for kind, t in s["tables"].items():
            d = t["soft"]
            worst = f"{d['worst_case'].split('_')[-1]} {d['worst_change']:+.1f}" if d["worst_case"] and d["worst_change"] < 0 else "无"
            lines.append(f"| {kind} | {seed} | {d['delta']:+.3f} | {fmt(d['to_right'], 3)} | {fmt(d['to_wrong'], 3)} | {fmt(d['both_wrong'], 3)} | "
                         f"{d['without_top']:+.3f}（{names([d['top_case']] if d['top_case'] else [])}） | {d['opposite']:+.3f} | {d['cases']}（{d['helped']} / {d['harmed']}） | {worst} |")
    lines += ["", "## 4. 是否值得做小规模配对训练", ""]
    for kind, checks in decision.items():
        lines += [f"- {kind}：" + "；".join(f"{name}：{'还没有结果' if ok is None else '是' if ok else '否'}" for name, ok in checks.items())]
    lines += ["", "两个种子共享患者，真实偏移的病例也重复出现，不能当作两份独立证据。这里通过不等于分割会变好。"]
    return lines


def run_tables(args):
    folders = [p.resolve() for p in args.table]
    if any(args.output_dir.resolve() == f or f in args.output_dir.resolve().parents for f in folders):
        raise ValueError("The audit must not write into a table folder")
    seeds = {}
    for folder in folders:
        row = audit_seed(folder)
        if str(row["seed"]) in seeds:
            raise ValueError("Two tables have the same seed")
        seeds[str(row["seed"])] = row
        for kind, digest in row["manifests"].items():
            if file_hash(folder / kind / "manifest.json") != digest or not opened(folder / kind):
                raise ValueError(f"{folder / kind} changed during the audit")
        print(f"seed {row['seed']}: audited", flush=True)
    replays = {}
    for path in args.replay:
        r = read_json(path)
        if seeds[str(r["seed"])]["manifests"].get(SOURCE[r["arm"]]) != r["grade_cache_sha256"]:
            raise ValueError(f"{path} replays another table")
        replays[str(r["seed"]), r["arm"]] = r["active_pixels"]
    decision = decide(seeds, replays)
    return {"seeds": seeds, "decision": decision}, tables_report(seeds, decision), "tables"


# ----------------------------------------------------------------- history ---

def run_history(args):
    studies = studies_by_seed(args.parser, args.study)
    rows, wrong, first = {}, {}, None
    for seed, study in studies.items():
        run = study / args.group / args.arm
        config, split = read_json(run / "config.json"), read_json(run / "split.json")
        if str(config["seed"]) != seed:
            raise ValueError(f"{run}: trained with seed {config['seed']}")
        cases = sorted(split["unlabeled_cases"])
        if first is None:
            first = cases
            findings, source, missing = case_findings(config, args, cases)
            if missing:
                raise ValueError(f"columns not found in the gradings: {missing}")
            hidden, images = grid_labels(config, cases), dict(grid_images(config, cases))
            geometry = read_json(args.geometry_manifest or config["context_geometry_manifest"])
            records = {r["case"]: r for r in geometry["records"] if r["split"] == "train"}
            spacings = {"label header": {c: hidden[c][1] for c in cases},
                        "verified image": {c: grid_spacing(records[c], config["image_size"]) for c in cases}}
            wrong = [c for c in cases if not np.allclose(*(s[c] for s in spacings.values()), rtol=.01)]
        elif cases != first:
            raise ValueError("The seeds have different unlabelled cases")
        for checkpoint in args.checkpoints:
            folder = args.labels / f"{args.group}-{args.arm}-{seed}-{checkpoint}"
            if read_json(folder / "source.json")["checkpoint"] != file_hash(run / f"{checkpoint}.pt"):
                raise ValueError(f"{folder} holds the labels of other weights")
            maps = {}
            for case in cases:
                with np.load(folder / f"{case}.npz") as saved:
                    maps[case] = saved["labels"]
            for kind, spacing in spacings.items():
                measured, truth, errors = {}, {}, {}
                for case in cases:
                    label, accepted, gt = (maps[case] % ACCEPTED).astype(np.int64), maps[case] >= ACCEPTED, hidden[case][0]
                    measured[case] = gl.measure_case(images[case], label, spacing[case])
                    truth[case] = true_start(gt, label, accepted, spacing[case])
                    errors[case] = start_errors(gt, label, accepted, spacing[case])
                starts = {c: m["start"] for c, m in measured.items()}
                measures = {c: m["measures"] for c, m in measured.items() if m["start"] is not None}
                matched = gl.cross_scores(measures, starts, findings)
                proposals = {c: gl.propose(starts[c], measured[c]["votes"], matched["scores"]["own"][:, i], np.isfinite(measures[c]).any(1),
                                           [set(findings[c])] * gl.SPLITS) for i, c in enumerate(matched["cases"])}
                rows[f"{checkpoint}/{seed}/{kind}"] = {"rules": grading_rules(matched["cases"], matched["scores"], starts, truth),
                                                       "hard": hard_starts(proposals, starts, truth, errors)}
                print(f"{checkpoint} seed {seed}, spacing from {kind}: done", flush=True)
    result = {"rows": rows, "header_spacing_wrong": wrong, "gradings": source, "seeds": list(studies)}
    return result, history_report(result, args), "history"


def history_report(result, args):
    lines = ["# 逐盘选片的历史诊断复核", "", "按计划 2.2 节重写的测量，对照计划里的原数字。原脚本 local.py 不在仓库里，因此只能比较结果，不能逐行核对。", "",
             f"标签头间距与核实的影像间距不同的病例（{len(result['header_spacing_wrong'])} 例）：{names(result['header_spacing_wrong'])}。历史结果用的是标签头。", "",
             "| 检查点 | 种子 | 间距来源 | 找回 % | 原值 | 投票错号 % | 原值 | 加分级错号 % | 原值 | 改对 / 改错 | 单次分折通过 | 原四项 |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |"]
    for key, r in result["rows"].items():
        checkpoint, seed, kind = key.split("/")
        old = EARLIER.get((checkpoint, seed), (None,) * 3)
        rules, hard = r["rules"], r["hard"]
        lines.append(f"| {checkpoint} | {seed} | {'标签头（历史口径）' if kind == 'label header' else '核实的影像'} | {fmt(rules and rules['found'], 1)} | {fmt(old[0], 1)} | "
                     f"{fmt(hard['vote_wrong'])} | {fmt(old[1])} | {fmt(hard['text_wrong'])} | {fmt(old[2])} | {len(hard['fixed'])} / {len(hard['broken'])} | "
                     f"{sum(hard['splits_passed'])} / {len(hard['splits_passed'])} | {'；'.join(say(v) for v in rules['checks'].values()) if rules else '不可判'} |")
    lines.append("")
    for checkpoint in args.checkpoints:
        for kind in ("label header", "verified image"):
            both = [all(x) for x in zip(*(result["rows"][f"{checkpoint}/{s}/{kind}"]["hard"]["splits_passed"] for s in result["seeds"]))]
            lines.append(f"- {checkpoint}，{'标签头' if kind == 'label header' else '核实的影像'}：各种子在同一套分折里同时通过 {sum(both)} / {len(both)} 次"
                         f"（原值 {EARLIER_BOTH.get(checkpoint)} / 20）。")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    tables = commands.add_parser("tables", help="judge sealed tables")
    tables.add_argument("--table", type=Path, action="append", required=True, help="one folder of build_grade_cache.py per seed")
    tables.add_argument("--replay", type=Path, action="append", default=[], help="replay.json of tools/replay_grade_level.py")
    history = commands.add_parser("history", help="repeat the per-disc diagnosis on saved last/best labels")
    history.add_argument("--study", type=study_argument, action="append", required=True, metavar="SEED=DIR")
    history.add_argument("--labels", type=Path, required=True, help="pseudo_labels folder of level_pseudo.py / level_grades.py")
    history.add_argument("--group", default="pct10")
    history.add_argument("--arm", default="JOINT-pos-TA-K0")
    history.add_argument("--checkpoints", nargs="+", choices=("last", "best"), default=["last", "best"])
    history.add_argument("--gradings")
    history.add_argument("--geometry-manifest", type=Path)
    for command in (tables, history):
        command.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.parser = parser
    result, lines, name = {"tables": run_tables, "history": run_history}[args.command](args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / f"{name}.json", json.loads(json.dumps(result, default=lambda o: o.item())))
    (args.output_dir / f"{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return result


if __name__ == "__main__":
    main()
