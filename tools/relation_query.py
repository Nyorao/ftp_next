"""6000-step test: do bidirectional disc/vertebra relation queries, and their text, help the edge refiner?

One command does everything and can be restarted (finished parts are skipped). About 9 minutes of GPU
per training run at the speed of edge-k0; 6 arms x 3 studies = 18 runs, plus evaluation:
    python tools/relation_query.py --study 42=<study42> --study 43=<study43> --study 44=<study44> \
        --budget 10 --arm JOINT-pos-TA-K0 --checkpoint best --geometry-manifest "$GEO" \
        --device cuda:0 --output-dir outputs/relation_query_k0
To use several GPUs, start it once per study with its own --study, --device and --output-dir, then once
more with all three studies for the common report.

Model. tools/edge_refiner.py unchanged (native image, 0.5 mm grid, +-2 mm band, levels from the arm,
frozen arm, labelled training cases only, 6000 steps) except that its correction is multiplied by a
gate 2 * sigmoid(...) per pixel: the edge refiner says how much to change, the gate where. For the two
interfaces "vertebra above / disc below" and "disc above / vertebra below" the gate gets
    support * [ <disc side, q_disc> + <vertebra side, q_vertebra>
                - <disc side, q_vertebra> - <vertebra side, q_disc> ]
"disc side" is the mean feature of the pixels the arm calls disc in a 2.5 mm wide, 6 mm tall window
on the side where the disc must lie, "vertebra side" the same for the vertebra on the other side. All
products are cosines. support is 1 only if both structures are present in their windows. "Above" is
anatomical (towards the head) and follows the vertical flips of the training patches.

Arms (all trained here, same data stream; the U-Net starts from the same weights):
  plain       the edge refiner as it is
  gate        + a gate that sees only the pixel's own features: no relation
  learned     + the relation term with four free query vectors
  one_side    the text queries, disc side only: one direction instead of two
  text        + the relation term, queries = four true sentences (frozen BiomedCLIP)
  mismatched  the same four sentences, paired so that the two sides describe no common interface
The text queries pass through a trained projection that starts from isotropic random weights, so the
sentences enter only through their similarities to each other. Randomly rotated sentences would
therefore be the same model with another random start; that control is left out for this reason.

The refiner never sees a network output, and the three studies share the same 17 labelled cases, so
one refiner seed would give three copies of one refiner. The n-th study therefore uses refiner seed
n - 1 for all arms (42 -> 0, 43 -> 1, 44 -> 2, whatever the order on the command line).

CRITERIA and decide() were written on 2026-12-30 before any result; do not edit them after seeing one.
Context: check 3 (edit_selector.py) had already failed: relation features added 0.08 points to a
selector where 0.3 were required. The user asked for this test nevertheless.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import edge_refiner as er  # noqa: E402

CRITERIA = {"dice_gain_min": 0.3, "hd95_increase_max": 0.05}
STEPS = 6000
REFINER_SEEDS = {42: 0, 43: 1, 44: 2}
ARMS = ("plain", "gate", "learned", "one_side", "text", "mismatched")
NAMES = {"plain": "边缘细化", "gate": "+ 门控，不看关系", "learned": "+ 双向关系，可学习查询",
         "one_side": "+ 单向关系，文本查询", "text": "+ 双向关系，文本查询", "mismatched": "+ 双向关系，句子配错"}
# Slots 0/1: disc side and vertebra side of "vertebra above, disc below"; slots 2/3: of "disc above, vertebra below".
SENTENCES = ("The intervertebral disc lies directly below the vertebral body above it.",
             "The vertebral body lies directly above the intervertebral disc below it.",
             "The intervertebral disc lies directly above the vertebral body below it.",
             "The vertebral body lies directly below the intervertebral disc above it.")
MISMATCH = (0, 2, 1, 3)     # each interface then holds two sentences about the same structure
WINDOW_MM = (6.0, 2.5)      # height on one side of the pixel, full width
SUPPORT_MM = 2.0            # column height of a structure in the window that counts as present
VERTEBRA, DISC = 1, 3


# ----------------------------------------------------------------- network ---

def unit_bank(vectors):
    """Centred unit rows: sentence vectors share most of their direction; only the differences can tell them apart."""
    vectors = F.normalize(vectors.float(), dim=1)
    centred = vectors - vectors.mean(0)
    if (centred.norm(dim=1) < 1e-4).any():
        raise ValueError("Two query sentences have the same vector")
    return F.normalize(centred, dim=1)


def query_payload(kind, sentences, seed):
    """What EdgeRefiner needs to become ``kind`` (None for plain); stored in the checkpoint."""
    if kind == "plain":
        return None
    bank = unit_bank(sentences)
    if kind == "learned":
        bank = unit_bank(torch.randn(bank.shape, generator=torch.Generator().manual_seed(1000 + seed)))
    elif kind == "mismatched":
        bank = bank[list(MISMATCH)]
    return {"kind": kind, "bank": bank, "window_mm": list(WINDOW_MM), "support_mm": SUPPORT_MM}


def one_sided_mean(x, height, width, down):
    """Mean over the pixel's row and the ``height`` rows after it (down) or before it, ``width`` columns."""
    side = width // 2
    padded = F.pad(x, (side, side, 0, height) if down else (side, side, height, 0))
    return F.avg_pool2d(padded, (height + 1, width), stride=1)


class QueryRefiner(er.EdgeRefiner):
    """EdgeRefiner whose correction is scaled per pixel by a gate that may read the two relation scores."""

    def __init__(self, image_channels, width, query, grid_mm=er.SETTINGS["grid_mm"], dim=32):
        super().__init__(image_channels, width)      # first, so all arms start from the same U-Net
        self.kind = query["kind"]
        height, across = query["window_mm"]
        self.window = (round(height / grid_mm), 2 * round((across / grid_mm - 1) / 2) + 1)
        self.support_rows = query["support_mm"] / grid_mm
        self.gate = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        if self.kind == "gate":
            return
        bank = query["bank"].clone()
        if self.kind == "learned":
            self.bank = nn.Parameter(bank)
        else:
            self.register_buffer("bank", bank)
        self.project = nn.Linear(bank.shape[1], dim, bias=False)
        self.embed = nn.Conv2d(width, dim, 1)
        self.weight = nn.Parameter(torch.ones(2))

    def side(self, x, mask, down):
        """Unit mean feature of ``mask`` on one side of every pixel, and whether the structure is there (0..1)."""
        height, width = self.window
        mass = one_sided_mean(mask, height, width, down)
        feature = F.normalize(one_sided_mean(x * mask, height, width, down), dim=1, eps=1e-6)
        return feature, (mass[:, 0] * (height + 1) / self.support_rows).clamp(max=1)

    def scores(self, x, coarse, cranial):
        """[B, 2, H, W]: vertebra above / disc below, disc above / vertebra below."""
        x, queries = self.embed(x), F.normalize(self.project(self.bank), dim=1)
        head_is_down = (cranial > 0).view(-1, 1, 1, 1)
        found = {}
        for tissue in (VERTEBRA, DISC):
            mask = coarse[:, tissue:tissue + 1]
            up, down = self.side(x, mask, False), self.side(x, mask, True)
            found[tissue] = tuple((torch.where(head_is_down, a, b), torch.where(head_is_down[:, 0], c, d))
                                  for (a, c), (b, d) in ((down, up), (up, down)))   # (above, below) in anatomy
        out = []
        for interface, (disc_at, vertebra_at) in enumerate(((1, 0), (0, 1))):
            disc, disc_there = found[DISC][disc_at]
            vertebra, vertebra_there = found[VERTEBRA][vertebra_at]
            contrast = queries[2 * interface] - queries[2 * interface + 1]
            score, support = torch.einsum("bchw,c->bhw", disc, contrast), disc_there
            if self.kind != "one_side":
                score = score - torch.einsum("bchw,c->bhw", vertebra, contrast)
                support = support * vertebra_there
            out.append(score * support)
        return torch.stack(out, 1)

    def forward(self, images, coarse, cranial=None):
        x = self.features(images, coarse)
        gate = self.gate(x)
        if self.kind != "gate":
            gate = gate + (self.weight[:, None, None] * self.scores(x, coarse, cranial)).sum(1, keepdim=True)
        return 2 * torch.sigmoid(gate) * self.head(x)


# ----------------------------------------------------------------- running ---

def sentence_vectors(args):
    """Frozen BiomedCLIP vectors of SENTENCES, encoded once offline into <output-dir>/sentences.pt."""
    path = args.output_dir / "sentences.pt"
    if path.is_file():
        stored = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(stored["sentences"]) != SENTENCES:
            raise ValueError(f"{path} holds other sentences; use a new --output-dir")
        return stored["vectors"]
    from tools.disc_prompts import encode_sentences
    vectors, info = encode_sentences(args.hub, SENTENCES)
    if info["truncated"]:
        raise ValueError("A query sentence was truncated")
    torch.save({"sentences": list(SENTENCES), "vectors": vectors, "info": info}, path)
    return vectors


def refiner_name(kind):
    return f"rq-{kind}"


def current(path, kind, seed, steps, wanted):
    """True if the checkpoint at ``path`` is this arm, finished; an unrelated file there is an error."""
    if not path.is_file():
        return False
    stored = torch.load(path, map_location="cpu", weights_only=True)
    query = stored.get("query")
    same = ((query is None) == (kind == "plain") and stored["seed"] == seed and stored["steps"] == steps
            and (query is None or (query["kind"] == kind and torch.allclose(query["bank"], wanted["bank"], atol=1e-5))))
    if not same:
        raise ValueError(f"{path} was trained with other settings; move it away before rerunning")
    return True


def run_study(seed, study, args, vectors):
    shared = ["--study", str(study), "--budget", str(args.budget), "--arm", args.arm, "--device", args.device,
              "--geometry-manifest", str(args.geometry_manifest)]
    parser = er.build_parser()
    for kind in ARMS:
        name, refiner_seed = refiner_name(kind), REFINER_SEEDS[seed]
        query = query_payload(kind, vectors, refiner_seed)
        path = study / f"pct{args.budget}" / "refiners" / name / "refiner.pt"
        if current(path, kind, refiner_seed, args.steps, query):
            print(f"seed {seed} {kind}: refiner exists", flush=True)
            continue
        print(f"seed {seed} {kind}: training {args.steps} steps", flush=True)
        options = parser.parse_args(["train", *shared, "--name", name, "--steps", str(args.steps),
                                     "--seed", str(refiner_seed), "--workers", str(args.workers)])
        options.query = query
        er.train(options)
    missing = [kind for kind in ARMS if not scored(seed, study, args, kind)]
    if missing:
        er.evaluate(parser.parse_args(["evaluate", *shared, "--checkpoint", args.checkpoint, "--refiners",
                                       *[refiner_name(k) for k in missing], "--report-suffix", "_relation_query"]))


def result_path(study, args, kind=None):
    from levelkey.cli.score import evaluation_directory
    folder = evaluation_directory(study, args.checkpoint, "offset_linear", "teacher1") / f"pct{args.budget}"
    return folder / (args.arm if kind is None else f"{args.arm}+{refiner_name(kind)}-cc") / "results.json"


def scored(seed, study, args, kind):
    """The arm's results.json if it belongs to the present refiner and arm checkpoints, else None."""
    from levelkey.utils import file_hash
    path, pct = result_path(study, args, kind), study / f"pct{args.budget}"
    if not path.is_file():
        return None
    result = json.loads(path.read_text())
    fresh = (result.get("refiner_sha256") == file_hash(pct / "refiners" / refiner_name(kind) / "refiner.pt")
             and result["checkpoint_sha256"] == file_hash(pct / args.arm / f"{args.checkpoint}.pt"))
    return result if fresh else None


def case_values(result):
    """{case: main Dice, mean HD95 of detected structures, Dice per tissue with levels merged}, in points / mm."""
    out = {}
    for case in result["cases"]:
        far = [row["hd95_mm"] for row in case["classes"] if row["class_id"] and row["hd95_mm"] is not None]
        out[case["case"]] = {"dice": er.case_dice(np.array(case["confusion"])),
                             "hd95": float(np.mean(far)) if far else np.nan,
                             **{t: np.nan if v is None else 100 * v for t, v in case["tissue_dice"].items()}}
    return out


# ------------------------------------------------------------------ report ---

STEPS_SHOWN = (("text", "plain", "整个模块：文本双向 − 边缘细化"), ("gate", "plain", "门控本身：门控 − 边缘细化"),
               ("learned", "gate", "关系：可学习双向 − 门控"), ("text", "one_side", "双向：文本双向 − 文本单向"),
               ("text", "learned", "文本：文本 − 可学习查询"), ("text", "mismatched", "文本：文本 − 句子配错"))
VERDICTS = {
    "go": "通过：模块提高了边缘细化，并且文本胜过可学习查询和配错的句子。可以进入接回半监督主网络的设计。",
    "no_text": "模块有用，但收益不能归因于文本。只能写“双向关系查询”，文本放进消融。",
    "stop": "不通过：加入双向关系文本查询后，边缘细化没有达到预设的提高。停止这个模块。"}


def decide(module, hd95_change, against_learned, against_mismatched):
    """module: row of text - plain; the last two: rows of text - learned and text - mismatched."""
    if not (module["mean"] >= CRITERIA["dice_gain_min"] and module["ci"][0] > 0 and min(module["by_seed"]) > 0
            and hd95_change <= CRITERIA["hd95_increase_max"]):
        return "stop"
    return "go" if against_learned["ci"][0] > 0 and against_mismatched["ci"][0] > 0 else "no_text"


def summarise(results):
    """results: {seed: {"base" or arm: case_values}}."""
    from levelkey.evaluation.scoring import bootstrap
    seeds, cases = list(results), list(results[next(iter(results))]["base"])
    if any(list(rows) != cases for by_arm in results.values() for rows in by_arm.values()):
        raise ValueError("Scored cases differ between arms or studies")
    table = {arm: {key: np.array([[results[s][arm][c][key] for c in cases] for s in seeds])
                   for key in ("dice", "hd95", "vertebra", "canal", "disc")} for arm in ("base", *ARMS)}

    def compare(first, second):
        diff = table[first]["dice"] - table[second]["dice"]
        mean = diff.mean(0)
        return {"mean": float(diff.mean()), "by_seed": diff.mean(1).tolist(), "ci": list(bootstrap(mean)),
                "better": int((mean > 0).sum()), "worse": int((mean < 0).sum())}
    steps = {f"{a} - {b}": compare(a, b) for a, b, _ in STEPS_SHOWN}
    hd95_change = float(np.nanmean(table["text"]["hd95"] - table["plain"]["hd95"]))
    return {"seeds": seeds, "cases": cases, "steps": steps, "hd95_change": hd95_change,
            "plain - base": compare("plain", "base"),
            "arms": {arm: {key: np.nanmean(v, 1).tolist() for key, v in rows.items()} for arm, rows in table.items()},
            "per_case": {arm: rows["dice"].mean(0).tolist() for arm, rows in table.items()},
            "decision": decide(steps["text - plain"], hd95_change, steps["text - learned"], steps["text - mismatched"])}


def report(s, args, vectors):
    def signed(row):
        return f"{row['mean']:+.2f} [{row['ci'][0]:+.2f}, {row['ci'][1]:+.2f}]"
    head, width = " | ".join(f"seed {x}" for x in s["seeds"]), len(s["seeds"])
    complete = sorted(s["seeds"]) == sorted(REFINER_SEEDS)
    lines = [f"# {args.steps} 步小测试：双向关系文本查询加边缘细化（{args.arm}，{args.checkpoint}.pt，"
             f"{len(s['cases'])} 例验证病例）", "",
             "主网络冻结，只训练边缘细化网络。单位为主 Dice 点，区间按病例重抽样，先对种子取平均。", "", "## 结论", "",
             "- " + (VERDICTS[s["decision"]] if complete else "种子不全，不作判定。三个种子都跑完后用同一条命令生成总报告。"),
             "", "## 各组", "",
             f"| 组 | {head} | 平均 Dice | HD95（mm） | 椎骨 | 椎管 | 椎间盘 |", "|---|" + "---:|" * (width + 5)]
    for arm, name in {"base": "不细化", **NAMES}.items():
        row = s["arms"][arm]
        lines.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in row["dice"]) + f" | {np.mean(row['dice']):.2f} | "
                     + " | ".join(f"{np.mean(row[k]):.2f}" for k in ("hd95", "vertebra", "canal", "disc")) + " |")
    lines += ["", "后三列合并了节段编号，按病例平均。", "", "## 逐项比较", "",
              f"| 比较 | {head} | 平均 [95% 区间] | 变好/变差病例 |", "|---|" + "---:|" * (width + 2)]
    for first, second, name in STEPS_SHOWN:
        row = s["steps"][f"{first} - {second}"]
        lines.append(f"| {name} | " + " | ".join(f"{v:+.2f}" for v in row["by_seed"])
                     + f" | {signed(row)} | {row['better']}/{row['worse']} |")
    lines += ["", f"参考：边缘细化 − 不细化为 {signed(s['plain - base'])}。HD95 变化（文本双向 − 边缘细化）："
              f"{s['hd95_change']:+.2f} mm。", "",
              f"预设标准：文本双向 − 边缘细化 ≥ {CRITERIA['dice_gain_min']:g} 点，区间下界 > 0，每个种子都 > 0，HD95 增加不超过 "
              f"{CRITERIA['hd95_increase_max']:g} mm。要写“文本有用”，文本还必须胜过可学习查询和配错的句子，两个区间下界都 > 0。", "",
              "## 每例（种子平均 Dice）", "", "| 病例 | 不细化 | " + " | ".join(NAMES.values()) + " |",
              "|---|" + "---:|" * (len(ARMS) + 1)]
    for i, case in enumerate(s["cases"]):
        lines.append(f"| {case} | " + " | ".join(f"{s['per_case'][a][i]:.2f}" for a in ("base", *ARMS)) + " |")
    cosine = F.normalize(vectors, dim=1) @ F.normalize(vectors, dim=1).T
    pairs = [f"{cosine[i, j]:.3f}" for i in range(len(SENTENCES)) for j in range(i + 1, len(SENTENCES))]
    lines += ["", "## 读数限制", "",
              f"- 四句话两两之间的余弦相似度为 {'、'.join(pairs)}。文本只通过这些相似度起作用，越接近 1，四句话越难区分。",
              "- 区间只反映病例差异。每组每个种子只训练一次，约 0.1 点以内的差别可能来自训练随机性。",
              "- 三个种子的标注病例相同，所以各用了不同的细化网络种子。",
              "- 只用标注病例训练，没有测半监督部分。",
              "- 这批验证病例已多次用于选择，best.pt 也由它们选出。"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    from tools.interface_ledger import study_argument
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=study_argument, action="append", required=True, metavar="SEED=DIRECTORY")
    parser.add_argument("--budget", type=int, choices=(10, 20), required=True)
    parser.add_argument("--arm", default="JOINT-pos-TA-K0")
    parser.add_argument("--checkpoint", choices=("last", "best"), required=True)
    parser.add_argument("--geometry-manifest", type=Path, default=ROOT / "data/spider_image_geometry_manifest.json")
    parser.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub", help="local BiomedCLIP files")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    studies = {int(seed): Path(study).resolve() for seed, study in args.study}
    if len(studies) != len(args.study) or len(set(studies.values())) != len(studies) or set(studies) - set(REFINER_SEEDS):
        parser.error(f"give each of the seeds {sorted(REFINER_SEEDS)} at most once, with its own directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vectors = sentence_vectors(args)
    unscored = [str(result_path(study, args)) for study in studies.values() if not result_path(study, args).is_file()]
    if unscored:
        raise FileNotFoundError(f"Score the unrefined arm first (scripts/score.py): {unscored}")
    results = {}
    for seed, study in sorted(studies.items()):
        run_study(seed, study, args, vectors)
        results[seed] = {"base": case_values(json.loads(result_path(study, args).read_text())),
                         **{kind: case_values(scored(seed, study, args, kind)) for kind in ARMS}}
    summary = summarise(results)
    text = report(summary, args, vectors)
    (args.output_dir / "report.md").write_text(text)
    (args.output_dir / "relation_query.json").write_text(json.dumps(
        {"criteria": CRITERIA, "steps": args.steps, "refiner_seeds": REFINER_SEEDS, "summary": summary}))
    print(text)
    print(f"Files: {args.output_dir}")


if __name__ == "__main__":
    main()
