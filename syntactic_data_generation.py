"""Generate training InkML from existing CROHME parse trees."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import math
from operator import attrgetter
from pathlib import Path, PurePosixPath
import pickle
import random
from tempfile import TemporaryDirectory
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile

from config import CONFIG
from inkml import Inkml


REPO_ROOT = Path(__file__).resolve().parent
TRAIN_SPLIT = "Train_2014"
CAPTION_FILE = "dset_caption.txt"
WIDTH_TOLERANCE = 100
MIN_RATIO, MAX_RATIO = 0.8, 1.25
PADDING = 10
BY_WIDTH = attrgetter("width")

EXPRESSION_TYPES = {
    "Expr", "SupExp", "LoopList", "SubExp", "UnaryExp", "ParExp", "FracExp",
    "LoopFactor", "InsExp", "SetExp", "Float", "FuncExp", "LimExp", "SumExp",
    "SetExpFull", "FactorialExp", "NumLoop",
}
SYMBOL_TYPES = {
    symbol: f"SAME{index}" if group == "SAME" else group
    for group, symbols in CONFIG.items()
    for index, symbol in enumerate(symbols)
}


class RelationUnpickler(pickle.Unpickler):
    """Read the shipped tree format, which uses only built-in containers."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Unexpected object in relation data: {module}.{name}")


@dataclass(frozen=True)
class Component:
    ids: tuple[str, ...]
    tokens: tuple[str, ...]
    kind: str


@dataclass(frozen=True)
class Candidate:
    source: PurePosixPath
    component: Component
    width: int
    height: int


def children(node):
    for side in ("left", "right"):
        if side in node:
            yield node[side]


def walk(node):
    yield node
    for child in children(node):
        yield from walk(child)


def stroke_ids(node):
    if "ids" in node:
        return tuple(node["ids"])
    return tuple(stroke_id for child in children(node) for stroke_id in stroke_ids(child))


def get_component(node):
    tokens = tuple(node["gt"].split())
    if not tokens or "^" in node["gt"] or "_" in node["gt"]:
        return None
    if node.get("type") not in EXPRESSION_TYPES and ("type" in node or "ids" not in node):
        return None
    kind = SYMBOL_TYPES.get(tokens[0]) if len(tokens) == 1 else "EXPR"
    ids = stroke_ids(node)
    if ids and kind and kind != "NOT_CHANGE":
        return Component(ids, tokens, kind)
    return None


def make_template(node, rng):
    """Mark unique token spans with indices so replacements cannot overlap text."""
    tokens = node["gt"].split()
    replacements = []
    replaced_ids = set()
    for child in children(node):
        component = get_component(child)
        if component is not None:
            options = [component]
            quota = 1
        else:
            options = [part for descendant in walk(child) if (part := get_component(descendant))]
            rng.shuffle(options)
            nonoverlapping = []
            used_ids = set()
            for option in options:
                if used_ids.isdisjoint(option.ids):
                    nonoverlapping.append(option)
                    used_ids.update(option.ids)
            options = nonoverlapping
            quota = math.ceil(len(options) / 4)

        for option in options:
            if not replaced_ids.isdisjoint(option.ids):
                continue
            size = len(option.tokens)
            matches = [
                start for start in range(len(tokens) - size + 1)
                if tuple(tokens[start:start + size]) == option.tokens
            ]
            if len(matches) != 1:
                continue
            start = matches[0]
            tokens[start:start + size] = [len(replacements)]
            replacements.append(option)
            replaced_ids.update(option.ids)
            quota -= 1
            if quota == 0:
                break
    return tokens, replacements


def load_training_trees(relation_file, limit):
    with relation_file.open("rb") as stream:
        trees = RelationUnpickler(stream).load()
    if not isinstance(trees, dict):
        raise ValueError(f"Expected a mapping of filenames to parse trees in {relation_file}")
    training = {}
    for filename, tree in trees.items():
        path = PurePosixPath(filename.replace("\\", "/"))
        if not path.parts or path.parts[0] != TRAIN_SPLIT:
            continue
        if ".." in path.parts or path.suffix.lower() != ".inkml":
            raise ValueError(f"Invalid training file in relation data: {filename}")
        training[path] = tree
        if len(training) == limit:
            break
    if not training:
        raise ValueError(f"No {TRAIN_SPLIT} InkML files found in {relation_file}")
    return training


@contextmanager
def open_dataset(dataset):
    """Yield a bounded cache for the extracted corpus or the original ZIP."""
    if dataset.is_dir():
        @lru_cache(maxsize=256)
        def load(source):
            return Inkml(dataset.joinpath(*source.parts))

        yield load
    else:
        with ZipFile(dataset) as archive:
            @lru_cache(maxsize=256)
            def load(source):
                try:
                    with archive.open(source.as_posix()) as stream:
                        return Inkml(stream)
                except KeyError as error:
                    raise FileNotFoundError(f"{source} is missing from {dataset}") from error

            yield load


def build_candidate_pool(trees, load):
    pool = defaultdict(list)
    for source, tree in trees.items():
        ink = load(source)
        for node in walk(tree):
            component = get_component(node)
            if component is None:
                continue
            _, _, width, height = ink.get_bound_box(component.ids)
            if width > 0 and height > 0:
                pool[component.kind, len(component.tokens)].append(
                    Candidate(source, component, width, height)
                )
    for candidates in pool.values():
        candidates.sort(key=BY_WIDTH)
    return pool


def choose_candidate(pool, target, width, height, rng):
    if width <= 0 or height <= 0:
        return None
    ratio = width / height
    group = pool.get((target.kind, len(target.tokens)), ())
    first = bisect_left(group, width - WIDTH_TOLERANCE, key=BY_WIDTH)
    last = bisect_right(group, width + WIDTH_TOLERANCE, key=BY_WIDTH)
    candidates = [
        candidate for candidate in group[first:last]
        if MIN_RATIO <= ratio / (candidate.width / candidate.height) <= MAX_RATIO
    ]
    return rng.choice(candidates) if candidates else None


def generate_sample(source, ids, tokens, replacements, groups, load, pool, rng):
    ink = load(source).select(ids)
    chosen_tokens = []
    replaced_ids = set()
    new_groups = {}

    for target in replacements:
        left, top, width, height = ink.get_bound_box(target.ids)
        candidate = choose_candidate(pool, target, width, height, rng)
        if candidate is None:
            return None

        donor = load(candidate.source).select(candidate.component.ids)
        donor_ids = candidate.component.ids
        scale = math.sqrt((width / candidate.width) * (height / candidate.height))
        donor.transformation(donor_ids, scale_factor=scale)
        donor_left, donor_top, _, _ = donor.get_bound_box(donor_ids)
        donor.transformation(donor_ids, tx_factor=left - donor_left, ty_factor=top - donor_top)

        last_trace, last_segment = ink.get_sid_segid()
        id_map = donor.update_sid_segid(last_trace + 100, last_segment)
        new_groups[target.ids[0]] = tuple(id_map.values())
        replaced_ids.update(target.ids)
        chosen_tokens.append(" ".join(candidate.component.tokens))
        ink.swap_ink_object(target.ids, donor, new_gt=ink.truth)

    ink.truth = " ".join(chosen_tokens[token] if isinstance(token, int) else token for token in tokens)
    existing_ids = set(ink.strokes)
    for group in groups:
        moved_ids = tuple(
            trace for old_id in group
            for trace in (new_groups.get(old_id, ()) if old_id in replaced_ids else (old_id,))
        )
        if moved_ids and existing_ids.issuperset(moved_ids):
            count = len(moved_ids)
            ink.transformation(
                moved_ids,
                angle_factor=rng.uniform(-20 / count, 20 / count),
                scale_factor=1 + rng.uniform(-0.2 / count, 0.2 / count),
                tx_factor=rng.uniform(-5, 5),
            )

    count = 2 * len(ids)
    ink.transformation(
        existing_ids,
        angle_factor=rng.uniform(-10 / count, 10 / count),
        scale_factor=1 + rng.uniform(-0.1 / count, 0.1 / count),
    )
    ink.re_arrange_stroke_value(existing_ids, padd=PADDING)
    return ink


def generate_dataset(output, trees, load, samples_per_expression, rng):
    pool = build_candidate_pool(trees, load)
    generated = skipped = template_index = 0
    with (output / CAPTION_FILE).open("w", encoding="utf-8", newline="\n") as captions:
        for source, tree in trees.items():
            groups = [stroke_ids(node) for child in children(tree) for node in walk(child)
                      if node["gt"] != "-"]
            for node in walk(tree):
                if node.get("type") not in EXPRESSION_TYPES:
                    continue
                ids = stroke_ids(node)
                if not ids:
                    continue
                tokens, replacements = make_template(node, rng)
                for sample_index in range(samples_per_expression):
                    ink = generate_sample(source, ids, tokens, replacements, groups, load, pool, rng)
                    if ink is None:
                        skipped += 1
                        continue
                    filename = f"{template_index}_{sample_index}.inkml"
                    ink.getInkML(output / filename)
                    captions.write(f"{filename}\t{ink.truth}\n")
                    generated += 1
                template_index += 1
    if not generated:
        raise ValueError("No samples were generated. Try a larger training subset.")
    return generated, skipped


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "Train_2014.zip",
                        help="CROHME ZIP or directory containing Train_2014 (default: bundled ZIP)")
    parser.add_argument("--relations", type=Path, default=REPO_ROOT / "relation_data.pkl",
                        help="precomputed parse-tree pickle (default: bundled relations)")
    parser.add_argument("--output", type=Path, default=Path("semantic_dataset"),
                        help="new output directory (default: ./semantic_dataset)")
    parser.add_argument("--samples-per-expression", type=positive_int, default=5,
                        help="attempts per expression or subexpression (default: 5)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument("--limit", type=positive_int,
                        help="use at most this many source InkML files for a quick check")
    args = parser.parse_args(argv)

    try:
        if args.output.exists():
            raise FileExistsError(f"Output directory already exists: {args.output}")
        trees = load_training_trees(args.relations, args.limit)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        print(f"Generating samples from {len(trees):,} training files (seed {args.seed})", flush=True)
        with TemporaryDirectory(prefix=".hme-", dir=args.output.parent) as staging:
            output = Path(staging) / "dataset"
            output.mkdir()
            with open_dataset(args.dataset) as load:
                generated, skipped = generate_dataset(
                    output, trees, load, args.samples_per_expression, random.Random(args.seed)
                )
            if args.output.exists():
                raise FileExistsError(f"Output directory already exists: {args.output}")
            output.rename(args.output)
    except (OSError, ValueError, BadZipFile, EOFError, pickle.UnpicklingError, ParseError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"Wrote {generated:,} samples to {args.output} (skipped {skipped:,} attempts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
