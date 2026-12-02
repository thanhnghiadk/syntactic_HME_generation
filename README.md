# Syntactic data generation for handwritten mathematical expressions

Generate synthetic InkML training examples by exchanging compatible symbols and subexpressions in CROHME 2014 parse trees. The generator applies local and global geometric distortions and writes a LaTeX label for each result. The method is described in the [Pattern Recognition Letters paper](https://doi.org/10.1016/j.patrec.2021.12.002).

## Quick start

With Python 3.10 or later, run the following commands from the repository directory. The first run uses the bundled archive directly.

```sh
python -m pip install -r requirements.txt
python syntactic_data_generation.py --seed 42 --limit 10 --output hme-smoke
```

For a full training run, omit `--limit`.

```sh
python syntactic_data_generation.py --seed 42 --output semantic_dataset
```

`--samples-per-expression` sets the number of generation attempts per eligible expression or subexpression (default: 5). The generator skips attempts when a compatible replacement is unavailable and reports the number skipped. `--limit` restricts both the inputs and the replacement pool. With the same input files, settings, Python, and NumPy versions, the same seed reproduces the output.

## Inputs and outputs

- `Train_2014.zip` contains the source InkML. To use an extracted copy, pass `--dataset PATH` with the parent directory of `Train_2014/`.
- `relation_data.pkl` contains precomputed parse trees. The generator uses only the `Train_2014` entries. `grammar/` contains the grammar resources used for decomposition. The parser used to build the trees is outside the scope of this release.
- The output contains generated `*.inkml` files and `dset_caption.txt`, a UTF-8, tab-separated list with one `filename<TAB>LaTeX` entry per sample.
- Choose a new output directory for each run. See `python syntactic_data_generation.py --help` for all options.

## Tests

```sh
python -m unittest discover -s tests
```

## Citation

```bibtex
@article{TRUONG202283,
  author  = {Thanh-Nghia Truong and Cuong Tuan Nguyen and Masaki Nakagawa},
  title   = {Syntactic data generation for handwritten mathematical expression recognition},
  journal = {Pattern Recognition Letters},
  volume  = {153},
  pages   = {83--91},
  year    = {2022},
  doi     = {10.1016/j.patrec.2021.12.002}
}
```

## License

This repository's code is distributed under the [GNU AGPL v3](LICENSE).
