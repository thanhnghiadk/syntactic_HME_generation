from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import pickle
import random
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from inkml import Inkml, Segment
from syntactic_data_generation import main, make_template


class InkmlTests(unittest.TestCase):
    def test_xml_round_trip_retains_only_selected_trace_references(self):
        source = Inkml()
        source.truth = "a < b & c"
        source.UI = "example & writer"
        source.strokes = {"0": "0 0, 1 1", "1": "1 1, 2 2"}
        source.segments = {"pair": Segment("pair", "<", {"0", "1"})}

        subset = source.select(["1"])
        with TemporaryDirectory() as folder:
            destination = Path(folder) / "subset.inkml"
            subset.getInkML(destination)
            decoded = Inkml(destination)

        self.assertEqual(decoded.truth, source.truth)
        self.assertEqual(decoded.UI, source.UI)
        self.assertEqual(decoded.segments["pair"].label, "<")
        self.assertEqual(decoded.segments["pair"].strId, {"1"})
        self.assertEqual(source.segments["pair"].strId, {"0", "1"})

    def test_renumbering_does_not_clobber_a_donor_trace(self):
        ink = Inkml()
        ink.strokes = {"1": "0 0", "2": "1 1"}
        ink.segments = {"2": Segment("2", "b", {"1", "2"})}

        self.assertEqual(ink.update_sid_segid(1, 1), {"1": "2", "2": "3"})
        self.assertEqual(ink.strokes, {"2": "0 0", "3": "1 1"})
        self.assertEqual(ink.segments["2"].strId, {"2", "3"})


class GenerationTests(unittest.TestCase):
    def test_templates_match_whole_latex_tokens(self):
        node = {
            "gt": r"\sin s < x",
            "type": "Expr",
            "left": {"gt": "s", "ids": ["0"]},
            "right": {"gt": "x", "ids": ["1"]},
        }

        tokens, replacements = make_template(node, random.Random(42))
        self.assertEqual(tokens, [r"\sin", 0, "<", 1])
        self.assertEqual([replacement.tokens for replacement in replacements], [("s",), ("x",)])

    def test_cli_generates_reproducible_output_from_zip_and_directory(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            archive_path, relations_path = root / "source.zip", root / "relations.pkl"
            source_file = root / "Train_2014" / "source.inkml"
            source_file.parent.mkdir()
            ink = Inkml()
            ink.strokes = {"0": "0 0, 4 4", "1": "5 5, 9 9"}
            ink.segments = {
                "a": Segment("a", "a", {"0"}),
                "b": Segment("b", "b", {"1"}),
            }
            ink.getInkML(source_file)
            with ZipFile(archive_path, "w") as archive:
                archive.write(source_file, "Train_2014/source.inkml")
            tree = {
                "gt": "a < b",
                "type": "Expr",
                "left": {"gt": "a", "ids": ["0"]},
                "right": {"gt": "b", "ids": ["1"]},
            }
            relations_path.write_bytes(pickle.dumps({r"Train_2014\source.inkml": tree}))
            common = ["--relations", str(relations_path), "--samples-per-expression", "1", "--seed", "42"]
            archive_args = common + ["--dataset", str(archive_path), "--output", str(root / "archive")]
            directory_args = common + ["--dataset", str(root), "--output", str(root / "directory")]

            with redirect_stdout(StringIO()):
                self.assertEqual(main(archive_args), 0)
                self.assertEqual(main(directory_args), 0)
            files = {path.name: path.read_bytes() for path in (root / "archive").iterdir()}
            self.assertEqual(files, {path.name: path.read_bytes() for path in (root / "directory").iterdir()})
            self.assertEqual(set(files), {"0_0.inkml", "dset_caption.txt"})
            label = Inkml(root / "archive" / "0_0.inkml").truth
            self.assertIn(" < ", label)
            self.assertEqual(files["dset_caption.txt"].decode("utf-8"), f"0_0.inkml\t{label}\n")

            with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as failure:
                main(archive_args)
            self.assertEqual(failure.exception.code, 1)
            self.assertIn("Output directory already exists", errors.getvalue())
            self.assertEqual((root / "archive" / "dset_caption.txt").read_bytes(), files["dset_caption.txt"])


if __name__ == "__main__":
    unittest.main()
