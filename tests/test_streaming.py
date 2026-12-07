import tempfile
import unittest
from pathlib import Path

import pandas as pd

from digalpha.data import panel_fingerprint, read_panel_csv, synthetic_panel
from digalpha.performance import panel_to_long


class StreamingInputTests(unittest.TestCase):
    def test_filtered_chunked_read_matches_the_in_memory_slice(self):
        panel = synthetic_panel(400, 20)
        start, end = panel.close.index[150], panel.close.index[220]
        symbols = list(panel.close.columns[:10])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.csv"
            panel_to_long(panel).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "input limit"):
                read_panel_csv(path, "fixture", max_bytes=1000)
            loaded = read_panel_csv(path, "fixture", max_bytes=1000, start=start, end=end, symbols=symbols, chunksize=100)
            pd.testing.assert_frame_equal(loaded.close, panel.close.loc[start:end, symbols],
                                          check_freq=False, check_names=False)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_identifier_na_is_preserved_as_a_symbol(self):
        panel = synthetic_panel(320, 10)
        frame = panel_to_long(panel)
        frame["symbol"] = frame.symbol.replace({"SIM000": "NA"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.csv"
            frame.to_csv(path, index=False)
            loaded = read_panel_csv(path, "fixture")
            self.assertIn("NA", loaded.close.columns)

    def test_unused_columns_do_not_change_parsed_content_fingerprint(self):
        panel = synthetic_panel(320, 10)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.csv"
            frame = panel_to_long(panel)
            frame.to_csv(path, index=False)
            one = read_panel_csv(path, "fixture")
            frame["unrelated_text"] = "unneeded vendor metadata"
            frame.to_csv(path, index=False)
            two = read_panel_csv(path, "fixture")
            self.assertEqual(panel_fingerprint(one), panel_fingerprint(two))
            two.close.iloc[-1, 0] += 1
            self.assertNotEqual(panel_fingerprint(one), panel_fingerprint(two))

    def test_empty_selection_and_inverted_dates_are_explicit_errors(self):
        panel = synthetic_panel(320, 10)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.csv"
            panel_to_long(panel).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "No rows"):
                read_panel_csv(path, "fixture", symbols=["DOES_NOT_EXIST"], chunksize=100)
            with self.assertRaisesRegex(ValueError, "start date"):
                read_panel_csv(path, "fixture", start="2024-01-01", end="2020-01-01")


if __name__ == "__main__":
    unittest.main()
