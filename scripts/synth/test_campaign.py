"""Offline checks only. No CVW checkout, PDK, or synthesis tools required."""

from pathlib import Path
import re
import unittest

from campaign import check_area, check_log, header


COMMON = ("ICACHE_SUPPORTED", "DCACHE_SUPPORTED", "USE_SRAM",
          "XQMAC8_SUPPORTED", "LDPI_SUPPORTED", "XACC_SUPPORTED")
TEMPLATE = "".join(f"localparam logic {name} = 0;\n" for name in COMMON)
DUAL = "localparam logic DUAL_ISSUE_SUPPORTED = 0;\n"
STREAM = "localparam logic DSTREAM_SUPPORTED = 0;\nlocalparam int DSTREAM_STREAMS = 1;\n"


class Campaign(unittest.TestCase):
    def test_headers(self):
        for variant in ("base", "x7", "x9", "x10"):
            template = TEMPLATE + (STREAM if variant == "x9" else DUAL)
            text = header(template, variant)
            pairs = re.findall(r"localparam \w+ (\w+) = (\d+);", text)
            flags = dict(pairs)
            self.assertEqual(len(flags), len(pairs))
            for name in COMMON[:3]:
                self.assertEqual(flags[name], "1")
            for name in COMMON[3:]:
                self.assertEqual(flags[name], "0" if variant == "base" else "1")
            if variant == "x9":
                self.assertEqual(flags["DSTREAM_STREAMS"], "8")
                self.assertEqual(flags["DSTREAM_SUPPORTED"], "1")
                self.assertNotIn("DUAL_ISSUE_SUPPORTED", flags)
            else:
                self.assertEqual(flags["DUAL_ISSUE_SUPPORTED"], "1" if variant == "x10" else "0")
                self.assertEqual(flags.get("DSTREAM_SUPPORTED", "0"), "0")

    def test_reject_mixed_or_duplicate_parameters(self):
        for template in (TEMPLATE + DUAL, TEMPLATE + STREAM + STREAM):
            with self.assertRaises(ValueError):
                header(template, "x9")

    def test_historical_area(self):
        reports = Path(__file__).resolve().parents[2] / "results/rtl/synth/campaign"
        for label in ("base_cache_nopt", "x7_cache_nopt", "x9_cache_nopt", "x10_cache_nopt", "x7_cache_opt"):
            area = (reports / f"area_{label}.rep").read_text()
            check_area(area)
            for marker in ("528", "2410521.539062", "saed32sram_tt1p05v25c"):
                with self.assertRaises(ValueError):
                    check_area(area.replace(marker, "0"))

    def test_incomplete_or_bad_link(self):
        passed = "CACHE_CHECK PASS linked\nCACHE_CHECK PASS mapped\n"
        check_log(passed)
        for log in ("", passed.splitlines()[0], passed + "Error: failed",
                    passed + "Warning: Unable to resolve reference (LINK-5)"):
            with self.assertRaises(ValueError):
                check_log(log)


if __name__ == "__main__":
    unittest.main()
