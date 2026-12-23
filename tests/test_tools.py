import ctypes as ct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench
from cuda_driver import Driver
from dram import parse_report


class Tools(unittest.TestCase):
    def test_report(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.csv"
            path.write_text(
                '==PROF== header\n"ID","Kernel Name","dram__bytes_write.sum","dram__bytes_read.sum"\n'
                '"","","byte","byte"\n"0","k0","100","1,024"\n"1","k1","200","128"\n'
            )
            report = parse_report(path)
            self.assertEqual(report["bytes"], 1452)
            self.assertEqual(report["launches"][0]["read"], 1024)
            for invalid in [
                "",
                "==ERROR== GPU counters unavailable",
                path.read_text().replace('byte"', 'MB"'),
            ]:
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    parse_report(path)

    def test_error_message(self):
        class Stub:
            def cuGetErrorString(self, code, result):
                ct.cast(result, ct.POINTER(ct.c_char_p))[0] = b"test error"

        driver = Driver.__new__(Driver)
        driver.lib = Stub()
        driver.check(0)
        with self.assertRaisesRegex(RuntimeError, "test error"):
            driver.check(42)

    def test_median(self):
        class Event:
            def __init__(self, enable_timing):
                pass

            def record(self):
                pass

            def synchronize(self):
                pass

            def elapsed_time(self, end):
                return next(timings)

        from types import SimpleNamespace

        timings = iter([12, 8, 70])
        cuda = SimpleNamespace(Event=Event, synchronize=lambda: None)
        args = SimpleNamespace(warmup=1, iters=4, samples=3)
        result = bench.measure(SimpleNamespace(cuda=cuda), lambda: None, args)
        self.assertEqual(result["median_ms"], 3)


if __name__ == "__main__":
    unittest.main()
