"""Record every ESP32 field to CSV (for replay in the dashboard) while printing live ECG analysis.

Usage: python scripts/record_session.py [--port ...] [--out data/session.csv]
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rpm.config import SERIAL_PORT  # noqa: E402
from rpm.monitor import Monitor  # noqa: E402
from rpm.protocol import FIELD_NAMES  # noqa: E402
from rpm.sources import SerialSource  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", default=SERIAL_PORT)
    p.add_argument("--out", default=f"data/session_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    p.add_argument("--spo2", type=float, default=None, help="manual SpO2 value for the AI assessment")
    args = p.parse_args()

    src = SerialSource(args.port)
    monitor = Monitor()
    Path(args.out).parent.mkdir(exist_ok=True)
    print(f"Recording {args.port} -> {args.out}. Ctrl+C to stop.")
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELD_NAMES)
        writer.writeheader()
        last_report = 0.0
        try:
            while True:
                records = src.read()
                writer.writerows(records)
                monitor.ingest(records)
                if time.time() - last_report > 2:
                    last_report = time.time()
                    fh.flush()
                    a = monitor.assess(spo2=args.spo2)
                    if a:
                        f = a.ecg_features or {}
                        hr = f"{a.hr:.0f}" if a.hr else "--"
                        st_dev = f"{f['st_dev']:+.2f}" if f else "--"
                        print(f"[{a.decision.level}] {a.activity.label} HR={hr} ST={st_dev} "
                              f"rhythm={a.rhythm}")
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            src.close()
