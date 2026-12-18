"""Record device-wide NVIDIA memory use, utilization and thermals during a run."""

import argparse
import json
import os
import time
from pathlib import Path

import psutil
import pynvml as nv
from bench import now, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--interval", type=float, default=5)
    args = p.parse_args()
    if args.interval < 1:
        p.error("Choose an interval of at least one second")
    nv.nvmlInit()
    try:
        gpu = nv.nvmlDeviceGetHandleByIndex(args.index)
        summary = {
            "started": now(),
            "device": nv.nvmlDeviceGetName(gpu),
            "driver": nv.nvmlSystemGetDriverVersion(),
            "pid": os.getpid(),
            "interval": args.interval,
            "max_device_used_mib": 0,
            "max_temp_c": 0,
            "samples": 0,
        }
        with (args.run / "device.jsonl").open("a", encoding="utf-8") as stream:
            while True:
                status = json.loads(
                    (args.run / "status.json").read_text(encoding="utf-8")
                )
                if status["state"] != "running" or not psutil.pid_exists(status["pid"]):
                    break
                used = round(nv.nvmlDeviceGetMemoryInfo(gpu).used / 2**20, 1)
                temp = nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU)
                row = {
                    "at": now(),
                    "arm": status["arm"],
                    "id": status["item"],
                    "phase": status["phase"],
                    "gpu_used_mib": used,
                    "temp_c": temp,
                    "utilization_pct": nv.nvmlDeviceGetUtilizationRates(gpu).gpu,
                    "ram_available_mib": round(
                        psutil.virtual_memory().available / 2**20, 1
                    ),
                }
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                summary.update(
                    max_device_used_mib=max(used, summary["max_device_used_mib"]),
                    max_temp_c=max(temp, summary["max_temp_c"]),
                    samples=summary["samples"] + 1,
                    last=row,
                )
                save(args.run / "device.json", summary)
                time.sleep(args.interval)
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    main()
