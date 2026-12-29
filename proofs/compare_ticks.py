"""Compare two release sweep_ticks test executables. Write paired observations to stdout."""

import argparse
import csv
import statistics
import subprocess
import sys
from pathlib import Path


def measure(binary):
    proc = subprocess.run(
        [str(binary.resolve()), "--ignored", "--nocapture", "--test-threads=1"],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    samples = {}
    for line in proc.stdout.splitlines():
        if "tick," not in line:
            continue
        name, seed, contacts, digest, nanos = line.split("tick,", 1)[1].split(",")
        key = (name, int(seed))
        if key in samples or int(contacts) <= 0 or int(nanos) <= 0:
            raise ValueError(f"Bad sample for {key}")
        samples[key] = (int(contacts), digest, int(nanos) / 16000)
    expected = {(s, n) for s in ("grid", "lane", "chains") for n in (42, 1337, 9001)}
    expected.update((f"sensor-{n}", 42) for n in (128, 512, 1024))
    if set(samples) != expected:
        raise ValueError("Missing or extra samples")
    return samples


def compare(baseline, candidate):
    if baseline.samefile(candidate):
        raise ValueError("Use executables built separately from the baseline and candidate")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["pair", "scene", "seed", "contacts", "digest", "base_us", "branch_us"])
    reference = measure(baseline)
    ratios = {scene: [] for scene, _ in reference}
    for pair in range(1, 13):
        if pair % 2:
            a, b = measure(baseline), measure(candidate)
        else:
            b, a = measure(candidate), measure(baseline)
        for k, (contacts, digest, x) in a.items():
            if a[k][:2] != b[k][:2] or a[k][:2] != reference[k][:2]:
                raise ValueError(f"Trace changed at {k}, pair {pair}")
            y = b[k][2]
            out.writerow([pair, *k, contacts, digest, f"{x:.3f}", f"{y:.3f}"])
            ratios[k[0]].append(x / y)
    for scene, values in ratios.items():
        print(scene, "paired median X/branch", round(statistics.median(values), 3), file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.candidate)
