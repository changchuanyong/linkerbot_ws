"""Read preallocated grasp traces, including ones left by a killed process."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import math
import os
import struct
import sys

from .trajectory import (
    ARM_JOINTS_COMMAND,
    ARM_JOINTS_FEEDBACK,
    ARM_POSE_COMMAND,
    ARM_POSE_FEEDBACK,
    HAND_COMMAND,
    HAND_FEEDBACK,
    HEADER,
    HEADER_SIZE,
    MAGIC,
    NOTE,
    RECORD,
    RECORD_MAGIC,
    RECORD_SIZE,
    STAGE,
)

KINDS = {
    ARM_JOINTS_COMMAND: "arm_joints_command",
    ARM_POSE_COMMAND: "arm_pose_command",
    HAND_COMMAND: "hand_command",
    ARM_JOINTS_FEEDBACK: "arm_joints_feedback",
    ARM_POSE_FEEDBACK: "arm_pose_feedback",
    HAND_FEEDBACK: "hand_feedback",
    STAGE: "stage",
    NOTE: "note",
}
SIDES = {0: "", 1: "left", 2: "right", 3: "both"}


def read_tlog(path):
    with open(path, "rb") as stream:
        raw = stream.read(HEADER_SIZE)
        if len(raw) != HEADER_SIZE:
            return
        magic, version, record_size, max_records, created_ns, attempt = HEADER.unpack(
            raw[:HEADER.size]
        )
        if magic != MAGIC or version != 1 or record_size != RECORD_SIZE:
            return
        expected = 0
        for _ in range(max_records):
            raw = stream.read(RECORD_SIZE)
            if len(raw) != RECORD_SIZE:
                return
            (
                record_magic,
                kind,
                side,
                count,
                seq,
                wall_ns,
                mono_ns,
                *values,
                label,
            ) = RECORD.unpack(raw)
            if record_magic != RECORD_MAGIC or seq != expected or count > 24:
                return
            expected += 1
            yield {
                "seq": seq,
                "kind": KINDS.get(kind, f"kind_{kind}"),
                "side": SIDES.get(side, ""),
                "label": label.split(b"\0", 1)[0].decode("utf-8", "replace"),
                "time": datetime.fromtimestamp(
                    wall_ns / 1e9, tz=timezone.utc
                ).isoformat(timespec="microseconds"),
                "mono_ns": mono_ns,
                "values": list(values[:count]),
            }


def export_csv(path, output):
    records = list(read_tlog(path))
    width = max((len(record["values"]) for record in records), default=0)
    with open(output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["seq", "time", "mono_ns", "kind", "side", "label"]
            + [f"value_{index}" for index in range(width)]
        )
        for record in records:
            values = [
                "" if math.isnan(value) else repr(value)
                for value in record["values"]
            ]
            writer.writerow(
                [
                    record["seq"],
                    record["time"],
                    record["mono_ns"],
                    record["kind"],
                    record["side"],
                    record["label"],
                    *values,
                ]
            )
    return len(records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("-o", "--output")
    args = parser.parse_args(argv)
    output = args.output or os.path.splitext(args.trace)[0] + ".csv"
    count = export_csv(args.trace, output)
    print(f"{count} records -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
