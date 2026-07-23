"""Extract a K=4 reader x case binary matrix from the LIDC-IDRI annotation XMLs.

LIDC-IDRI (Armato et al., Med Phys 2011) is the canonical public multi-reader
dataset: every CT scan was read independently by four thoracic radiologists.
The annotation XMLs are distributed on their own, without the image volumes,
which makes this the one genuinely ungated source of real per-reader labels.

Task modelled here, chosen because it needs no cross-reader spatial matching
and is therefore free of any subjective matching parameter:

    "Does this scan contain at least one nodule >= 3 mm?"

In the LIDC protocol only nodules >= 3 mm receive a ``characteristics`` block
(subtlety, malignancy, and so on); smaller marks are recorded as a bare point.
So the presence of a characterised nodule in a reading session is exactly that
reader's answer to the question above.

Output: data/lidc_reads.csv with one row per scan and one column per reader
slot, plus the per-reader count of characterised nodules.
"""

from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

NS = {"n": "http://www.nih.gov"}
DATA = Path(__file__).parent / "data"
XML_ROOT = DATA / "lidc_xml"
OUT = DATA / "lidc_reads.csv"


def read_sessions(path: Path) -> tuple[str | None, list[dict]]:
    """Return (series_uid, per-session summaries) for one annotation file."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return None, []

    header = root.find("n:ResponseHeader", NS)
    series = None
    if header is not None:
        node = header.find("n:SeriesInstanceUid", NS)
        series = node.text.strip() if node is not None and node.text else None

    sessions = []
    for session in root.findall("n:readingSession", NS):
        malignancies = []
        characterised = 0
        for nodule in session.findall("n:unblindedReadNodule", NS):
            characteristics = nodule.find("n:characteristics", NS)
            if characteristics is None:
                continue  # nodule < 3 mm: point mark only, no characteristics
            characterised += 1
            malignancy = characteristics.find("n:malignancy", NS)
            if malignancy is not None and malignancy.text:
                malignancies.append(int(malignancy.text))
        sessions.append(
            {
                "positive": int(characterised > 0),
                "n_nodules": characterised,
                "max_malignancy": max(malignancies) if malignancies else 0,
            }
        )
    return series, sessions


def main() -> None:
    files = sorted(XML_ROOT.rglob("*.xml"))
    if not files:
        raise SystemExit(f"no XML under {XML_ROOT}; run the download step first")

    # One series can appear in several files (resubmissions/corrections). Keep the
    # richest read per series -- most reading sessions, then most total marks --
    # so a truncated resubmission never displaces a complete original.
    best: dict[str, tuple[Path, list[dict]]] = {}
    skipped = Counter()
    for path in files:
        series, sessions = read_sessions(path)
        if series is None:
            skipped["no_series_uid"] += 1
            continue
        if not sessions:
            skipped["no_reading_sessions"] += 1
            continue
        score = (len(sessions), sum(s["n_nodules"] for s in sessions))
        if series not in best or score > (
            len(best[series][1]),
            sum(s["n_nodules"] for s in best[series][1]),
        ):
            best[series] = (path, sessions)

    session_counts = Counter(len(sessions) for _, sessions in best.values())
    four = {uid: s for uid, (_, s) in best.items() if len(s) == 4}

    DATA.mkdir(exist_ok=True)
    with OUT.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["series_uid"]
            + [f"r{i}_positive" for i in range(1, 5)]
            + [f"r{i}_n_nodules" for i in range(1, 5)]
            + [f"r{i}_max_malignancy" for i in range(1, 5)]
        )
        for uid, sessions in sorted(four.items()):
            writer.writerow(
                [uid]
                + [s["positive"] for s in sessions]
                + [s["n_nodules"] for s in sessions]
                + [s["max_malignancy"] for s in sessions]
            )

    print(f"XML files scanned .............. {len(files)}")
    print(f"distinct series ................ {len(best)}")
    for count in sorted(session_counts):
        print(f"  series with {count} reading session(s) ... {session_counts[count]}")
    if skipped:
        print(f"  skipped: {dict(skipped)}")
    print(f"\nwrote {OUT.relative_to(Path(__file__).parent)}  ({len(four)} scans x 4 readers)")

    agreement = Counter(sum(s["positive"] for s in sessions) for sessions in four.values())
    print("\nreaders calling the scan positive (>=1 nodule >= 3 mm):")
    for k in range(5):
        n = agreement.get(k, 0)
        bar = "#" * round(60 * n / max(1, len(four)))
        print(f"  {k}/4 : {n:5d}  {bar}")
    unanimous = agreement.get(0, 0) + agreement.get(4, 0)
    print(f"\nunanimous on {unanimous}/{len(four)} scans ({unanimous / len(four):.1%});")
    print(f"the four radiologists disagree on {1 - unanimous / len(four):.1%} of scans.")


if __name__ == "__main__":
    main()
