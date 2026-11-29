"""Tóm tắt tiến độ CHECKLIST.md theo từng người (chỉ đọc, không sửa file).

Usage:
    python scripts/checklist_progress.py            # tổng hợp theo người
    python scripts/checklist_progress.py --todo M3  # liệt kê việc chưa xong của M3
    python scripts/checklist_progress.py --late 10  # việc chưa xong có hạn <= N10

Mỗi dòng việc trong bảng có dạng:
    | M1-03 | Công việc | Mô tả | M1 | N4 | [ ] |
Người đầu tiên ở cột "Phụ trách" là người chịu trách nhiệm đánh dấu; việc CN-xx
được tính riêng thành nhóm "CN".
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

CHECKLIST = Path(__file__).resolve().parents[1] / "CHECKLIST.md"
ROW = re.compile(r"^\|\s*((?:M[1-5]|CN)-\d+)\s*\|(.*)\|\s*\[( |x|X)\]\s*\|\s*$")


def parse(path: Path) -> list[dict]:
    tasks = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        m = ROW.match(line)
        if not m:
            continue
        cells = [c.strip() for c in m.group(2).split("|")]
        if len(cells) < 4:
            sys.exit(f"CHECKLIST.md:{lineno}: dòng sai định dạng (thiếu cột)")
        name, desc, owner, due = cells[0], " | ".join(cells[1:-2]), cells[-2], cells[-1]
        tasks.append({
            "id": m.group(1), "name": name, "desc": desc,
            "owner": "CN" if m.group(1).startswith("CN") else owner.split(",")[0].strip(),
            "due": int(due[1:]) if re.fullmatch(r"N\d+", due) else None,
            "done": m.group(3).lower() == "x",
            "optional": "(TÙY CHỌN" in desc or "(DỰ PHÒNG" in desc,
        })
    return tasks


def bar(done: int, total: int, width: int = 20) -> str:
    fill = round(width * done / total) if total else 0
    return "#" * fill + "-" * (width - fill)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--todo", metavar="Mx", help="liệt kê việc chưa xong của một người (M1..M5, CN)")
    ap.add_argument("--late", type=int, metavar="NGAY", help="việc bắt buộc chưa xong có hạn <= N<NGAY>")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # tiếng Việt trên console Windows

    tasks = parse(CHECKLIST)
    if not tasks:
        sys.exit("Không đọc được dòng việc nào trong CHECKLIST.md")

    if args.todo:
        who = args.todo.upper()
        for t in tasks:
            if t["owner"].upper() == who and not t["done"]:
                tag = " (tùy chọn/dự phòng)" if t["optional"] else ""
                print(f"{t['id']:6s} N{t['due'] or '?':<3} {t['name']}{tag}")
        return

    if args.late is not None:
        late = [t for t in tasks if not t["done"] and not t["optional"]
                and t["due"] is not None and t["due"] <= args.late]
        for t in late:
            print(f"{t['id']:6s} N{t['due']:<3} {t['owner']:3s} {t['name']}")
        print(f"\n{len(late)} việc bắt buộc chưa xong có hạn <= N{args.late}")
        return

    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for t in tasks:
        if t["optional"] and not t["done"]:
            continue  # việc tùy chọn chưa làm không tính vào tổng
        stats[t["owner"]][1] += 1
        stats[t["owner"]][0] += t["done"]
    print(f"{'Người':6s} {'Xong':>9s}  Tiến độ")
    for who in sorted(stats):
        d, n = stats[who]
        print(f"{who:6s} {d:>4d}/{n:<4d} [{bar(d, n)}] {100 * d / n:5.1f}%")
    d = sum(v[0] for v in stats.values())
    n = sum(v[1] for v in stats.values())
    print(f"{'TỔNG':6s} {d:>4d}/{n:<4d} [{bar(d, n)}] {100 * d / n:5.1f}%")
    print("(Việc TÙY CHỌN / DỰ PHÒNG chưa làm không được tính.)")


if __name__ == "__main__":
    main()
