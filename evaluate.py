"""라우터 채점.

python evaluate.py            # 조정용(tune)
python evaluate.py --holdout  # 마지막 비교에서만
"""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import agent

ROOT = Path(__file__).parent
LABELS = list(agent.NAMES)


def load(split, name="evalset.csv"):
    with (ROOT / "data" / name).open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def macro_f1(pairs):
    scores = []
    for label in LABELS:
        tp = sum(g == label and p == label for g, p in pairs)
        wrong = sum((g == label) != (p == label) for g, p in pairs)
        scores.append(2 * tp / (2 * tp + wrong) if tp else 0.0)
    return sum(scores) / len(scores)


def report(name, rows, preds):
    pairs = [(r["label"], p[0]) for r, p in zip(rows, preds)]
    acc = sum(g == p for g, p in pairs) / len(pairs)
    print(f"\n## {name}: 정확도 {acc:.1%}, macro F1 {macro_f1(pairs):.3f}")
    print("정답\\예측 " + " ".join(f"{x:>7}" for x in LABELS))
    for gold in LABELS:
        print(f"{gold:<9} " + " ".join(f"{sum(g == gold and p == x for g, p in pairs):>7}" for x in LABELS))
    for r, (label, conf) in zip(rows, preds):
        if label != r["label"]:
            print(f"  X {r['id']} 정답 {r['label']} 예측 {label} ({conf:.2f}) {r['text']}")


def thresholds(rows, preds, clears):
    """기준값별로 넘긴 비율, 자동 처리한 것의 정확도, 잘못 처리한 건수."""
    print("\n## 넘기기 기준값 비교\n기준  넘긴 비율  자동 처리 정확도  잘못 자동 처리")
    for t in [0.0, 0.6, 0.8, 0.9, 0.99]:
        auto = [(r, p) for r, p, c in zip(rows, preds, clears)
                if not agent.handoff_reason(p[0], p[1], c, t)]
        right = sum(r["label"] == p[0] for r, p in auto)
        print(f"{t:<5} {1 - len(auto) / len(rows):>8.0%} {right / len(auto) if auto else 0:>15.0%} {len(auto) - right:>10}")


def ambiguous(split, clears, rows):
    """넘기는 것이 정답인 애매한 문장을 몇 건 넘겼는지, 분명한 문장을 잘못 막은 건 없는지."""
    items = load(split, "ambiguous.csv")
    old = new = 0
    print("\n## 애매한 문장")
    for r in items:
        label, conf = agent.llm_route(r["text"])
        a = agent.handoff_reason(label, conf)
        b = a or agent.handoff_reason(label, conf, agent.is_clear(r["text"]))
        old, new = old + bool(a), new + bool(b)
        print(f"  {'넘김' if b else '놓침'} {r['id']} {label} {conf:.2f} {r['text']}")
    print(f"넘긴 건수: 확신도만 {old}/{len(items)}, 내용 검사 추가 {new}/{len(items)}")
    auto = [(r, c) for r, c in zip(rows, clears) if r["label"] in ("FEATURE", "BUG", "HOWTO")]
    print(f"분명한 요청을 내용 부족으로 막음: {sum(not c for _, c in auto)}/{len(auto)}",
          [r["id"] for r, c in auto if not c])


if __name__ == "__main__":
    split = "holdout" if "--holdout" in sys.argv else "tune"
    rows = load(split)
    print(f"{split} {len(rows)}건, 모델 {agent.MODEL}")
    report("규칙 라우터", rows, [agent.rule_route(r["text"]) for r in rows])
    with ThreadPoolExecutor(8) as pool:
        preds = list(pool.map(agent.llm_route, [r["text"] for r in rows]))
    report("LLM 라우터", rows, preds)
    with ThreadPoolExecutor(8) as pool:
        clears = list(pool.map(agent.is_clear, [r["text"] for r in rows]))
    print("\n[분류 확신도만]")
    thresholds(rows, preds, [True] * len(rows))
    print("\n[확신도 + 내용 검사]")
    thresholds(rows, preds, clears)
    ambiguous(split, clears, rows)
    print("\n## 확신도가 낮은 순 5건")
    for r, (label, conf) in sorted(zip(rows, preds), key=lambda x: x[1][1])[:5]:
        print(f"  {conf:.3f} {r['id']} 정답 {r['label']} 예측 {label} {r['text']}")
