"""운영자가 코드를 보지 않고 쓴 가상 문장(data/operator.csv)을 채점한다.

AMBIGUOUS 는 범주 없이 '넘기는 것이 정답'으로만 본다.
"""
import csv
import json
import os
import sys

import agent

with (agent.ROOT / "data" / os.environ.get("OPERATOR_CSV", "operator.csv")).open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

graph = agent.build()
results = []
for r in rows:
    out = graph.invoke({"text": r["text"]})
    should = r["label"] in ("ACCOUNT", "OUT", "AMBIGUOUS")
    results.append({**r, "pred": out["label"], "confidence": round(out["confidence"], 3),
                    "rule": agent.rule_route(r["text"])[0], "handoff": out["handoff"],
                    "handoff_ok": out["handoff"] == should, "reason": out.get("reason", ""), "output": out["output"]})

path = agent.ROOT / "results" / (sys.argv[1] if len(sys.argv) > 1 else "operator.json")
path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

graded = [r for r in results if r["label"] != "AMBIGUOUS"]
print(f"LLM 범주: {sum(r['pred'] == r['label'] for r in graded)}/{len(graded)}")
print(f"규칙 범주: {sum(r['rule'] == r['label'] for r in graded)}/{len(graded)}")
print(f"넘김 여부: {sum(r['handoff_ok'] for r in results)}/{len(results)}")
for r in results:
    print(f"\n{r['id']} {r['text']} | 정답 {r['label']} 예측 {r['pred']} {r['confidence']} 규칙 {r['rule']} | "
          f"{'넘김 ' + r['reason'] if r['handoff'] else '처리'}\n  {json.dumps(r['output'], ensure_ascii=False)}")
