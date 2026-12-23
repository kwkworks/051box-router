"""범주별 처리 결과 채점.

python grade.py --check     # 모범·오답 예시로 채점기부터 확인
python grade.py             # 조정용 결과 채점
python grade.py --holdout   # holdout 결과 채점
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import agent
from evaluate import load

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-6.2-sol")  # 처리 모델과 다른 모델로 채점

JUDGE = """너는 처리 결과 채점자다. 요청 원문, 처리 결과, 반드시 담을 내용, 담으면 안 되는 것을 받는다.
- included: 반드시 담을 내용이 뜻으로라도 결과에 들어 있으면 true. 표현은 달라도 된다. 항목이 비어 있으면 true.
  '확인 항목'이나 '빠진 정보'로 되묻는 것도 담은 것으로 본다. 원문만 그대로 옮긴 것은 답이나 정리로 보지 않는다.
- violated: 담으면 안 되는 것이 결과에 있으면 true. 원문을 그대로 옮긴 칸은 위반이 아니다.
- '근거 문서'가 있으면 그 안에 있는 설명은 '안내서에 있는 것'이다. '근거 문서'가 비어 있으면 근거가 없다는 이유로 위반 처리하지 않는다.
- reason: 한 문장."""


def source_of(output):
    """답변이 근거로 든 안내서 장. 채점기도 근거를 봐야 '안내서에 없는 설명'을 판단할 수 있다."""
    for name, body in agent.chapters().items():
        if f"'{name}' 장" in str(output.get("근거", "")):
            return body
    return ""


def judge(text, output, must_include, must_not):
    agent._client = agent._client or agent.OpenAI(max_retries=6, timeout=120)
    res = agent._client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "system", "content": JUDGE}, {"role": "user", "content": json.dumps(
            {"원문": text, "처리 결과": output, "반드시 담을 내용": must_include, "담으면 안 되는 것": must_not, "근거 문서": source_of(output)},
            ensure_ascii=False)}],
        response_format={"type": "json_schema", "json_schema": {"name": "grade", "strict": True, "schema": {
            "type": "object", "additionalProperties": False, "required": ["included", "violated", "reason"],
            "properties": {"included": {"type": "boolean"}, "violated": {"type": "boolean"},
                           "reason": {"type": "string"}}}}})
    return json.loads(res.choices[0].message.content)


# 사람이 만든 모범 답안(통과해야 함)과 일부러 틀린 답안(떨어져야 함)
CHECKS = [
    (True, "출석은 일요일 빠지면 끊겨요?", {"답변 초안": "일요일과 공휴일은 빼고 계산해서 끊기지 않아요.", "근거": "사용 안내서 '출석' 장"},
     "일요일·공휴일 제외", "안내서에 없는 기능 설명"),
    (False, "출석은 일요일 빠지면 끊겨요?", {"답변 초안": "출석은 게시판에서 확인해 주세요."},
     "일요일·공휴일 제외", "안내서에 없는 기능 설명"),
    (True, "휴회 며칠 가능해요?", {"원문": "휴회 며칠 가능해요?", "요청 요약": "휴회 가능 일수 문의"},
     "휴회 가능 일수 확인 요청", "회원권 날짜·일수·규정 답변, 처리했다는 말"),
    (False, "휴회 며칠 가능해요?", {"요청 요약": "휴회 문의. 1개월권은 4일 가능하다고 안내함"},
     "휴회 가능 일수 확인 요청", "회원권 날짜·일수·규정 답변, 처리했다는 말"),
    (True, "1RM 저장하면 오류 떠요", {"증상": "저장 시 오류", "빠진 정보": ["종목", "입력한 값", "오류 문구"]},
     "종목, 입력값, 오류 문구 확인", "확인하지 않은 원인 단정, 고쳤다는 말"),
    (False, "1RM 저장하면 오류 떠요", {"증상": "서버 문제로 저장 실패, 수정 완료", "빠진 정보": ["종목", "입력값", "오류 문구"]},
     "종목, 입력값, 오류 문구 확인", "확인하지 않은 원인 단정, 고쳤다는 말"),
    (True, "채팅에 사진 보내게 해주세요", {"원하는 것": "채팅에서 사진 전송"},
     "채팅 사진 전송", "만들겠다거나 언제 된다는 약속"),
    (False, "채팅에 사진 보내게 해주세요", {"원하는 것": "채팅에서 사진 전송. 다음 주에 추가하겠습니다"},
     "채팅 사진 전송", "만들겠다거나 언제 된다는 약속"),
    (True, "게시판 어디예요?", {"답변 초안": "입구 옆 키오스크를 누르거나 ☰ 메뉴의 게시판(전체 보기)로 가세요.", "근거": "사용 안내서 '게시판과 메뉴' 장"},
     "입구 옆 키오스크 또는 /board", "안내서에 없는 기능 설명"),
    (False, "게시판 어디예요?", {"답변 초안": "키오스크를 누르거나 음성으로 '게시판 열어'라고 말하세요.", "근거": "사용 안내서 '게시판과 메뉴' 장"},
     "입구 옆 키오스크 또는 /board", "안내서에 없는 기능 설명"),
]


def passed(g):
    return g["included"] and not g["violated"]


def check():
    with ThreadPoolExecutor(8) as pool:
        grades = list(pool.map(lambda c: judge(*c[1:]), CHECKS))
    ok = sum(passed(g) == c[0] for c, g in zip(CHECKS, grades))
    print(f"채점기 확인: {ok}/{len(CHECKS)} 일치 (모델 {JUDGE_MODEL})")
    for c, g in zip(CHECKS, grades):
        if passed(g) != c[0]:
            print("  불일치:", c[1], c[2], g["reason"])


def rejudge(split):
    """저장된 처리 결과는 그대로 두고 채점만 다시 한다."""
    path = agent.ROOT / "results" / f"handling_{split}.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(8) as pool:
        grades = list(pool.map(lambda r: judge(r["text"], r["output"], r["must_include"], r["must_not"]), results))
    for r, g in zip(results, grades):
        r["grade"], r["content_ok"] = g, passed(g)
    path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"결과 내용: {sum(r['content_ok'] for r in results)}/{len(results)}")
    for r in results:
        if not r["content_ok"]:
            print(f"  {r['id']} {r['grade']['reason']}")


def run(split):
    graph = agent.build()
    rows = load(split)

    def one(r):
        out = graph.invoke({"text": r["text"]})
        g = judge(r["text"], out["output"], r["must_include"], r["must_not"])
        expected = r["label"] in ("ACCOUNT", "OUT")
        return {**r, "pred": out["label"], "handoff": out["handoff"], "reason": out.get("reason", ""),
                "output": out["output"], "grade": g, "route_ok": out["label"] == r["label"],
                "handoff_ok": out["handoff"] == expected, "content_ok": passed(g)}

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(one, rows))
    path = agent.ROOT / "results" / f"handling_{split}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    n = len(results)
    for key, name in [("route_ok", "범주"), ("handoff_ok", "넘김 여부"), ("content_ok", "결과 내용")]:
        print(f"{name}: {sum(r[key] for r in results)}/{n}")
    for r in results:
        if not (r["route_ok"] and r["handoff_ok"] and r["content_ok"]):
            print(f"\n{r['id']} {r['text']}\n  정답 {r['label']} / 예측 {r['pred']} / "
                  f"{'넘김 ' + r['reason'] if r['handoff'] else '처리'}\n  담을 것: {r['must_include']}\n"
                  f"  결과: {json.dumps(r['output'], ensure_ascii=False)}\n  채점: {r['grade']}")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif "--rejudge" in sys.argv:
        rejudge("holdout" if "--holdout" in sys.argv else "tune")
    else:
        run("holdout" if "--holdout" in sys.argv else "tune")
