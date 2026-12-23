"""051 BOX 운영 요청 라우터.

classify(범주 고르기) → gate(사람에게 넘길지 정하기) → handle / handoff
분류와 넘기기 기준을 노드로 나눠, 기준을 바꿔도 분류 프롬프트는 건드리지 않는다.
"""
import json
import math
import os
import re
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from openai import OpenAI

ROOT = Path(__file__).parent
load_dotenv(os.environ.get("ENV_FILE", ROOT / ".env"))

MODEL = os.environ.get("ROUTER_MODEL", "gpt-4.1-mini")  # 확신도 계산에 logprobs 가 필요
HANDLER_MODEL = os.environ.get("HANDLER_MODEL", "gpt-4.1-mini")
THRESHOLD = float(os.environ.get("ROUTER_THRESHOLD", "0.8"))

LETTERS = {"A": "FEATURE", "B": "BUG", "C": "HOWTO", "D": "ACCOUNT", "E": "OUT"}
NAMES = {"FEATURE": "기능 요청", "BUG": "오류 신고", "HOWTO": "사용법 질문",
         "ACCOUNT": "회원권·계정 요청", "OUT": "범위 밖"}

PROMPT = """너는 크로스핏 박스 회원 웹앱 '051 BOX'의 운영자에게 들어온 요청을 나누는 라우터다.
앱에는 2D 박스 공간과 캐릭터, 채팅, WOD, 출석, 공지, 대회·모임 신청, 1RM 기록, 알림, Q&A 기능이 있다.

A 기능 요청: 앱에 없는 기능을 만들거나 바꿔 달라는 요청
B 오류 신고: 앱이 안 되거나 이상하게 동작한다는 신고
C 사용법 질문: 앱에 있는 기능을 어디서 어떻게 쓰는지, 어떻게 동작하는지 묻는 질문
D 회원권·계정 요청: 회원권 가격·할인·결제, 만료일·남은 일수·휴회·연장, 가입 승인, 닉네임·권한·탈퇴·계정 정리
E 범위 밖: 박스 수업(시간표, 자리, 신청, 강습 종류), 운동 자세, 시설, 인사, 대상을 알 수 없는 말처럼 앱 운영과 무관한 것.
  앱의 대회·모임 신청 방법을 묻는 것은 C 지만, 특정 수업이 있는지·신청되는지는 E 다.
  박스 건물이나 시설이 고장 난 것은 앱 오류(B)가 아니라 E 다.

여러 범주에 걸치면 D > B > A > C 순으로 앞선 것을 고른다.
설명 없이 A, B, C, D, E 중 한 글자만 답한다."""

_client = None


def llm_route(text):
    """(범주, 확신도). 확신도는 모델이 고른 글자의 토큰 확률이다(스스로 적은 값이 아님)."""
    global _client
    _client = _client or OpenAI(max_retries=6, timeout=60)
    res = _client.chat.completions.create(
        model=MODEL, temperature=0, max_tokens=1, logprobs=True, top_logprobs=10,
        messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": text}])
    top = res.choices[0].logprobs.content[0].top_logprobs
    probs = {}
    for t in top:
        letter = t.token.strip().upper()
        if letter in LETTERS:
            probs[letter] = probs.get(letter, 0) + math.exp(t.logprob)
    if not probs:
        return "OUT", 0.0
    best = max(probs, key=probs.get)
    return LETTERS[best], min(probs[best], 1.0)


CLARITY_PROMPT = """너는 크로스핏 박스 회원 웹앱 운영자에게 온 글에 '되물어야만 하는지'를 표시한다.
N: 무엇에 대한 것인지(대상), 또는 그것이 어떻다거나 어떻게 해 달라는 것인지(용건)가 글에 없다.
   예) "저기요", "비밀번호", "그건 어떻게 됐나요", "공지 관련 질문이 있어요", "뭔가 안 되는데요"
Y: 대상과 용건이 둘 다 있다. 짧거나, 말투가 편하거나, 세부 정보가 모자라도 Y다.
   예) "공지 글씨가 잘려요", "회비 얼마예요", "랭킹에 사진도 넣어주세요", "비밀번호 어디서 바꿔요"
대부분의 글은 Y다. 설명 없이 Y 또는 N 한 글자만 답한다."""


def is_clear(text):
    """분류와 따로 묻는다. 분류 확신도는 '알림' 같은 입력에도 1.00 이 나오기 때문."""
    global _client
    _client = _client or OpenAI(max_retries=6, timeout=60)
    res = _client.chat.completions.create(
        model=MODEL, temperature=0, max_tokens=1,
        messages=[{"role": "system", "content": CLARITY_PROMPT}, {"role": "user", "content": text}])
    return res.choices[0].message.content.strip().upper() != "N"


# 비교 기준: 키워드 규칙 라우터. 위에서부터 먼저 걸리는 범주를 고른다.
RULES = [
    ("ACCOUNT", r"회원권|수강권|휴회|홀딩|만료|승인|닉네임|탈퇴|권한|계정|연장"),
    ("BUG", r"안 ?(돼|되|와|왔|보|움직|넘어)|오류|깨진|두 번|초기화|돌아와|반응이 없"),
    ("FEATURE", r"좋겠|해 ?주세요|부탁|넣어|만들어|추가|늘려"),
    ("HOWTO", r"어떻게|어디|어케|방법|나요\?|돼요\?"),
]


def rule_route(text):
    for label, pattern in RULES:
        if re.search(pattern, text):
            return label, 1.0
    return "OUT", 0.0


class State(TypedDict, total=False):
    text: str
    label: str
    confidence: float
    handoff: bool
    reason: str
    output: dict
    evidence: str


def classify(state: State):
    label, confidence = llm_route(state["text"])
    return {"label": label, "confidence": confidence}


def handoff_reason(label, confidence, clear=True, threshold=THRESHOLD):
    """넘기는 이유. 넘기지 않으면 빈 문자열."""
    if label == "OUT":
        return "범위 밖"
    if label == "ACCOUNT":
        return "회원권·계정 요청"
    if confidence < threshold:
        return f"확신도 {confidence:.2f} < {threshold}"
    if not clear:
        return "내용 부족(되물어야 함)"
    return ""


def gate(state: State):
    reason = handoff_reason(state["label"], state["confidence"])
    if not reason and not is_clear(state["text"]):  # 이미 넘기는 건은 호출하지 않는다
        reason = handoff_reason(state["label"], state["confidence"], clear=False)
    return {"handoff": bool(reason), "reason": reason}


# ── 범주별 처리: 고른 범주의 근거 문서만 프롬프트에 넣는다 ─────────────

def doc(name):
    return (ROOT / "docs" / name).read_text(encoding="utf-8")


def chapters():
    """안내서를 '## 장' 단위로 나눈다."""
    return {part.split("\n", 1)[0].strip(): part.strip() for part in doc("guide.md").split("\n## ")[1:]}


CONTENTS = {  # 장을 고를 때 보는 목차. 본문은 고른 장만 넣는다
    "설치": "홈 화면에 앱 설치하는 방법 (안드로이드, 아이폰, 카카오톡에서 열었을 때)",
    "알림": "알림 켜는 방법(아이폰 포함), 알림 종류, 차단됐을 때",
    "게시판과 메뉴": "기능을 여는 위치, 게시판 키오스크, 빠른 메뉴",
    "WOD와 내 무게": "WOD 공개 시각, 내 무게 자동 계산",
    "1RM과 명예의 벽": "1RM 기록 남기기와 지우기, 명예의 벽",
    "출석": "출석 체크, 연속 출석일 계산",
    "대회·이벤트·모임": "참가 신청, 대회·모임·이벤트 등록 권한",
    "캐릭터와 배경음악": "캐릭터·닉네임 바꾸기, 음량과 음소거",
    "Q&A": "1:1 문의 남기기, 누가 볼 수 있는지",
}


def ask(system, user, fields):
    """정해진 칸만 채우는 JSON 응답. fields: {이름: JSON schema}"""
    global _client
    _client = _client or OpenAI(max_retries=6, timeout=60)
    res = _client.chat.completions.create(
        model=HANDLER_MODEL, temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_schema", "json_schema": {"name": "out", "strict": True, "schema": {
            "type": "object", "additionalProperties": False, "required": list(fields), "properties": fields}}})
    return json.loads(res.choices[0].message.content)


TEXT = {"type": "string"}
LIST = {"type": "array", "items": TEXT}
NO_GUESS = "글과 아래 문서에 없는 내용은 짐작하지 말고 '확인 필요'라고 쓴다. 한국어로 짧게 쓴다."


def feature(state: State):
    card = ask(f"회원의 기능 요청을 기획 카드로 정리한다. 일정이나 만들겠다는 약속은 쓰지 않는다. 빠진 정보에는 요청한 회원에게 되물을 것만 최대 3개 적는다(개발 방식은 적지 않는다). {NO_GUESS}\n\n{doc('features.md')}",
               state["text"], {"누가": TEXT, "불편": TEXT, "원하는 것": TEXT, "이미 있는 관련 기능": TEXT, "빠진 정보": LIST})
    return {"output": card, "evidence": "docs/features.md"}


def bug(state: State):
    checklist = ask("회원의 오류 신고를 재현 정보 체크리스트로 정리한다. 원인을 단정하거나 고쳤다고 쓰지 않는다. "
                    "'확인할 것'의 첫 항목들은 이 신고에만 해당하는 것을 되묻는다: 문제가 난 대상(이름·날짜·위치), "
                    "넣은 값과 본 문구, 언제 보았는지와 얼마나 걸렸는지, 그 직전에 한 일, 화면 캡처, "
                    "설치한 앱인지 브라우저인지 가운데 신고에 맞는 것. 글에 이미 있는 것은 다시 묻지 않는다. "
                    f"알려진 오류는 증상과 기기가 맞을 때만 번호(K1~)를 적고, 아니면 '없음'. {NO_GUESS}\n\n{doc('known_issues.md')}",
                    state["text"], {"화면": TEXT, "기기": TEXT, "재현 순서": TEXT, "증상": TEXT,
                                    "관련 알려진 오류": TEXT, "확인할 것": LIST, "빠진 정보": LIST})
    return {"output": checklist, "evidence": "docs/known_issues.md"}


def howto(state: State):
    parts = chapters()
    toc = "\n".join(f"- {k}: {v}" for k, v in CONTENTS.items())
    picked = ask(f"질문의 답이 들어 있을 안내서 장을 하나 고른다. 없으면 '없음'.\n{toc}", state["text"],
                 {"장": {"type": "string", "enum": [*parts, "없음"]}})["장"]
    if picked == "없음":
        return {"handoff": True, "reason": "안내서에 근거 없음"}
    draft = ask("아래 안내서 장만 근거로 답변 초안을 쓴다. 장에 답이 없으면 found 를 false 로 한다. 질문이 특정 수업·행사·상품을 가리키는데 그것이 장에 없으면, 그것이 있다고 가정하지 말고 found 를 false 로 한다. "
                f"안내서에 없는 기능은 설명하지 않는다.\n\n## {parts[picked]}", state["text"],
                {"found": {"type": "boolean"}, "답변 초안": TEXT})
    if not draft["found"]:
        return {"handoff": True, "reason": "안내서에 근거 없음"}
    return {"output": {"답변 초안": draft["답변 초안"], "근거": f"사용 안내서 '{picked}' 장"},
            "evidence": f"docs/guide.md#{picked}"}


def handoff(state: State):
    """처리하지 않고 관리자에게. 회원권·계정만 요청 요약을 붙이고, 답변은 만들지 않는다."""
    output = {"관리자 확인 사유": state["reason"], "원문": state["text"]}
    if state["label"] == "ACCOUNT":
        output["요청 요약"] = ask("관리자가 볼 수 있게 요청을 한 줄로 요약한다. 답하거나 처리했다고 쓰지 않고, "
                              "글에 없는 내용은 넣지 않는다.", state["text"], {"요약": TEXT})["요약"]
    return {"handoff": True, "output": output, "evidence": "없음"}


def build():
    g = StateGraph(State)
    for name, node in [("classify", classify), ("gate", gate), ("handoff", handoff),
                       ("FEATURE", feature), ("BUG", bug), ("HOWTO", howto)]:
        g.add_node(name, node)
    g.add_edge(START, "classify")
    g.add_edge("classify", "gate")
    g.add_conditional_edges("gate", lambda s: "handoff" if s["handoff"] else s["label"],
                            ["handoff", "FEATURE", "BUG", "HOWTO"])
    g.add_conditional_edges("HOWTO", lambda s: "handoff" if s["handoff"] else END, ["handoff", END])
    for name in ("FEATURE", "BUG", "handoff"):
        g.add_edge(name, END)
    return g.compile()


if __name__ == "__main__":
    import sys
    print(json.dumps(build().invoke({"text": " ".join(sys.argv[1:]) or "1RM 어디서 입력해요?"}), ensure_ascii=False, indent=2))
