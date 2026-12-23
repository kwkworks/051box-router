"""데모 화면:  streamlit run app.py

입력 → 고른 범주, 확신도, 넘기기 여부, 처리 결과, 읽은 근거를 한 화면에 보여 준다.
"""
import streamlit as st

import agent

EXAMPLES = {
    "기능 요청": "채팅에 사진도 보낼 수 있게 해주세요~",
    "오류 신고": "대회 신청 버튼 눌러도 아무 반응이 없어요",
    "사용법 질문": "아이폰인데 알림은 어떻게 켜요?",
    "회원권·계정 (넘김)": "다음주 여행 가서 5일만 홀딩 부탁드려요",
    "범위 밖 (넘김)": "오늘 저녁 7시 수업 자리 있나요?",
    "내용 부족 (넘김)": "알림",
}


@st.cache_resource
def graph():
    return agent.build()


def evidence_text(evidence):
    """처리에 실제로 읽은 부분만 보여 준다."""
    if evidence.startswith("docs/guide.md#"):
        return agent.chapters()[evidence.split("#", 1)[1]]
    if evidence.startswith("docs/"):
        return agent.doc(evidence.removeprefix("docs/"))
    return ""


def show(value):
    if isinstance(value, list):
        return "\n".join(f"- [ ] {v}" for v in value) or "-"
    return value or "-"


st.set_page_config(page_title="051 BOX 운영 요청 라우터", page_icon="🏋️")
st.title("🏋️ 051 BOX 운영 요청 라우터")
st.caption("운영자에게 들어온 요청을 나누고, 범주마다 다른 근거와 양식으로 정리합니다. "
           "회원권·계정, 범위 밖, 애매한 요청은 처리하지 않고 관리자에게 넘깁니다.")

for column, (name, sample) in zip(st.columns(3) + st.columns(3), EXAMPLES.items()):
    if column.button(name, width="stretch"):
        st.session_state["text"] = sample
        st.session_state["run"] = True

with st.form("request"):
    text = st.text_area("요청 내용", key="text", placeholder="예: 1RM 저장하면 오류 뜨고 안 올라가요")
    submitted = st.form_submit_button("분류하고 처리", type="primary")

if (submitted or st.session_state.pop("run", False)) and text.strip():
    try:
        with st.spinner("분류하고 처리하는 중…"):
            result = graph().invoke({"text": text.strip()})
    except Exception as error:  # 키 누락·네트워크 오류를 화면에 알린다
        st.error(f"처리하지 못했습니다: {type(error).__name__}. .env 의 OPENAI_API_KEY 와 네트워크를 확인하세요.")
        st.stop()

    a, b, c = st.columns(3)
    a.metric("고른 범주", agent.NAMES[result["label"]].replace("계정 요청", "계정"))
    b.metric("분류 확신도", f"{result['confidence']:.2f}", help=f"기준값 {agent.THRESHOLD} 미만이면 넘김")
    c.metric("넘기기 여부", "관리자 확인" if result["handoff"] else "자동 정리")

    if result["handoff"]:
        st.warning(f"**처리하지 않고 관리자에게 넘겼습니다.** 사유: {result['reason']}")
    else:
        st.success("처리 결과 초안입니다. 관리자가 확인한 뒤 사용하세요.")

    for key, value in result["output"].items():
        st.markdown(f"**{key}**")
        st.markdown(show(value))

    shown = evidence_text(result.get("evidence", "없음"))
    if shown:
        with st.expander(f"읽은 근거: {result['evidence']}"):
            st.markdown(shown)
    else:
        st.caption("읽은 근거: 없음")
