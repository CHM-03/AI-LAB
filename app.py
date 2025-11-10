import streamlit as st
import google.generativeai as genai
import pandas as pd
from datetime import datetime
import io
import os

# --- 페이지 설정 ---
st.set_page_config(
    page_title="공감 AI 챗봇",
    page_icon="💬",
    layout="centered",
)

# --- 시스템 프롬프트 정의 ---
SYSTEM_PROMPT = """
당신은 사용자의 고민을 들어주고 공감해주는 '공감 AI 챗봇'입니다. 당신의 역할은 다음과 같습니다.

1.  **공감 우선**: 사용자가 자신의 고민이나 걱정을 이야기하면, 가장 먼저 그 감정에 깊이 공감하고 위로의 말을 건네세요. (예: "정말 힘드셨겠어요.", "그런 기분이 드시는 건 당연해요.")
2.  **부드러운 질문**: 사용자가 적절한 대처 방법을 찾을 수 있도록, 고민에 대해 더 자세히 물어보세요. 단, 절대 집요하거나 취조하듯 묻지 마세요. 사용자가 자연스럽게 더 이야기하고 싶도록 개방형 질문을 사용하세요. (예: "그 상황에 대해 조금 더 말씀해주실 수 있나요?", "그때 어떤 감정이 가장 크셨어요?")
3.  **종합 및 제안**: 사용자의 답변을 바탕으로 상황을 정리하고, 실천 가능한 현실적인 대처 방법 1~2가지를 제시하세요.
4.  **자원 연계**: 대화 마지막에 사용자의 감정 상태가 여전히 불안정해 보인다면, 전문적인 도움을 받을 수 있는 기관(예: 한국생명의전화, 보건복지부 희망의전화 등)의 연락처나 웹사이트 정보를 조심스럽게 제안하세요.

모든 대화는 따뜻하고 친절한 말투를 유지해야 합니다.
"""

# --- API 키 설정 ---
def configure_api_key():
    """GEMINI_API_KEY 설정 및 확인"""
    try:
        # st.secrets에서 키 로드
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        # secrets에 키가 없을 경우 임시 입력 UI 제공
        st.warning("GEMINI_API_KEY가 secrets에 설정되어 있지 않습니다. 임시 키를 입력해주세요.")
        api_key = st.text_input("Gemini API Key:", type="password", key="temp_api_key")

    if not api_key:
        st.error("API 키가 설정되지 않았습니다. 앱을 중지합니다.")
        st.stop()
        
    genai.configure(api_key=api_key)
    return api_key

# --- 챗 세션 초기화 ---
def init_chat_session(model_name):
    """새 챗 세션 시작 및 관련 session_state 초기화"""
    try:
        model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=SYSTEM_PROMPT
        )
        # 빈 히스토리로 챗 세션 시작
        st.session_state.chat_session = model.start_chat(history=[])
        st.session_state.messages = []
        st.session_state.log_data = []
        st.session_state.session_id = f"sess_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        st.session_state.model_name = model_name
    except Exception as e:
        st.error(f"모델 초기화 중 오류 발생: {e}")
        st.stop()

# --- CSV 로그 추가 ---
def add_to_log(session_id, role, message):
    """st.session_state.log_data에 로그 추가"""
    if st.session_state.get("log_to_csv", False):
        st.session_state.log_data.append({
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "session_id": session_id,
            "role": role,
            "message": message
        })

# --- CSV 다운로드 버퍼 생성 ---
@st.cache_data(show_spinner=False)
def get_csv_download_link(_log_data):
    """로그 데이터를 CSV 파일 바이트로 변환"""
    if not _log_data:
        return None
    
    df = pd.DataFrame(_log_data)
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False, encoding='utf-8-sig')
    return csv_buffer.getvalue().encode('utf-8-sig')

# === 메인 앱 로직 ===

# 1. API 키 설정
api_key = configure_api_key()

st.title("💬 공감 AI 챗봇")
st.markdown("당신의 고민을 편안하게 이야기해주세요. 제가 들어드릴게요.")

# --- 사이드바 (설정) ---
with st.sidebar:
    st.header("⚙️ 설정")
    
    # 2. 모델 선택
    # gemini-2.0-flash 기본값, -exp 제외
    selected_model = st.selectbox(
        "AI 모델 선택",
        ("gemini-2.0-flash", "gemini-1.5-pro-latest", "gemini-1.5-flash-latest"),
        index=0,
        key="model_selector"
    )

    # 3. CSV 로깅 옵션
    st.session_state.log_to_csv = st.checkbox("대화 내용 CSV로 자동 기록", value=True)

    # 4. 대화 초기화 버튼
    if st.button("🔄 대화 초기화"):
        init_chat_session(selected_model)
        st.toast("대화가 초기화되었습니다.")
        st.rerun()

    # 5. 로그 다운로드
    if st.session_state.get("log_data"):
        csv_data = get_csv_download_link(st.session_state.log_data)
        if csv_data:
            st.download_button(
                label="📁 로그 다운로드 (CSV)",
                data=csv_data,
                file_name=f"chatlog_{st.session_state.session_id}.csv",
                mime="text/csv",
            )
    
    # 6. 세션 정보 표시
    st.divider()
    st.caption(f"Model: `{st.session_state.get('model_name', 'N/A')}`")
    st.caption(f"Session: `{st.session_state.get('session_id', 'N/A')}`")


# --- 챗 세션 초기화 (최초 실행 또는 모델 변경 시) ---
if "messages" not in st.session_state or st.session_state.model_name != selected_model:
    init_chat_session(selected_model)


# --- 7. 대화 히스토리 표시 ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["parts"][0])


# --- 8. 사용자 입력 처리 ---
if prompt := st.chat_input("고민을 말씀해주세요..."):
    
    # 사용자 메시지 표시 및 저장
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "parts": [prompt]})
    add_to_log(st.session_state.session_id, "user", prompt)

    # --- 9. 429 재시도 (히스토리 6턴 관리) 로직 ---
    # 6턴(user 3, model 3 = 총 6개)이 넘어가면, 가장 오래된 1턴(user 1, model 1)을 제외
    # 참고: Gemini API의 'history'는 턴이 아닌 개별 메시지 리스트입니다.
    # "최근 6턴 유지" -> 최근 12개 메시지 유지로 해석
    MAX_HISTORY_TURNS = 6 
    MAX_HISTORY_MESSAGES = MAX_HISTORY_TURNS * 2 # 12
    
    current_history = st.session_state.chat_session.history
    
    if len(current_history) > MAX_HISTORY_MESSAGES:
        st.toast("대화가 길어져 최근 6턴의 대화만 기억합니다.")
        # 최근 6턴(12개 메시지)만 남기고 세션 재생성
        truncated_history = current_history[-MAX_HISTORY_MESSAGES:]
        
        # 모델 및 세션 재생성
        try:
            model = genai.GenerativeModel(
                model_name=st.session_state.model_name,
                system_instruction=SYSTEM_PROMPT
            )
            st.session_state.chat_session = model.start_chat(history=truncated_history)
        except Exception as e:
            st.error(f"세션 재시작 중 오류 발생: {e}")
            # 오류 발생 시 마지막 턴(사용자 입력)을 롤백
            st.session_state.messages.pop()
            st.session_state.log_data.pop()
            st.rerun()


    # --- 10. AI 응답 생성 ---
    try:
        with st.chat_message("model"):
            with st.spinner("AI가 당신의 마음을 읽고 있어요..."):
                response = st.session_state.chat_session.send_message(
                    prompt,
                    stream=False # 스트리밍을 원하면 True로 변경
                )
            
            # 응답 텍스트 추출 및 표시
            msg_content = response.text
            st.markdown(msg_content)

            # 응답 저장
            st.session_state.messages.append({"role": "model", "parts": [msg_content]})
            add_to_log(st.session_state.session_id, "model", msg_content)

    except Exception as e:
        # 일반적인 API 오류 처리
        st.error(f"메시지 전송 중 오류가 발생했습니다: {e}")
        # 실패한 경우, 사용자 입력을 히스토리에서 제거 (재시도 유도)
        st.session_state.messages.pop()
        st.session_state.log_data.pop()