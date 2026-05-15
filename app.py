import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Smart Campus Assistant",
    page_icon="🎓",
    layout="centered"
)

# ---------- CSS DESIGN ----------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #eef2ff, #f8fafc);
}

.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
    color: #1e3a8a;
}

.sub-title {
    text-align: center;
    font-size: 17px;
    color: #475569;
    margin-bottom: 25px;
}

.chat-box {
    padding: 15px;
    border-radius: 18px;
    margin: 10px 0;
    max-width: 85%;
    font-size: 16px;
}

.user-msg {
    background-color: #2563eb;
    color: white;
    margin-left: auto;
    text-align: right;
}

.bot-msg {
    background-color: white;
    color: #0f172a;
    border: 1px solid #e2e8f0;
    margin-right: auto;
}

.card {
    background-color: white;
    padding: 18px;
    border-radius: 18px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    margin-top: 30px;
}
</style>
""", unsafe_allow_html=True)

# ---------- TITLE ----------
st.markdown('<div class="main-title">🎓 Smart Campus Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Ask me about admissions, fees, placements, hostel, transport, exams, and more.</div>', unsafe_allow_html=True)

# ---------- FAQ DATA ----------
faq_data = {
    "What courses are offered?": "Our college offers Computer Science, Information Technology, Electronics, Mechanical, Civil, Artificial Intelligence, and Data Science programs.",
    "What is the admission process?": "Admission is based on eligibility criteria, entrance marks, counseling process, and document verification.",
    "What documents are required for admission?": "You need mark sheets, transfer certificate, community certificate, passport-size photos, Aadhaar card, and entrance exam scorecard if applicable.",
    "What is the fee structure?": "The fee structure depends on the course and category. Students can contact the college office for exact fee details.",
    "Does the college provide hostel facilities?": "Yes, separate hostel facilities are available for boys and girls with food, security, and basic amenities.",
    "Are placements available?": "Yes, the placement cell conducts training, aptitude sessions, mock interviews, and campus recruitment drives.",
    "Which companies visit for placements?": "Companies from IT, core engineering, analytics, banking, and service sectors visit for campus recruitment.",
    "Is there a library?": "Yes, the college has a central library with textbooks, reference books, journals, magazines, and digital resources.",
    "Are scholarships available?": "Yes, scholarships are available based on merit, government schemes, category, and financial background.",
    "What is the exam pattern?": "The exam pattern includes internal tests, assignments, practical exams, projects, and semester examinations.",
    "Is transport available?": "Yes, college bus transport is available for different routes with fixed pickup and drop points.",
    "What are the college timings?": "The usual college timing is from 9:00 AM to 4:00 PM.",
    "Is there a canteen?": "Yes, the college has a hygienic canteen that provides snacks, meals, and beverages.",
    "Are sports facilities available?": "Yes, indoor and outdoor sports facilities are available for students.",
    "How can I contact the college office?": "You can contact the college office through the official phone number or visit the administrative office during working hours."
}

questions = list(faq_data.keys())
answers = list(faq_data.values())

vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

# ---------- CHATBOT FUNCTION ----------
def get_answer(user_question):
    user_vector = vectorizer.transform([user_question])
    similarity_scores = cosine_similarity(user_vector, question_vectors)

    best_match_index = similarity_scores.argmax()
    best_score = similarity_scores[0][best_match_index]

    if best_score < 0.2:
        return (
            "Sorry, I could not understand your question clearly. "
            "You can ask about admission, fees, hostel, placements, transport, exams, library, or scholarships.",
            best_score
        )

    return answers[best_match_index], best_score

# ---------- SESSION ----------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------- SIDEBAR ----------
with st.sidebar:
    st.title("📌 Quick Help")
    st.write("Click any question:")

    quick_questions = [
        "What courses are offered?",
        "What is the admission process?",
        "Are placements available?",
        "Does the college provide hostel facilities?",
        "What is the fee structure?",
        "Is transport available?"
    ]

    for q in quick_questions:
        if st.button(q):
            ans, score = get_answer(q)
            st.session_state.chat_history.append(("You", q))
            st.session_state.chat_history.append(("Bot", ans))

    st.markdown("---")
    st.write("Built using:")
    st.write("Python | Streamlit | NLP | TF-IDF")

# ---------- INPUT CARD ----------
st.markdown('<div class="card">', unsafe_allow_html=True)

user_input = st.text_input("💬 Type your question here:")

col1, col2 = st.columns([1, 1])

with col1:
    send = st.button("🚀 Send")

with col2:
    clear = st.button("🗑️ Clear Chat")

st.markdown('</div>', unsafe_allow_html=True)

if clear:
    st.session_state.chat_history = []

if send:
    if user_input.strip() == "":
        st.warning("Please enter a question.")
    else:
        bot_response, confidence = get_answer(user_input)

        st.session_state.chat_history.append(("You", user_input))
        st.session_state.chat_history.append(("Bot", bot_response))

# ---------- CHAT DISPLAY ----------
st.subheader("Conversation")

if len(st.session_state.chat_history) == 0:
    st.info("Start chatting by asking a college-related question.")

for sender, message in st.session_state.chat_history:
    if sender == "You":
        st.markdown(
            f'<div class="chat-box user-msg">🧑 <b>You:</b><br>{message}</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="chat-box bot-msg">🤖 <b>Campus Bot:</b><br>{message}</div>',
            unsafe_allow_html=True
        )

# ---------- FOOTER ----------
st.markdown(
    '<div class="footer">Smart Campus Assistant © 2026 | NLP Based FAQ Chatbot</div>',
    unsafe_allow_html=True
)