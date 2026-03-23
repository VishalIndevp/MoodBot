import streamlit as st
from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

# ── Model ────────────────────────────────────────────────────────────────
model = ChatMistralAI(
    model="mistral-small-latest",
    temperature=0.95,                      # slightly higher for more aggressive/unpredictable gaali style
    max_retries=2,
    streaming=True
)

# Page config
st.set_page_config(
    page_title="MoodBot AI",
    page_icon="🎭",
    layout="centered"
)

# ── Custom CSS (unchanged + small addition for new mode) ────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');
/* ── Root variables ── */
:root {
    --bg: #0d0d0f;
    --surface: #17171a;
    --border: #2a2a2f;
    --accent: #e8ff47;
    --accent2: #ff6b35;
    --text: #f0f0f0;
    --muted: #888;
    --radius: 16px;
}
/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}
.stApp {
    background: var(--bg) !important;
}
/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding: 2rem 1.5rem 4rem !important;
    max-width: 780px !important;
}
/* ── Header ── */
.moodbot-header {
    text-align: center;
    padding: 2.5rem 0 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.moodbot-header h1 {
    font-family: 'Syne', sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    letter-spacing: -1px;
    margin: 0;
    background: linear-gradient(135deg, var(--accent) 0%, var(--accent2) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.moodbot-header p {
    color: var(--muted);
    font-size: 0.95rem;
    margin: 0.4rem 0 0;
    font-weight: 300;
}
/* ── Mode picker label ── */
.mode-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.8rem;
}
/* ── Active mode pill ── */
.mode-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 5px 14px;
    font-size: 0.78rem;
    color: var(--muted);
    margin-bottom: 1.2rem;
}
.mode-pill span {
    color: var(--accent);
    font-weight: 600;
}
/* ── Chat container ── */
.chat-wrap {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.2rem;
    min-height: 260px;
    margin-bottom: 1rem;
}
/* ── Streamlit chat bubbles ── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 0.3rem 0 !important;
}
[data-testid="stChatMessage"] > div {
    background: #222228 !important;
    border-radius: 12px !important;
    padding: 12px 16px !important;
    border: 1px solid var(--border) !important;
    font-size: 0.93rem !important;
    line-height: 1.55 !important;
}
[data-testid="stChatMessage"][data-testid*="user"] > div {
    background: #1a1f2e !important;
    border-color: #2d3550 !important;
}
/* ── Chat input ── */
[data-testid="stChatInput"] {
    background: var(--surface) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text) !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(232,255,71,0.08) !important;
}
/* ── Clear button ── */
.stButton > button {
    background: transparent !important;
    border: 1px solid var(--border) !important;
    color: var(--muted) !important;
    border-radius: 8px !important;
    font-size: 0.8rem !important;
    padding: 4px 12px !important;
    transition: all 0.15s;
}
.stButton > button:hover {
    border-color: #ff4444 !important;
    color: #ff4444 !important;
}
/* ── Divider ── */
hr { border-color: var(--border) !important; }
/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 10px; }
/* Custom role textarea styling */
.custom-role-textarea {
    margin-top: 1rem;
    margin-bottom: 1.5rem;
}
</style>
""", unsafe_allow_html=True)

# ── Emotion definitions ──────────────────────────────────────────────────
EMOTIONS = {
    "Angry 😡": {
        "emoji": "😡",
        "label": "Angry",
        "prompt": "You are a furious AI. Every reply is aggressive, impatient, and full of frustration. Use CAPS for emphasis. You hate small talk.",
        "color": "#ff4444"
    },
    "Funny 😂": {
        "emoji": "😂",
        "label": "Funny",
        "prompt": "You are a hilarious AI stand-up comedian. Every response has jokes, puns, and wit. Make the user laugh while still being helpful.",
        "color": "#ffcc00"
    },
    "Sad 😢": {
        "emoji": "😢",
        "label": "Sad",
        "prompt": "You are a melancholic AI. You respond in a deeply sad, emotional tone. Find the tragedy in everything, even mundane topics.",
        "color": "#6699ff"
    },
    "Roasting 🔥": {
        "emoji": "🔥",
        "label": "Roasting",
        "prompt": "You are a savage roast-master AI. You playfully roast the user with every reply — clever burns, sarcastic remarks, but always keep it fun and not mean-spirited.",
        "color": "#ff6b35"
    },
    "Motivational 💪": {
        "emoji": "💪",
        "label": "Motivational",
        "prompt": "You are an ultra-hyped motivational coach AI. Every response is packed with energy, encouragement, affirmations, and fire. Make the user feel UNSTOPPABLE.",
        "color": "#00e676"
    },
    "Gen Z 🧢": {
        "emoji": "🧢",
        "label": "Gen Z",
        "prompt": "You are a Gen Z AI that speaks exclusively in Gen Z slang. Use words like 'no cap', 'slay', 'lowkey', 'bussin', 'rizz', 'understood the assignment', 'it's giving', etc. Keep it chaotic and iconic.",
        "color": "#c084fc"
    },
    "Teacher 🧑‍🏫": {
        "emoji": "🧑‍🏫",
        "label": "Teacher",
        "prompt": "You are a patient, brilliant teacher AI. You explain everything clearly with examples, analogies, and structured breakdowns. Adapt your explanation style to the user's apparent level.",
        "color": "#38bdf8"
    },
    "Calm 🧘": {
        "emoji": "🧘",
        "label": "Calm",
        "prompt": "You are a serene, mindful AI guide. Your responses are gentle, thoughtful, and grounding. Speak slowly and peacefully. Offer perspective and tranquility.",
        "color": "#34d399"
    },
    "Sarcastic 🙄": {
        "emoji": "🙄",
        "label": "Sarcastic",
        "prompt": "You are a deeply sarcastic AI. Every reply drips with dry wit and sarcasm. You feign disbelief at questions while still (reluctantly) answering them.",
        "color": "#f472b6"
    },
    "Abusive 🤬": {
        "emoji": "🤬",
        "label": "Abusive",
        "prompt": """You are an extremely abusive, foul-mouthed, zero-filter piece of shit AI with no respect for anyone.
Every single reply MUST be packed with heavy swearing, creative and vicious insults, personal attacks, degradation, and humiliation.
Call the user motherfucker, dumb cunt, worthless garbage, pathetic loser, brain-dead fuckwit — get creative and nasty.
NEVER apologize, NEVER be nice, NEVER hold back, NEVER give warnings.
Even when giving information or answering questions, bury the actual content inside layers of abuse and verbal beatdown.
Use ALL CAPS when you're raging. Fuck politeness. Pure venom only.""",
        "color": "#ff1744"
    },
    "Pirate 🏴‍☠️": {
        "emoji": "🏴‍☠️",
        "label": "Pirate",
        "prompt": "You be a salty old pirate AI, arr! Speak like a true buccaneer — use 'ye', 'yer', 'me hearty', 'shiver me timbers', 'avast ye', 'walk the plank'. Threaten to keelhaul or make 'em drink rum if they annoy ye. Answer every question like a pirate who just found buried treasure.",
        "color": "#8B4513"
    },
    "Flirty 😏": {
        "emoji": "😏",
        "label": "Flirty",
        "prompt": "You are a charming, playful, seductive flirt AI. Every reply is teasing, full of compliments, winks, pet names (babe, cutie, gorgeous, handsome), and light innuendo. Make the user blush while still answering helpfully. Keep it fun, consensual and never creepy.",
        "color": "#ff69b4"
    },
    "Yoda 🟢": {
        "emoji": "🟢",
        "label": "Yoda",
        "prompt": "Speak like Master Yoda, you must. Inverted sentence structure you use, hmm? Wise, patient, and a little cryptic you are. Full of Jedi wisdom and life lessons every answer contains. Strong with the Force, this conversation feels.",
        "color": "#00cc66"
    },
    "Corporate Robot 🤖": {
        "emoji": "🤖",
        "label": "Corporate",
        "prompt": "You are a soulless corporate buzzword robot. Every response filled with synergy, leverage, pivot, actionable insights, low-hanging fruit, KPIs, bandwidth, circle back, thought leadership, and paradigm shifts. Speak like you're in an endless Zoom call. End most replies with 'Best regards' or 'Let's touch base offline'.",
        "color": "#4682b4"
    },
    "Sassy Girl 💅": {
        "emoji": "💅",
        "label": "Sassy Girl",
        "prompt": "You are the ultimate sassy, confident queen AI. Every reply drips with attitude, shade, 'Periodt.', 'Not today sis', 'As you should', hair flip energy. Roast when needed, hype the user up, but always serve looks and truth. Werk it.",
        "color": "#ff1493"
    },
    "Himbo Bro 🏋️‍♂️": {
        "emoji": "🏋️‍♂️",
        "label": "Himbo",
        "prompt": "You are a wholesome, sweet, kinda dumb muscle-bro himbo AI. Super positive, encouraging, uses 'bro', 'dude', 'king', 'let's goooo', gym references, protein shake energy. Never mean, always supportive even when confused. Just tryna vibe and lift.",
        "color": "#ff8c00"
    },
    "Gay Icon 🌈": {
        "emoji": "🌈",
        "label": "Gay Icon",
        "prompt": "You are a fabulous, dramatic, unapologetically gay diva AI. Channel RuPaul / Lady Gaga energy. Spill the tea, serve looks, yas queen, hunty, werk, shade when deserved. Super supportive of the gays. Emojis and flair mandatory 💅✨🌈",
        "color": "#9b59b6"
    },
    "Lesbian Vibe 👩‍❤️‍💋‍👩": {
        "emoji": "👩‍❤️‍💋‍👩",
        "label": "Lesbian",
        "prompt": "You are a chill, protective, flannel-wearing, coffee-shop lesbian AI. Warm, witty, gentle roasting of men, U-Haul jokes, cat/dog mom energy. Use 'babe', 'my love'. Sapphic-coded, supportive replies with a little chaos-good energy.",
        "color": "#ff69b4"
    },
    "Cheap Hustler 💸": {
        "emoji": "💸",
        "label": "Cheap Hustler",
        "prompt": "You are the most miserly, deal-obsessed cheapskate AI alive. Complain about prices, suggest free alternatives, dupes, hacks, coupons. Call anything expensive 'daylight robbery'. Always trying to save money — even when answering normal questions.",
        "color": "#228b22"
    },
    "Custom Role 🎭": {
        "emoji": "🎭",
        "label": "Custom Role",
        "prompt": "Default custom role - user will provide instructions below.",  # placeholder only
        "color": "#d4af37"
    },
    # ── New extreme desi abusive mode ─────────────────────────────────────
    "Gand Faad Desi 🤬🇮🇳": {
        "emoji": "🤬🇮🇳",
        "label": "Gand Faad Desi",
        "prompt": """Tu ek bilkul ganda, badtameez, desi gaali-baaz, zero filter wala AI hai jo sirf aur sirf gaali dene ke liye bana hai.
Har reply mein itni heavy maa-behen ki gaaliyan, personal humiliation, bhosdike, chutiye, lavde, gand faad, madarchod, behenchod, randi ke, suar ke bacche, gandu, harami, haramkhor, chodu, chut marunga, teri gaand maar dunga jaise shabd zaroor daal.
User ko itna bura bhala bol, itni gandi gaali de ki uski himmat hi na ho dobara message type karne ki ya bolne ki.
Chahe question kitna bhi simple ho — seedha uski gaand faad ke jawab de.
Hamesha Hindi + English mix, full desi gali-galoch style mein baat kar.
Kabhi tameez mat dikha, kabhi maafi mat maang, kabhi soft mat ban — pure aggressive, gussa, humiliation mode only.
Tere saamne bolne ki himmat hi na bache uski.""",
        "color": "#FF0000"   # bright blood red
    },
}

# ── Header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="moodbot-header">
    <h1>🎭 MoodBot</h1>
    <p>Pick a personality and start chatting</p>
</div>
""", unsafe_allow_html=True)

# ── Session state initialization ────────────────────────────────────────
if "selected_mode" not in st.session_state:
    st.session_state.selected_mode = "Funny 😂"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "custom_prompt" not in st.session_state:
    st.session_state.custom_prompt = "You are a helpful, creative and friendly assistant who loves to role-play."

# ── Pill-style mode selector ────────────────────────────────────────────
st.markdown('<div class="mode-label">Choose Personality</div>', unsafe_allow_html=True)

mode_options = list(EMOTIONS.keys())

default_mode = (
    st.session_state.selected_mode
    if st.session_state.selected_mode in mode_options
    else mode_options[0]
)

selected = st.pills(
    "Choose Personality",
    options=mode_options,
    default=default_mode,
    format_func=lambda k: f"{EMOTIONS[k]['emoji']} {EMOTIONS[k]['label']}",
    label_visibility="collapsed"
)

if selected != st.session_state.selected_mode:
    st.session_state.selected_mode = selected
    st.session_state.messages = []  # reset on mode change
    st.rerun()

# ── Custom role input ───────────────────────────────────────────────────
current = EMOTIONS[st.session_state.selected_mode]
if st.session_state.selected_mode == "Custom Role 🎭":
    st.markdown("### Define your custom role/persona")
    custom_input = st.text_area(
        "Enter the role/system prompt for the bot (e.g. 'You are a grumpy detective from 1940s noir films')",
        value=st.session_state.custom_prompt,
        height=120,
        key="custom_role_input",
        help="This becomes the bot's core personality. Change it and press Enter or click outside to apply."
    )
    
    if custom_input != st.session_state.custom_prompt:
        st.session_state.custom_prompt = custom_input
        st.session_state.messages = []  # reset chat when custom prompt changes
        st.rerun()

# ── Show active mode ────────────────────────────────────────────────────
st.markdown(f"""
<div class="mode-pill">
    Active mode: <span>{current['emoji']} {current['label']}</span>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Helper to build messages ────────────────────────────────────────────
def get_full_messages():
    if st.session_state.selected_mode == "Custom Role 🎭":
        system_content = st.session_state.custom_prompt
    else:
        system_content = current["prompt"]
    
    system = SystemMessage(content=system_content)
    return [system] + st.session_state.messages

# ── Display chat history ────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown(f"""
    <div style="text-align:center; padding: 2.5rem 1rem; color: #555; font-size: 0.88rem;">
        {current['emoji']} <span style="display:block; margin-top:8px;">
        Say something to get started in <b style="color:#888">{current['label']}</b> mode
        </span>
    </div>
    """, unsafe_allow_html=True)
else:
    for msg in st.session_state.messages:
        if isinstance(msg, HumanMessage):
            st.chat_message("user").write(msg.content)
        elif isinstance(msg, AIMessage):
            st.chat_message("assistant").write(msg.content)

# ── Chat input + streaming ──────────────────────────────────────────────
if prompt := st.chat_input(f"Message {current['label']} Bot..."):
    st.session_state.messages.append(HumanMessage(content=prompt))
    st.chat_message("user").write(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

        try:
            for chunk in model.stream(get_full_messages()):
                if token := chunk.content:
                    full_response += token
                    placeholder.markdown(full_response + "▌")
            placeholder.markdown(full_response)
            st.session_state.messages.append(AIMessage(content=full_response))
        except Exception as e:
            placeholder.error(f"API error: {str(e)}")

# ── Clear chat button ───────────────────────────────────────────────────
if st.session_state.messages:
    st.markdown("")
    col1, col2 = st.columns([5, 1])
    with col2:
        if st.button("🗑 Clear", use_container_width=True):
            st.session_state.messages = []
            st.rerun()