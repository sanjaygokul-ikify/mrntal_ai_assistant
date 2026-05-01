"""
Mental AI — Local Response Engine (100% local, no APIs)
Clean rebuild — simple, reliable, warm responses.
"""

import re, random

CONFIDENCE_THRESHOLD = 0.42
NEG_EMOTIONS = {"sad", "angry", "fear", "disgust"}

SYNONYMS = {
    "frustrated": "angry",
    "irritated": "angry",
    "annoyed": "angry",
    "furious": "angry",
    "mad": "angry",
    "pissed": "angry",
    "anxious": "fear",
    "nervous": "fear",
    "worried": "fear",
    "scared": "fear",
    "terrified": "fear",
    "exhausted": "sad",
    "overwhelmed": "sad",
    "depressed": "sad",
    "lonely": "sad",
    "upset": "sad",
    "heartbroken": "sad",
    "miserable": "sad",
    "hopeless": "sad",
    "devastated": "sad",
    "excited": "happy",
    "grateful": "happy",
    "relieved": "happy",
    "joy": "happy",
    "love": "happy",
    "content": "happy",
    "proud": "happy",
    "stress": "sad",
    "anger": "angry",
    "sadness": "sad",
    "grief": "sad",
    "guilt": "sad",
}

SUBJECT_PATTERNS = [
    (r"\bmy (boss|manager|supervisor|coworker|colleague)\b", "boss", "work"),
    (r"\bmy (job|work|office|workplace|career)\b", "job", "work"),
    (r"\b(exam|test|assignment|homework|grades?|semester)\b", "exam", "school"),
    (r"\b(college|university|school|class|teacher|professor)\b", "school", "school"),
    (r"\bmy (girlfriend|boyfriend|partner|gf|bf)\b", "partner", "relationship"),
    (r"\b(breakup|broke up|dumped|cheated|cheating)\b", "breakup", "relationship"),
    (
        r"\bmy (mom|dad|father|mother|parents?|family|sister|brother)\b",
        "family",
        "family",
    ),
    (r"\b(money|broke|bills|rent|debt|loan|afford|salary)\b", "money", "money"),
    (r"\b(alone|lonely|isolated|no friends|nobody)\b", "loneliness", "loneliness"),
    (r"\b(future|career|direction|purpose|lost|confused)\b", "future", "future"),
    (r"\b(anxiety|panic|panic attack|mental health|therapy)\b", "anxiety", "health"),
    (r"\b(sleep|insomnia)\b", "sleep", "health"),
]


def extract_topic(text):
    t = text.lower()
    for pattern, subject, topic in SUBJECT_PATTERNS:
        if re.search(pattern, t):
            return subject, topic
    return None, None


SMALL_TALK = [
    (
        r"^(hey|hi|hello|hii|heyy|yo|sup|hola|howdy)[\s!?.]*$",
        [
            "Hey! How are you doing?",
            "Hey, what's going on with you today?",
            "Hi! How are you feeling?",
        ],
    ),
    (
        r"how\s*(are\s*you|r\s*u|are\s*u|r\s*you|you\s*doing|u\s*doin|u\s*doing)",
        [
            "I'm good! But honestly — how are you really doing?",
            "Doing well! What about you though?",
            "Pretty good. What's going on with you?",
        ],
    ),
    (
        r"what\s*'?s\s*up|wassup|wsp|wyd",
        [
            "Not much! What's on your mind?",
            "Just here. How are you doing?",
            "All good. What's going on with you?",
        ],
    ),
    (
        r"^(nice|cool|awesome|wow|great|amazing|bro|dude|lol|haha|lmao|omg)[\s!?.]*$",
        [
            "Ha! What's been going on with you today?",
            "Right! How are you feeling overall?",
        ],
    ),
    (
        r"thank(s| you)|ty|thx",
        ["Of course — I'm here whenever.", "Anytime. How are you feeling right now?"],
    ),
    (
        r"^(good night|gn|goodnight|bye|goodbye|see you|cya)[\s!?.]*$",
        ["Take care! Come back anytime.", "Good night! Hope tomorrow feels easier."],
    ),
    (
        r"^(idk|i don't know|i dont know)$",
        [
            "That's okay — you don't have to have it figured out. What are you feeling right now?",
            "No worries. Sometimes just talking helps. What's been on your mind?",
        ],
    ),
    (
        r"i'?m?\s*(fine|okay|ok|alright)[\s!?.]*$",
        [
            "You sure? You can tell me what's really going on.",
            "Okay! Anything on your mind though?",
        ],
    ),
]

CONFLICT = {
    ("neutral", "sad"): [
        "You say you're okay, but you seem a little down. What's really going on?",
        "I can tell something's on your mind. You don't have to pretend.",
        "You sure you're okay? I'm here if something's bothering you.",
    ],
    ("neutral", "angry"): [
        "You seem a bit tense. Something on your mind?",
        "I notice you might be a little frustrated. What's going on?",
    ],
    ("neutral", "fear"): [
        "You seem a bit anxious. What's worrying you?",
        "Something on your mind? You seem a little uneasy.",
    ],
    ("happy", "sad"): [
        "You seem upbeat but something feels off. Everything really okay?",
        "I hear you saying things are good, but are they really?",
    ],
    ("happy", "angry"): ["You seem a bit fired up. What's going on?"],
}

ACK = {
    "sad": [
        "That sounds really hard.",
        "I hear you.",
        "I'm sorry.",
        "That's a lot.",
        "Ugh, that's rough.",
    ],
    "angry": [
        "That sounds so frustrating.",
        "Ugh, that's annoying.",
        "That makes sense.",
        "I'd be upset too.",
    ],
    "fear": [
        "That sounds scary.",
        "That's a lot to have on your mind.",
        "I hear you.",
        "That sounds really stressful.",
    ],
    "happy": ["That's great!", "I love that.", "Really good to hear."],
    "disgust": ["Yeah that sounds awful.", "Ugh, seriously."],
    "surprise": ["Oh wow.", "Wait, really?"],
    "neutral": ["", "", "Got it.", ""],
}

FIRST_TURN = {
    "sad": [
        "Hey, I'm here. What's been going on?",
        "That sounds really heavy. Do you want to talk about it?",
        "I'm sorry you're feeling this way. What happened?",
        "That's a lot to carry. What's going on?",
    ],
    "angry": [
        "That sounds really frustrating. What happened?",
        "I'd be upset too. Walk me through it.",
        "Ugh, what's going on?",
        "That's valid — what set this off?",
    ],
    "fear": [
        "That sounds scary. What's been worrying you?",
        "I hear you — that sounds stressful. What's going on?",
        "What feels most overwhelming right now?",
        "You're not alone. What's on your mind?",
    ],
    "happy": [
        "That's really good to hear! What's been going well?",
        "Love that energy — what happened?",
        "Tell me more! What's been lifting your mood?",
    ],
    "disgust": [
        "Sounds like something really got to you. What happened?",
        "That sounds genuinely unpleasant. Want to talk about it?",
    ],
    "surprise": [
        "Oh wow — good surprise or bad?",
        "Wait really? Tell me what happened.",
    ],
    "neutral": [
        "What's been on your mind?",
        "How are you really doing today?",
        "Anything you want to talk about?",
        "What's been going on with you lately?",
    ],
}

FOLLOWUP = {
    "work": {
        "sad": [
            "Has this been building up for a while, or did something specific happen?",
            "Is it the work itself or the people that's draining you?",
            "What's the hardest part of it right now?",
        ],
        "angry": [
            "Is this a one-time thing with your boss or has it been ongoing?",
            "What exactly happened?",
            "Have you been able to say anything to them?",
        ],
        "fear": [
            "Is it one specific thing about work worrying you, or the whole situation?",
            "What are you most afraid is going to happen?",
        ],
        "neutral": ["What's been going on at work lately?"],
    },
    "school": {
        "sad": [
            "Is it one subject pulling everything down, or everything at once?",
            "What's the biggest thing stressing you out about school?",
        ],
        "fear": [
            "When's the exam? How much time do you have?",
            "Is it one subject or multiple things piling up?",
        ],
        "angry": ["What happened — is it the workload or something with a teacher?"],
        "neutral": ["What's been happening with school lately?"],
    },
    "relationship": {
        "sad": [
            "How long were you together?",
            "Was this something that built up or did it come out of nowhere?",
            "What's the hardest part right now — missing them or the way it ended?",
        ],
        "angry": [
            "What did they do? Walk me through it.",
            "Have you talked to them about this?",
        ],
        "fear": ["What are you most scared of losing?"],
        "neutral": ["What's been happening between you two?"],
    },
    "family": {
        "sad": [
            "Is it one person making things hard or the whole situation?",
            "Has it always been like this or is something new happening?",
        ],
        "angry": ["What happened? Is this ongoing?"],
        "neutral": ["What's been going on at home?"],
    },
    "loneliness": {
        "sad": [
            "Has it been like this for a while?",
            "Is there anyone you feel even slightly close to right now?",
            "Is there someone specific you wish you could talk to?",
        ],
        "neutral": ["What's been making you feel this way?"],
    },
    "money": {
        "sad": [
            "Is this a sudden thing or has it been building?",
            "What's the most pressing thing financially right now?",
        ],
        "fear": ["What's the main thing you're worried about right now?"],
        "neutral": ["What's the situation with money right now?"],
    },
    "future": {
        "fear": [
            "What feels most uncertain right now?",
            "Is there a specific decision you're trying to make?",
        ],
        "sad": [
            "When did you start feeling this lost?",
            "Is there anything — even small — that you still feel drawn to?",
        ],
        "neutral": ["What's been taking up the most headspace about the future?"],
    },
    "health": {
        "sad": [
            "How long has this been going on?",
            "Are you getting any support with it?",
        ],
        "fear": [
            "Is this something new or ongoing?",
            "Have you been able to talk to anyone about it?",
        ],
        "neutral": ["What's been going on with your health?"],
    },
    "anxiety": {
        "fear": [
            "When does it hit you hardest — specific situations or kind of random?",
            "What helps you even a little when it comes on?",
        ],
        "sad": [
            "Anxiety and low mood together is really exhausting. How long has this been?"
        ],
        "neutral": ["What's been triggering it lately?"],
    },
    "sleep": {
        "sad": [
            "How long have you been sleeping badly?",
            "Is your mind racing when you try to sleep?",
        ],
        "neutral": ["What's been keeping you up?"],
    },
}

DEEPENING = {
    "sad": [
        "That's a lot. How are you holding up day to day with all this?",
        "What's been the hardest moment in all of this?",
        "What do you need most right now?",
        "When things feel this heavy, what usually helps you — even a little?",
    ],
    "angry": [
        "Has this changed how you feel about the whole situation?",
        "What do you actually want to happen from here?",
        "Have you been able to get any of this off your chest?",
    ],
    "fear": [
        "What's the worst case scenario you keep playing out in your head?",
        "What would make you feel even a little bit better about this?",
        "How much headspace is this taking up for you right now?",
    ],
    "happy": [
        "That's genuinely great. What else has been good?",
        "I love that. You deserve it.",
    ],
    "neutral": [
        "What else has been going on?",
        "Is there something specific on your mind right now?",
    ],
}

ESCALATION = [
    "I've noticed things have been really heavy for you lately. How are you actually holding up?",
    "You've been carrying a lot in this conversation. Is there anything that would help right now?",
    "💜 It sounds like it's been a genuinely hard stretch. I'm right here.",
    "That's been a lot of hard feelings in a row. What does support look like for you right now?",
]


class Memory:
    def __init__(self):
        self.reset()

    def reset(self):
        self.turn = 0
        self.topic = None
        self.subject = None
        self.emotions = []
        self.escalated = False

    def update(self, emotion, topic, subject):
        self.turn += 1
        self.emotions.append(emotion)
        if topic and not self.topic:
            self.topic, self.subject = topic, subject

    def neg_streak(self, n=3):
        return sum(1 for e in self.emotions[-n:] if e in NEG_EMOTIONS) >= n


_mem = Memory()


def reset_memory():
    _mem.reset()


def build_response(
    user_text,
    fused_emotion,
    emotion_history=None,
    text_emotion=None,
    text_conf=0.0,
    face_emotion=None,
    face_conf=0.0,
):

    text_clean = (user_text or "").strip()
    text_lower = text_clean.lower()

    emotion = SYNONYMS.get(
        str(fused_emotion or "neutral").lower(), str(fused_emotion or "neutral").lower()
    )
    if emotion not in FIRST_TURN:
        emotion = "neutral"

    subject, topic = extract_topic(text_clean)
    _mem.update(emotion, topic, subject)

    if len(text_clean.split()) <= 6:
        for pattern, replies in SMALL_TALK:
            if re.search(pattern, text_lower):
                return random.choice(replies)

    if (
        text_emotion
        and face_emotion
        and face_conf >= 0.52
        and text_conf >= CONFIDENCE_THRESHOLD
    ):
        tn = SYNONYMS.get(text_emotion, text_emotion)
        fn = SYNONYMS.get(face_emotion, face_emotion)
        if tn != fn and (tn, fn) in CONFLICT:
            return random.choice(CONFLICT[(tn, fn)])

    if _mem.neg_streak(3) and not _mem.escalated:
        _mem.escalated = True
        return random.choice(ESCALATION)

    current_topic = topic or _mem.topic

    def ack_plus(q):
        a = random.choice(ACK.get(emotion, [""]))
        return f"{a } {q }".strip() if a else q

    if _mem.turn >= 3 and current_topic:
        return ack_plus(random.choice(DEEPENING.get(emotion, DEEPENING["neutral"])))

    if _mem.turn >= 2 and current_topic:
        tmap = FOLLOWUP.get(current_topic, {})
        pool = tmap.get(emotion) or tmap.get("neutral")
        if pool:
            return ack_plus(random.choice(pool))

    if current_topic:
        tmap = FOLLOWUP.get(current_topic, {})
        pool = tmap.get(emotion) or tmap.get("neutral")
        if pool:
            return ack_plus(random.choice(pool))

    return random.choice(FIRST_TURN.get(emotion, FIRST_TURN["neutral"]))


def fuse_emotions(text_emotion, text_conf, face_emotion, face_conf):
    te = text_emotion if (text_conf or 0) >= CONFIDENCE_THRESHOLD else None
    fe = face_emotion if (face_conf or 0) >= CONFIDENCE_THRESHOLD else None
    if te and not fe:
        return te
    if fe and not te:
        return fe
    if not te and not fe:
        return "neutral"
    if te == fe:
        return te
    tw = (text_conf or 0) * (1.4 if te in NEG_EMOTIONS else 1.0)
    fw = (face_conf or 0) * (1.4 if fe in NEG_EMOTIONS else 1.0)
    return te if tw >= fw else fe
