import random

CONFIDENCE_THRESHOLD = 0.40


def fuse_emotions(text_emotion, text_conf, face_emotion, face_conf):
    te = text_emotion if (text_conf or 0) >= CONFIDENCE_THRESHOLD else None
    fe = face_emotion if (face_conf or 0) >= CONFIDENCE_THRESHOLD else None

    if te and not fe:
        return te
    if fe and not te:
        return fe
    if not te and not fe:
        return "neutral"
    if str(te).lower() == str(fe).lower():
        return te

    PRIORITY = {"sad", "angry", "fear", "disgust"}
    tw = (text_conf or 0) * (1.4 if str(te).lower() in PRIORITY else 1.0)
    fw = (face_conf or 0) * (1.4 if str(fe).lower() in PRIORITY else 1.0)
    return te if tw >= fw else fe


SYNONYMS = {
    "frustrated": "angry",
    "irritated": "angry",
    "annoyed": "angry",
    "anxious": "fear",
    "nervous": "fear",
    "worried": "fear",
    "exhausted": "sad",
    "overwhelmed": "sad",
    "depressed": "sad",
    "lonely": "sad",
    "upset": "sad",
    "excited": "happy",
    "grateful": "happy",
    "relieved": "happy",
    "joy": "happy",
    "stress": "sad",
}


RESPONSES = {
    "happy": [
        "That's really good to hear 😊 What's been making things feel good?",
        "I can feel that energy! What's going well for you right now?",
        "Love that! Tell me more about what's been lifting your mood.",
        "That's great — seriously. What happened?",
        "You seem in a really good place. What's been going on?",
    ],
    "sad": [
        "Hey, I'm here. What's been weighing on you? 💙",
        "That sounds really heavy. Want to talk about it?",
        "You don't have to carry this alone — what's going on?",
        "I hear you. What's been making things feel hard lately?",
        "Take your time. I'm listening.",
        "That makes sense to feel this way. What happened?",
    ],
    "angry": [
        "That sounds really frustrating. What happened?",
        "I'd be upset too. Tell me what's going on.",
        "That's valid — what set this off?",
        "Sounds like something really got to you. What's going on?",
        "I hear that frustration. What happened?",
    ],
    "fear": [
        "That sounds really scary. What's been worrying you?",
        "You're not alone in this. What's on your mind?",
        "I'm here — what's making you feel this way?",
        "Let's slow down. What feels overwhelming right now?",
        "I hear you. What's the thing that's scaring you most?",
    ],
    "disgust": [
        "Something clearly got to you. What happened?",
        "That sounds like it really bothered you — want to talk about it?",
        "I can tell something's off. What's going on?",
    ],
    "surprise": [
        "Oh wow — good surprise or bad? Tell me what happened!",
        "That sounds unexpected! What's going on?",
        "I want to hear about this — what happened?",
    ],
    "neutral": [
        "Hey! How's your day going?",
        "What's on your mind today?",
        "I'm here — how are you really doing?",
        "How's everything been lately?",
        "What's been going on with you?",
        "Anything you want to talk about?",
    ],
}


PATTERN_NOTES = [
    " 💜 You've been going through a lot lately — please be kind to yourself.",
    " You've had a rough stretch recently. I'm here with you.",
    " 💙 That's a lot to carry. It's okay to lean on someone.",
]


def get_response(emotion, user_text, emotion_history):
    emotion = str(emotion).lower() if emotion else "neutral"
    emotion = SYNONYMS.get(emotion, emotion)

    pool = RESPONSES.get(emotion, RESPONSES["neutral"])
    reply = random.choice(pool)

    neg = {"sad", "angry", "fear", "disgust"}
    neg_count = sum(1 for e in (emotion_history or [])[-5:] if e in neg)
    if neg_count >= 3:
        reply += random.choice(PATTERN_NOTES)

    return reply
