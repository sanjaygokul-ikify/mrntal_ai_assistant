"""
Mental AI — Local LLM Engine
Uses LLaMA 3.2 1B running entirely on CPU via llama-cpp-python.

Install:  pip install llama-cpp-python
Download: https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF
File:     Llama-3.2-1B-Instruct-Q4_K_M.gguf
Save to:  mental_ai_assistant/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf
"""

import os, time
from response_engine import build_response as fallback_response, fuse_emotions

BASE_DIR = r"C:\Users\Sanjay Gokul\OneDrive\Desktop\mental_ai_assistant"
MODEL_PATH = os.path.join(BASE_DIR, "models", "Llama-3.2-1B-Instruct-Q4_K_M.gguf")

N_CTX = 2048
MAX_TOKENS = 100
TEMPERATURE = 0.7
TOP_P = 0.9
N_THREADS = 4

CONFIDENCE_THRESHOLD = 0.42
NEG_EMOTIONS = {"sad", "angry", "fear", "disgust"}
SYNONYMS = {
    "frustrated": "angry",
    "irritated": "angry",
    "annoyed": "angry",
    "anxious": "fear",
    "nervous": "fear",
    "worried": "fear",
    "scared": "fear",
    "exhausted": "sad",
    "overwhelmed": "sad",
    "depressed": "sad",
    "lonely": "sad",
    "upset": "sad",
    "heartbroken": "sad",
    "miserable": "sad",
    "hopeless": "sad",
    "excited": "happy",
    "grateful": "happy",
    "relieved": "happy",
    "joy": "happy",
    "love": "happy",
    "content": "happy",
}

llm = None


def load_llm():
    global llm
    if not os.path.exists(MODEL_PATH):
        print(f"✗ LLM model not found at:\n  {MODEL_PATH }")
        print(f"  Download Llama-3.2-1B-Instruct-Q4_K_M.gguf from:")
        print(f"  https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF")
        print(f"  Using rule-based fallback until then.")
        return False
    try:
        from llama_cpp import Llama

        print("Loading LLM... (~5 seconds)")
        llm = Llama(
            model_path=MODEL_PATH,
            n_ctx=N_CTX,
            n_threads=N_THREADS,
            n_gpu_layers=0,
            verbose=False,
        )
        print("✓ LLM loaded    (LLaMA 3.2 1B — fully local)")
        return True
    except ImportError:
        print("✗ llama-cpp-python not installed. Run: pip install llama-cpp-python")
        return False
    except Exception as e:
        print(f"✗ LLM load error: {e }")
        return False


SYSTEM_PROMPT = (
    "You are Mental AI, a warm and caring friend who listens and supports people emotionally. "
    "Reply in 1-2 short sentences only. Never use lists or bullet points. "
    "Sound human and natural, not like a therapist or robot. "
    "Ask one focused follow-up question when appropriate. "
    "Never repeat phrases like 'I understand' or 'I'm sorry to hear that'."
)


def build_prompt(
    user_message,
    fused_emotion,
    conversation_history,
    text_emotion=None,
    text_conf=0.0,
    face_emotion=None,
    face_conf=0.0,
):

    e = SYNONYMS.get(str(fused_emotion or "neutral"), str(fused_emotion or "neutral"))
    emotion_hint = ""
    if e and e != "neutral":
        emotion_hint = f" The person seems to be feeling {e }."

    if (
        text_emotion in ("happy", "neutral")
        and face_emotion in ("sad", "angry", "fear")
        and (face_conf or 0) >= 0.52
    ):
        emotion_hint += " They may be hiding how they really feel."

    messages = [{"role": "system", "content": SYSTEM_PROMPT + emotion_hint}]

    for turn in (conversation_history or [])[-6:]:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": user_message})

    prompt = "<|begin_of_text|>"
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        prompt += f"<|start_header_id|>{role }<|end_header_id|>\n\n{content }<|eot_id|>"
    prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"

    return prompt


def generate_response(
    user_message,
    fused_emotion,
    conversation_history=None,
    text_emotion=None,
    text_conf=0.0,
    face_emotion=None,
    face_conf=0.0,
):
    """
    Generate response using LLM. Falls back to rule-based if LLM unavailable.
    Returns (reply_text, source) where source = "llm" or "fallback"
    """

    if llm is None:
        reply = fallback_response(
            user_message,
            fused_emotion,
            emotion_history=[m.get("emotion") for m in (conversation_history or [])],
            text_emotion=text_emotion,
            text_conf=text_conf,
            face_emotion=face_emotion,
            face_conf=face_conf,
        )
        return reply, "fallback"

    try:
        prompt = build_prompt(
            user_message,
            fused_emotion,
            conversation_history or [],
            text_emotion,
            text_conf,
            face_emotion,
            face_conf,
        )

        start = time.time()
        output = llm(
            prompt,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            stop=["<|eot_id|>", "<|start_header_id|>", "\nUser:", "\nHuman:"],
            echo=False,
        )
        elapsed = time.time() - start

        reply = output["choices"][0]["text"].strip()

        for tok in ["<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>"]:
            reply = reply.replace(tok, "").strip()

        if not reply or len(reply) < 4:
            raise ValueError("Empty LLM response")

        sentences = [
            s.strip()
            for s in reply.replace("?", "?.").replace("!", "!.").split(".")
            if s.strip()
        ]
        if len(sentences) > 2:
            reply = ". ".join(sentences[:2])
            if not reply.endswith(("?", "!", ".")):
                reply += "."

        print(f"LLM: {elapsed :.1f}s")
        return reply, "llm"

    except Exception as e:
        print(f"LLM error: {e } — fallback")
        reply = fallback_response(
            user_message,
            fused_emotion,
            emotion_history=[m.get("emotion") for m in (conversation_history or [])],
            text_emotion=text_emotion,
            text_conf=text_conf,
            face_emotion=face_emotion,
            face_conf=face_conf,
        )
        return reply, "fallback"
