"""End-to-end smoke against the live backend.

Drives the real pipeline over the refactored modules: ASR transcribe -> voiceprint
resolve + decision evaluate -> direct-LLM chat -> TTS stream. Each stage is
independent; a failure prints but does not abort the rest.
"""

import struct
import sys
import wave

import httpx

BASE = "http://localhost:8000"
WAV = "voiceprint-service/models/models/iic--speech_campplus_sv_zh-cn_16k-common/snapshots/v1.0.0/examples/speaker1_a_cn_16k.wav"

def load_float32(path):
    with wave.open(path, "rb") as w:
        n = w.getnchannels()
        sw = w.getsampwidth()
        fr = w.getframerate()
        frames = w.readframes(w.getnframes())
    assert n == 1 and sw == 2 and fr == 16000, (n, sw, fr)
    pcm16 = struct.unpack(f"<{len(frames)//2}h", frames)
    return struct.pack(f"<{len(pcm16)}f", *(s / 32768.0 for s in pcm16))

def main():
    audio = load_float32(WAV)
    print(f"audio bytes={len(audio)} (~{len(audio)//4/16000:.1f}s)")
    c = httpx.Client(base_url=BASE, timeout=90.0)
    ok = {}

    s = c.post("/api/session/start")
    sid = s.json()["session_id"]
    ok["session/start"] = s.status_code == 200
    print(f"[1] session/start -> 200 session_id={sid[:8]}")

    # transcribe (raw float32 body)
    try:
        r = c.post("/api/transcribe", params={"session_id": sid},
                   content=audio, headers={"Content-Type": "application/octet-stream"})
        ok["transcribe"] = r.status_code == 200
        txt = (r.json().get("text") or "").strip()
        print(f"[2] transcribe -> {r.status_code} text={txt[:60]!r}")
    except Exception as e:
        ok["transcribe"] = False; print(f"[2] transcribe FAILED: {e}")

    # begin turn
    t = c.post(f"/api/session/{sid}/turns", json={"source": "vad", "assistant_speaking": False})
    turn_id = t.json()["turn_id"]
    ok["turns/begin"] = t.status_code == 200
    print(f"[3] begin_turn -> 200 turn_id={turn_id[:8]}")

    # evaluate: force wake via kws_detected so a fresh speaker joins + gets replied
    try:
        e = c.post(f"/api/session/{sid}/turns/{turn_id}/evaluate",
                   data={"text": "志玲你好", "language": "zh",
                         "kws_detected": "true", "kws_keyword": "志玲"},
                   files={"audio": ("u.pcm", audio, "application/octet-stream")})
        ej = e.json()
        ok["evaluate"] = e.status_code == 200
        print(f"[4] evaluate -> {e.status_code} should_reply={ej.get('should_reply')} "
              f"joined={ej.get('joined_session')} created={ej.get('speaker',{}).get('created')} "
              f"decision_respond={ej.get('response_type')}")
    except Exception as ex:
        ok["evaluate"] = False; print(f"[4] evaluate FAILED: {ex}")

    # chat (direct-LLM agent)
    reply = ""
    try:
        ch = c.post("/api/chat", json={"session_id": sid, "turn_id": turn_id})
        ok["chat"] = ch.status_code == 200
        cj = ch.json()
        reply = cj.get("reply", "")
        print(f"[5] chat -> {ch.status_code} reply={reply[:50]!r} "
              f"instruction={cj.get('tts_instruction','')[:30]!r}")
    except Exception as ex:
        ok["chat"] = False; print(f"[5] chat FAILED: {ex}")

    # tts (streaming PCM)
    try:
        tts = c.post("/api/tts", json={"text": reply or "志玲在的，有什么可以帮你？"})
        body = tts.content
        sr = tts.headers.get("x-sample-rate", "?")
        rid = tts.headers.get("x-tts-request-id", "?")
        ok["tts"] = tts.status_code == 200 and len(body) > 0
        print(f"[6] tts -> {tts.status_code} bytes={len(body)} sample_rate={sr} request_id={rid}")
    except Exception as ex:
        ok["tts"] = False; print(f"[6] tts FAILED: {ex}")

    c.delete(f"/api/session/{sid}")
    print("cleanup: session deleted")

    print("\n=== RESULT ===")
    all_ok = all(ok.values())
    for k, v in ok.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"OVERALL: {'ALL PASS' if all_ok else 'SOME FAILED'}")
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
