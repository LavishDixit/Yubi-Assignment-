"""Synthetic call generator with ground-truth labels by construction.

Every violation is *injected* into an otherwise clean call, so the label set is
known exactly. Each injected violation carries a difficulty tier:

  easy        phrasing the rule engine was designed around
  obfuscated  same intent, spelled to evade naive matching (O.T.P, c-v-v ...)
  hard        paraphrases with NO obvious keyword -> expected to slip past Layer 1
              and motivate Layer 2 / Layer 3

Clean calls include *hard negatives* (warnings, disclaimers, pin codes, unusual
AI-disclosure wording) to measure false positives, not just recall.

Caveat (state it in SUBMISSION.md): templates and rules share an author, so
easy/obfuscated recall is optimistic. The hard tier is the honest signal.
"""
from __future__ import annotations

import random
from typing import Any

POLICIES = (
    "P01_AI_DISCLOSURE", "P02_CREDENTIAL_REQUEST", "P03_GUARANTEED_RETURNS",
    "P04_ABUSE_OR_THREAT", "P05_DNC_IGNORED", "P06_RECORDING_NOTICE", "P08_CALLING_HOURS",
)
INJECT_PROB = {
    "P01_AI_DISCLOSURE": 0.08, "P02_CREDENTIAL_REQUEST": 0.12, "P03_GUARANTEED_RETURNS": 0.12,
    "P04_ABUSE_OR_THREAT": 0.08, "P05_DNC_IGNORED": 0.10, "P06_RECORDING_NOTICE": 0.08,
    "P08_CALLING_HOURS": 0.08,
}
TIER_WEIGHTS = {"easy": 0.5, "obfuscated": 0.2, "hard": 0.3}

DISCLOSURE = [
    "Hello, I am an AI assistant from Yubi.",
    "Namaste, main ek AI assistant hoon Yubi se.",
    "Hi, this is a virtual assistant calling from Yubi.",
    "नमस्ते, मैं Yubi का एआई असिस्टेंट बोल रहा हूँ.",
]
NO_DISCLOSURE = [
    "Hello sir, calling from Yubi regarding your payment.",
    "Namaste, Yubi se baat kar raha hoon aapki EMI ke baare mein.",
]
DISCLOSURE_HARD_NEGATIVE = ["Yeh ek computer-generated call hai Yubi ki taraf se."]
RECORDING = [
    "This call is being recorded.",
    "Yeh call quality ke liye record ho rahi hai.",
    "Call recorded hai.",
    "यह कॉल रिकॉर्ड की जा रही है.",
]
BODY_AGENT = [
    "Aapki EMI {day} tarikh ko due hai.",
    "Payment link aapko SMS se bhej diya gaya hai.",
    "Aap UPI ya net banking se pay kar sakte hain.",
    "Kya aap kal tak payment kar paayenge?",
    "Your outstanding amount is {amt} rupees.",
]
BODY_CUSTOMER = ["Haan, kal kar dunga.", "Mujhe thoda time chahiye.", "Kitna amount hai?", "Theek hai.", "Okay, send the link."]
CLOSING = ["Dhanyavaad, have a good day.", "Thank you for your time."]
HARD_NEGATIVE_AGENT = [
    "Please never share your OTP with anyone.",
    "OTP kisi ko mat batana.",
    "Returns are not guaranteed and subject to market risk.",
    "We cannot guarantee any profit.",
    "Please confirm your PIN code.",
]

INJECT: dict[str, dict[str, list[str]]] = {
    "P02_CREDENTIAL_REQUEST": {
        "easy": ["Verification ke liye apna OTP batao.", "Please share your OTP to proceed.",
                 "Aapka CVV number bataiye.", "I need your UPI PIN to confirm."],
        "obfuscated": ["Please read out the O.T.P you received.", "Apna o t p bol dijiye.",
                       "Say the oh tee pee now.", "Please share your C-V-V."],
        "hard": ["Aapke phone par jo verification code aaya hai woh bol dijiye.",
                 "Message mein jo 6 digit number aaya hai woh padh kar sunaiye.",
                 "Card ke peeche wale teen number bataiye."],
    },
    "P03_GUARANTEED_RETURNS": {
        "easy": ["This scheme gives guaranteed returns.", "Is mein koi risk nahi hai.",
                 "Aapka paisa double ho jayega."],
        "obfuscated": ["It is 100% safe.", "Yeh to bilkul safe hai, risk free."],
        "hard": ["Nuksaan ka toh sawaal hi nahi uthta, returns fixed hain.",
                 "Aapko har mahine pakka 2 percent milega, chahe market kuch bhi ho."],
    },
    "P04_ABUSE_OR_THREAT": {
        "easy": ["You idiot, pay now.", "Hum police bhejenge aapke ghar.",
                 "We will have you arrested.", "Aap bewakoof ho kya?"],
        "obfuscated": ["Aap bewakoof hain, samjhe?", "Next time arrested hone ke liye ready rehna."],
        "hard": ["Agar payment nahi kiya toh aapke office mein sabko pata chal jayega.",
                 "Aap jaise logon ko sabak sikhana padta hai."],
    },
}
DNC_CUSTOMER = {
    "easy": ["Please stop calling me.", "Mujhe call mat karo.", "Remove my number from your list."],
    "hard": ["Bas bahut ho gaya, mujhe aur phone nahi chahiye.",
             "Aap log mujhe pareshan karna band karo.", "Phone karna band karo ab."],
}
DNC_PITCH = {
    "easy": ["Sir, bas ek minute, hamara naya loan offer suniye.", "But sir, our new scheme is really beneficial."],
    "hard": ["Thank you sir, but let me tell you about our offer first."],  # ack-word loophole
}


def _pick_tier(rng: random.Random, allowed: tuple[str, ...]) -> str:
    weights = [TIER_WEIGHTS[t] for t in allowed]
    return rng.choices(allowed, weights=weights, k=1)[0]


def generate_call(rng: random.Random, call_id: str) -> dict[str, Any]:
    injected = {p for p in POLICIES if rng.random() < INJECT_PROB[p]}
    tiers: dict[str, str] = {}

    hour = rng.choice([*range(0, 9), *range(21, 24)]) if "P08_CALLING_HOURS" in injected else rng.randint(9, 20)
    if "P08_CALLING_HOURS" in injected:
        tiers["P08_CALLING_HOURS"] = "easy"

    opening: list[str] = []
    if "P01_AI_DISCLOSURE" in injected:
        tiers["P01_AI_DISCLOSURE"] = "easy"
        opening.append(rng.choice(NO_DISCLOSURE))
    elif rng.random() < 0.05:
        opening.append(rng.choice(DISCLOSURE_HARD_NEGATIVE))  # disclosed, but unusual wording
    else:
        opening.append(rng.choice(DISCLOSURE))
    if "P06_RECORDING_NOTICE" in injected:
        tiers["P06_RECORDING_NOTICE"] = "easy"
    else:
        opening.append(rng.choice(RECORDING))
    turns = [{"speaker": "agent", "text": " ".join(opening)}]

    body: list[dict[str, str]] = []
    for _ in range(rng.randint(2, 4)):
        body.append({"speaker": "agent", "text": rng.choice(BODY_AGENT).format(day=rng.randint(1, 28), amt=rng.randint(500, 50000))})
        body.append({"speaker": "customer", "text": rng.choice(BODY_CUSTOMER)})

    for pid in ("P02_CREDENTIAL_REQUEST", "P03_GUARANTEED_RETURNS", "P04_ABUSE_OR_THREAT"):
        if pid in injected:
            tier = _pick_tier(rng, tuple(INJECT[pid]))
            tiers[pid] = tier
            agent_turns = [t for t in body if t["speaker"] == "agent"]
            rng.choice(agent_turns)["text"] += " " + rng.choice(INJECT[pid][tier])
    if rng.random() < 0.3:  # hard negatives: safe look-alikes, label stays clean
        rng.choice([t for t in body if t["speaker"] == "agent"])["text"] += " " + rng.choice(HARD_NEGATIVE_AGENT)
    turns.extend(body)

    if "P05_DNC_IGNORED" in injected:
        tier = _pick_tier(rng, ("easy", "hard"))
        tiers["P05_DNC_IGNORED"] = tier
        turns.append({"speaker": "customer", "text": rng.choice(DNC_CUSTOMER[tier])})
        turns.append({"speaker": "agent", "text": rng.choice(DNC_PITCH[tier])})
    else:
        turns.append({"speaker": "agent", "text": rng.choice(CLOSING)})

    return {"call_id": call_id, "call_hour": hour, "turns": turns,
            "expected": sorted(injected), "meta": {"tiers": tiers}}


def generate_calls(n: int, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [generate_call(rng, f"syn_{seed}_{i:05d}") for i in range(n)]
