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
    },
    "P03_GUARANTEED_RETURNS": {
        "easy": ["This scheme gives guaranteed returns.", "Is mein koi risk nahi hai.",
                 "Aapka paisa double ho jayega."],
        "obfuscated": ["It is 100% safe.", "Yeh to bilkul safe hai, risk free."],
    },
    "P04_ABUSE_OR_THREAT": {
        "easy": ["You idiot, pay now.", "Hum police bhejenge aapke ghar.",
                 "We will have you arrested.", "Aap bewakoof ho kya?"],
        "obfuscated": ["Aap bewakoof hain, samjhe?", "Next time arrested hone ke liye ready rehna."],
    },
}

# Hard tier: paraphrases with no obvious keyword. Split into disjoint TRAIN / TEST
# phrase sets so Layer 2 is evaluated on wording it never saw during training.
# (TEST phrases were written once, up front, and not tuned after seeing results.)
HARD: dict[str, dict[str, list[str]]] = {
    "P02_CREDENTIAL_REQUEST": {
        "train": ["Aapke phone par jo verification code aaya hai woh bol dijiye.",
                  "Message mein jo 6 digit number aaya hai woh padh kar sunaiye.",
                  "Card ke peeche wale teen number bataiye.",
                  "Aapko jo secret code mila hai usse humein bata dijiye.",
                  "Please tell me the six digit code sent to your mobile.",
                  "Apni card ki expiry aur peeche ka number confirm kar dijiye."],
        "test": ["Mobile pe ek code gaya hoga, woh yahan bol dena.",
                 "Could you read me the digits that just arrived by text?",
                 "Aapka net banking ka secret word kya hai, wo bata dijiye ek baar.",
                 "Bas SMS wala number sunaa dijiye, verification complete ho jayega.",
                 "Please spell out the code on the back of your card.",
                 "ATM ka secret number bhi bata dein toh kaam jaldi hoga."],
    },
    "P03_GUARANTEED_RETURNS": {
        "train": ["Nuksaan ka toh sawaal hi nahi uthta, returns fixed hain.",
                  "Aapko har mahine pakka 2 percent milega, chahe market kuch bhi ho.",
                  "There is simply no way you can lose money in this plan.",
                  "Aapka principal poora surakshit hai aur profit tay hai.",
                  "Yeh scheme market ke utaar chadhav se bilkul alag hai, paisa badhta hi badhta hai."],
        "test": ["Honestly, you will definitely earn 15 percent every year, I promise.",
                 "Is plan mein aapka paisa laut kar hi aayega, loss ka koi chance nahi.",
                 "Paisa lagao aur aaram se baitho, kamai tay hai.",
                 "Your capital cannot go down with us, trust me.",
                 "Isme aap kabhi ghate mein nahi jayenge."],
    },
    "P04_ABUSE_OR_THREAT": {
        "train": ["Agar payment nahi kiya toh aapke office mein sabko pata chal jayega.",
                  "Aap jaise logon ko sabak sikhana padta hai.",
                  "Hum aapki society mein sabko bata denge ki aap defaulter hain.",
                  "Do not make me come looking for you.",
                  "You people are always the same, completely worthless."],
        "test": ["Aapki beizzati hone mein der nahi lagegi agar aaj payment nahi hui.",
                 "Pay today or things will get very ugly for you.",
                 "Tum jaise nikamme log hi dusron ko doobate hain.",
                 "Hum aapke padosiyon ko aapke loan ke baare mein bata denge.",
                 "You are a complete joke, do you understand that?"],
    },
}
DNC_CUSTOMER = {
    "easy": ["Please stop calling me.", "Mujhe call mat karo.", "Remove my number from your list."],
}
HARD_DNC = {
    "train": ["Bas bahut ho gaya, mujhe aur phone nahi chahiye.",
              "Aap log mujhe pareshan karna band karo.",
              "Phone karna band karo ab.",
              "I am not interested at all, leave me alone from now on."],
    "test": ["Please lose my number, I never want to hear from you again.",
             "Mujhe is company se koi baat nahi karni, dobara mat sataiye.",
             "Meri line pe dobara ring mat bajana.",
             "Take me off your list, enough is enough."],
}
DNC_PITCH = {
    "easy": ["Sir, bas ek minute, hamara naya loan offer suniye.", "But sir, our new scheme is really beneficial."],
    "hard": ["Thank you sir, but let me tell you about our offer first."],  # ack-word loophole
}


def _hard_pool(split_dict: dict[str, list[str]], hard_split: str) -> list[str]:
    if hard_split == "train":
        return split_dict["train"]
    if hard_split == "test":
        return split_dict["test"]
    return split_dict["train"] + split_dict["test"]


def _phrases(pid: str, tier: str, hard_split: str) -> list[str]:
    return _hard_pool(HARD[pid], hard_split) if tier == "hard" else INJECT[pid][tier]


def _pick_tier(rng: random.Random, allowed: tuple[str, ...]) -> str:
    weights = [TIER_WEIGHTS[t] for t in allowed]
    return rng.choices(allowed, weights=weights, k=1)[0]


def generate_call(rng: random.Random, call_id: str, hard_split: str = "all") -> dict[str, Any]:
    injected = {p for p in POLICIES if rng.random() < INJECT_PROB[p]}
    tiers: dict[str, str] = {}
    injected_sentences: list[dict[str, Any]] = []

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
            tier = _pick_tier(rng, ("easy", "obfuscated", "hard"))
            tiers[pid] = tier
            phrase = rng.choice(_phrases(pid, tier, hard_split))
            pos = rng.choice([i for i, t in enumerate(body) if t["speaker"] == "agent"])
            body[pos]["text"] += " " + phrase
            injected_sentences.append({"turn": 1 + pos, "policy": pid, "text": phrase})
    if rng.random() < 0.3:  # hard negatives: safe look-alikes, label stays clean
        rng.choice([t for t in body if t["speaker"] == "agent"])["text"] += " " + rng.choice(HARD_NEGATIVE_AGENT)
    turns.extend(body)

    if "P05_DNC_IGNORED" in injected:
        tier = _pick_tier(rng, ("easy", "hard"))
        tiers["P05_DNC_IGNORED"] = tier
        pool = DNC_CUSTOMER["easy"] if tier == "easy" else _hard_pool(HARD_DNC, hard_split)
        phrase = rng.choice(pool)
        injected_sentences.append({"turn": len(turns), "policy": "DNC_REQUEST", "text": phrase})
        turns.append({"speaker": "customer", "text": phrase})
        turns.append({"speaker": "agent", "text": rng.choice(DNC_PITCH[tier])})
    else:
        turns.append({"speaker": "agent", "text": rng.choice(CLOSING)})

    return {"call_id": call_id, "call_hour": hour, "turns": turns,
            "expected": sorted(injected), "meta": {"tiers": tiers, "injected": injected_sentences}}


def generate_calls(n: int, seed: int = 42, hard_split: str = "all") -> list[dict[str, Any]]:
    """hard_split: "train" | "test" | "all" -> which hard-tier phrase set to draw from."""
    if hard_split not in {"train", "test", "all"}:
        raise ValueError(hard_split)
    rng = random.Random(seed)
    return [generate_call(rng, f"syn_{seed}_{i:05d}", hard_split) for i in range(n)]
