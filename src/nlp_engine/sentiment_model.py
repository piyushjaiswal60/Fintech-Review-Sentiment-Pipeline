"""Google Pay review NLP: DistilBERT sentiment + evidence-led zero-shot aspects.

The binary DistilBERT SST-2 model is intentionally retained for sentiment.
The previous six labels are replaced with seven clearer GPay product areas.
The zero-shot model is used only to resolve reviews that contain evidence for
more than one area. It is not allowed to invent a topic for a generic review.

aspect_confidence is a decision-strength proxy, not a calibrated probability.
"""

import logging
import re
from typing import Dict, List, Tuple

from src.nlp_engine.cleaner import clean_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

SENTIMENT_MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"
ASPECT_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

# Taxonomy is based on the raw Google Pay reviews supplied with this project.
ASPECT_DESCRIPTIONS: Dict[str, str] = {
    "Overall Experience & Usability": (
        "overall opinion, praise or criticism about Google Pay, ease of use, user interface, "
        "app design, navigation, simplicity, user experience, suggestions for general features, "
        "or feedback that does not identify a specific payment, reward, account, credit or support issue"
    ),
    "UPI Payments & Transactions": (
        "UPI payments, sending or receiving money, bank transfers, failed or pending payments, "
        "money debited but not received, transaction history, payment status, balance display, "
        "refunds, duplicate payments, QR payments, bill payments, recharges, AutoPay or mandates"
    ),
    "Rewards, Cashback & Offers": (
        "cashback, cash back, scratch cards, rewards, promotional offers, coupons, vouchers, "
        "referral bonuses, reward points, missing rewards, low cashback or reward policy"
    ),
    "App Reliability & Technical Issues": (
        "Google Pay app crashes, freezes, hangs, lags, slow loading, server outages, network errors, "
        "bugs, glitches, QR scanner or camera failures, accessibility permission problems, "
        "compatibility problems, app updates or technical errors"
    ),
    "Account Access & Security": (
        "account blocked, suspended or frozen, login, password, OTP, KYC, bank account linking, "
        "UPI PIN access, hacked accounts, fraud, scams, phishing, stolen money, unauthorized "
        "transactions, suspicious activity or account security"
    ),
    "Credit, Loans & Financial Products": (
        "CIBIL score, credit score, credit history, personal loans, loan offers, EMI, credit cards, "
        "credit limits, pay later, gold purchases, demat accounts, trading or other financial products"
    ),
    "Customer Support & Complaint Resolution": (
        "customer support, customer care, support team, complaints, tickets, raised queries, "
        "unresolved issues, delayed responses, representatives, helpline, grievance handling "
        "or poor resolution of customer problems"
    ),
}

GPAY_ASPECTS = list(ASPECT_DESCRIPTIONS)
GENERAL_ASPECT = "Overall Experience & Usability"

# (pattern, evidence weight); weights are rule evidence points, not probabilities.
# Avoid broad tokens such as "app", "money" or "account" on their own.
ASPECT_RULES: Dict[str, List[Tuple[str, float]]] = {
    "UPI Payments & Transactions": [
        (r"\bupi\b", 2.8),
        (r"\bpayment(?:s)?\b", 1.6),
        (r"\btransactions?\b|\btransections?\b|\btransctions?\b|\btransations?\b", 2.5),
        (r"\btransfers?\b|\bsend money\b|\breceive money\b|\bmoney sent\b|\bmoney received\b", 2.4),
        (r"\b(not able to receive money|unable to receive money|cannot receive money|can't receive money|not receiving money)\b", 4.2),
        (r"\b(payment failed|failed payment|failed transaction|pending payment|pending transaction)\b", 3.8),
        (r"\b(money|amount|paisa|paise)\b.{0,35}\b(deducted|debited|cut|kat gaya|kat gaye|kat liya)\b", 4.0),
        (r"\b(deducted|debited)\b.{0,50}\b(not received|not credited|not reached|stuck|missing)\b", 4.0),
        (r"\b(refund|refunded|reversal|reversed|double payment|duplicate payment|double debit)\b", 3.2),
        (r"\b(transaction history|payment history|balance amount|bank balance|account balance|balance not updated|wrong balance|incorrect balance)\b", 3.3),
        (r"\b(monthly total|monthly spending|total spending|spending summary|monthly expenditure|transaction summary|ledger|statement)\b", 3.0),
        (r"\b(auto\s*pay|autopay|mandate|standing instruction)\b", 3.0),
        (r"\b(recharge|bill payment|utility bill|electricity bill|mobile recharge|qr payment|scan and pay)\b", 2.7),
        (r"\b(payment issue|payment problem|transaction issue|transaction problem|payment on hold)\b", 3.2),
        (r"भुगतान|लेनदेन|पैसे|पैसा|यूपीआई|ऑटोपे|रिफंड|बैंक ट्रांसफर", 3.0),
        (r"पैसे.{0,18}(कट|नहीं आए|नही आए|नहीं मिला|नही मिला)|पैसा.{0,18}(कट|नहीं आया|नही आया)", 4.0),
    ],
    "Rewards, Cashback & Offers": [
        (r"\bcash\s*back\b|\bcashback\b|\bcashbak\b", 3.8),
        (r"\bscratch\s*cards?\b", 3.8),
        (r"\brewards?\b|\breward points?\b|\bbonus(?:es)?\b", 3.2),
        (r"\b(coupons?|vouchers?|gift cards?|promo codes?|promotions?)\b", 3.2),
        (r"\b(offers?|referral|refer and earn|invite and earn)\b", 2.6),
        (r"\b(reward|rewards|cashback|cash back)\b.{0,35}\b(need to improve|should improve|improve)\b", 3.8),
        (r"\b(no reward|no cashback|no cash back|reward not received|cashback not received|not giving cashback|not giving cash back)\b", 4.2),
        (r"\b(cashback|cash back|reward|scratch card|voucher)\b.{0,35}\b(missing|pending|not received|not credited|not available|low|less|poor)\b", 4.0),
        (r"\b(chahiye|chaahiye|want|need|please give)\b.{0,30}\b(cashback|cash back|reward|scratch card|voucher)\b", 3.3),
        (r"कैशबैक|इनाम|रिवॉर्ड|स्क्रैच कार्ड|वाउचर|कूपन|ऑफर", 3.2),
    ],
    "App Reliability & Technical Issues": [
        (r"\b(server (?:is )?(?:down|problem|issue|error|slow|busy)|server not responding|server outage)\b", 4.0),
        # When a server/network outage is explicitly linked to payment failures,
        # classify the likely root cause as technical reliability.
        (r"\b(server|network|internet)\b.{0,60}\b(payment|payments|transaction|transactions)\b.{0,30}\b(fail(?:ed|ure)?|not working|stuck)\b|\b(payment|payments|transaction|transactions)\b.{0,35}\b(fail(?:ed|ure)?|not working)\b.{0,35}\b(server|network|internet)\b", 4.8),
        (r"\b(network (?:problem|issue|error|slow|poor)|poor network|internet (?:problem|issue|not working)|no internet)\b", 3.4),
        (r"\b(crash(?:es|ed|ing)?|freez(?:e|es|ing|en)|hang(?:s|ing)?|lag(?:gy|ging)?|glitch(?:es)?|bugs?)\b", 3.3),
        (r"\b(slow app|app is slow|too much slow|too slow|loading problem|stuck on loading)\b", 3.3),
        (r"\b(app|application)\b.{0,25}\b(not working|does not work|doesn't work|not opening|cannot open|can't open|incompatible)\b", 3.4),
        (r"\b(not opening|does not open|doesn't open|unable to open|won't open|not compatible with device)\b", 3.4),
        (r"\b(qr scan|scan(?:ning)? qr|qr scanner|camera access|camera not working|flash light|flashlight|torch not working)\b", 2.8),
        (r"\b(accessibility permission|accessibility options|turn off accessibility|app compatibility|device compatibility)\b", 3.2),
        (r"\b(recent update|latest update|new update|app update|version update|frequent updates|stable version)\b", 2.8),
        (r"\b(technical problem|technical issue|technical error|app error|system error)\b", 3.0),
        (r"ऐप.{0,18}(नहीं खुल|नही खुल|काम नहीं|काम नही)|ऐप क्रैश|धीमा चल|सर्वर", 3.2),
    ],
    "Account Access & Security": [
        (r"\b(account (?:is )?(?:blocked|suspended|suspend|frozen|disabled|locked)|temporarily suspend(?:ed)?|account access)\b", 3.8),
        (r"\b(block(?:ed|ing)?)\b.{0,45}\b(open|account|access|login|use)\b|\b(unnecessary block|unable to unblock)\b", 4.1),
        (r"\b(login|log in|sign in|password|passcode|otp|one time password|kyc|verification)\b", 2.8),
        (r"\b(upi pin|pin not working|pin issue|bank account linking|link bank account|add bank account)\b", 3.0),
        (r"\b(fraud|scam(?:med|ming)?|phishing|hack\w*|stolen money|money stolen)\b", 4.2),
        (r"\b(unauthori[sz]ed|unrecognized transaction|unrecognised transaction|suspicious activity|security breach|account security)\b", 4.0),
        (r"\b(safe account|secure account|account safety|account hacked|bank account hacked|someone accessed my account)\b", 3.4),
        (r"\b(security|secure|safety)\b", 2.4),
        (r"\b(block(?:ed|ing)? my account|unable to access my account|cannot access my account|can't access my account)\b", 3.8),
        (r"धोखाधड़ी|धोखा|हैक|चोरी|अनधिकृत|फ्रॉड|स्कैम|खाता बंद|खाता फ्रीज", 4.0),
    ],
    "Credit, Loans & Financial Products": [
        (r"\bcibil\b|\bcredit score\b|\bcredit history\b|\bcredit rating\b", 4.0),
        (r"\b(personal loan|loan offer|loan application|loan|loans|emi|pay later|credit line|credit limit)\b", 3.4),
        (r"\b(credit card|debit card|demat|trading|stock market|mutual fund|digital gold|gold purchase|gold investment)\b", 3.2),
        (r"सिबिल|क्रेडिट स्कोर|लोन|ऋण|ईएमआई", 3.5),
    ],
    "Customer Support & Complaint Resolution": [
        (r"\b(customer support|customer care|customer service|support team|help desk|helpdesk|helpline)\b", 3.8),
        (r"\b(complaint|complaints|grievance|raised (?:a )?(?:ticket|query|complaint)|support ticket|ticket number)\b", 3.4),
        (r"\b(not resolved|unresolved|unsolved|not solving|not responding|no response|no reply|no help received|help not received)\b", 3.8),
        (r"\b(representative|customer executive|support executive)\b", 3.0),
        (r"\b(call me|no one called|waiting for response)\b", 1.8),
        (r"\b(issue resolution|resolve my issue|money related problem.*support|refund.*support team)\b", 3.0),
    ],
    "Overall Experience & Usability": [
        (r"\b(user interface|\bui\b|interface|app design|design|navigation|layout)\b", 2.0),
        (r"\b(user friendly|user-friendly|easy to use|easy to operate|simple to use|simple interface|smooth experience)\b", 2.0),
        (r"\b(overall experience|overall opinion|recommend(?:ed|ation)?|satisfied with|love this app)\b", 1.8),
        (r"\b(feature request|new features|more features|feature suggestion|please add feature)\b", 1.7),
    ],
}

# Sentiment is separate from aspect. These rules are intentionally explicit.
POSITIVE_PATTERNS = [
    r"\b(good|great|nice|best|excellent|awesome|super|superb|amazing|marvelous|marvellous|wonderful|fantastic|brilliant|outstanding)\b",
    r"\b(happy|love|lovely|smooth|easy|convenient|useful|helpful|fast|perfect|pleasant|satisfied|reliable|trusted|secure|seamless)\b",
    r"\b(mast|accha|acchi|acha|achha|achhi|bahut achcha|bahot achcha|badhiya|badiya|shandar|sahi|behtareen|zabardast|osam|osm|exellent|exlent|gud|v good|vary good)\b",
    r"बहुत अच्छा|अच्छा|अच्छी|शानदार|बेहतरीन|मस्त|बढ़िया|उपयोगी|धन्यवाद|भरोसा|सुरक्षित|સારુ|சூப்பர்",
    r"\bthank you\b|\bthanks\b|\bno problem\b|\bwithout any problem\b",
    r"\b(mashallah|mashallaha|mashallah)\b",
    r"[👍👌👏😍🥰😊☺😄😁❤️❤💯]",
]

NEGATIVE_PATTERNS = [
    r"\b(not good|not nice|not great|not useful|not satisfied|very bad|too bad|worst|worst app|third class)\b",
    r"\b(bad|poor|terrible|useless|waste|disappoint\w*|irritat\w*|annoy\w*|frustrat\w*|ghatiya|bakwas|bekar|kharab|faltu)\b",
    r"\b(problem|problems|issue|issues|error|failed|failure|not working|does not work|doesn't work|not opening|crash\w*|hang\w*|slow|server down|server problem|network problem)\b",
    r"\b(not received|never received|not credited|no cashback|no cash back|no reward|no scratch cards?|not giving cashback|not giving cash back|money deducted|money debited|not reached)\b",
    r"\b(don't get|do not get|didn't get|did not get|not getting|doesn't give|not showing|not show|removed|bring back|inconvenience|please fix|frozen|suspend(?:ed)?|blocked)\b",
    r"\b(unable to|not able to|cannot|can't|complicated|confusing|late|delayed|delay|needs improvement|need to improve|requires improvement|high interest)\b",
    r"\b(loan|credit|reward|cashback|cash back)\b.{0,35}\b(no apply|not applying|not available|need to improve|should improve)\b",
    r"\b(vishwas nahi|vishwas nhi|bharosa nahi|bharosa nhi|trust nahi|trust nhi)\b",
    r"\b(cashback|cash back|reward|rewards)\b.{0,35}\b(less|low|poor|only rs|only ₹|not available|not received|not credited|not given)\b",
    r"\b(only got cashback once|cashback only once|cashback sirf pehle|sirf pehle hi mila|no help|not resolved|unresolved|no response|not responding)\b",
    r"\b(to[o]? much server problem|server is very slow|very slow server|server issue|server error)\b",
    r"\b(nahi mila|nhi mila|nahi milta|nhi milta|nahi mil raha|nhi mil raha|nahi aaya|nhi aaya|kaam nahi|kaam nhi|sahi se nahi|nahi hota|nhi hota|nahi dikhta|nhi dikhta)\b",
    r"\b(nahi|nhi|nai)\b.{0,35}\b(show|dikh|hota|hoti|karte|karta|kar|mil|aata|aati|khul|chal)\w*\b",
    r"\b(nahi|nhi|nai|nahin)\b.{0,35}\b(hai|he|h|apply|available|working|mil|mila|aaya|aaye|dikh)\b",
    r"खराब|बेकार|बकवास|घटिया|परेशान|नहीं मिला|नही मिला|नहीं आया|नही आया|काम नहीं|काम नही|नहीं दिख|नही दिख|हटा दिया|पैसे कट",
    r"\b(please refund|refund my|help me refund|request(?:ing)? a refund|refund (?:my )?(?:money|payment|amount))\b",
    r"[👎😡😠😞😢😭☹]",
]

NEUTRAL_PATTERNS = [
    r"^(ok|okay|okey|okie|fine|average|normal|so so|nothing to say|no comments?)$",
    r"\b(no active loans yet|you have no active loans)\b",
]

NO_COMPLAINT_PATTERNS = [
    r"\b(no issue|no issues|no problem|no problems|nothing wrong|without any problem|without problems|without any glitch|without glitches|not an issue)\b",
]

REQUEST_PATTERNS = [
    r"\b(i want|i need|we need|please add|please provide|please give|bring back|add a feature|need a feature|kindly add)\b",
    r"\b(chahiye|chaahiye|milna chahiye|hona chahiye|kar do|le kai aye)\b",
]

STRONG_NEGATIVE_PATTERNS = [
    r"\b(money deducted|money debited|not received|not credited|payment failed|failed payment|double payment|duplicate payment|fraud|scam|hacked|stolen money|account frozen|account suspended)\b",
    r"\b(no cashback|no cash back|no reward|not resolved|not responding|server down|server problem)\b",
    r"\b(please refund|refund my|help me refund|request(?:ing)? a refund|refund (?:my )?(?:money|payment|amount))\b",
    r"\b(loan|credit|reward|cashback|cash back)\b.{0,35}\b(no apply|not applying|not available|need to improve|should improve)\b",
    r"\b(vishwas nahi|vishwas nhi|bharosa nahi|bharosa nhi|trust nahi|trust nhi)\b",
    r"\b(nahi mila|nhi mila|nahi aaya|nhi aaya|kaam nahi|kaam nhi)\b",
]

HIGH_SEVERITY_PATTERNS = [
    r"\b(fraud|scam(?:med|ming)?|phishing|hacked|account compromised|money stolen|stolen money)\b",
    r"\b(unauthori[sz]ed|unrecognized|unrecognised)\b.{0,40}\b(transaction|payment|debit|withdrawal)\b",
    r"\b(money|amount|balance)\b.{0,35}\b(deducted|debited|cut)\b.{0,65}\b(not credited|not received|not reached|stuck|missing)\b",
    r"\b(double payment|duplicate debit|debited twice|charged twice)\b",
    r"धोखाधड़ी|धोखा|खाता हैक|पैसे चोरी|अनधिकृत लेनदेन",
]

CONTRAST_RE = re.compile(r"\b(but|however|although|though|lekin|magar|par)\b", re.IGNORECASE)


def _normalize_for_rules(text: str) -> str:
    """Normalize common review typos without changing the stored raw review."""
    value = clean_text(text)
    replacements = {
        r"\btransection(s)?\b": r"transaction\1",
        r"\btransction(s)?\b": r"transaction\1",
        r"\btransation(s)?\b": r"transaction\1",
        r"\brecieve(d)?\b": r"receive\1",
        r"\brecieved\b": "received",
        r"\bpement\b": "payment",
        r"\bpament\b": "payment",
        r"\bpaymant\b": "payment",
        r"\bpaymnet\b": "payment",
        r"\bplz\b": "please",
        r"\bservr\b": "server",
        r"\bcashbak\b": "cashback",
    }
    for pattern, replacement in replacements.items():
        value = re.sub(pattern, replacement, value, flags=re.IGNORECASE)
    return value


def _match_any(text: str, patterns: List[str]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def score_aspect_rules(raw_text: str):
    """Return ranked (aspect, evidence_score, matched_rule_count) candidates."""
    text = _normalize_for_rules(raw_text)
    ranked = []
    for aspect, rules in ASPECT_RULES.items():
        score = 0.0
        matched = 0
        for pattern, weight in rules:
            if re.search(pattern, text, flags=re.IGNORECASE):
                score += weight
                matched += 1
        # A single low-weight phrase should not create a specific issue category.
        if score >= 1.55:
            ranked.append((aspect, round(score, 3), matched))
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked


def _rule_confidence(score: float, matched_rules: int) -> float:
    """Conservative evidence-strength proxy, deliberately capped below 0.9."""
    value = 0.60 + min(score, 6.0) * 0.025 + min(max(matched_rules - 1, 0), 3) * 0.025
    return round(min(0.84, value), 4)


def sentiment_rule_override(raw_text: str):
    """Return an explicit sentiment label, or None when a model is needed."""
    text = _normalize_for_rules(raw_text)

    if _match_any(text, NEUTRAL_PATTERNS):
        return "NEUTRAL"

    # Negated complaint words must not flip positive reviews to negative.
    if re.search(r"\bnot (?:bad|too bad)\b", text):
        return "POSITIVE"
    if _match_any(text, NO_COMPLAINT_PATTERNS):
        if _match_any(text, POSITIVE_PATTERNS):
            return "POSITIVE"
        return "NEUTRAL"

    # The clause after a contrast word usually contains the actual complaint
    # or the final opinion: "good app but cashback is not received".
    parts = CONTRAST_RE.split(text)
    if len(parts) >= 3:
        tail = parts[-1].strip()
        tail_negative = _match_any(tail, NEGATIVE_PATTERNS)
        tail_positive = _match_any(tail, POSITIVE_PATTERNS)
        if tail_negative:
            return "NEGATIVE"
        if tail_positive:
            return "POSITIVE"

    if _match_any(text, STRONG_NEGATIVE_PATTERNS):
        return "NEGATIVE"

    if _match_any(text, REQUEST_PATTERNS) and not _match_any(text, NEGATIVE_PATTERNS):
        return "NEUTRAL"

    negative = _match_any(text, NEGATIVE_PATTERNS)
    positive = _match_any(text, POSITIVE_PATTERNS)

    if negative and positive:
        return None
    if negative:
        return "NEGATIVE"
    if positive:
        return "POSITIVE"
    return None


def is_high_severity(raw_text: str, sentiment_label: str) -> bool:
    """Flag explicit compromise/funds-loss events, not ordinary app complaints."""
    if str(sentiment_label).upper() != "NEGATIVE":
        return False
    return _match_any(_normalize_for_rules(raw_text), HIGH_SEVERITY_PATTERNS)


class NLPProcessor:
    """Loads DistilBERT sentiment and mDeBERTa zero-shot aspect classifiers."""

    def __init__(self):
        # Lazy import means rule-only unit tests do not download transformer models.
        from transformers import pipeline

        logging.info("Loading DistilBERT sentiment model: %s", SENTIMENT_MODEL_ID)
        self.sentiment_analyzer = pipeline(
            "sentiment-analysis",
            model=SENTIMENT_MODEL_ID,
            device=-1,
        )

        logging.info("Loading multilingual zero-shot aspect model: %s", ASPECT_MODEL_ID)
        self.aspect_classifier = pipeline(
            "zero-shot-classification",
            model=ASPECT_MODEL_ID,
            device=-1,
        )

        self.description_to_aspect = {
            description: aspect for aspect, description in ASPECT_DESCRIPTIONS.items()
        }
        logging.info("DistilBERT and mDeBERTa models loaded successfully.")

    @staticmethod
    def _signed_score(label: str, strength: float) -> float:
        strength = max(0.0, min(0.82, float(strength)))
        if label == "POSITIVE":
            return round(strength, 4)
        if label == "NEGATIVE":
            return round(-strength, 4)
        return 0.0

    def _predict_sentiment(self, text: str):
        override = sentiment_rule_override(text)
        if override == "NEUTRAL":
            return "NEUTRAL", 0.0
        if override in {"POSITIVE", "NEGATIVE"}:
            # Explicit language rules take precedence over a binary English model.
            return override, self._signed_score(override, 0.72)

        prediction = self.sentiment_analyzer(
            text,
            truncation=True,
            max_length=256,
        )[0]
        model_label = str(prediction.get("label", "")).upper()
        if model_label in {"LABEL_1", "1"}:
            model_label = "POSITIVE"
        elif model_label in {"LABEL_0", "0"}:
            model_label = "NEGATIVE"

        if model_label not in {"POSITIVE", "NEGATIVE"}:
            raise ValueError(f"Unexpected DistilBERT label: {model_label!r}")

        raw_confidence = float(prediction.get("score", 0.5))
        # Compress the model confidence so a raw 0.99 is not presented as a
        # near-certain correct prediction. This remains a polarity/intensity proxy.
        strength = 0.50 + max(0.0, min(0.5, raw_confidence - 0.5)) * 0.60
        return model_label, self._signed_score(model_label, strength)

    def _predict_aspect(self, text: str):
        candidates = score_aspect_rules(text)
        # A broad UI/ease-of-use phrase must not dilute a specific issue mention.
        # Keep the overall category as a fallback only when no specific product
        # area was found.
        specific_candidates = [item for item in candidates if item[0] != GENERAL_ASPECT]
        if specific_candidates:
            candidates = specific_candidates
        elif not candidates:
            # No concrete product area was mentioned: do not let zero-shot invent one.
            return GENERAL_ASPECT, 0.42
        else:
            # Only general UI/experience evidence is present.
            return GENERAL_ASPECT, _rule_confidence(candidates[0][1], candidates[0][2])

        if len(candidates) == 1:
            aspect, score, matched = candidates[0]
            return aspect, _rule_confidence(score, matched)

        best_aspect, best_score, best_matches = candidates[0]
        second_aspect, second_score, _ = candidates[1]

        # Strongly dominant evidence does not need a model call.
        if best_score - second_score >= 1.10:
            return best_aspect, _rule_confidence(best_score, best_matches)

        # Use zero-shot only among categories that have actual phrase evidence.
        # This prevents unrelated labels (e.g. CIBIL) winning on generic praise.
        candidate_aspects = [item[0] for item in candidates[:4]]
        candidate_descriptions = [ASPECT_DESCRIPTIONS[name] for name in candidate_aspects]
        result = self.aspect_classifier(
            text[:1024],
            candidate_labels=candidate_descriptions,
            hypothesis_template="This Google Pay customer review is mainly about {}.",
            multi_label=False,
            truncation=True,
            max_length=256,
        )

        ranked = [
            (self.description_to_aspect[label], float(score))
            for label, score in zip(result["labels"], result["scores"])
        ]
        top_aspect, top_score = ranked[0]
        second_model_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top_score - second_model_score

        if top_score >= 0.44 and margin >= 0.08:
            confidence = min(0.80, 0.54 + 0.22 * top_score + 0.55 * margin)
            return top_aspect, round(confidence, 4)

        # If zero-shot cannot separate two evidence-backed topics, keep the
        # strongest rule-based category and lower its confidence visibly.
        return best_aspect, 0.48

    def analyze_review(self, raw_text):
        clean_review = clean_text(raw_text or "")
        if not clean_review:
            return None

        sentiment_label, sentiment_score = self._predict_sentiment(clean_review)
        aspect_name, aspect_confidence = self._predict_aspect(clean_review)
        severity_flag = is_high_severity(clean_review, sentiment_label)

        return {
            "aspect": aspect_name,
            "aspect_confidence": round(float(aspect_confidence), 4),
            "sentiment_label": sentiment_label,
            "sentiment_score": float(sentiment_score),
            "is_severity_high": bool(severity_flag),
            "review_length": len(clean_review),
        }
