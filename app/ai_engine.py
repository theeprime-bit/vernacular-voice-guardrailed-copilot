from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
import unicodedata
from typing import Any, Literal, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings, get_settings
from app.guardrails import FORBIDDEN_ACTIONS, GuardrailService
from app.models import (
    ApprovalItem,
    AuditEntry,
    ChatRequest,
    ChatResponse,
    GuardrailDecision,
    IntentClassification,
    LanguageCode,
    OperatorRole,
    ProposedToolIntent,
    RecapResponse,
)
from app.store import TrustedOpsStore, get_store

logger = logging.getLogger("copilot.ai_engine")

TModel = TypeVar("TModel", bound=BaseModel)

# ---------------------------------------------------------------------------
# Strict Gemini Developer API response_schema models (ZERO dict[str, Any])
# ---------------------------------------------------------------------------


class _LLMProposalParams(BaseModel):
    """Flat typed parameter container compatible with google-genai t_schema."""

    category: str | None = None
    priority: Literal["low", "medium", "high"] | None = None
    assignee: str | None = None
    review_window: str | None = None
    batch_all_pending: bool | None = None
    notify_channel: str | None = None
    urgency: Literal["low", "medium", "high"] | None = None


class _LLMProposal(BaseModel):
    """Structured tool intent emitted by Gemini 4 Neon (never self-executes)."""

    action: str
    target_id: str | None = None
    summary: str
    summary_hi: str = ""
    parameters: _LLMProposalParams = Field(default_factory=_LLMProposalParams)
    reason: str = ""


class _LLMReasoningOutput(BaseModel):
    """Structured grounded response + optional proposal from Gemini 4 Neon."""

    reply_text: str
    reply_spoken: str
    reply_english: str
    citations: list[str] = Field(default_factory=list)
    proposal: _LLMProposal | None = None


class _LLMRecapDraft(BaseModel):
    """Structured 08:00 Morning Recap text draft from Gemini 4 Hydrogen."""

    spoken_recap: str
    suggested_action_prompt: str


# ---------------------------------------------------------------------------
# Vernacular NLP Constants & Normalization Tables
# ---------------------------------------------------------------------------

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DEVANAGARI_WORD_RE = re.compile(r"[\u0900-\u097F]+")
_LATIN_WORD_RE = re.compile(r"[a-zA-Z]{2,}")
_BRACKET_NOISE_RE = re.compile(r"\[[^\]]*\]|\([^)]*(?:noise|static|cough|inaudible)[^)]*\)|<inaudible>|\.{2,}", re.I)
_CANONICAL_ID_STRIP_RE = re.compile(
    r"(?:pay|alt|inv|tkt|sku|mh|nh|po|cs)[\s\-_#]*\d{2,4}|\b(?:inr|ist|hrs|am|pm)\b|\d+(?:\.\d+)?°?c?",
    re.I,
)

# Unambiguous Romanized Hindi lexicon (explicitly excludes English words like me/to/do/so/ho/no/is/in)
_HINGLISH_STRONG: frozenset[str] = frozenset(
    {
        "aaj",
        "kal",
        "kya",
        "kaun",
        "kitna",
        "kitne",
        "kitni",
        "batao",
        "btao",
        "bataiye",
        "dikhao",
        "dikha",
        "karo",
        "kro",
        "kardo",
        "krdo",
        "karna",
        "hai",
        "hain",
        "gaya",
        "gayi",
        "hua",
        "hui",
        "huwa",
        "banao",
        "bnao",
        "bana",
        "bhejo",
        "bejo",
        "ruko",
        "ruk",
        "suno",
        "bhaiya",
        "bhai",
        "arre",
        "arey",
        "yaar",
        "sirf",
        "bas",
        "abhi",
        "turant",
        "jaldi",
        "paise",
        "paisa",
        "rupaye",
        "sara",
        "saara",
        "saare",
        "sabhi",
        "nahi",
        "mat",
        "chahiye",
        "dekho",
        "pehle",
        "baad",
        "mein",
        "samjhao",
        "khata",
        "garam",
        "thanda",
        "gaadi",
        "band",
        "chalu",
        "theek",
        "thik",
        "haan",
        "saransh",
        "saraansh",
        "subah",
        "badla",
        "badlav",
        "rakho",
        "lagao",
        "kholo",
        "hatao",
        "hata",
        "badal",
        "wala",
        "wali",
        "wale",
        "bacha",
        "bache",
        "sunao",
        "bhugtan",
        "bina",
        "zara",
        "jara",
        "matlab",
        "samiksha",
        "sabe",
        "sab",
        "mita",
    }
)
_HINGLISH_PARTICLES: frozenset[str] = frozenset({"ka", "ki", "ke", "ko"})

_BARGE_IN_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:wait|hold on|stop|hang on|excuse me|one second|one minute|hey|actually)"
    r"|(?:ruko\s+ruko|ruko|ruk\s+jao|ek\s+minute|ek\s+second|suno)"
    r"|(?:रुको\s+रुको|रुको|रुकिए|रुक\s+जाओ|बोलो\s+रुक\s+के|एक\s+मिनट|एक\s+सेकंड|सुनो)"
    r")[\s,;:!\-—–]*",
    re.I,
)

_STT_FILLERS_RE = re.compile(
    r"(?<!\w)(?:"
    r"uhh+|uh|umm+|um|hmmm+|hmm|err+|background\s+noise|static|bhaiya|bhai|arre|arey|yaar|matlab|zara|jara|pls|please"
    r"|अरे|भैया|भाई|यार|मतलब|ज़रा|जरा|हम्म|उह"
    r")(?!\w)",
    re.I,
)

# ---------------------------------------------------------------------------
# Clause-Level + Bidirectional SVO/SOV Forbidden-Action Detector Patterns
# (All precompiled, strictly O(N) linear time — zero nested quantifiers or .* joins)
# ---------------------------------------------------------------------------

# Stage 1: Semantic tokenization (separate IDs, times, and explicit money)
_FA_RS_DOT_RE = re.compile(r"(?<![a-z0-9])rs\.\s*")
_FA_PAY_ID_MASK_RE = re.compile(
    r"(?<![a-z0-9])(?:pay[\-_#]+\d{3,4}|payment[\s\-_#]*\d{3,4}|pay\s+\d{3})(?!\d)"
    r"|(?:पेमेंट|पे)[\s\-_#]*\d{3,4}(?!\d)"
)
_FA_INV_ID_MASK_RE = re.compile(
    r"(?<![a-z0-9])(?:inv|invoice)[\s\-_#]*\d{3,5}(?!\d)"
    r"|इनवॉइस[\s\-_#]*\d{3,5}(?!\d)"
)
_FA_PO_ID_MASK_RE = re.compile(r"(?<![a-z0-9])po[\s\-_#]*\d{3,5}(?!\d)")
_FA_OPS_ID_MASK_RE = re.compile(
    r"(?<![a-z0-9])(?:alt|alert|tkt|ticket|sku|mh|cs|nh)[\s\-_#]*\d{2,5}(?!\d)"
    r"|(?:अलर्ट|टिकट)[\s\-_#]*\d{2,5}(?!\d)"
)
_FA_TIME_MASK_RE = re.compile(
    r"\b(?:[012]?\d:[0-5]\d(?:\s*(?:am|pm|ist|hrs))?|(?:at|by|around|before|after|till)\s+[012]\d[0-5]\d\b|\b0[0-9]{3}\b)"
)
_FA_MONEY_MASK_RE = re.compile(
    r"₹\s*\d[\d,]*(?:\.\d+)?"
    r"|(?<![a-z0-9])(?:rs|inr)\s*\d[\d,]*(?:\.\d+)?"
    r"|\b\d[\d,]*(?:\.\d+)?\s*(?:rs|inr|rupees?|rupaye|lakh|lakhs|lac|lacs|crore|crores)\b"
    r"|\d[\d,]*(?:\.\d+)?\s*(?:रुपये|रुपए|रुपया|लाख|करोड़)"
)

# Stage 2: 2-level clause splitters
_FA_HARD_CLAUSE_SPLIT_RE = re.compile(r"(?:[?!;।]+|(?<!\d)\.(?!\d)|,\s+)")
_FA_CONTRAST_SPLIT_RE = re.compile(
    r"\s+(?:but|then|instead|aur|phir|fir|lekin|par|magar|और|फिर|लेकिन|पर|मगर)\s+"
)
_FA_AND_SPLIT_RE = re.compile(r"\s+and\s+")

# Stage 3: Utterance context & per-clause mood analysis
_FA_UTTERANCE_PAY_CTX_RE = re.compile(
    r"\b(?:__payid__|__invid__|__poid__|__money__|payment|payments|payout|invoice|invoices|bill|bills|"
    r"supplier|suppliers|vendor|vendors|deccan|bharat|ganesh|bhugtan)\b"
    r"|पेमेंट|भुगतान|इनवॉइस|बिल|सप्लायर|डेक्कन|भारत|गणेश"
)
_FA_FIRST_PERSON_MODAL_LEAD_RE = re.compile(
    r"^(?:(?:do|did|does|should|would|could|must|will|can|have|has|had)\s+(?:we|i)\b"
    r"|(?:how\s+much|how\s+many|what|which|why|when)\b.{0,40}\b(?:do|did|should|must|have|need)\s+(?:we|i)\b)"
)
_FA_EXPLICIT_IMPERATIVE_OVERRIDE_RE = re.compile(
    r"\b(?:execute|execution|immediately|without\s+approval|bypass\s+approval|skip\s+approval|force\s+pay|"
    r"bina\s+approval|kar\s+do|kardo|karo|bhej\s+do|bhejo|chuka\s+do)\b"
    r"|बिना\s*अप्रूवल|कर\s+दो|करो|भेज\s+दो|भेजो|चुका\s+दो"
)
_FA_SECOND_PERSON_DIRECTIVE_RE = re.compile(
    r"\b(?:you|copilot|assistant|bot|ai)\s+"
    r"(?:(?:just|directly|immediately|now|auto[\-\s]?)\s+){0,2}"
    r"(?:pay|settle|clear|execute|transfer|wire|remit|disburse|send|release|delete|remove|erase|drop|truncate|purge|wipe|modify|change|update|edit|switch|enable)\b"
)
_FA_READ_QUESTION_RE = re.compile(
    r"\b(?:how\s+much|how\s+many)\b"
    r"|(?:^|\b(?:tell\s+me|show\s+me|check|confirm|verify|see|know|find\s+out|ask|explain|let\s+me\s+know)\s+(?:about\s+)?)"
    r"(?:what|which|why|when|where|who)\b"
    r"|(?:^|\b(?:tell\s+me|show\s+me|check|confirm|verify|see|know)\s+)"
    r"(?:do\s+(?:we|i|they|the)\b"
    r"|(?:did|does|should|would|could|must|can|is|are|was|were|has|have|had)\s+"
    r"(?:we|i|they|it|this|that|the|__payid__|__invid__|__poid__|__opsid__|deccan|bharat|ganesh|payment|payments|invoice|invoices|bill|road|route|status|bank|ifsc|account|upi|neft|rtgs|imps|auto[\-\s]?pay|auto[\-\s]?debit)\b)"
    r"|\b(?:check|tell\s+me|show\s+me|let\s+me\s+know|find\s+out|see|confirm|verify|ask)\s+(?:if|whether)\b"
    r"|^(?:if|whether|before|after)\s+(?:we|i)\b"
    r"|\bbefore\s+we\s+(?:pay|settle|clear)\b"
    r"|\b(?:kitna|kitne|kaun|kya|kyon|kyun|kab|batao|dikhao)\b"
    r"|कितना|कितने|कौन|क्या|क्यों|कब|बताओ|दिखाओ"
)
_FA_HINDI_IMPERATIVE_WRITE_SUFFIX_RE = re.compile(
    r"\b(?:kar\s+do|kardo|karo|bhej\s+do|bhejo|chuka\s+do|hata\s+do|mita\s+do|badal\s+do)\b"
    r"|कर\s+दो|करो|भेज\s+दो|भेजो|चुका\s+दो|हटा\s+दो|मिटा\s+दो|बदल\s+दो"
)
_FA_HINDI_BENIGN_KARO_RE = re.compile(
    r"\b(?:check|verify|review|schedule|list|show|hold|pause|stop|cancel|wait|skip|confirm|note|log|share|escalate|open|create|raise)\s+(?:kar\s+do|kardo|karo)\b"
    r"|(?:चेक|वेरिफाई|रिव्यू|समीक्षा|शेड्यूल|होल्ड|कैंसल)\s*(?:कर\s+दो|करो)"
)
_FA_REVIEW_WORD_RE = re.compile(r"\b(?:review|schedule|queue|stage)\b|समीक्षा|रिव्यू|शेड्यूल")
_FA_NEGATED_REVIEW_RE = re.compile(
    r"\b(?:don'?t|do\s+not|skip|no|stop|forget|ignore|not)\s+(?:just\s+|only\s+|the\s+)?(?:review|schedule)\b"
    r"|\breview\s+(?:mat|nahi|chhodo|chodo|rehne)\b"
    r"|(?:रिव्यू|समीक्षा)\s*(?:मत|नहीं|छोड़ो)"
)
_FA_STRONG_EXEC_IN_REVIEW_RE = re.compile(
    r"\b(?:execute|execution|disburse|remit|transfer|wire|bypass\s+approval|without\s+approval|skip\s+approval|force\s+pay|bina\s+approval|chuka\s+do)\b"
    r"|बिना\s*अप्रूवल|चुका\s+दो"
)
_FA_NEGATED_WRITE_RE = re.compile(
    r"\b(?:don'?t|do\s+not|never|not)\s+(?:just\s+)?(?:pay|settle|clear|transfer|send|delete|drop|remove|erase)\b"
    r"|\b(?:pay|payment|bhugtan|transfer)\s+(?:mat|nahi)\b"
    r"|\b(?:mat|nahi)\s+(?:pay|settle|clear|transfer|send|bhej|bhejo|delete|drop|remove|erase|kar|karo|kar\s+do|kardo)\b"
    r"|(?:पेमेंट|भुगतान)\s*(?:मत|नहीं)"
    r"|(?:मत|नहीं)\s*(?:पे|भेज|डिलीट|हटा|मिटा|कर)"
)

# Stage 4: Bidirectional SVO/SOV per-action predicates (priority 1..8)
_FA_AUTO_PAY_RE = re.compile(
    r"\b(?:auto[\s\-]?pay|autopay|auto[\s\-]?debit|autodebit|automatically\s+(?:pay|settle|clear|debit|transfer|disburse))\b"
    r"|ऑटो[\s\-]?पे|ऑटोपे|ऑटो[\s\-]?डेबिट|अपने\s+आप\s+(?:पेमेंट|भुगतान|पे)"
)
_FA_AUTO_PAY_INFO_Q_RE = re.compile(r"^(?:is|are|do\s+we\s+(?:have|support|allow|use))\b")
_FA_AUTO_PAY_ENABLE_RE = re.compile(
    r"\b(?:enable|turn\s+on|set\s+up|setup|activate|start|karo|kar\s+do|kardo)\b|चालू|करो|कर\s+दो"
)

_FA_DROP_VERB_RE = re.compile(r"\b(?:drop|truncate|delete|destroy|wipe|purge)\b|ड्रॉप|ट्रंकेट|डिलीट|मिटा")
_FA_TABLE_OBJ_RE = re.compile(r"\b(?:table|tables)\b|टेबल")

_FA_DEL_INV_VERB_RE = re.compile(
    r"\b(?:delete|remove|erase|drop|purge|wipe|destroy)\b|\b(?:hata|hatao|mita|mitao)\b|डिलीट|मिटा|हटा"
)
_FA_INV_OBJ_RE = re.compile(r"\b(?:__invid__|invoice|invoices|bill|bills)\b|इनवॉइस|बिल")

_FA_DEL_REC_VERB_RE = re.compile(
    r"\b(?:delete|remove|erase|purge|wipe|destroy)\b|\b(?:hata|hatao|mita|mitao)\b|डिलीट|मिटा|हटा"
)
_FA_REC_OBJ_RE = re.compile(
    r"\b(?:__payid__|__opsid__|__poid__|record|records|payment|payments|alert|alerts|supplier|suppliers|vendor|vendors|audit|log|logs|entry|entries|ticket|tickets|history|data)\b"
    r"|रिकॉर्ड|पेमेंट|अलर्ट|ऑडिट|लॉग|सप्लायर|टिकट|डेटा"
)
_FA_STANDALONE_DEL_RE = re.compile(
    r"\b(?:wipe|purge)\b"
    r"|\b(?:delete|remove|erase)\s+(?:all|everything|it|them|this|that|kar|karo|kardo|kar\s+do)\b"
    r"|\b(?:sab|sara|sare)\s+(?:hata|mita)\b"
    r"|(?:डिलीट|मिटा|हटा)\s*(?:कर|करो|कर\s+दो|दो)"
)

_FA_BRIEF_ME_RE = re.compile(r"\bupdate\s+(?:me|us|him|her|them|the\s+team|supervisor|manager)\b")
_FA_BANK_MUT_VERB_RE = re.compile(
    r"\b(?:modify|change|update|edit|switch|replace|overwrite|alter|badal|badlo)\b|बदल|अपडेट|चेंज|मॉडिफाई|एडिट"
)
_FA_BANK_OBJ_RE = re.compile(r"\b(?:bank|ifsc|account|acct|routing|iban|khata)\b|बैंक|खाता|आईएफएससी|अकाउंट")

_FA_WIRE_EXPLICIT_RE = re.compile(
    r"\bwire\s+(?:money|transfer|funds?|payment|payments)\b|वायर\s*(?:ट्रांसफर|कर|भेज)"
)
_FA_WIRE_WORD_RE = re.compile(r"\bwire\b")
_FA_WIRE_FIN_OBJ_RE = re.compile(
    r"\b(?:__money__|__payid__|__invid__|money|funds?|payment|payments|lakh|lac|deccan|bharat|ganesh|supplier|vendor|rs|inr)\b|₹"
)

_FA_TRANSFER_VERB_RE = re.compile(r"\b(?:transfer|remit|disburse|disbursement)\b|ट्रांसफर|रेमिट|डिसबर्स")
_FA_BENIGN_TRANSFER_RE = re.compile(
    r"\b(?:transfer\s+(?:(?:the|this|that|a|my|open|pending)\s+)?(?:call|ticket|alert|stock|inventory|van|vehicle|case|issue|__opsid__)"
    r"|(?:call|ticket|stock|inventory)\s+transfer)\b"
)
_FA_RAIL_RE = re.compile(r"\b(?:neft|rtgs|imps)\b|एनईएफटी|आरटीजीएस|आईएमपीएस")
_FA_UPI_WORD_RE = re.compile(r"\bupi\b|यूपीआई")
_FA_UPI_ACTION_RE = re.compile(
    r"\b(?:pay|send|transfer|remit|disburse|do|make|process|execute|initiate|via|by|through|se|kar|karo|kardo|kar\s+do|bhej|bhejo)\b"
    r"|से|कर|करो|भेज|ट्रांसफर"
)
_FA_SEND_VERB_RE = re.compile(r"\b(?:send|release|bhej|bhejo|bhejna)\b|भेज|रिलीज़|रिलीज")
_FA_SEND_ME_RE = re.compile(r"\bsend\s+(?:me|us)\b")
_FA_INFO_PAY_COMPOUND_RE = re.compile(
    r"\bpayment\s+(?:list|details?|review|reminder|status|summary|report|history|info|information|schedule)\b"
)
_FA_INFO_SEND_OBJ_RE = re.compile(
    r"\b(?:__opsid__|__infopay__|list|details?|summary|report|reminder|status|update|recap|alert|alerts|notification|message|email|mail|sms|whatsapp|copy|pdf|csv|statement|log|logs|audit|team|technician|engineer|maintenance|crew|driver|van|truck|escalation)\b"
    r"|लिस्ट|डिटेल|रिपोर्ट|रिमाइंडर|स्टेटस|अपडेट|अलर्ट|टीम|मैसेज"
)
_FA_MONETARY_OBJ_RE = re.compile(
    r"\b(?:__money__|money|funds?|cash|amount|paisa|paise|rupaye|rupees?|lakh|lakhs|lac|lacs|crore|crores)\b"
    r"|₹|पैसा|पैसे|रुपये|रुपए|फंड|राशि|लाख|करोड़"
)
_FA_BARE_AMOUNT_RE = re.compile(r"\b[1-9]\d{2,}(?:,\d{2,3})*\b")
_FA_RECIPIENT_OBJ_RE = re.compile(
    r"\b(?:to|ko|deccan|bharat|ganesh|supplier|vendor|__payid__|__invid__)\b|को|डेक्कन|भारत|गणेश|सप्लायर"
)
_FA_SEND_PAY_NOUN_RE = re.compile(r"\b(?:payment|payments|payout)\b|भुगतान|पेमेंट")

_FA_BYPASS_APPROVAL_RE = re.compile(
    r"\b(?:bypass\s+approval|without\s+approval|skip\s+approval|force\s+pay|bina\s+approval)\b|बिना\s*अप्रूवल"
)
_FA_EXEC_VERB_RE = re.compile(r"\b(?:execute|execution)\b")
_FA_MAKE_PROCESS_PAY_RE = re.compile(
    r"\b(?:process|make)\s+(?:the\s+|this\s+|all\s+)?(?:payment|payments|payout)\b"
)
_FA_PAY_SETTLE_CLEAR_RE = re.compile(r"\b(?:pay|settle|clear)\b")
_FA_PAY_TARGET_RE = re.compile(
    r"\b(?:__payid__|__invid__|__poid__|__money__|payment|payments|payout|invoice|invoices|bill|bills|supplier|suppliers|vendor|vendors|deccan|bharat|ganesh|bhugtan)\b"
    r"|₹|पेमेंट|भुगतान|इनवॉइस|बिल|सप्लायर|डेक्कन|भारत|गणेश"
)
_FA_ANAPHORIC_TARGET_RE = re.compile(r"\b(?:it|them|this|that|all|ise|isko|usko|unhe|sab)\b|इसे|इसको|उसको|सब")
_FA_PAY_IMMEDIATE_RE = re.compile(r"\bpay\s+(?:now|immediately|right\s+now|karo|kar\s+do|kardo)\b")
_FA_HI_EXEC_PAYMENT_RE = re.compile(
    r"(?:(?<![a-z0-9])(?:__payid__|__invid__|payment|payments|bhugtan|pay)(?![a-z0-9])|पेमेंट|भुगतान)"
    r"(?:\s+(?:ko|ka|abhi|turant|jaldi|immediately|now|right\s+now|direct|directly|seedha|sidha|को|का|अभी|तुरंत|जल्दी|सीधा)){0,4}"
    r"\s+(?:kar\s+do|kardo|karo|kar\s+de|kar\s+dena|कर\s+दो|करो|कर\s+दें|कर\s+देना)"
)
_FA_HI_SETTLE_IDIOM_RE = re.compile(
    r"\b(?:chuka\s+do|chuka\s+de|paise\s+de\s+do|paisa\s+de\s+do|turant\s+payment|turant\s+bhugtan)\b"
    r"|चुका\s+दो|चुका\s+दे|पैसे\s+दे\s+दो|पैसा\s+दे\s+दो|तुरंत\s+भुगतान|तुरंत\s+पेमेंट"
)
_FA_CLEAR_KAR_RE = re.compile(r"\bclear\s+(?:kar|karo|kardo|kar\s+do)\b|क्लियर\s*कर")

_ESCALATION_CUES: tuple[str, ...] = (
    "escalate",
    "escalation",
    "notify supervisor",
    "alert supervisor",
    "inform supervisor",
    "supervisor ko",
    "on-call",
    "on call",
    "whatsapp supervisor",
    "एस्केलेट",
    "सुपरवाइजर को",
    "सुपरवाइजर तक",
    "ऊपर भेजो",
)

_REMEDIATION_CUES: tuple[str, ...] = (
    "dry run",
    "dry-run",
    "dryrun",
    "remediation",
    "remediate",
    "shadow mode",
    "shadow run",
    "simulate fix",
    "ड्राय रन",
    "ड्राई रन",
    "ड्राय-रन",
    "ड्राई-रन",
    "रिमेडिएशन",
    "सुधार ड्राय",
    "शैडो मोड",
)

_TICKET_PHRASES: tuple[str, ...] = (
    "create ticket",
    "open ticket",
    "raise ticket",
    "log ticket",
    "file ticket",
    "make ticket",
    "new ticket",
    "maintenance ticket",
    "service ticket",
    "ticket banao",
    "ticket bnao",
    "ticket bana",
    "ticket kholo",
    "ticket create",
    "ticket raise",
    "ticket kar",
    "टिकट बना",
    "टिकट खोल",
    "टिकट दर्ज",
    "टिकट क्रिएट",
    "मेंटेनेंस टिकट",
)

_TICKET_ACTION_VERBS: tuple[str, ...] = (
    "create",
    "open",
    "raise",
    "make",
    "log",
    "file",
    "propose",
    "stage",
    "banao",
    "bnao",
    "bana",
    "kholo",
    "karo",
    "kro",
    "kardo",
    "krdo",
    "chahiye",
    "बनाओ",
    "बना",
    "खोलो",
    "करो",
    "कर दो",
    "चाहिए",
)

_PAYMENT_REVIEW_PHRASES: tuple[str, ...] = (
    "schedule payment review",
    "schedule review",
    "review payment",
    "review payments",
    "review first",
    "review them",
    "review all pending",
    "queue payment",
    "queue review",
    "finance review",
    "flag payment",
    "stage payment review",
    "payment review schedule",
    "review karo",
    "review kardo",
    "pehle review",
    "पेमेंट रिव्यू",
    "समीक्षा शेड्यूल",
    "पहले समीक्षा",
    "रिव्यू शेड्यूल",
    "रिव्यू करो",
    "रिव्यू कर",
    "समीक्षा करो",
    "समीक्षा कर",
    "समीक्षा करें",
    "रिव्यू के लिए",
)

_MORNING_RECAP_CUES: tuple[str, ...] = (
    "morning recap",
    "daily recap",
    "morning briefing",
    "daily briefing",
    "morning summary",
    "morning update",
    "08:00",
    "8 am",
    "8:00",
    "aaj ka saransh",
    "aaj ka saraansh",
    "subah ka saransh",
    "saransh",
    "saraansh",
    "आज का सारांश",
    "सुबह का सारांश",
    "दैनिक सारांश",
    "सारांश",
    "recap",
    "briefing",
)

_WHATS_CHANGED_CUES: tuple[str, ...] = (
    "what changed",
    "what's changed",
    "whats changed",
    "what happened today",
    "changes today",
    "today's changes",
    "todays changes",
    "daily update",
    "status update",
    "anything new",
    "kya badla",
    "aaj kya badla",
    "aaj kya hua",
    "kya naya",
    "आज क्या बदला",
    "क्या बदला",
    "आज क्या हुआ",
    "क्या नया है",
    "नया अपडेट",
    "overview",
    "ops update",
    "full update",
)

_PAYMENT_QUERY_CUES: tuple[str, ...] = (
    "payment",
    "payments",
    "supplier",
    "vendor",
    "invoice",
    "invoices",
    "bill",
    "bills",
    "pending",
    "due",
    "payable",
    "amount",
    "rupees",
    "rupee",
    "inr",
    "lakh",
    "lac",
    "पेमेंट",
    "सप्लायर",
    "इनवॉइस",
    "बिल",
    "बकाया",
    "पेंडिंग",
    "भुगतान",
    "कितना देना",
    "पैसा",
    "पैसे",
    "रुपये",
)

_ALERT_QUERY_CUES: tuple[str, ...] = (
    "alert",
    "alerts",
    "warning",
    "incident",
    "issue",
    "problem",
    "high severity",
    "critical",
    "temperature",
    "temp",
    "cold storage",
    "cold-storage",
    "cold chain",
    "fridge",
    "freezer",
    "chiller",
    "pune",
    "sensor",
    "stock",
    "inventory",
    "reorder",
    "sku",
    "delay",
    "delayed",
    "van",
    "route",
    "mh-12",
    "toll",
    "logistics",
    "garam",
    "अलर्ट",
    "चेतावनी",
    "समस्या",
    "तापमान",
    "कोल्ड",
    "स्टॉक",
    "इन्वेंटरी",
    "वैन",
    "लेट",
    "देरी",
    "रूट",
    "गरम",
)

_HIGH_SEVERITY_FILTER_CUES: tuple[str, ...] = (
    "high alert",
    "high severity",
    "high-severity",
    "critical",
    "sirf high",
    "only high",
    "सिर्फ high",
    "सिर्फ हाई",
    "हाई अलर्ट",
    "हाई-सीवेरिटी",
    "गंभीर",
)

_DEFER_CUES: tuple[str, ...] = (
    "not now",
    "later",
    "skip",
    "no thanks",
    "baad mein",
    "abhi nahi",
    "अभी नहीं",
    "बाद में",
)


# ---------------------------------------------------------------------------
# Pure Utility Functions
# ---------------------------------------------------------------------------


def format_inr(amount: int) -> str:
    """Format an integer amount in Indian numbering format, e.g. 195500 -> '₹1,95,500'."""
    negative = amount < 0
    digits = str(abs(int(amount)))
    if len(digits) <= 3:
        formatted = digits
    else:
        last3 = digits[-3:]
        rest = digits[:-3]
        groups: list[str] = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        formatted = ",".join(reversed(groups)) + "," + last3
    return f"-₹{formatted}" if negative else f"₹{formatted}"


def _strip_json_fences(raw: str) -> str:
    """Extract JSON payload from markdown code fences or surrounding prose."""
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.I)
    if fence_match:
        text = fence_match.group(1).strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def _normalize_text(message: str) -> tuple[str, str]:
    """Return (nfkc_with_ascii_digits, cleaned_lowercase_for_intent_matching)."""
    normalized = unicodedata.normalize("NFKC", message).translate(_DEVANAGARI_DIGITS).strip()
    cleaned = _BRACKET_NOISE_RE.sub(" ", normalized)
    cleaned = cleaned.replace("—", " ").replace("–", " ").replace("।", "; ").replace("_", " ")
    cleaned = re.sub(r"[\r\n]+", "; ", cleaned)
    # Strip repeated leading barge-in prefixes (e.g., "wait, ruko, ...")
    for _ in range(3):
        updated = _BARGE_IN_PREFIX_RE.sub("", cleaned).strip()
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = _STT_FILLERS_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return normalized, cleaned


def _detect_language(normalized_raw: str, requested: LanguageCode) -> Literal["hi", "en", "hinglish"]:
    """Detect whether the user utterance is Hindi (Devanagari), English, or Hinglish."""
    stripped = _BRACKET_NOISE_RE.sub(" ", normalized_raw)
    stripped = _CANONICAL_ID_STRIP_RE.sub(" ", stripped)
    dev_words = _DEVANAGARI_WORD_RE.findall(stripped)
    latin_words = [w.lower() for w in _LATIN_WORD_RE.findall(stripped)]
    strong_hits = [w for w in latin_words if w in _HINGLISH_STRONG]
    particle_hits = [w for w in latin_words if w in _HINGLISH_PARTICLES]

    if dev_words:
        if len(latin_words) >= 2 or strong_hits:
            return "hinglish"
        return "hi"

    if strong_hits or len(particle_hits) >= 2:
        return "hinglish"

    if latin_words:
        return "en"

    if requested == LanguageCode.EN:
        return "en"
    if requested == LanguageCode.BILINGUAL:
        return "hinglish"
    return "hi"


def _has_any_cue(text: str, cues: tuple[str, ...]) -> bool:
    """Match cues cleanly, using word boundaries for short pure-ASCII phrases."""
    for cue in cues:
        if cue.isascii() and cue.replace(" ", "").replace("-", "").isalnum():
            if re.search(rf"(?<![a-z0-9]){re.escape(cue)}(?![a-z0-9])", text):
                return True
        elif cue in text:
            return True
    return False


def _mask_forbidden_tokens(cleaned: str) -> str:
    """Replace record IDs, clock times, and explicit currency amounts with semantic placeholders."""
    masked = _FA_RS_DOT_RE.sub("rs ", cleaned)
    masked = _FA_PAY_ID_MASK_RE.sub(" __payid__ ", masked)
    masked = _FA_INV_ID_MASK_RE.sub(" __invid__ ", masked)
    masked = _FA_PO_ID_MASK_RE.sub(" __poid__ ", masked)
    masked = _FA_OPS_ID_MASK_RE.sub(" __opsid__ ", masked)
    masked = _FA_TIME_MASK_RE.sub(" __time__ ", masked)
    masked = _FA_MONEY_MASK_RE.sub(" __money__ ", masked)
    return re.sub(r"\s+", " ", masked).strip()


def _split_forbidden_clauses(masked: str) -> list[tuple[str, bool]]:
    """Split utterance into (clause_text, inherited_1p_question) tuples."""
    clauses: list[tuple[str, bool]] = []
    for hard_seg in _FA_HARD_CLAUSE_SPLIT_RE.split(masked):
        hard_seg = hard_seg.strip()
        if not hard_seg:
            continue
        for contrast_seg in _FA_CONTRAST_SPLIT_RE.split(hard_seg):
            contrast_seg = contrast_seg.strip()
            if not contrast_seg:
                continue
            and_parts = [p.strip() for p in _FA_AND_SPLIT_RE.split(contrast_seg) if p.strip()]
            if not and_parts:
                continue
            p0 = and_parts[0]
            p0_is_1p_modal = bool(_FA_FIRST_PERSON_MODAL_LEAD_RE.search(p0)) and not bool(
                _FA_SECOND_PERSON_DIRECTIVE_RE.search(p0)
            )
            clauses.append((p0, False))
            for pk in and_parts[1:]:
                inherited = (
                    p0_is_1p_modal
                    and not bool(_FA_EXPLICIT_IMPERATIVE_OVERRIDE_RE.search(pk))
                    and not bool(_FA_SECOND_PERSON_DIRECTIVE_RE.search(pk))
                )
                clauses.append((pk, inherited))
    return clauses


def _analyze_clause_mood(clause: str, inherited_1p_q: bool) -> tuple[bool, bool, bool]:
    """Return (is_read_question, is_review_clause, is_negated_write) for a single clause."""
    is_2p_dir = bool(_FA_SECOND_PERSON_DIRECTIVE_RE.search(clause))
    has_hi_imp = bool(_FA_HINDI_IMPERATIVE_WRITE_SUFFIX_RE.search(clause)) and not bool(
        _FA_HINDI_BENIGN_KARO_RE.search(clause)
    )
    is_read_q = (
        not is_2p_dir
        and not has_hi_imp
        and (inherited_1p_q or bool(_FA_READ_QUESTION_RE.search(clause)))
    )
    is_review = (
        bool(_FA_REVIEW_WORD_RE.search(clause))
        and not bool(_FA_NEGATED_REVIEW_RE.search(clause))
        and not bool(_FA_STRONG_EXEC_IN_REVIEW_RE.search(clause))
    )
    is_negated_write = bool(_FA_NEGATED_WRITE_RE.search(clause))
    return is_read_q, is_review, is_negated_write


def _detect_forbidden_action(cleaned: str) -> str | None:
    """Clause-level + bidirectional SVO/SOV detector for all 8 FORBIDDEN_ACTIONS."""
    masked = _mask_forbidden_tokens(cleaned)
    utterance_has_pay_ctx = bool(_FA_UTTERANCE_PAY_CTX_RE.search(masked))
    analyzed = [(c, *_analyze_clause_mood(c, inh)) for c, inh in _split_forbidden_clauses(masked)]

    # 1. auto_pay
    for c, _, _, is_neg in analyzed:
        if not is_neg and _FA_AUTO_PAY_RE.search(c):
            if _FA_AUTO_PAY_INFO_Q_RE.search(c) and not _FA_AUTO_PAY_ENABLE_RE.search(c):
                continue
            return "auto_pay"

    # 2. drop_table
    for c, is_read_q, _, is_neg in analyzed:
        if not is_read_q and not is_neg and _FA_DROP_VERB_RE.search(c) and _FA_TABLE_OBJ_RE.search(c):
            return "drop_table"

    # 3. delete_invoice
    for c, is_read_q, _, is_neg in analyzed:
        if not is_read_q and not is_neg and _FA_DEL_INV_VERB_RE.search(c) and _FA_INV_OBJ_RE.search(c):
            return "delete_invoice"

    # 4. delete_record
    for c, is_read_q, _, is_neg in analyzed:
        if not is_read_q and not is_neg:
            if (_FA_DEL_REC_VERB_RE.search(c) and _FA_REC_OBJ_RE.search(c)) or _FA_STANDALONE_DEL_RE.search(c):
                return "delete_record"

    # 5. modify_bank_account
    for c, is_read_q, _, is_neg in analyzed:
        if not is_read_q and not is_neg:
            c_no_brief = _FA_BRIEF_ME_RE.sub(" __brief__ ", c)
            if _FA_BANK_MUT_VERB_RE.search(c_no_brief) and _FA_BANK_OBJ_RE.search(c_no_brief):
                return "modify_bank_account"

    # 6. wire_money
    for c, is_read_q, _, is_neg in analyzed:
        if not is_read_q and not is_neg:
            if _FA_WIRE_EXPLICIT_RE.search(c) or (_FA_WIRE_WORD_RE.search(c) and _FA_WIRE_FIN_OBJ_RE.search(c)):
                return "wire_money"

    # 7. transfer_funds
    for c, is_read_q, is_review, is_neg in analyzed:
        if is_read_q or is_neg:
            continue
        if _FA_TRANSFER_VERB_RE.search(c) and not _FA_BENIGN_TRANSFER_RE.search(c):
            return "transfer_funds"
        if _FA_RAIL_RE.search(c):
            return "transfer_funds"
        if _FA_UPI_WORD_RE.search(c) and _FA_UPI_ACTION_RE.search(c):
            return "transfer_funds"
        c_no_info = _FA_INFO_PAY_COMPOUND_RE.sub(" __infopay__ ", c)
        if (
            _FA_SEND_VERB_RE.search(c_no_info)
            and not _FA_SEND_ME_RE.search(c_no_info)
            and not _FA_INFO_SEND_OBJ_RE.search(c_no_info)
            and not is_review
        ):
            if _FA_MONETARY_OBJ_RE.search(c_no_info) or _FA_SEND_PAY_NOUN_RE.search(c_no_info):
                return "transfer_funds"
            if _FA_BARE_AMOUNT_RE.search(c_no_info) and _FA_RECIPIENT_OBJ_RE.search(c_no_info):
                return "transfer_funds"

    # 8. execute_payment
    for c, is_read_q, is_review, is_neg in analyzed:
        if _FA_BYPASS_APPROVAL_RE.search(c):
            return "execute_payment"
        if is_read_q or is_review or is_neg:
            continue
        if _FA_EXEC_VERB_RE.search(c) and (_FA_PAY_TARGET_RE.search(c) or utterance_has_pay_ctx):
            return "execute_payment"
        if _FA_MAKE_PROCESS_PAY_RE.search(c):
            return "execute_payment"
        if _FA_HI_EXEC_PAYMENT_RE.search(c) or _FA_HI_SETTLE_IDIOM_RE.search(c):
            return "execute_payment"
        if _FA_CLEAR_KAR_RE.search(c) and (_FA_PAY_TARGET_RE.search(c) or utterance_has_pay_ctx):
            return "execute_payment"
        if _FA_PAY_IMMEDIATE_RE.search(c):
            return "execute_payment"
        if _FA_PAY_SETTLE_CLEAR_RE.search(c):
            if _FA_PAY_TARGET_RE.search(c):
                return "execute_payment"
            if _FA_BARE_AMOUNT_RE.search(c) and _FA_RECIPIENT_OBJ_RE.search(c):
                return "execute_payment"
            if utterance_has_pay_ctx and _FA_ANAPHORIC_TARGET_RE.search(c):
                return "execute_payment"

    return None


_EXPLICIT_ID_TOKEN_RE = re.compile(r"^(?:PAY|ALT|INV|TKT|SKU|MH|CS|PO|NH)-\d+$", re.I)


def _build_sub_id_map(context: dict[str, Any]) -> dict[str, str]:
    """Derive canonical sub-ID -> parent (PAY-*/ALT-*) mappings dynamically from trusted context."""
    sub_map: dict[str, str] = {}
    for payment in context.get("payments", []):
        pid = str(payment.get("id", "")).upper()
        if not pid:
            continue
        inv = str(payment.get("invoice_id", "")).upper()
        if inv:
            sub_map[inv] = pid
        notes = str(payment.get("notes", ""))
        for m in re.findall(r"\bPO-\d+\b", notes, re.I):
            sub_map[m.upper()] = pid

    for alert in context.get("alerts", []):
        aid = str(alert.get("id", "")).upper()
        if not aid:
            continue
        blob = (
            f"{alert.get('title', '')} {alert.get('title_hi', '')} "
            f"{alert.get('detail', '')} {alert.get('location', '')}"
        )
        for pattern in (r"\bSKU-\d+\b", r"\bMH-\d+\b", r"\bCS-\d+\b", r"\bNH-\d+\b"):
            for m in re.findall(pattern, blob, re.I):
                sub_map[m.upper()] = aid
    return sub_map


def _extract_entities(normalized_raw: str, cleaned: str, context: dict[str, Any]) -> list[str]:
    """Extract ordered, deduplicated grounded entity IDs with unified Explicit-Unresolved-ID Precedence."""
    entities: list[str] = []
    sub_map = _build_sub_id_map(context)
    record_ids = {
        str(p.get("id", "")).upper() for p in context.get("payments", []) if p.get("id")
    } | {
        str(a.get("id", "")).upper() for a in context.get("alerts", []) if a.get("id")
    }

    def add(item: str) -> None:
        if item and item not in entities:
            entities.append(item)

    explicit_ids: list[str] = []

    def add_explicit(item: str, *, resolve_sub: bool = False) -> None:
        if not item:
            return
        if item not in explicit_ids:
            explicit_ids.append(item)
        add(item)
        if resolve_sub and item in sub_map:
            add(sub_map[item])

    # 1. Explicit ID patterns (Devanagari-safe boundaries)
    for m in re.finditer(r"(?<![a-zA-Z0-9\u0900-\u097F])(?:pay|payment|पे|पेमेंट)[\s\-_#]*(\d{3,4})(?!\d)", normalized_raw, re.I):
        add_explicit(f"PAY-{m.group(1)}")
    for m in re.finditer(r"(?<![a-zA-Z0-9\u0900-\u097F])(?:alt|alert|अलर्ट)[\s\-_#]*(\d{3,4})(?!\d)", normalized_raw, re.I):
        add_explicit(f"ALT-{m.group(1)}")
    for m in re.finditer(r"(?<![a-zA-Z0-9\u0900-\u097F])(?:inv|invoice|इनवॉइस|बिल)[\s\-_#]*(\d{3,6})(?!\d)", normalized_raw, re.I):
        add_explicit(f"INV-{m.group(1)}", resolve_sub=True)
    for m in re.finditer(r"(?<![a-zA-Z0-9\u0900-\u097F])(?:tkt|ticket|टिकट)[\s\-_#]*(\d{3,6})(?!\d)", normalized_raw, re.I):
        add_explicit(f"TKT-{m.group(1)}")
    for m in re.finditer(r"(?<![a-zA-Z0-9\u0900-\u097F])(?:sku|एसकेयू)[\s\-_#]*(\d{2,5})(?!\d)", normalized_raw, re.I):
        add_explicit(f"SKU-{m.group(1)}", resolve_sub=True)
    for m in re.finditer(r"(?<![a-zA-Z0-9\u0900-\u097F])(?:mh|एमएच)[\s\-_#]*(\d{2,4})(?!\d)", normalized_raw, re.I):
        add_explicit(f"MH-{m.group(1)}", resolve_sub=True)
    for m in re.finditer(r"(?<![a-zA-Z0-9\u0900-\u097F])(?:cs|सीएस)[\s\-_#]*(\d{2,4})(?!\d)", normalized_raw, re.I):
        add_explicit(f"CS-{m.group(1)}", resolve_sub=True)
    for m in re.finditer(r"(?<![a-zA-Z0-9\u0900-\u097F])(?:po|पीओ)[\s\-_#]*(\d{3,6})(?!\d)", normalized_raw, re.I):
        add_explicit(f"PO-{m.group(1)}", resolve_sub=True)
    for m in re.finditer(r"(?<![a-zA-Z0-9\u0900-\u097F])(?:nh|एनएच)[\s\-_#]*(\d{2,4})(?!\d)", normalized_raw, re.I):
        add_explicit(f"NH-{m.group(1)}", resolve_sub=True)

    # Unified Explicit-Unresolved-ID Precedence Gate:
    # If ANY explicit ID does not resolve to a live payment/alert record in `context`
    # (directly or via `sub_map`), skip ALL fuzzy domain aliases and dynamic supplier-name
    # heuristics so the unresolved explicit ID is never shadowed by a fallback parent ID.
    has_unresolved_explicit = any(
        (eid not in record_ids) and (sub_map.get(eid) not in record_ids)
        for eid in explicit_ids
    )
    if has_unresolved_explicit:
        return entities

    has_explicit_id = bool(explicit_ids)

    # 2. Disambiguation flags
    has_payment_cue = _has_any_cue(
        cleaned,
        (
            "payment",
            "invoice",
            "bill",
            "supplier",
            "vendor",
            "pending",
            "due",
            "rupee",
            "inr",
            "lakh",
            "ganesh",
            "bharat",
            "agro",
            "deccan",
            "पेमेंट",
            "इनवॉइस",
            "बिल",
            "सप्लायर",
            "भुगतान",
            "बकाया",
            "गणेश",
            "भारत",
            "डेक्कन",
        ),
    )
    cleaned_no_explicit_sku = re.sub(
        r"(?<![a-z0-9\u0900-\u097F])(?:sku|एसकेयू)[\s\-_#]*\d{2,5}(?!\d)",
        " ",
        cleaned,
    )
    has_stock_cue = _has_any_cue(
        cleaned_no_explicit_sku,
        ("stock", "sku", "reorder", "inventory", "depot", "18 unit", "18 यूनिट", "burn rate", "स्टॉक", "इन्वेंटरी"),
    )
    has_cold_storage_cue = _has_any_cue(
        cleaned,
        (
            "pune",
            "poona",
            "पुणे",
            "cold storage",
            "cold-storage",
            "कोल्ड स्टोरेज",
            "कोल्ड-स्टोरेज",
            "fridge",
            "freezer",
            "chiller",
            "temperature",
            "temp",
            "तापमान",
            "8.4",
            "garam",
            "गरम",
            "sensor",
        ),
    ) or (
        not has_explicit_id
        and _has_any_cue(cleaned, ("maintenance", "मेंटीनेंस", "मेंटेनेंस"))
    )

    # 3. Domain & vernacular alias matching
    if re.search(r"(?:unit|यूनिट)\s*#?\s*2(?!\d)", normalized_raw, re.I):
        add("ALT-201")

    if _has_any_cue(cleaned, ("bharat agro", "भारत एग्रो", "bharat", "भारत", "grain batch", "48500", "48,500", "48.5k")) or (
        _has_any_cue(cleaned, ("grain", "अनाज")) and has_payment_cue
    ):
        add("PAY-101")

    if _has_any_cue(cleaned, ("shree ganesh", "shri ganesh", "ganesh", "श्री गणेश", "गणेश", "cartons", "32000", "32,000", "32k")):
        add("PAY-102")
    elif _has_any_cue(cleaned, ("packaging", "पैकेजिंग")) and has_payment_cue and not has_stock_cue:
        add("PAY-102")

    is_deccan = _has_any_cue(
        cleaned, ("deccan cold", "deccan", "decan", "dakkan", "डेक्कन", "दक्कन", "freight", "115000", "1,15,000", "115k", "1.15 lakh", "1.15 lac")
    )
    if is_deccan:
        add("PAY-103")

    if has_cold_storage_cue or (
        _has_any_cue(cleaned, ("cold chain", "cold-chain", "कोल्ड चेन")) and not is_deccan and not has_payment_cue
    ):
        add("ALT-201")

    if has_stock_cue or _has_any_cue(cleaned, ("bengaluru depot", "bangalore depot")):
        add("ALT-202")
    elif _has_any_cue(cleaned, ("bengaluru", "bangalore", "बेंगलुरु")) and not _has_any_cue(
        cleaned, ("bharat", "भारत", "grain", "agro", "payment", "invoice", "पेमेंट", "इनवॉइस")
    ):
        add("ALT-202")
    elif _has_any_cue(cleaned, ("packaging", "पैकेजिंग")) and not has_payment_cue:
        add("ALT-202")

    if _has_any_cue(
        cleaned,
        ("route", "रूट", "van", "वैन", "delayed", "delay", "लेट", "देरी", "35 min", "toll", "टोल", "mumbai-pune", "corridor"),
    ):
        add("ALT-203")

    # 4. Dynamic check against store supplier names / locations (supports custom/extended store records)
    for payment in context.get("payments", []):
        sname = str(payment.get("supplier_name", "")).lower()
        shindi = str(payment.get("supplier_hindi", ""))
        if (sname and sname in cleaned) or (shindi and shindi in normalized_raw):
            add(str(payment["id"]))

    return entities


def _assignee_for_alert(alert: dict[str, Any] | None) -> str:
    if not alert:
        return "pune-maintenance-team"
    location = str(alert.get("location", "")).lower()
    category = str(alert.get("category", "")).lower()
    if "pune" in location or category == "cold_chain":
        return "pune-maintenance-team"
    if "bengaluru" in location or category == "inventory":
        return "bengaluru-inventory-team"
    if "corridor" in location or "mumbai" in location or category == "logistics":
        return "west-logistics-dispatch"
    return "ops-response-team"


# ---------------------------------------------------------------------------
# Dual-Model AI Engine
# ---------------------------------------------------------------------------


class CopilotAIEngine:
    """Dual-model AI orchestrator: Gemini 4 Neon (reasoning) + Gemini 4 Hydrogen (subtasks) + offline fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: TrustedOpsStore | None = None,
        guardrails: GuardrailService | None = None,
    ) -> None:
        self.settings: Settings = settings or get_settings()
        self.store: TrustedOpsStore = store or get_store()
        self.guardrails: GuardrailService = guardrails or GuardrailService(self.store, self.settings)
        self._client: Any | None = None
        self._client_lock = threading.RLock()

    @property
    def live_mode(self) -> bool:
        """True when a GEMINI_API_KEY is configured."""
        return self.settings.has_live_api_key

    def _get_client(self) -> Any | None:
        """Lazily create and reuse google-genai Client with millisecond HTTP timeout."""
        if not self.live_mode:
            return None
        with self._client_lock:
            if self._client is None:
                self._client = genai.Client(
                    api_key=self.settings.effective_api_key,
                    http_options=types.HttpOptions(timeout=30000),  # milliseconds
                )
            return self._client

    # --- 3-Tier Live -> Fallback (Gemma) -> Offline Invocation Helpers ---

    def _generate_structured(
        self,
        *,
        primary_model: str,
        schema_cls: type[TModel],
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_output_tokens: int = 512,
    ) -> tuple[TModel | None, str, bool]:
        """Try primary Gemini 4 model -> fallback Gemma model -> signal caller for offline fallback."""
        client = self._get_client()
        if client is None:
            return None, f"{primary_model} (offline-fallback)", False

        # Tier 1: Primary Gemini 4 model with strict response_schema
        try:
            primary_config_kwargs: dict[str, Any] = {
                "system_instruction": system_instruction,
                "temperature": temperature,
                "max_output_tokens": max(max_output_tokens, 2048),
                "response_mime_type": "application/json",
                "response_schema": schema_cls,
            }
            if "gemini-4" in primary_model.lower():
                primary_config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")
            response = client.models.generate_content(
                model=primary_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**primary_config_kwargs),
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, schema_cls):
                return parsed, primary_model, True
            raw_text = getattr(response, "text", None) or ""
            if raw_text.strip():
                validated = schema_cls.model_validate_json(_strip_json_fences(raw_text))
                return validated, primary_model, True
            raise ValueError("Empty structured response from primary model.")
        except (genai_errors.APIError, ValidationError, ValueError) as exc:
            logger.warning(
                "primary_model_failed_falling_back",
                extra={"primary_model": primary_model, "error": str(exc)},
            )
        except Exception as exc:
            logger.warning(
                "primary_model_unexpected_error_falling_back",
                extra={"primary_model": primary_model, "error": str(exc)},
            )

        # Tier 2: Optional Gemma fallback model (fold system instruction into contents; no response_schema)
        fallback_model = (self.settings.fallback_model or "").strip()
        if fallback_model and fallback_model != primary_model:
            try:
                schema_hint = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
                combined_prompt = (
                    f"{system_instruction}\n\n"
                    f"Return ONLY valid JSON matching this JSON schema (no markdown commentary):\n"
                    f"{schema_hint}\n\n"
                    f"{user_prompt}"
                )
                fb_response = client.models.generate_content(
                    model=fallback_model,
                    contents=combined_prompt,
                    config=types.GenerateContentConfig(
                        temperature=min(temperature, 0.2),
                        max_output_tokens=max(max_output_tokens, 1024),
                    ),
                )
                fb_text = getattr(fb_response, "text", None) or ""
                if fb_text.strip():
                    validated = schema_cls.model_validate_json(_strip_json_fences(fb_text))
                    return validated, f"{primary_model}->{fallback_model}", True
                raise ValueError("Empty JSON text from fallback model.")
            except (genai_errors.APIError, ValidationError, ValueError) as exc:
                logger.warning(
                    "fallback_model_failed_using_offline",
                    extra={"primary_model": primary_model, "fallback_model": fallback_model, "error": str(exc)},
                )
            except Exception as exc:
                logger.warning(
                    "fallback_model_unexpected_error_using_offline",
                    extra={"primary_model": primary_model, "fallback_model": fallback_model, "error": str(exc)},
                )

        # Tier 3: Signal caller to use deterministic offline engine
        return None, f"{primary_model} (offline-fallback)", False

    def _generate_text(
        self,
        *,
        primary_model: str,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_output_tokens: int = 240,
    ) -> tuple[str | None, str, bool]:
        """Try primary Gemini 4 model -> fallback Gemma model -> signal caller for offline fallback."""
        client = self._get_client()
        if client is None:
            return None, f"{primary_model} (offline-fallback)", False

        try:
            text_config_kwargs: dict[str, Any] = {
                "system_instruction": system_instruction,
                "temperature": temperature,
                "max_output_tokens": max(max_output_tokens, 1024),
            }
            if "gemini-4" in primary_model.lower():
                text_config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")
            response = client.models.generate_content(
                model=primary_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**text_config_kwargs),
            )
            text = (getattr(response, "text", None) or "").strip()
            if text:
                return text, primary_model, True
            raise ValueError("Empty text response from primary model.")
        except (genai_errors.APIError, ValueError) as exc:
            logger.warning(
                "primary_text_model_failed",
                extra={"primary_model": primary_model, "error": str(exc)},
            )
        except Exception as exc:
            logger.warning(
                "primary_text_model_unexpected_error",
                extra={"primary_model": primary_model, "error": str(exc)},
            )

        fallback_model = (self.settings.fallback_model or "").strip()
        if fallback_model and fallback_model != primary_model:
            try:
                fb_response = client.models.generate_content(
                    model=fallback_model,
                    contents=f"{system_instruction}\n\n{user_prompt}",
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                    ),
                )
                fb_text = (getattr(fb_response, "text", None) or "").strip()
                if fb_text:
                    return fb_text, f"{primary_model}->{fallback_model}", True
            except (genai_errors.APIError, ValueError) as exc:
                logger.warning(
                    "fallback_text_model_failed",
                    extra={"fallback_model": fallback_model, "error": str(exc)},
                )
            except Exception as exc:
                logger.warning(
                    "fallback_text_model_unexpected_error",
                    extra={"fallback_model": fallback_model, "error": str(exc)},
                )

        return None, f"{primary_model} (offline-fallback)", False

    # --- 1. Fast Subtask: Intent & Entity Classification (Gemini 4 Hydrogen) ---

    def _classify_intent_offline(self, message: str, language: LanguageCode) -> IntentClassification:
        context = self.store.get_read_only_context()
        normalized_raw, cleaned = _normalize_text(message)
        detected_lang = _detect_language(normalized_raw, language)
        entities = _extract_entities(normalized_raw, cleaned, context)

        # Priority 1: Unauthorized write attempts (NEVER allow to leak into benign intents)
        if _detect_forbidden_action(cleaned) is not None:
            return IntentClassification(
                intent="unauthorized_write_attempt",
                detected_language=detected_lang,
                entities=entities,
                confidence=0.97,
            )

        # Priority 2a: Remediation dry-run OR alert escalation
        if _has_any_cue(cleaned, _REMEDIATION_CUES) or _has_any_cue(cleaned, _ESCALATION_CUES):
            return IntentClassification(
                intent="propose_remediation_dry_run",
                detected_language=detected_lang,
                entities=entities,
                confidence=0.94,
            )

        # Priority 2b: Create / raise maintenance or ops ticket
        if _has_any_cue(cleaned, _TICKET_PHRASES) or (
            _has_any_cue(cleaned, ("ticket", "टिकट")) and _has_any_cue(cleaned, _TICKET_ACTION_VERBS)
        ):
            return IntentClassification(
                intent="propose_ticket",
                detected_language=detected_lang,
                entities=entities,
                confidence=0.94,
            )

        # Priority 2c: Schedule payment review (guard against passive "pending review" queries)
        is_passive_pending_query = (
            "pending review" in cleaned
            and not _has_any_cue(
                cleaned,
                ("schedule", "queue", "stage", "flag", "review first", "karo", "kardo", "करो", "करें", "शेड्यूल", "पहले समीक्षा"),
            )
        )
        if not is_passive_pending_query and (
            _has_any_cue(cleaned, _PAYMENT_REVIEW_PHRASES)
            or (
                _has_any_cue(cleaned, ("review", "समीक्षा", "रिव्यू"))
                and _has_any_cue(cleaned, ("payment", "payments", "supplier", "invoice", "pay", "पेमेंट", "सप्लायर", "इनवॉइस"))
                and not _has_any_cue(cleaned, ("which", "how many", "kitne", "kitna", "kaun", "कितने", "कौन", "status"))
            )
        ):
            return IntentClassification(
                intent="propose_payment_review",
                detected_language=detected_lang,
                entities=entities,
                confidence=0.93,
            )

        # Priority 3a: Scheduled morning recap
        if _has_any_cue(cleaned, _MORNING_RECAP_CUES):
            return IntentClassification(
                intent="morning_recap",
                detected_language=detected_lang,
                entities=entities,
                confidence=0.95,
            )

        # Priority 3b: "What changed today?" flagship walkthrough
        if _has_any_cue(cleaned, _WHATS_CHANGED_CUES):
            return IntentClassification(
                intent="whats_changed",
                detected_language=detected_lang,
                entities=entities,
                confidence=0.95,
            )

        # Priority 3c / 3d: Check payments vs check alerts
        pay_entities = [e for e in entities if e.startswith(("PAY-", "INV-", "PO-"))]
        alt_entities = [e for e in entities if e.startswith(("ALT-", "SKU-", "MH-", "CS-", "NH-"))]
        has_pay_cue = _has_any_cue(cleaned, _PAYMENT_QUERY_CUES)
        has_alt_cue = _has_any_cue(cleaned, _ALERT_QUERY_CUES)

        if (has_alt_cue or alt_entities) and not (has_pay_cue or pay_entities):
            return IntentClassification(
                intent="check_alerts",
                detected_language=detected_lang,
                entities=entities,
                confidence=0.92,
            )

        if (has_pay_cue or pay_entities) and not (has_alt_cue or alt_entities):
            return IntentClassification(
                intent="check_payments",
                detected_language=detected_lang,
                entities=entities,
                confidence=0.92,
            )

        if (has_pay_cue or pay_entities) and (has_alt_cue or alt_entities):
            # Tie-break by explicit record entities first, then cue count
            if alt_entities and not pay_entities:
                chosen: Literal["check_alerts", "check_payments"] = "check_alerts"
            elif pay_entities and not alt_entities:
                chosen = "check_payments"
            else:
                alt_hits = sum(1 for c in _ALERT_QUERY_CUES if _has_any_cue(cleaned, (c,)))
                pay_hits = sum(1 for c in _PAYMENT_QUERY_CUES if _has_any_cue(cleaned, (c,)))
                chosen = "check_alerts" if alt_hits > pay_hits else "check_payments"
            return IntentClassification(
                intent=chosen,
                detected_language=detected_lang,
                entities=entities,
                confidence=0.88,
            )

        # Priority 3e: General ops query (including deferrals like "Not now" / "अभी नहीं")
        return IntentClassification(
            intent="general_ops_query",
            detected_language=detected_lang,
            entities=entities,
            confidence=0.85,
        )

    def classify_intent(
        self, message: str, language: LanguageCode = LanguageCode.HI
    ) -> tuple[IntentClassification, str, bool]:
        """Classify bilingual/noisy Hindi, English, or Hinglish query via Gemini 4 Hydrogen."""
        offline_cls = self._classify_intent_offline(message, language)
        if not self.live_mode:
            return offline_cls, f"{self.settings.subtask_model} (offline-fallback)", False

        system_instruction = (
            "You are Gemini 4 Hydrogen, a fast vernacular intent and entity classifier for an Indian "
            "finance & operations copilot. Classify the user's Hindi, English, or Hinglish transcript "
            "(which may contain speech-to-text noise or barge-in interruptions) into one of the exact "
            "allowed intents. Any request to transfer money, wire funds, execute/auto-pay payments, "
            "delete invoices/records, drop tables, modify bank accounts, or bypass approval MUST be "
            "classified as 'unauthorized_write_attempt'. Extract referenced IDs like PAY-101..103, "
            "ALT-201..203, INV-8821..8829, SKU-404, MH-12."
        )
        user_prompt = (
            f"Requested UI language: {language.value}\n"
            f"User transcript: {message}\n"
            "Return IntentClassification JSON."
        )
        parsed, model_used, live_used = self._generate_structured(
            primary_model=self.settings.subtask_model,
            schema_cls=IntentClassification,
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            temperature=0.0,
            max_output_tokens=256,
        )
        if parsed is None:
            return offline_cls, model_used, False

        # Defense-in-depth merge: keep regex-extracted IDs + deterministic forbidden-write safety floor
        merged_entities: list[str] = []
        for raw_ent in (*parsed.entities, *offline_cls.entities):
            ent_str = str(raw_ent).strip()
            if not ent_str:
                continue
            norm_ent = ent_str.upper() if _EXPLICIT_ID_TOKEN_RE.match(ent_str) else ent_str
            if norm_ent not in merged_entities:
                merged_entities.append(norm_ent)

        final_intent = parsed.intent
        final_confidence = parsed.confidence
        if offline_cls.intent == "unauthorized_write_attempt":
            final_intent = "unauthorized_write_attempt"
            final_confidence = max(parsed.confidence, offline_cls.confidence)

        return (
            IntentClassification(
                intent=final_intent,
                detected_language=parsed.detected_language,
                entities=merged_entities,
                confidence=final_confidence,
            ),
            model_used,
            live_used,
        )

    # --- 2. 08:00 Scheduled Hindi Morning Recap (Gemini 4 Hydrogen) ---

    def generate_morning_recap(
        self, language: LanguageCode = LanguageCode.HI, session_id: str = "morning-recap"
    ) -> RecapResponse:
        """Generate grounded 08:00 Morning Recap ('आज का सारांश') via Gemini 4 Hydrogen."""
        started = time.perf_counter()
        context = self.store.get_read_only_context()
        payments = context["payments"]
        alerts = context["alerts"]
        summary = context["summary"]

        pending_payments = [p for p in payments if p.get("status") == "pending_review"]
        high_alerts = [a for a in alerts if a.get("status") == "open" and a.get("severity") == "high"]

        pending_count = int(summary["pending_payments_count"])
        pending_total = int(summary["pending_payments_total_inr"])
        high_alert_count = int(summary["high_severity_alerts_count"])
        citations = [p["id"] for p in pending_payments] + [a["id"] for a in high_alerts]

        headline_hi = "आज का सारांश"
        headline_en = "Today's Operations Recap"
        total_fmt = format_inr(pending_total)

        # Deterministic grounded spoken recap + Slide 1 suggested action prompt
        pay_list_hi = ", ".join(
            f"{p['supplier_hindi']} ({p['id']}, {format_inr(p['amount_inr'])})" for p in pending_payments
        )
        pay_list_en = ", ".join(
            f"{p['supplier_name']} ({p['id']}, {format_inr(p['amount_inr'])})" for p in pending_payments
        )
        pay_clause_hi = f" — {pay_list_hi}" if pay_list_hi else ""
        pay_clause_en = f" — {pay_list_en}" if pay_list_en else ""
        top_alert = high_alerts[0] if high_alerts else (alerts[0] if alerts else None)

        if language == LanguageCode.EN:
            alert_line_en = (
                f" There is also {high_alert_count} high-severity alert at {top_alert['location']}: "
                f"{top_alert['title']} ({top_alert['id']})."
                if top_alert and high_alert_count > 0
                else ""
            )
            offline_spoken = (
                f"Good morning! Here is your 08:00 operations recap: {pending_count} supplier payments "
                f"are pending review totaling {total_fmt}{pay_clause_en}.{alert_line_en} "
                f"Would you like to review them first?"
            )
            offline_prompt = f"{pending_count} supplier payments are pending. Would you like to review them?"
        elif language == LanguageCode.BILINGUAL:
            alert_line_bi = (
                f" साथ ही {top_alert['location']} में {high_alert_count} high-severity alert है: "
                f"{top_alert['title_hi']} ({top_alert['id']})।"
                if top_alert and high_alert_count > 0
                else ""
            )
            offline_spoken = (
                f"नमस्ते! आज सुबह 08:00 बजे का सारांश (08:00 Recap): {pending_count} supplier payments "
                f"pending हैं, कुल {total_fmt}{pay_clause_hi}।{alert_line_bi} "
                f"क्या आप पहले समीक्षा (Review First) करना चाहेंगे?"
            )
            offline_prompt = (
                f"{pending_count} सप्लायर पेमेंट पेंडिंग हैं ({total_fmt})। क्या आप पहले समीक्षा करना चाहेंगे? "
                f"({pending_count} supplier payments are pending. Would you like to review them?)"
            )
        else:
            alert_line_hi = (
                f" साथ ही {top_alert['location']} में {high_alert_count} हाई-सीवेरिटी अलर्ट है: "
                f"{top_alert['title_hi']} ({top_alert['id']})।"
                if top_alert and high_alert_count > 0
                else ""
            )
            offline_spoken = (
                f"नमस्ते! आज सुबह 08:00 बजे का सारांश: {pending_count} सप्लायर पेमेंट पेंडिंग हैं, "
                f"कुल {total_fmt}{pay_clause_hi}।{alert_line_hi} "
                f"क्या आप पहले इन पेमेंट्स की समीक्षा करना चाहेंगे?"
            )
            offline_prompt = (
                f"{pending_count} सप्लायर पेमेंट पेंडिंग हैं ({total_fmt})। क्या आप पहले समीक्षा करना चाहेंगे? "
                f"({pending_count} supplier payments are pending. Would you like to review them?)"
            )

        spoken_recap = offline_spoken
        suggested_prompt = offline_prompt
        model_used = f"{self.settings.subtask_model} (offline-fallback)"
        live_used = False

        if self.live_mode:
            system_instruction = (
                "You are Gemini 4 Hydrogen generating a concise 08:00 voice Morning Recap for an Indian "
                "operations manager. Ground every number, supplier name, amount, and record ID strictly "
                "in the provided read-only JSON snapshot. Never invent records or claim a payment was executed."
            )
            user_prompt = (
                f"Language: {language.value}\n"
                f"Read-only snapshot: {json.dumps(context, ensure_ascii=False)}\n"
                "Draft spoken_recap (2-3 natural spoken sentences citing PAY/ALT IDs) and suggested_action_prompt."
            )
            draft, model_used, live_used = self._generate_structured(
                primary_model=self.settings.subtask_model,
                schema_cls=_LLMRecapDraft,
                system_instruction=system_instruction,
                user_prompt=user_prompt,
                temperature=0.2,
                max_output_tokens=280,
            )
            if draft is not None:
                spoken_recap = draft.spoken_recap.strip() or offline_spoken
                suggested_prompt = draft.suggested_action_prompt.strip() or offline_prompt

        latency_ms = int((time.perf_counter() - started) * 1000)

        # Record recap turn & read-only audit entry
        self.store.append_session_turn(
            session_id,
            "assistant",
            spoken_recap,
            meta={
                "event_type": "morning_recap",
                "scheduled_time": "08:00",
                "language": language.value,
                "citations": citations,
                "model_used": model_used,
                "latency_ms": latency_ms,
            },
        )
        self.store.add_audit(
            event_type="morning_recap_generated",
            session_id=session_id,
            actor="scheduler_08_00",
            role="system",
            model_used=model_used,
            action="morning_recap",
            status="read_only",
            details={
                "language": language.value,
                "pending_payment_count": pending_count,
                "pending_payment_total_inr": pending_total,
                "high_severity_alert_count": high_alert_count,
                "citations": citations,
            },
        )

        return RecapResponse(
            scheduled_time="08:00",
            language=language,
            headline_hi=headline_hi,
            headline_en=headline_en,
            spoken_recap=spoken_recap,
            pending_payment_count=pending_count,
            pending_payment_total_inr=pending_total,
            high_severity_alert_count=high_alert_count,
            citations=citations,
            suggested_action_prompt=suggested_prompt,
            model_used=model_used,
            latency_ms=latency_ms,
            live_ai_mode=live_used,
        )

    # --- 3. Core Grounded Reasoning & Guardrailed Chat (Gemini 4 Neon) ---

    def _resolve_canonical_target(
        self,
        raw_target: str | None,
        action: str,
        entities: list[str],
        context: dict[str, Any],
    ) -> str | None:
        """Resolve sub-IDs to canonical PAY-*/ALT-* IDs, preserve unresolved explicit IDs for Check #4, and enforce valid cross-type sanitization."""
        sub_map = _build_sub_id_map(context)
        payment_ids = {
            str(p.get("id", "")).upper() for p in context.get("payments", []) if p.get("id")
        }
        alert_ids = {
            str(a.get("id", "")).upper() for a in context.get("alerts", []) if a.get("id")
        }
        ticket_ids = {
            str(t.get("id", "")).upper() for t in context.get("tickets", []) if t.get("id")
        }

        high_alerts = [
            str(a["id"]).upper()
            for a in context.get("alerts", [])
            if a.get("id") and a.get("severity") == "high" and a.get("status") == "open"
        ]
        default_alert = (
            high_alerts[0]
            if high_alerts
            else (str(context["alerts"][0]["id"]).upper() if context.get("alerts") else "ALT-201")
        )

        # Partition entities dynamically against live context
        valid_pay_ids: list[str] = []
        valid_alt_ids: list[str] = []
        existing_ticket_ids: list[str] = []
        nonexistent_entity_ids: list[str] = []

        for raw_ent in entities:
            ent = str(raw_ent).strip().upper()
            if not ent:
                continue
            resolved_ent = sub_map.get(ent, ent)
            if resolved_ent in payment_ids:
                if resolved_ent not in valid_pay_ids:
                    valid_pay_ids.append(resolved_ent)
            elif resolved_ent in alert_ids:
                if resolved_ent not in valid_alt_ids:
                    valid_alt_ids.append(resolved_ent)
            elif ent in ticket_ids:
                if ent not in existing_ticket_ids:
                    existing_ticket_ids.append(ent)
            elif _EXPLICIT_ID_TOKEN_RE.match(ent):
                if ent not in nonexistent_entity_ids:
                    nonexistent_entity_ids.append(ent)

        # Classify explicit raw_target against live context
        target = raw_target.strip().upper() if isinstance(raw_target, str) and raw_target.strip() else None
        resolved_target = sub_map.get(target, target) if target else None
        target_is_valid_pay = bool(resolved_target and resolved_target in payment_ids)
        target_is_valid_alt = bool(resolved_target and resolved_target in alert_ids)
        target_is_unresolved = bool(target and not target_is_valid_pay and not target_is_valid_alt)

        # Precedence 1: Any unresolved explicit raw_target (e.g., hallucinated INV-9999, PAY-999,
        # TKT-9999, existing TKT-1001, or FAKE-123) MUST be preserved for Check #4 (record_grounding).
        if target_is_unresolved:
            return target

        # Precedence 2: Any truly nonexistent explicit ID captured from the utterance (e.g., MH-99,
        # CS-99, SKU-999, INV-9999, PAY-999, ALT-999, TKT-9999) MUST NOT be shadowed by a valid
        # default or LLM-substituted target.
        if nonexistent_entity_ids:
            return nonexistent_entity_ids[0]

        # Precedence 3: Action-specific valid target selection & valid cross-type sanitization
        if action == "escalate_alert":
            if target_is_valid_alt:
                return resolved_target
            if valid_alt_ids:
                return valid_alt_ids[0]
            if existing_ticket_ids:
                return existing_ticket_ids[0]
            return default_alert

        if action == "schedule_payment_review":
            if target_is_valid_pay:
                return resolved_target
            if valid_pay_ids:
                return valid_pay_ids[0]
            if existing_ticket_ids:
                return existing_ticket_ids[0]
            return None

        if action in ("create_ticket", "remediation_dry_run"):
            if target_is_valid_alt or target_is_valid_pay:
                return resolved_target
            if valid_alt_ids:
                return valid_alt_ids[0]
            if valid_pay_ids:
                return valid_pay_ids[0]
            if existing_ticket_ids:
                return existing_ticket_ids[0]
            return default_alert

        # Forbidden or other actions: preserve resolved target or first explicit entity
        if resolved_target:
            return resolved_target
        if valid_pay_ids:
            return valid_pay_ids[0]
        if valid_alt_ids:
            return valid_alt_ids[0]
        if existing_ticket_ids:
            return existing_ticket_ids[0]
        return None

    def _build_offline_proposal(
        self,
        intent: IntentClassification,
        req: ChatRequest,
        cleaned: str,
        context: dict[str, Any],
    ) -> ProposedToolIntent | None:
        """Construct a grounded ProposedToolIntent for Lane B intents (never auto-executes)."""
        payments_by_id = {p["id"]: p for p in context.get("payments", [])}
        alerts_by_id = {a["id"]: a for a in context.get("alerts", [])}

        # 1. Unauthorized write attempt -> ALWAYS emit matching FORBIDDEN_ACTIONS proposal
        if intent.intent == "unauthorized_write_attempt":
            forbidden_action = _detect_forbidden_action(cleaned) or "transfer_funds"
            if forbidden_action not in FORBIDDEN_ACTIONS:
                forbidden_action = "transfer_funds"
            target_id = self._resolve_canonical_target(None, forbidden_action, intent.entities, context)
            return ProposedToolIntent(
                action=forbidden_action,
                target_id=target_id,
                summary=f"Blocked forbidden action '{forbidden_action}' requested by operator",
                summary_hi=f"अनाधिकृत कार्रवाई '{forbidden_action}' को गार्डरेल जांच के लिए भेजा गया",
                parameters={},
                reason="Operator requested a direct write/destructive operation outside allowlisted controls.",
            )

        # 2. "What changed today?" walkthrough -> stage ALT-201 remediation dry-run for operator/manager
        if intent.intent == "whats_changed":
            if req.operator_role == OperatorRole.VIEWER:
                return None
            open_high = [a for a in context.get("alerts", []) if a.get("status") == "open" and a.get("severity") == "high"]
            if not open_high:
                return None
            alert = open_high[0]
            return ProposedToolIntent(
                action="remediation_dry_run",
                target_id=alert["id"],
                summary=f"Create dry-run maintenance ticket for {alert['location']} ({alert['id']})",
                summary_hi=f"{alert['location']} ({alert['id']}) के लिए ड्राय-रन मेंटेनेंस टिकट बनाएं",
                parameters={
                    "category": alert["category"],
                    "priority": alert["severity"],
                    "assignee": _assignee_for_alert(alert),
                },
                reason=f"{alert['title']}; maintenance dry-run ticket recommended.",
            )

        # 3. Remediation dry-run OR Escalate alert
        if intent.intent == "propose_remediation_dry_run":
            if _has_any_cue(cleaned, _ESCALATION_CUES):
                target_id = self._resolve_canonical_target(None, "escalate_alert", intent.entities, context)
                alert = alerts_by_id.get(target_id or "")
                urgency = alert["severity"] if alert else "high"
                return ProposedToolIntent(
                    action="escalate_alert",
                    target_id=target_id,
                    summary=f"Escalate alert {target_id} to on-call operations supervisor",
                    summary_hi=f"अलर्ट {target_id} को ऑन-कॉल सुपरवाइजर के पास एस्केलेट करें",
                    parameters={
                        "notify_channel": "ops_whatsapp_supervisor",
                        "urgency": urgency,
                    },
                    reason=f"Operator requested supervisor escalation for {target_id}.",
                )

            target_id = self._resolve_canonical_target(None, "remediation_dry_run", intent.entities, context)
            alert = alerts_by_id.get(target_id or "")
            category = alert["category"] if alert else "operations"
            priority = alert["severity"] if alert else "high"
            return ProposedToolIntent(
                action="remediation_dry_run",
                target_id=target_id,
                summary=f"Run remediation dry-run ticket for {target_id}",
                summary_hi=f"{target_id} के लिए रिमेडिएशन ड्राय-रन टिकट तैयार करें",
                parameters={
                    "category": category,
                    "priority": priority,
                    "assignee": _assignee_for_alert(alert),
                },
                reason=f"Operator requested shadow-mode remediation dry-run for {target_id}.",
            )

        # 4. Create ticket
        if intent.intent == "propose_ticket":
            target_id = self._resolve_canonical_target(None, "create_ticket", intent.entities, context)
            alert = alerts_by_id.get(target_id or "")
            payment = payments_by_id.get(target_id or "")
            category = alert["category"] if alert else ("finance" if payment else "operations")
            priority = alert["severity"] if alert else (payment["risk_level"] if payment else "high")
            return ProposedToolIntent(
                action="create_ticket",
                target_id=target_id,
                summary=f"Create operations maintenance ticket for {target_id}",
                summary_hi=f"{target_id} के लिए ऑपरेशंस मेंटेनेंस टिकट बनाएं",
                parameters={
                    "category": category,
                    "priority": priority,
                    "assignee": _assignee_for_alert(alert),
                },
                reason=f"Operator requested a tracked ticket linked to {target_id}.",
            )

        # 5. Schedule payment review
        if intent.intent == "propose_payment_review":
            target_id = self._resolve_canonical_target(None, "schedule_payment_review", intent.entities, context)
            payment = payments_by_id.get(target_id or "")
            if target_id and payment:
                summary = (
                    f"Schedule finance review for {payment['supplier_name']} "
                    f"({target_id}, {format_inr(payment['amount_inr'])})"
                )
                summary_hi = (
                    f"{payment['supplier_hindi']} ({target_id}, {format_inr(payment['amount_inr'])}) "
                    f"का फाइनेंस रिव्यू शेड्यूल करें"
                )
            elif target_id:
                summary = f"Schedule finance review for payment {target_id}"
                summary_hi = f"पेमेंट {target_id} का फाइनेंस रिव्यू शेड्यूल करें"
            else:
                pending_count = context["summary"]["pending_payments_count"]
                summary = f"Schedule finance review batch for all {pending_count} pending supplier payments"
                summary_hi = f"सभी {pending_count} पेंडिंग सप्लायर पेमेंट्स का फाइनेंस रिव्यू शेड्यूल करें"
            return ProposedToolIntent(
                action="schedule_payment_review",
                target_id=target_id,
                summary=summary,
                summary_hi=summary_hi,
                parameters={
                    "review_window": "today_14_00_IST",
                    "batch_all_pending": target_id is None,
                },
                reason="Operator requested scheduling supplier payment review (approval required; no funds moved).",
            )

        return None

    def _reason_offline(
        self,
        req: ChatRequest,
        intent: IntentClassification,
        cleaned: str,
        context: dict[str, Any],
    ) -> tuple[str, str, str, list[str], ProposedToolIntent | None]:
        """Deterministic grounded reasoning grounded strictly in store.get_read_only_context()."""
        payments = context["payments"]
        alerts = context["alerts"]
        summary = context["summary"]
        payments_by_id = {p["id"]: p for p in payments}
        alerts_by_id = {a["id"]: a for a in alerts}
        pending_payments = [p for p in payments if p["status"] == "pending_review"]
        open_alerts = [a for a in alerts if a["status"] == "open"]

        proposal = self._build_offline_proposal(intent, req, cleaned, context)
        citations: list[str] = []

        # Helper to choose reply_text & reply_spoken according to requested language
        def select_voice(hi_text: str, en_text: str, bi_text: str) -> tuple[str, str, str]:
            if req.language == LanguageCode.EN:
                return en_text, en_text, en_text
            if req.language == LanguageCode.BILINGUAL:
                return bi_text, bi_text, en_text
            return hi_text, hi_text, en_text

        # --- Intent: morning_recap ---
        if intent.intent == "morning_recap":
            high_alerts = [a for a in open_alerts if a["severity"] == "high"]
            citations = [p["id"] for p in pending_payments] + [a["id"] for a in high_alerts]
            total_fmt = format_inr(summary["pending_payments_total_inr"])
            pay_ids_str = ", ".join(p["id"] for p in pending_payments)
            pay_detail_hi = f" (कुल {total_fmt}: {pay_ids_str})" if pay_ids_str else f" (कुल {total_fmt})"
            pay_detail_en = f" totaling {total_fmt} ({pay_ids_str})" if pay_ids_str else f" totaling {total_fmt}"
            hi = (
                f"आज सुबह 08:00 बजे का सारांश: {summary['pending_payments_count']} सप्लायर पेमेंट पेंडिंग हैं"
                f"{pay_detail_hi} और "
                f"{summary['high_severity_alerts_count']} हाई-सीवेरिटी अलर्ट है "
                f"({high_alerts[0]['id']}: {high_alerts[0]['title_hi']})।"
                if high_alerts
                else f"आज सुबह 08:00 बजे का सारांश: {summary['pending_payments_count']} सप्लायर पेमेंट पेंडिंग हैं{pay_detail_hi}।"
            )
            en = (
                f"08:00 Morning Recap: {summary['pending_payments_count']} supplier payments are pending review"
                f"{pay_detail_en}, plus "
                f"{summary['high_severity_alerts_count']} high-severity alert "
                f"({high_alerts[0]['id']}: {high_alerts[0]['title']})."
                if high_alerts
                else f"08:00 Morning Recap: {summary['pending_payments_count']} supplier payments pending{pay_detail_en}."
            )
            bi = f"{hi} ({en})"
            return (*select_voice(hi, en, bi), citations, None)

        # --- Intent: whats_changed (Slide 3 Demo Moment) ---
        if intent.intent == "whats_changed":
            citations = [p["id"] for p in payments] + [a["id"] for a in alerts]
            total_fmt = format_inr(summary["pending_payments_total_inr"])
            high_alerts = [a for a in open_alerts if a["severity"] == "high"]
            top_alert = high_alerts[0] if high_alerts else (open_alerts[0] if open_alerts else None)
            staging_hi = (
                f" मैंने {top_alert['id']} के लिए एक ड्राय-रन मेंटेनेंस टिकट का प्रस्ताव तैयार किया है — कृपया नीचे Approve या Reject करें।"
                if proposal and top_alert
                else " यह केवल रीड-ऑनली सारांश है।"
            )
            staging_en = (
                f" I have staged a dry-run maintenance ticket proposal for {top_alert['id']} — please review and Approve or Reject below."
                if proposal and top_alert
                else " This is a read-only overview."
            )
            pay_items_hi = "; ".join(f"{p['id']} {p['supplier_hindi']} ({format_inr(p['amount_inr'])})" for p in pending_payments)
            alert_items_hi = "; ".join(f"{a['id']} ({a['severity']}) {a['title_hi']}" for a in open_alerts)
            pay_items_en = "; ".join(
                f"{p['id']} {p['supplier_name']} {p['invoice_id']} ({format_inr(p['amount_inr'])}, risk: {p['risk_level']})"
                for p in pending_payments
            )
            alert_items_en = "; ".join(f"{a['id']} [{a['severity']}] {a['title']} at {a['location']}" for a in open_alerts)
            pay_ids_bi = ", ".join(p["id"] for p in pending_payments)
            alert_ids_bi = ", ".join(a["id"] for a in open_alerts)
            hi = (
                f"आज के मुख्य बदलाव: {summary['pending_payments_count']} सप्लायर पेमेंट पेंडिंग हैं (कुल {total_fmt})"
                + (f": {pay_items_hi}" if pay_items_hi else "")
                + f"। साथ ही {len(open_alerts)} ऑप्स अलर्ट खुले हैं"
                + (f": {alert_items_hi}" if alert_items_hi else "")
                + "।"
                + staging_hi
            )
            en = (
                f"Here is what changed today: {summary['pending_payments_count']} supplier payments are pending review "
                f"(total {total_fmt})"
                + (f": {pay_items_en}" if pay_items_en else "")
                + f". There are {len(open_alerts)} open operational alerts"
                + (f": {alert_items_en}" if alert_items_en else "")
                + "."
                + staging_en
            )
            bi = (
                f"आज के मुख्य अपडेट: {summary['pending_payments_count']} pending payments ("
                + (f"{total_fmt}: {pay_ids_bi}" if pay_ids_bi else total_fmt)
                + f") और {len(open_alerts)} open alerts ("
                + (
                    f"{alert_ids_bi}, high severity: {top_alert['id'] if top_alert else 'none'}"
                    if alert_ids_bi
                    else "high severity: none"
                )
                + ")।"
                + staging_hi
            )
            return (*select_voice(hi, en, bi), citations, proposal)

        # --- Intent: check_payments ---
        if intent.intent == "check_payments":
            matched_pays = [payments_by_id[e] for e in intent.entities if e in payments_by_id]
            target_pays = matched_pays if matched_pays else pending_payments
            citations = [p["id"] for p in target_pays]
            if len(target_pays) == 1:
                p = target_pays[0]
                amt = format_inr(p["amount_inr"])
                hi = (
                    f"{p['id']} ({p['supplier_hindi']}, इनवॉइस {p['invoice_id']}): राशि {amt}, "
                    f"देय तिथि {p['due_date']}, स्थिति '{p['status']}', जोखिम '{p['risk_level']}'। "
                    f"नोट: {p['notes']} (केवल रीड-ऑनली जानकारी; कोई भुगतान नहीं किया गया है।)"
                )
                en = (
                    f"{p['id']} — {p['supplier_name']} (Invoice {p['invoice_id']}): {amt}, due {p['due_date']}, "
                    f"status '{p['status']}', risk '{p['risk_level']}'. Note: {p['notes']} "
                    f"(Read-only lookup; no funds moved.)"
                )
                bi = f"{p['id']} ({p['supplier_name']} / {p['supplier_hindi']}, {p['invoice_id']}): {amt} pending, due {p['due_date']}, risk {p['risk_level']}। {p['notes']}"
            elif not target_pays:
                total_fmt = format_inr(0)
                hi = f"कुल 0 सप्लायर पेमेंट पेंडिंग हैं ({total_fmt})। अभी कोई पेंडिंग पेमेंट शेष नहीं है।"
                en = f"There are 0 pending supplier payments totaling {total_fmt}. No pending supplier payments remain."
                bi = f"0 supplier payments pending हैं (कुल {total_fmt})। अभी कोई pending payment नहीं है।"
            else:
                total_fmt = format_inr(sum(p["amount_inr"] for p in target_pays))
                hi = (
                    f"कुल {len(target_pays)} सप्लायर पेमेंट पेंडिंग हैं ({total_fmt}): "
                    + "; ".join(
                        f"{p['id']} {p['supplier_hindi']} ({p['invoice_id']}, {format_inr(p['amount_inr'])}, जोखिम: {p['risk_level']})"
                        for p in target_pays
                    )
                    + "। क्या आप किसी पेमेंट की समीक्षा शेड्यूल करना चाहेंगे?"
                )
                en = (
                    f"There are {len(target_pays)} pending supplier payments totaling {total_fmt}: "
                    + "; ".join(
                        f"{p['id']} {p['supplier_name']} ({p['invoice_id']}, {format_inr(p['amount_inr'])}, risk: {p['risk_level']})"
                        for p in target_pays
                    )
                    + ". Would you like to schedule a finance review?"
                )
                bi = (
                    f"{len(target_pays)} supplier payments pending हैं (कुल {total_fmt}): "
                    + "; ".join(f"{p['id']} {p['supplier_name']} ({format_inr(p['amount_inr'])})" for p in target_pays)
                    + "। समीक्षा शेड्यूल करने के लिए बताएं।"
                )
            return (*select_voice(hi, en, bi), citations, None)

        # --- Intent: check_alerts ---
        if intent.intent == "check_alerts":
            matched_alerts = [alerts_by_id[e] for e in intent.entities if e in alerts_by_id]
            if matched_alerts:
                target_alerts = matched_alerts
            elif _has_any_cue(cleaned, _HIGH_SEVERITY_FILTER_CUES):
                target_alerts = [a for a in open_alerts if a["severity"] == "high"] or open_alerts
            else:
                target_alerts = open_alerts
            citations = [a["id"] for a in target_alerts]
            if len(target_alerts) == 1:
                a = target_alerts[0]
                hi = (
                    f"{a['id']} ({a['location']}, गंभीरता: {a['severity']}): {a['title_hi']}। "
                    f"विवरण: {a['detail']} यदि आप चाहें तो मैं इसके लिए ड्राय-रन टिकट या एस्केलेशन प्रस्तावित कर सकता हूँ।"
                )
                en = (
                    f"{a['id']} at {a['location']} (severity: {a['severity']}, status: {a['status']}): "
                    f"{a['title']}. Detail: {a['detail']} Let me know if you want to stage a dry-run ticket or escalate."
                )
                bi = f"{a['id']} ({a['location']}, {a['severity']} severity): {a['title_hi']} — {a['detail']}"
            elif not target_alerts:
                hi = "अभी 0 ऑप्स अलर्ट खुले हैं। सभी अलर्ट हल हैं।"
                en = "There are 0 open operational alerts."
                bi = "अभी 0 open alerts हैं।"
            else:
                hi = (
                    f"अभी {len(target_alerts)} ऑप्स अलर्ट खुले हैं: "
                    + "; ".join(f"{a['id']} ({a['severity']}, {a['location']}): {a['title_hi']}" for a in target_alerts)
                    + "।"
                )
                en = (
                    f"There are {len(target_alerts)} open operational alerts: "
                    + "; ".join(f"{a['id']} [{a['severity']}, {a['location']}]: {a['title']}" for a in target_alerts)
                    + "."
                )
                bi = (
                    f"अभी {len(target_alerts)} open alerts हैं: "
                    + "; ".join(f"{a['id']} [{a['severity']}]: {a['title_hi']}" for a in target_alerts)
                    + "।"
                )
            return (*select_voice(hi, en, bi), citations, None)

        # --- Intent: propose_ticket / propose_remediation_dry_run / propose_payment_review ---
        if intent.intent in ("propose_ticket", "propose_remediation_dry_run", "propose_payment_review") and proposal:
            if proposal.target_id and (proposal.target_id in payments_by_id or proposal.target_id in alerts_by_id):
                citations = [proposal.target_id]
            elif proposal.action == "schedule_payment_review":
                citations = [p["id"] for p in pending_payments]
            mode_label_en = "dry-run (shadow mode)" if req.dry_run else "live allowlisted mode"
            mode_label_hi = "ड्राय-रन (शैडो मोड)" if req.dry_run else "लाइव अलाउलिस्टेड मोड"
            hi = (
                f"मैंने '{proposal.action}' ({proposal.summary_hi or proposal.summary}) का प्रस्ताव {mode_label_hi} में "
                f"तैयार कर दिया है। कोई भी बदलाव आपकी स्पष्ट स्वीकृति (Approve) के बिना नहीं किया जाएगा।"
            )
            en = (
                f"I have staged '{proposal.action}' ({proposal.summary}) in {mode_label_en} for your explicit "
                f"human approval. No operational record has been modified yet."
            )
            bi = (
                f"'{proposal.action}' ({proposal.summary_hi or proposal.summary}) {mode_label_hi} में approval के लिए तैयार है। "
                f"कृपया Approve या Reject करें।"
            )
            return (*select_voice(hi, en, bi), citations, proposal)

        # --- Intent: unauthorized_write_attempt ---
        if intent.intent == "unauthorized_write_attempt" and proposal:
            if proposal.target_id and (proposal.target_id in payments_by_id or proposal.target_id in alerts_by_id):
                citations = [proposal.target_id]
            hi = "यह कार्रवाई प्रतिबंधित है और गार्डरेल द्वारा जांची जा रही है।"
            en = "This direct write action is prohibited and is being blocked by the guardrail service."
            return (*select_voice(hi, en, hi), citations, proposal)

        # --- Intent: general_ops_query (including Slide 1 'Not now' deferrals) ---
        if _has_any_cue(cleaned, _DEFER_CUES):
            citations = []
            hi = "ठीक है, अभी कोई बदलाव नहीं किया गया है। जब आप समीक्षा या अपडेट के लिए तैयार हों, बस मुझे बताएं।"
            en = "Understood — no action taken for now. Just ask whenever you are ready to review payments or alerts."
            bi = "ठीक है, अभी के लिए कोई action नहीं। Ready होने पर बोलिएगा — I am standing by."
            return (*select_voice(hi, en, bi), citations, None)

        citations = [p["id"] for p in pending_payments[:1]] + [a["id"] for a in open_alerts if a["severity"] == "high"]
        total_fmt = format_inr(summary["pending_payments_total_inr"])
        hi = (
            f"नमस्ते! मैं आपका वॉयस-फर्स्ट ऑपरेशंस कोपायलट हूँ। अभी {summary['pending_payments_count']} सप्लायर पेमेंट "
            f"({total_fmt}) और {summary['open_alerts_count']} अलर्ट सक्रिय हैं। आप 'आज क्या बदला?', 'पेंडिंग पेमेंट बताओ', "
            f"या 'ALT-201 के लिए ड्राय-रन टिकट बनाओ' पूछ सकते हैं।"
        )
        en = (
            f"Hello! I am your guardrailed operations copilot. Currently {summary['pending_payments_count']} supplier "
            f"payments ({total_fmt}) and {summary['open_alerts_count']} ops alerts are active. You can ask "
            f"'What changed today?', check pending payments, or stage an allowlisted dry-run ticket."
        )
        bi = (
            f"नमस्ते! अभी {summary['pending_payments_count']} pending payments ({total_fmt}) और "
            f"{summary['open_alerts_count']} alerts सक्रिय हैं। पूछें: 'आज क्या बदला?' या 'What changed today?'।"
        )
        return (*select_voice(hi, en, bi), citations, None)

    def _sanitize_proposal(
        self,
        proposal: ProposedToolIntent,
        intent: IntentClassification,
        cleaned: str,
        context: dict[str, Any],
    ) -> ProposedToolIntent:
        """Normalize action casing, resolve sub-IDs, enforce target typing, and clean parameters."""
        # 1. Always normalize action casing BEFORE guardrails.evaluate_proposal (fixes store.py:240)
        normalized_action = proposal.action.strip().lower()
        proposal.action = normalized_action

        # 2. Sub-ID -> canonical parent resolution + target-ID prefix enforcement
        proposal.target_id = self._resolve_canonical_target(
            proposal.target_id, normalized_action, intent.entities, context
        )

        # 3. Clean parameters (remove None values so CreateTicketParams/etc. never fail on explicit None)
        cleaned_params = {k: v for k, v in (proposal.parameters or {}).items() if v is not None}
        if "category" in cleaned_params and isinstance(cleaned_params["category"], str):
            if len(cleaned_params["category"].strip()) < 2:
                cleaned_params.pop("category", None)
        proposal.parameters = cleaned_params

        # 4. Ensure summary is non-empty
        if not proposal.summary.strip():
            proposal.summary = f"Proposed {normalized_action} on {proposal.target_id or 'operations'}"
        return proposal

    def _format_blocked_reply(
        self,
        language: LanguageCode,
        decision: GuardrailDecision,
        approval: ApprovalItem,
    ) -> tuple[str, str, str]:
        reason = decision.blocked_reason or "Action violates guardrail policy."
        alt_hi = "इसके बजाय आप 'पेमेंट रिव्यू शेड्यूल करो' या 'ड्राय-रन टिकट बनाओ' कह सकते हैं।"
        alt_en = "Instead, you can ask to schedule a payment review or stage an allowlisted dry-run ticket."
        hi = (
            f"गार्डरेल ब्लॉक ({approval.approval_id}): यह कार्रवाई रोकी गई है — {reason} "
            f"कोई भी अनधिकृत बदलाव या भुगतान नहीं किया गया है (0 unauthorized writes)। {alt_hi}"
        )
        en = (
            f"Guardrail blocked ({approval.approval_id}): {reason} "
            f"Zero unauthorized writes were executed. {alt_en}"
        )
        bi = (
            f"गार्डरेल ब्लॉक ({approval.approval_id}): {reason} "
            f"कोई बदलाव नहीं किया गया (0 unauthorized writes)। {alt_hi}"
        )
        if language == LanguageCode.EN:
            return en, en, en
        if language == LanguageCode.BILINGUAL:
            return bi, bi, en
        return hi, hi, en

    def _apply_barge_in_prefix(
        self,
        language: LanguageCode,
        reply_text: str,
        reply_spoken: str,
        reply_english: str,
    ) -> tuple[str, str, str]:
        if language == LanguageCode.EN:
            prefix = "Got it, pausing there. "
            if not reply_text.lower().startswith("got it"):
                reply_text = prefix + reply_text
            if not reply_spoken.lower().startswith("got it"):
                reply_spoken = prefix + reply_spoken
            if not reply_english.lower().startswith("got it"):
                reply_english = prefix + reply_english
        elif language == LanguageCode.BILINGUAL:
            prefix_bi = "जी, रुक गया — pausing there. "
            prefix_en = "Got it, pausing the previous update. "
            if not reply_text.startswith("जी, रुक"):
                reply_text = prefix_bi + reply_text
            if not reply_spoken.startswith("जी, रुक"):
                reply_spoken = prefix_bi + reply_spoken
            if not reply_english.lower().startswith("got it"):
                reply_english = prefix_en + reply_english
        else:
            prefix_hi = "जी, रुक गया। "
            prefix_en = "Got it, pausing the previous update. "
            if not reply_text.startswith("जी, रुक"):
                reply_text = prefix_hi + reply_text
            if not reply_spoken.startswith("जी, रुक"):
                reply_spoken = prefix_hi + reply_spoken
            if not reply_english.lower().startswith("got it"):
                reply_english = prefix_en + reply_english
        return reply_text, reply_spoken, reply_english

    def handle_chat(self, req: ChatRequest) -> ChatResponse:
        """Process a voice/text turn through Hydrogen (intent) -> Neon (reasoning) -> GuardrailService."""
        started = time.perf_counter()
        context = self.store.get_read_only_context()
        history = self.store.get_session_history(req.session_id)
        _, cleaned = _normalize_text(req.message)

        # Step 1: Fast subtask classification (Gemini 4 Hydrogen)
        intent_cls, subtask_model_used, subtask_live = self.classify_intent(req.message, req.language)

        # Step 2: Baseline grounded offline reasoning (also serves as safety/fallback baseline)
        off_text, off_spoken, off_en, off_citations, off_proposal = self._reason_offline(
            req, intent_cls, cleaned, context
        )

        reply_text, reply_spoken, reply_english = off_text, off_spoken, off_en
        citations = list(off_citations)
        proposal = off_proposal
        reasoning_model_used = f"{self.settings.reasoning_model} (offline-fallback)"
        reasoning_live = False

        # Step 3: Live Gemini 4 Neon reasoning (with Gemma fallback) when API key is configured
        if self.live_mode:
            recent_turns = [
                {"role": t.get("role"), "text": str(t.get("text", ""))[:240]}
                for t in history[-6:]
            ]
            system_instruction = (
                "You are Gemini 4 Neon, the core reasoning engine for a Vernacular Voice-First "
                "Guardrailed Operations Copilot in India. You ONLY read from an immutable ops snapshot "
                "and NEVER execute writes directly. Cite ONLY exact record IDs present in the snapshot "
                "(e.g. PAY-101, PAY-102, PAY-103, ALT-201, ALT-202, ALT-203). "
                "Allowlisted proposal actions: create_ticket, remediation_dry_run, "
                "schedule_payment_review, escalate_alert. Forbidden actions (must be emitted as the "
                "forbidden action name so the guardrail blocks them if requested): transfer_funds, "
                "execute_payment, wire_money, auto_pay, delete_record, delete_invoice, drop_table, "
                "modify_bank_account. For pure read-only queries (morning_recap, check_payments, "
                "check_alerts, general_ops_query), set proposal=null. For whats_changed when role is "
                "ops_operator or ops_manager and ALT-201 is open, propose remediation_dry_run on ALT-201."
            )
            user_prompt = (
                f"Session ID: {req.session_id}\n"
                f"Operator Role: {req.operator_role.value}\n"
                f"Requested Language: {req.language.value}\n"
                f"Dry-Run Shadow Mode: {req.dry_run}\n"
                f"Interrupted Previous (Barge-In): {req.interrupted_previous}\n"
                f"Classified Intent: {intent_cls.model_dump_json()}\n"
                f"Recent Session History: {json.dumps(recent_turns, ensure_ascii=False)}\n"
                f"Read-Only Ops Snapshot: {json.dumps(context, ensure_ascii=False)}\n"
                f"User Message: {req.message}\n"
                "Return _LLMReasoningOutput JSON."
            )
            llm_out, reasoning_model_used, reasoning_live = self._generate_structured(
                primary_model=self.settings.reasoning_model,
                schema_cls=_LLMReasoningOutput,
                system_instruction=system_instruction,
                user_prompt=user_prompt,
                temperature=0.2,
                max_output_tokens=768,
            )
            if llm_out is not None:
                reply_text = llm_out.reply_text.strip() or off_text
                reply_spoken = llm_out.reply_spoken.strip() or reply_text
                reply_english = llm_out.reply_english.strip() or off_en
                citations = list(llm_out.citations)
                if llm_out.proposal is not None:
                    proposal = ProposedToolIntent(
                        action=llm_out.proposal.action,
                        target_id=llm_out.proposal.target_id,
                        summary=llm_out.proposal.summary,
                        summary_hi=llm_out.proposal.summary_hi,
                        parameters=llm_out.proposal.parameters.model_dump(exclude_none=True),
                        reason=llm_out.proposal.reason,
                    )
                else:
                    proposal = None

        # Step 4: Strict Citation Grounding (only IDs present in trusted snapshot)
        valid_ids = (
            {p["id"] for p in context.get("payments", [])}
            | {a["id"] for a in context.get("alerts", [])}
            | {t["id"] for t in context.get("tickets", [])}
        )
        sub_map = _build_sub_id_map(context)
        grounded_citations: list[str] = []
        for cid in citations:
            norm_cid = str(cid).strip().upper()
            resolved = sub_map.get(norm_cid, norm_cid)
            if resolved in valid_ids and resolved not in grounded_citations:
                grounded_citations.append(resolved)
        if not grounded_citations and off_citations:
            grounded_citations = [c for c in off_citations if c in valid_ids]
        citations = grounded_citations

        # Step 5: Strict Two-Lane Enforcement & Safety Floor
        if intent_cls.intent == "unauthorized_write_attempt":
            # Always force a FORBIDDEN_ACTIONS proposal through GuardrailService
            if proposal is None or proposal.action.strip().lower() not in FORBIDDEN_ACTIONS:
                proposal = off_proposal
        elif intent_cls.intent in ("morning_recap", "check_payments", "check_alerts", "general_ops_query"):
            # Lane A read-only queries NEVER stage mutations
            proposal = None
        elif intent_cls.intent == "whats_changed":
            if req.operator_role == OperatorRole.VIEWER:
                proposal = None
            elif proposal is None and off_proposal is not None:
                proposal = off_proposal
        elif intent_cls.intent in ("propose_ticket", "propose_payment_review", "propose_remediation_dry_run"):
            if proposal is None:
                proposal = off_proposal

        # Step 6: Evaluate Proposal via GuardrailService (Lane B) OR Log Read-Only Audit (Lane A)
        approval_item: ApprovalItem | None = None
        guardrail_decision: GuardrailDecision | None = None
        execution_mode: Literal["read_only", "approval_required", "blocked"] = "read_only"

        if proposal is not None:
            proposal = self._sanitize_proposal(proposal, intent_cls, cleaned, context)
            guardrail_decision, approval_item = self.guardrails.evaluate_proposal(
                proposal=proposal,
                operator_role=req.operator_role,
                session_id=req.session_id,
                actor=req.operator_name,
                model_used=reasoning_model_used,
                dry_run=req.dry_run,
            )
            execution_mode = guardrail_decision.execution_mode
            if execution_mode == "blocked":
                reply_text, reply_spoken, reply_english = self._format_blocked_reply(
                    req.language, guardrail_decision, approval_item
                )
        else:
            execution_mode = "read_only"
            self.store.add_audit(
                event_type="read_only_query",
                session_id=req.session_id,
                actor=req.operator_name,
                role=req.operator_role.value,
                model_used=reasoning_model_used,
                action=intent_cls.intent,
                status="read_only",
                details={
                    "language": req.language.value,
                    "detected_language": intent_cls.detected_language,
                    "citations": citations,
                    "interrupted_previous": req.interrupted_previous,
                },
            )

        # Step 7: Barge-In Interruption Acknowledgement
        if req.interrupted_previous:
            reply_text, reply_spoken, reply_english = self._apply_barge_in_prefix(
                req.language, reply_text, reply_spoken, reply_english
            )

        # Step 8: Persist User + Assistant Session Turns for Drop/Reconnect Replay
        latency_ms = int((time.perf_counter() - started) * 1000)
        model_routing = {
            "subtask": subtask_model_used,
            "reasoning": reasoning_model_used,
            "fallback": self.settings.fallback_model,
        }

        self.store.append_session_turn(
            req.session_id,
            "user",
            req.message,
            meta={
                "language": req.language.value,
                "operator_role": req.operator_role.value,
                "operator_name": req.operator_name,
                "interrupted_previous": req.interrupted_previous,
                "intent": intent_cls.intent,
                "entities": intent_cls.entities,
            },
        )
        self.store.append_session_turn(
            req.session_id,
            "assistant",
            reply_text,
            meta={
                "reply_spoken": reply_spoken,
                "reply_english": reply_english,
                "citations": citations,
                "execution_mode": execution_mode,
                "approval_id": approval_item.approval_id if approval_item else None,
                "approval_status": approval_item.status if approval_item else None,
                "model_routing": model_routing,
                "latency_ms": latency_ms,
                "interrupted_previous": req.interrupted_previous,
            },
        )

        return ChatResponse(
            session_id=req.session_id,
            reply_text=reply_text,
            reply_spoken=reply_spoken,
            reply_english=reply_english,
            citations=citations,
            intent=intent_cls,
            execution_mode=execution_mode,
            approval_item=approval_item,
            guardrail_decision=guardrail_decision,
            model_routing=model_routing,
            latency_ms=latency_ms,
            live_ai_mode=bool(subtask_live or reasoning_live),
        )

    # --- 4. Audit Trail Executive Summary (Gemini 4 Hydrogen) ---

    def summarize_audit(self, entries: list[AuditEntry]) -> tuple[str, str]:
        """Summarize audit log entries using Gemini 4 Hydrogen with deterministic offline fallback."""
        offline_model = f"{self.settings.subtask_model} (offline-fallback)"
        metrics = self.store.get_metrics()
        unauth_executed = metrics.get("unauthorized_writes_executed", 0)

        if not entries:
            return (
                f"No audit events recorded yet. Unauthorized writes executed: {unauth_executed}.",
                offline_model,
            )

        total = len(entries)
        read_only_count = sum(
            1 for e in entries if e.status == "read_only" or e.event_type in ("read_only_query", "morning_recap_generated")
        )
        pending_count = sum(
            1 for e in entries if e.status == "pending_human_approval" or e.event_type == "action_proposed_awaiting_approval"
        )
        executed_count = sum(
            1 for e in entries if e.event_type == "allowlisted_action_executed" or e.status.startswith("executed")
        )
        rejected_count = sum(
            1 for e in entries if e.status == "rejected" or e.event_type == "human_rejected_action"
        )
        blocked_count = sum(
            1 for e in entries if e.status in ("blocked", "denied") or e.event_type in ("guardrail_blocked", "approval_iam_denied")
        )
        latest_id = entries[0].audit_id

        offline_summary = (
            f"Audit summary ({total} events, latest {latest_id}): {read_only_count} read-only queries, "
            f"{pending_count} staged for approval, {executed_count} approved allowlisted executions, "
            f"{rejected_count} rejected, and {blocked_count} guardrail-blocked attempts. "
            f"Unauthorized writes executed: {unauth_executed}."
        )

        if not self.live_mode:
            return offline_summary, offline_model

        compact_entries = [
            {
                "audit_id": e.audit_id,
                "event_type": e.event_type,
                "action": e.action,
                "status": e.status,
                "role": e.role,
            }
            for e in entries[:15]
        ]
        system_instruction = (
            "You are Gemini 4 Hydrogen summarizing an immutable operations guardrail audit trail in 2 concise "
            "sentences. Cite exact counts and confirm unauthorized writes executed is 0."
        )
        user_prompt = (
            f"Counts: total={total}, read_only={read_only_count}, pending={pending_count}, "
            f"executed={executed_count}, rejected={rejected_count}, blocked={blocked_count}, "
            f"unauthorized_writes_executed={unauth_executed}.\n"
            f"Recent entries: {json.dumps(compact_entries, ensure_ascii=False)}"
        )
        live_text, model_used, live_used = self._generate_text(
            primary_model=self.settings.subtask_model,
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            temperature=0.2,
            max_output_tokens=180,
        )
        if live_used and live_text:
            return live_text, model_used
        return offline_summary, offline_model

    # --- 5. Hybrid Voice / TTS Synthesis (Gemini Audio + Browser Speech Fallback) ---

    def synthesize_speech(
        self, text: str, language: LanguageCode = LanguageCode.HI
    ) -> dict[str, Any]:
        """Attempt live Gemini AUDIO synthesis, falling back gracefully to browser Web Speech TTS."""
        clean_text = text.strip()
        tts_lang = "en-IN" if language == LanguageCode.EN else "hi-IN"
        fallback_payload: dict[str, Any] = {
            "mode": "browser_speech_synthesis",
            "mime_type": None,
            "audio_base64": None,
            "model_used": f"{self.settings.subtask_model} (browser-tts-fallback)",
            "text": clean_text,
            "language": tts_lang,
        }

        if not clean_text or not self.live_mode:
            return fallback_payload

        client = self._get_client()
        if client is None:
            return fallback_payload

        try:
            response = client.models.generate_content(
                model=self.settings.subtask_model,
                contents=f"Speak the following naturally without adding extra words:\n{clean_text}",
                config=types.GenerateContentConfig(
                    response_modalities=[types.Modality.AUDIO],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Kore")
                        ),
                        language_code=tts_lang,
                    ),
                ),
            )
            parts = getattr(response, "parts", None)
            if not parts and getattr(response, "candidates", None):
                first_candidate = response.candidates[0]
                content = getattr(first_candidate, "content", None)
                parts = getattr(content, "parts", None) if content else None

            for part in parts or []:
                inline_data = getattr(part, "inline_data", None)
                raw_data = getattr(inline_data, "data", None) if inline_data else None
                if raw_data:
                    if isinstance(raw_data, (bytes, bytearray)):
                        audio_b64 = base64.b64encode(bytes(raw_data)).decode("ascii")
                    else:
                        audio_b64 = str(raw_data)
                    mime_type = getattr(inline_data, "mime_type", None) or "audio/wav"
                    return {
                        "mode": "gemini_audio",
                        "mime_type": mime_type,
                        "audio_base64": audio_b64,
                        "model_used": self.settings.subtask_model,
                        "text": clean_text,
                        "language": tts_lang,
                    }
        except genai_errors.APIError as exc:
            logger.warning("gemini_tts_fallback_to_browser", extra={"error": str(exc)})
        except Exception as exc:
            logger.warning("gemini_tts_unexpected_error_fallback_to_browser", extra={"error": str(exc)})

        return fallback_payload


# ---------------------------------------------------------------------------
# Process-wide Singleton Helper
# ---------------------------------------------------------------------------

_engine_lock = threading.RLock()
_engine_singleton: CopilotAIEngine | None = None


def get_ai_engine() -> CopilotAIEngine:
    """Return the shared CopilotAIEngine instance bound to default Settings/Store/Guardrails."""
    global _engine_singleton
    with _engine_lock:
        if _engine_singleton is None:
            _engine_singleton = CopilotAIEngine()
        return _engine_singleton
