# app/main.py
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, Dict, Any, List
import os
import re
import logging
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse

# ----------------------------
# Logging
# ----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger("fake-news-detector")

# ----------------------------
# FastAPI app + CORS
# ----------------------------
app = FastAPI(title="AI Fake News Detector", version="0.3.0")  # >>> CHANGED (version bump)

FRONTENDS = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://localhost:5174,http://127.0.0.1:5173"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in FRONTENDS if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# Models / Schemas
# ----------------------------
class TextRequest(BaseModel):
    text: str

class UrlRequest(BaseModel):
    url: str

class AnalyzeResponse(BaseModel):
    label: str                 # "Fake" or "Real" (best-effort)
    credibility_score: float   # 0..100 higher is more trustworthy
    model_confidence: float    # 0..1
    source: Optional[str] = None
    source_reputation: Optional[float] = None # 0..1
    fact_check: Optional[list] = []
    highlights: Optional[list] = []
    explainability: Optional[dict] = None
    breakdown: Optional[dict] = None

# ----------------------------
# Zero-shot model (instead of sentiment) 
# ----------------------------
from transformers import pipeline

MODEL_NAME = os.getenv("MODEL_NAME", "facebook/bart-large-mnli")  # >>> 

log.info(f"Loading HF pipeline (zero-shot): {MODEL_NAME}")
zero_shot = pipeline(
    task="zero-shot-classification",
    model=MODEL_NAME,
    device=-1,  # CPU; set to 0 if you have CUDA
)

# >>> zero-shot labels & prompt
ZS_LABELS = ["fake", "real", "satire", "opinion"]
ZS_HYPOTHESIS = "This text is {} news."

# ----------------------------
# Reputation map (simple demo)
# ----------------------------
DOMAIN_REPUTATION: Dict[str, float] = {
    "reuters.com": 0.95,
    "apnews.com": 0.93,
    "bbc.com": 0.92,
    "nytimes.com": 0.92,
    "theguardian.com": 0.88,
    "clickbaitnews.com": 0.10,   # demo "bad" site
    "example.com": 0.50
}

# ----------------------------
# Helpers
# ----------------------------
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/123.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}

# >>> broadened suspicious patterns
SUSPICIOUS_PATTERNS = [
    r"\bmiracle cure\b",
    r"\bhidden by big pharma\b",
    r"\baliens (have|has).*landed\b",
    r"\bshocking truth\b",
    r"\bguaranteed.*overnight\b",
    r"\bgovernment.*cover[- ]?up\b",
    r"\bsecret documents leaked\b",
    r"\b100% proven\b",
    r"\bdoctors hate\b",
]

def heuristic_suspicion(text: str) -> float:
    """Return 0..1 based on presence of suspicious phrases."""
    score = 0.0
    lower = text.lower()
    for pat in SUSPICIOUS_PATTERNS:
        if re.search(pat, lower):
            score += 0.2
    return min(score, 1.0)

# >>> logical red flags for obvious contradictions
_ANIMALS = {"dog", "cat", "cow", "goat", "sheep", "lion", "tiger", "elephant", "horse", "monkey", "bear"}
_COUNTRIES = {"india", "pakistan", "china", "usa", "russia", "france", "germany", "japan", "uk"}

def logical_red_flags(text: str) -> float:
    """
    Return 0..1 penalty if we detect statements like:
      - "a dog is a cat"
      - "X is the capital of Y" where both are countries
    """
    t = text.lower()

    # animal → animal contradictions
    m = re.search(r"\b(a|an)\s+([a-z]+)\s+is\s+(a|an)\s+([a-z]+)\b", t)
    if m:
        _, x, _, y = m.groups()
        if x in _ANIMALS and y in _ANIMALS and x != y:
            return 0.6  # strong red flag

    # country is capital of another country
    m2 = re.search(r"\b([a-z]+)\s+is\s+the\s+capital\s+of\s+([a-z]+)\b", t)
    if m2:
        x, y = m2.groups()
        if x in _COUNTRIES and y in _COUNTRIES and x != y:
            return 0.5

    # extreme absolutes + "proof"
    if "everyone knows this is true" in t and "proof" in t:
        return 0.3

    return 0.0

def split_sentences(text: str) -> List[str]:
    parts = re.split(r'(?<=[\.\!\?])\s+', text.strip())
    return [p.strip() for p in parts if p.strip()]

# >>>  zero-shot model scoring (returns raw scores too)
def model_score(text: str) -> (float, str, Dict[str, float]):
    """
    Zero-shot with labels ["fake","real","satire","opinion"].
    Returns (confidence, mapped_label, raw_scores)
    """
    try:
        inp = text[:MODEL_MAX_LENGTH]
        res = zero_shot(inp, ZS_LABELS, hypothesis_template=ZS_HYPOTHESIS, multi_label=False)
        scores = dict(zip(res["labels"], res["scores"]))
        p_fake = float(scores.get("fake", 0.0))
        p_real = float(scores.get("real", 0.0))

        if p_fake >= p_real:
            out_label = "Fake"
            conf = p_fake
        else:
            out_label = "Real"
            conf = p_real

        return conf, out_label, {k: round(v, 4) for k, v in scores.items()}
    except Exception as e:
        log.warning(f"Zero-shot inference failed: {e}")
        return 0.5, "Real", {}

# >>> final score includes logic penalty
def compute_final_score(
    model_conf: float,
    model_label: str,
    source_rep: Optional[float],
    heur: float,
    logic_penalty: float
) -> (float, str, Dict[str, float]):

    w_model = float(os.getenv("WEIGHT_MODEL", "0.6"))
    w_source = float(os.getenv("WEIGHT_SOURCE", "0.15"))
    w_heur   = float(os.getenv("WEIGHT_HEUR", "0.25"))
    norm = max(w_model + w_source + w_heur, 1e-6)

    model_component = model_conf if model_label == "Real" else (1.0 - model_conf)
    source_component = source_rep if source_rep is not None else 0.5
    heur_component = 1.0 - heur  # more heuristics => lower trust

    score01 = (w_model * model_component + w_source * source_component + w_heur * heur_component) / norm

    # apply logic penalty (downweight credibility)
    score01 = max(0.0, score01 - logic_penalty)

    score100 = round(100.0 * score01, 2)
    final_label = "Real" if score100 >= 60 else "Fake"
    breakdown = {
        "model_score": round(100 * model_component, 2),
        "source_score": round(100 * source_component, 2),
        "heuristic_score": round(100 * heur_component, 2),
        "logic_penalty": round(100 * logic_penalty, 2)
    }
    return score100, final_label, breakdown

def extract_readable_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    # remove scripts/styles
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    # try common article containers
    candidates = []
    for sel in ["article", "main", "[role=main]", ".article-body", ".story-body", ".post", ".content", "#content"]:
        for el in soup.select(sel):
            txt = el.get_text(separator=" ", strip=True)
            if txt and len(txt) > 200:
                candidates.append(txt)
    if candidates:
        candidates.sort(key=len, reverse=True)
        return candidates[0]
    # fallback: whole page text
    return soup.get_text(separator=" ", strip=True)

def get_domain_reputation(url: str) -> (str, Optional[float]):
    try:
        domain = urlparse(url).hostname or ""
        parts = domain.split(".")
        base = ".".join(parts[-2:]) if len(parts) >= 2 else domain
        rep = DOMAIN_REPUTATION.get(base)
        return base, rep
    except Exception:
        return "", None

# ----------------------------
# Routes
# ----------------------------
@app.get("/")
def root():
    return {"message": "Hello from FastAPI!"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/config")
def config():
    return {
        "model": MODEL_NAME,
        "max_length": MODEL_MAX_LENGTH,
        "cors_allowed": FRONTENDS
    }

@app.post("/analyze_text", response_model=AnalyzeResponse)
def analyze_text(req: TextRequest):
    text = (req.text or "").strip()
    if not text:
        return AnalyzeResponse(
            label="Fake",
            credibility_score=0.0,
            model_confidence=0.0,
            explainability={"error": "Empty text"}
        )

    heur = heuristic_suspicion(text)
    logic = logical_red_flags(text)  # >>> 

    mconf, mlabel, raw_scores = model_score(text)  # >>>

    # sentence-level highlights (simple): pick top suspicious lines
    sents = split_sentences(text)
    hi = []
    for i, s in enumerate(sents):
        hs = heuristic_suspicion(s)
        if hs >= 0.4:
            hi.append({"sentence": s, "suspicion_score": round(hs, 2), "position": i, "label": "Suspicious"})

    cred, final_label, breakdown = compute_final_score(mconf, mlabel, None, heur, logic)  # >>> 
    return AnalyzeResponse(
        label=final_label,
        credibility_score=cred,
        model_confidence=round(mconf, 3),
        source=None,
        source_reputation=None,
        fact_check=[{"note": "fact-check API not configured", "mock": True}],
        highlights=hi[:5],
        explainability={
            "method": "zero-shot + heuristics + logic",
            "model_label": mlabel,
            "zs_scores": raw_scores  # >>> 
        },
        breakdown=breakdown
    )

@app.post("/analyze_url", response_model=AnalyzeResponse)
def analyze_url(req: UrlRequest):
    url = (req.url or "").strip()
    if not url:
        return AnalyzeResponse(
            label="Fake",
            credibility_score=0.0,
            model_confidence=0.0,
            explainability={"error": "Empty URL"}
        )

    base, rep = get_domain_reputation(url)

    try:
        # First try strict TLS
        resp = requests.get(url, headers=BROWSER_HEADERS, timeout=12)
        if resp.status_code != 200:
            # Retry once with verify=False to survive weird SSLs (demo/dev only)
            log.info(f"Fetch retry with verify=False due to HTTP {resp.status_code}")
            resp = requests.get(url, headers=BROWSER_HEADERS, timeout=12, verify=False)

        if resp.status_code != 200:
            return AnalyzeResponse(
                label="Fake",
                credibility_score=40.0 if (rep and rep > 0.7) else 20.0,
                model_confidence=0.0,
                source=base,
                source_reputation=rep,
                fact_check=[{"note": f"fetch failed HTTP {resp.status_code}"}],
                explainability={"error": f"HTTP {resp.status_code}"},
                breakdown={
                    "model_score": 50.0,
                    "source_score": round(100 * (rep if rep is not None else 0.5), 2),
                    "heuristic_score": 50.0,
                    "logic_penalty": 0.0
                }
            )

        html = resp.text
        article_text = extract_readable_text(html)
        trimmed = article_text[:MODEL_MAX_LENGTH] if article_text else ""

        heur = heuristic_suspicion(trimmed)
        logic = logical_red_flags(trimmed)  # >>> 
        mconf, mlabel, raw_scores = model_score(trimmed if trimmed else base)  # >>> 

        cred, final_label, breakdown = compute_final_score(mconf, mlabel, rep, heur, logic)  # >>> 
        # simple highlight from URL flow (pick up to 3 suspicious sentences)
        hi = []
        for i, s in enumerate(split_sentences(trimmed)[:12]):
            hs = heuristic_suspicion(s)
            if hs >= 0.4:
                hi.append({"sentence": s, "suspicion_score": round(hs, 2), "position": i, "label": "Suspicious"})

        return AnalyzeResponse(
            label=final_label,
            credibility_score=cred,
            model_confidence=round(mconf, 3),
            source=base,
            source_reputation=rep,
            fact_check=[{"note": "fact-check API not configured", "mock": True}],
            highlights=hi[:3],
            explainability={
                "method": "html->article->zero-shot + heuristics + logic",  # >>> 
                "model_label": mlabel,
                "zs_scores": raw_scores  # >>> 
            },
            breakdown=breakdown
        )

    except requests.exceptions.SSLError as e:
        return AnalyzeResponse(
            label="Fake",
            credibility_score=30.0,
            model_confidence=0.0,
            source=base,
            source_reputation=rep,
            fact_check=[{"note": "SSL error; site may block non-browsers"}],
            explainability={"error": f"SSL error: {str(e)}"},
            breakdown={
                "model_score": 50.0,
                "source_score": round(100 * (rep if rep is not None else 0.5), 2),
                "heuristic_score": 50.0,
                "logic_penalty": 0.0
            }
        )
    except requests.exceptions.RequestException as e:
        return AnalyzeResponse(
            label="Fake",
            credibility_score=30.0,
            model_confidence=0.0,
            source=base,
            source_reputation=rep,
            fact_check=[{"note": "network error"}],
            explainability={"error": f"Request error: {str(e)}"},
            breakdown={
                "model_score": 50.0,
                "source_score": round(100 * (rep if rep is not None else 0.5), 2),
                "heuristic_score": 50.0,
                "logic_penalty": 0.0
            }
        )