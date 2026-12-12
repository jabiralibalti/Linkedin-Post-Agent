"""
LINKPILOT AI - Intelligent LinkedIn Post Agent
Streamlit + Groq API + official LinkedIn API (OAuth 2.0, Posts API).

Secrets (Streamlit Secrets or environment variables):
  GROQ_API_KEY, LINKEDIN_CLIENT_ID, LINKEDIN_CLIENT_SECRET, LINKEDIN_REDIRECT_URI
Optional:
  GROQ_MODEL, LINKEDIN_API_VERSION
"""
from __future__ import annotations

import copy
import html
import json
import logging
import os
import re
import secrets
import threading
import time
import uuid
from datetime import datetime
from urllib.parse import quote, urlencode

import groq
import requests
import streamlit as st
import streamlit.components.v1 as components

# --------------------------------------------------------------------------
# Page config (must be the first Streamlit call)
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="LINKPILOT AI",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("linkpilot")

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
APP_NAME = "LINKPILOT AI"

LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_POSTS_URL = "https://api.linkedin.com/rest/posts"
LINKEDIN_SCOPES = "openid profile w_member_social"
DEFAULT_LINKEDIN_VERSION = "202607"  # YYYYMM; override with LINKEDIN_API_VERSION
LINKEDIN_CHAR_LIMIT = 3000
REQUEST_TIMEOUT = 25
OAUTH_STATE_TTL = 15 * 60

# Groq models (llama-3.x models were announced as deprecated for Aug 2026).
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.6-27b"]

TONES = ["Professional", "Inspirational", "Educational", "Conversational",
         "Storytelling", "Thought Leadership", "Informative", "Motivational"]
LENGTHS = {
    "Short": "about 600-800 characters (roughly 100-130 words)",
    "Medium": "about 1,100-1,500 characters (roughly 180-250 words)",
    "Long": "about 1,800-2,400 characters (roughly 300-400 words)",
}
PAGES = ["Dashboard", "Create Post", "Post History", "LinkedIn Account", "Settings", "About"]
PAGE_ICONS = {"Dashboard": "🏠", "Create Post": "✍️", "Post History": "🕘",
              "LinkedIn Account": "🔗", "Settings": "⚙️", "About": "ℹ️"}

FORM_KEYS = ["topic", "idea", "audience", "purpose", "tone", "length"]
SNAPSHOT_KEYS = ["history", "draft"] + FORM_KEYS
PERSIST_KEYS = ["nav", "draft", "model", "custom_model", "temperature",
                "n_hashtags", "emoji_policy"] + FORM_KEYS

# AI improvement tools: key -> (button label, instruction)
TOOLS = {
    "improve": ("Improve Post",
                "Improve this post overall: sharper clarity, better flow and stronger impact, "
                "while keeping its meaning, facts and voice."),
    "engaging": ("Make It More Engaging",
                 "Make this post more engaging: stronger hook, vivid but honest language, "
                 "better rhythm and a clearer call to action. Keep the facts unchanged."),
    "professional": ("Make It More Professional",
                     "Rewrite this post in a more polished, professional and credible tone "
                     "suitable for a business audience. Keep the meaning unchanged."),
    "simplify": ("Simplify Language",
                 "Simplify the language: shorter sentences, plain words, no jargon. "
                 "Keep the meaning and structure."),
    "hook": ("Generate Better Hook",
             "Rewrite ONLY the opening hook (the first one or two lines) so it stops the scroll. "
             "Keep the rest of the post exactly as it is."),
    "cta": ("Improve CTA",
            "Rewrite ONLY the closing call to action so it invites genuine discussion or a clear "
            "next step. Keep the rest of the post exactly as it is."),
    "hashtags": ("Generate Hashtags",
                 "Replace the hashtags at the end with exactly {n} relevant, specific hashtags "
                 "(no overly generic ones). If there are none, add them on the final line. "
                 "Do not change the body text."),
    "natural": ("Rewrite Naturally",
                "Rewrite this post so it sounds like a real person wrote it: natural rhythm, "
                "no clichés, no 'AI-sounding' phrases. Keep the meaning and facts."),
    "shorter": ("Make Shorter",
                "Make this post roughly 35% shorter without losing the key message or the CTA."),
    "longer": ("Make Longer",
               "Expand this post by roughly 35% with useful detail or an example. "
               "Do not add filler or invent facts."),
    "tone": ("Change Tone", "Rewrite this post in a {tone} tone. Keep the meaning and facts."),
    "grammar": ("Fix Grammar & Spelling",
                "Correct all grammar, spelling and punctuation errors. Change nothing else."),
    "remove_hashtags": ("Remove Hashtags", ""),
}
PRIMARY_TOOLS = ["improve", "engaging", "professional", "simplify",
                 "hook", "cta", "hashtags", "natural"]
SECONDARY_TOOLS = ["shorter", "longer", "tone", "grammar", "remove_hashtags"]


class AppError(Exception):
    """Error with a message that is safe to show to the user."""


# --------------------------------------------------------------------------
# Secrets / configuration helpers
# --------------------------------------------------------------------------
def get_secret(name: str, default: str = "") -> str:
    """Read from Streamlit Secrets first, then environment variables."""
    value = None
    try:
        value = st.secrets[name]
    except Exception:
        value = None
    if value in (None, ""):
        value = os.environ.get(name, default)
    return str(value or default).strip()


def li_credentials() -> tuple[str, str, str]:
    return (get_secret("LINKEDIN_CLIENT_ID"),
            get_secret("LINKEDIN_CLIENT_SECRET"),
            get_secret("LINKEDIN_REDIRECT_URI"))


def li_configured() -> bool:
    return all(li_credentials())


def li_api_version() -> str:
    return get_secret("LINKEDIN_API_VERSION", DEFAULT_LINKEDIN_VERSION)


def effective_model() -> str:
    s = st.session_state
    return (s.custom_model or "").strip() or s.model


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
def init_state() -> None:
    s = st.session_state
    env_model = get_secret("GROQ_MODEL")
    defaults = {
        "nav": "Dashboard", "history": [], "draft": "",
        "topic": "", "idea": "", "audience": "", "purpose": "",
        "tone": "Professional", "length": "Medium",
        "li_token": None, "li_expires_at": 0.0, "li_profile": None, "li_scope": "",
        "oauth_state": None, "flash": [],
        "model": env_model if env_model in GROQ_MODELS else GROQ_MODELS[0],
        "custom_model": env_model if env_model and env_model not in GROQ_MODELS else "",
        "temperature": 0.7, "n_hashtags": 4, "emoji_policy": "Minimal",
    }
    for key, value in defaults.items():
        if key not in s:
            s[key] = value


def keep_widget_state() -> None:
    """Re-assign widget keys each run so values survive page navigation."""
    s = st.session_state
    for key in PERSIST_KEYS:
        if key in s:
            s[key] = s[key]


def flash(level: str, message: str) -> None:
    st.session_state.flash.append((level, message))


def show_flash() -> None:
    for level, message in st.session_state.flash:
        getattr(st, level, st.info)(message)
    st.session_state.flash = []


def queue(kind: str, arg: str | None = None) -> None:
    """Button callback: queue an AI action to run at the top of the next run."""
    st.session_state.pending = {"kind": kind, "arg": arg}


def goto(page: str) -> None:
    st.session_state.nav = page


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------
def clean_output(text: str) -> str:
    """Remove artefacts models sometimes add (think blocks, fences, markdown)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text).strip()
    text = re.sub(r"^(here('s| is)[^\n]*:)\s*\n+", "", text, flags=re.I)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)      # LinkedIn doesn't render markdown
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.M)  # markdown headings (not hashtags)
    if len(text) > 1 and text[0] == '"' and text[-1] == '"' and text.count('"') == 2:
        text = text[1:-1]
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def strip_hashtags(text: str) -> str:
    lines = text.rstrip().split("\n")
    kept = [ln for ln in lines
            if not (ln.strip() and all(re.fullmatch(r"#\w+", t) for t in ln.split()))]
    out = "\n".join(kept).rstrip()
    out = re.sub(r"(?:[ \t]+#\w+)+\s*$", "", out)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


_LI_RESERVED = re.compile(r"([\\|{}@\[\]()<>*_~])")


def escape_commentary(text: str) -> str:
    """LinkedIn 'little text' format: reserved characters must be backslash-escaped,
    otherwise the post can be truncated. '#' is left as-is so hashtags still work."""
    return _LI_RESERVED.sub(r"\\\1", text)


# --------------------------------------------------------------------------
# Groq AI layer
# --------------------------------------------------------------------------
def system_prompt() -> str:
    s = st.session_state
    emoji_rule = ("Do not use any emojis." if s.emoji_policy == "None"
                  else "Use at most one or two emojis, and only when they add meaning.")
    return (
        "You are an expert LinkedIn ghostwriter who writes clear, human, high-quality posts.\n"
        "Rules:\n"
        "- Output ONLY the post text. No preface, no explanations, no quotation marks around it.\n"
        "- Plain text only: no markdown, no bold, no headings, no bullet symbols other than '-'.\n"
        "- Start with an attention-grabbing hook on its own line, then a short introduction, "
        "then valuable and relevant content, then a strong conclusion, then one engaging call to action.\n"
        "- Use short paragraphs (1-3 lines) separated by a blank line.\n"
        f"- End with exactly {s.n_hashtags} relevant hashtags on the final line.\n"
        f"- {emoji_rule}\n"
        "- Avoid generic AI phrases (e.g. 'In today's fast-paced world', 'game-changer', 'delve'), "
        "repetition, filler and hype. Never invent statistics, quotes or personal facts.\n"
        f"- Keep the post under {LINKEDIN_CHAR_LIMIT - 200} characters."
    )


def call_groq(user_prompt: str, temperature: float | None = None, max_tokens: int = 3000) -> str:
    """Call Groq with friendly error handling and automatic model fallback."""
    key = get_secret("GROQ_API_KEY")
    if not key:
        raise AppError("The Groq API key is missing. Add GROQ_API_KEY to your Streamlit Secrets "
                       "(see the README), then reload the app.")
    client = groq.Groq(api_key=key, timeout=60.0, max_retries=2)
    selected = effective_model()
    candidates = [selected] + [m for m in GROQ_MODELS if m != selected]
    temp = st.session_state.temperature if temperature is None else temperature

    for model in candidates:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system_prompt()},
                          {"role": "user", "content": user_prompt}],
                temperature=temp,
                max_completion_tokens=max_tokens,
            )
            text = clean_output(resp.choices[0].message.content or "")
            if not text:
                raise AppError("The AI returned an empty response. Please try again.")
            return text
        except groq.AuthenticationError:
            raise AppError("Your Groq API key was rejected. Check GROQ_API_KEY in your secrets.")
        except groq.PermissionDeniedError:
            raise AppError("Your Groq account does not have permission to use this model.")
        except groq.RateLimitError:
            raise AppError("Groq rate limit reached. Please wait a minute and try again.")
        except groq.APIConnectionError:
            raise AppError("Could not reach Groq (network problem or timeout). Please try again.")
        except (groq.NotFoundError, groq.BadRequestError) as exc:
            if "model" in str(exc).lower():
                logger.warning("Groq model %s unavailable; trying next.", model)
                continue
            raise AppError("Groq rejected the request. Try shorter input or another model.")
        except groq.APIStatusError as exc:
            raise AppError(f"Groq service error ({exc.status_code}). Please try again shortly.")
    raise AppError("None of the configured Groq models are available. Open Settings and enter a "
                   "current model name from console.groq.com/docs/models.")


def generate_post(kind: str) -> str:
    s = st.session_state
    topic, idea = s.topic.strip(), s.idea.strip()
    if not topic and not idea:
        raise AppError("Enter a topic or a main idea / rough draft first.")
    prompt = (
        "Write a LinkedIn post using this brief.\n"
        f"Topic: {topic or '(derive it from the main idea below)'}\n"
        f"Main idea / rough draft: {idea or '(none)'}\n"
        f"Target audience: {s.audience.strip() or 'General professional audience'}\n"
        f"Purpose of the post: {s.purpose.strip() or 'Share valuable insight and start a conversation'}\n"
        f"Writing tone: {s.tone}\n"
        f"Length: {LENGTHS[s.length]}"
    )
    temp = s.temperature
    if kind == "alternative" and s.draft.strip():
        prompt += ("\n\nHere is the current version. Write a clearly different alternative with a "
                   f"new hook, angle and structure:\n\"\"\"\n{s.draft}\n\"\"\"")
        temp = min(1.0, temp + 0.15)
    elif kind == "regenerate":
        prompt += "\n\nThis is a fresh attempt. Use a different hook and different wording than before."
        if s.draft.strip():
            prompt += f"\nPrevious attempt (do NOT repeat it):\n\"\"\"\n{s.draft}\n\"\"\""
        temp = min(1.0, temp + 0.1)
    return call_groq(prompt, temperature=temp)


def transform_post(tool: str) -> str:
    s = st.session_state
    if not s.draft.strip():
        raise AppError("There is no post to edit yet. Generate or paste one first.")
    instruction = TOOLS[tool][1].format(tone=s.tone, n=s.n_hashtags)
    prompt = (f"{instruction}\n\nReturn ONLY the full revised post, ready to publish.\n\n"
              f"POST:\n\"\"\"\n{s.draft}\n\"\"\"")
    return call_groq(prompt, temperature=0.6)


def add_history(text: str, label: str) -> None:
    s = st.session_state
    s.history.insert(0, {
        "id": uuid.uuid4().hex[:8],
        "ts": datetime.now().strftime("%d %b %Y, %H:%M"),
        "label": label,
        "text": text,
        "settings": {k: s[k] for k in FORM_KEYS},
    })
    del s.history[50:]


def run_pending_action() -> None:
    """Run the queued AI action BEFORE widgets are created so the editor can be updated."""
    s = st.session_state
    pending = s.pop("pending", None)
    if not pending:
        return
    kind, arg = pending["kind"], pending.get("arg")
    labels = {"generate": "Post generated", "regenerate": "Post regenerated",
              "alternative": "Alternative version"}
    try:
        with st.spinner("LINKPILOT AI is working on your post..."):
            if kind in labels:
                text, label = generate_post(kind), labels[kind]
            elif arg == "remove_hashtags":
                text, label = strip_hashtags(s.draft), TOOLS[arg][0]
            else:
                text, label = transform_post(arg), TOOLS[arg][0]
        s.draft = text
        add_history(text, label)
        flash("success", f"{label} - review and edit it below.")
    except AppError as exc:
        flash("error", str(exc))
    except Exception as exc:  # never show tracebacks to users
        logger.error("Unexpected error in AI action: %s", type(exc).__name__)
        flash("error", "Something went wrong while generating. Please try again.")


# --------------------------------------------------------------------------
# LinkedIn OAuth + publishing
# --------------------------------------------------------------------------
@st.cache_resource
def _oauth_store() -> dict:
    """Server-side store of pending OAuth states (survives the redirect, which
    starts a brand new Streamlit session)."""
    return {"lock": threading.Lock(), "items": {}}


def register_oauth_state(snapshot: dict) -> str:
    s = st.session_state
    if not s.oauth_state:
        s.oauth_state = secrets.token_urlsafe(24)
    store, now = _oauth_store(), time.time()
    with store["lock"]:
        items = store["items"]
        for k in [k for k, v in items.items() if now - v["ts"] > OAUTH_STATE_TTL]:
            items.pop(k, None)
        while len(items) > 500:
            items.pop(min(items, key=lambda k: items[k]["ts"]), None)
        items[s.oauth_state] = {"ts": now, "snapshot": snapshot}
    return s.oauth_state


def consume_oauth_state(state: str) -> dict | None:
    store = _oauth_store()
    with store["lock"]:
        entry = store["items"].pop(state, None)
    if entry and time.time() - entry["ts"] <= OAUTH_STATE_TTL:
        return entry
    return None


def build_auth_url(state: str) -> str:
    client_id, _, redirect = li_credentials()
    params = {"response_type": "code", "client_id": client_id, "redirect_uri": redirect,
              "state": state, "scope": LINKEDIN_SCOPES}
    return f"{LINKEDIN_AUTH_URL}?{urlencode(params, quote_via=quote)}"


def _api_message(resp: requests.Response) -> str:
    try:
        data = resp.json()
        return str(data.get("error_description") or data.get("message") or "")[:300]
    except Exception:
        return ""


def exchange_code_for_token(code: str) -> tuple[str, int, str]:
    client_id, client_secret, redirect = li_credentials()
    if not (client_id and client_secret and redirect):
        raise AppError("LinkedIn credentials are missing. Add them to your Streamlit Secrets.")
    try:
        resp = requests.post(
            LINKEDIN_TOKEN_URL,
            data={"grant_type": "authorization_code", "code": code, "redirect_uri": redirect,
                  "client_id": client_id, "client_secret": client_secret},
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.exceptions.RequestException:
        raise AppError("Network problem while contacting LinkedIn. Please try again.")
    if resp.status_code != 200:
        detail = _api_message(resp)
        raise AppError("LinkedIn rejected the sign-in. Check that your Client ID/Secret and "
                       "Redirect URI match the LinkedIn app exactly."
                       + (f" Details: {detail}" if detail else ""))
    data = resp.json()
    return data["access_token"], int(data.get("expires_in", 5184000)), data.get("scope", "")


def fetch_linkedin_profile(token: str) -> dict:
    try:
        resp = requests.get(LINKEDIN_USERINFO_URL,
                            headers={"Authorization": f"Bearer {token}"},
                            timeout=REQUEST_TIMEOUT)
    except requests.exceptions.RequestException:
        raise AppError("Network problem while loading your LinkedIn profile.")
    if resp.status_code == 401:
        raise AppError("Your LinkedIn session has expired or is invalid. Please reconnect.")
    if resp.status_code == 403:
        raise AppError("LinkedIn denied profile access. Make sure the 'Sign In with LinkedIn "
                       "using OpenID Connect' product is added to your LinkedIn app.")
    if resp.status_code != 200:
        raise AppError(f"Could not load your LinkedIn profile (error {resp.status_code}).")
    return resp.json()


def clear_linkedin_session() -> None:
    s = st.session_state
    s.li_token, s.li_expires_at, s.li_profile, s.li_scope = None, 0.0, None, ""


def li_status() -> str:
    s = st.session_state
    if not s.li_token:
        return "disconnected"
    return "connected" if time.time() < s.li_expires_at else "expired"


def complete_connection(code: str) -> None:
    token, expires_in, scope = exchange_code_for_token(code)
    profile = fetch_linkedin_profile(token)
    s = st.session_state
    s.li_token, s.li_profile, s.li_scope = token, profile, scope
    s.li_expires_at = time.time() + expires_in - 60
    if "w_member_social" not in scope:
        flash("warning", "LinkedIn did not grant the 'w_member_social' permission. Add the "
                         "'Share on LinkedIn' product to your app, then reconnect.")


def handle_oauth_callback() -> None:
    qp = st.query_params
    if "code" not in qp and "error" not in qp:
        return
    code, state = qp.get("code"), qp.get("state")
    error, error_desc = qp.get("error"), qp.get("error_description")
    st.query_params.clear()
    s = st.session_state
    s.nav = "LinkedIn Account"
    if error:
        if error in ("user_cancelled_authorize", "user_cancelled_login"):
            flash("warning", "You cancelled the LinkedIn authorization.")
        else:
            flash("error", f"LinkedIn authorization failed: {error_desc or error}")
        return
    entry = consume_oauth_state(state or "")
    if not entry:
        flash("error", "This sign-in request is invalid or has expired. Please click "
                       "'Connect LinkedIn' again.")
        return
    try:
        complete_connection(code or "")
        snap = entry.get("snapshot") or {}
        if not s.history and not s.draft.strip():  # restore work from the original tab
            for k, v in snap.items():
                s[k] = v
        name = (s.li_profile or {}).get("name", "your account")
        flash("success", f"LinkedIn connected as {name}.")
    except AppError as exc:
        flash("error", str(exc))


def _publish_error(resp: requests.Response) -> str:
    code, detail = resp.status_code, _api_message(resp)
    if code == 401:
        clear_linkedin_session()
        return "Your LinkedIn access token has expired or is invalid. Please reconnect your account."
    if code == 403:
        return ("LinkedIn denied permission to post. Add the 'Share on LinkedIn' product to your "
                "LinkedIn app (w_member_social), then disconnect and reconnect.")
    if code == 422:
        return ("LinkedIn rejected the content. It may be a duplicate of a recent post or contain "
                "unsupported content. Edit the post and try again.")
    if code == 426:
        return ("The LinkedIn API version in use is no longer supported. Set LINKEDIN_API_VERSION "
                "in your secrets to a current YYYYMM version.")
    if code == 429:
        return "LinkedIn rate limit reached. Please try again later."
    if code >= 500:
        return "LinkedIn is having problems right now. Please try again in a few minutes."
    return f"LinkedIn could not publish the post (error {code})." + (f" {detail}" if detail else "")


def publish_to_linkedin(text: str) -> dict:
    s = st.session_state
    status = li_status()
    if status == "expired":
        clear_linkedin_session()
        raise AppError("Your LinkedIn connection has expired. Please reconnect your account.")
    if status != "connected":
        raise AppError("Connect your LinkedIn account first.")
    if not text.strip():
        raise AppError("The post is empty.")
    if len(text) > LINKEDIN_CHAR_LIMIT:
        raise AppError(f"The post is longer than LinkedIn's {LINKEDIN_CHAR_LIMIT:,} character limit.")
    member_id = (s.li_profile or {}).get("sub")
    if not member_id:
        raise AppError("Your LinkedIn member ID is missing. Please disconnect and reconnect.")

    payload = {
        "author": f"urn:li:person:{member_id}",
        "commentary": escape_commentary(text),
        "visibility": "PUBLIC",
        "distribution": {"feedDistribution": "MAIN_FEED", "targetEntities": [],
                         "thirdPartyDistributionChannels": []},
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }
    headers = {
        "Authorization": f"Bearer {s.li_token}",
        "Content-Type": "application/json",
        "X-Restli-Protocol-Version": "2.0.0",
        "Linkedin-Version": li_api_version(),
    }
    try:
        resp = requests.post(LINKEDIN_POSTS_URL, headers=headers, json=payload,
                             timeout=REQUEST_TIMEOUT)
    except requests.exceptions.Timeout:
        raise AppError("LinkedIn took too long to respond. Check your profile before retrying.")
    except requests.exceptions.RequestException:
        raise AppError("Network problem while contacting LinkedIn. Please try again.")
    if resp.status_code in (200, 201):
        urn = resp.headers.get("x-restli-id", "")
        return {"urn": urn,
                "url": f"https://www.linkedin.com/feed/update/{urn}/" if urn else ""}
    raise AppError(_publish_error(resp))


# --------------------------------------------------------------------------
# UI helpers
# --------------------------------------------------------------------------
CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.lp-logo {font-size: 1.4rem; font-weight: 800; letter-spacing: .5px; color: #0A66C2;}
.lp-sub {font-size: .8rem; opacity: .7; margin-bottom: .5rem;}
.lp-hero {background: linear-gradient(135deg, #0A66C2 0%, #0B2545 100%); padding: 28px 32px;
          border-radius: 16px; margin-bottom: 18px;}
.lp-hero h1 {color: #fff; margin: 0 0 6px 0; font-size: 2rem;}
.lp-hero p {color: #E6F0FA; margin: 0; font-size: 1rem;}
.li-card {background: #fff; color: #1F2328; border: 1px solid #D0D7DE; border-radius: 10px;
          padding: 16px 18px; font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;}
.li-head {display: flex; gap: 10px; align-items: center; margin-bottom: 12px;}
.li-avatar {width: 48px; height: 48px; border-radius: 50%; object-fit: cover; background: #0A66C2;
            color: #fff; display: flex; align-items: center; justify-content: center;
            font-weight: 700; font-size: 1.1rem; flex-shrink: 0;}
.li-name {font-weight: 600; font-size: .95rem; color: #1F2328;}
.li-meta {font-size: .78rem; color: #57606A;}
.li-body {font-size: .95rem; line-height: 1.5; word-wrap: break-word; color: #1F2328;}
.li-tag {color: #0A66C2; font-weight: 600;}
.li-actions {border-top: 1px solid #E5E9EC; margin-top: 14px; padding-top: 8px; display: flex;
             justify-content: space-around; font-size: .82rem; color: #57606A;}
.stButton > button, .stDownloadButton > button, .stLinkButton > a {border-radius: 10px; font-weight: 600;}
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background-color: #0A66C2; border-color: #0A66C2; color: #fff;}
</style>
"""


def render_preview(text: str) -> None:
    profile = st.session_state.li_profile or {}
    name = profile.get("name") or "Your Name"
    picture = profile.get("picture")
    if picture:
        avatar = f'<img class="li-avatar" src="{html.escape(picture, quote=True)}" alt="profile">'
    else:
        initials = "".join(p[0] for p in name.split()[:2]).upper() or "U"
        avatar = f'<div class="li-avatar">{html.escape(initials)}</div>'
    if text.strip():
        body = html.escape(text, quote=False).replace("\r\n", "\n").replace("\n", "<br>")
        body = re.sub(r"(?<![\w&])(#\w+)", r'<span class="li-tag">\1</span>', body)
    else:
        body = '<span style="color:#6E7781">Your post preview will appear here.</span>'
    sub = "LinkedIn member" if profile else "Connect LinkedIn to personalise this preview"
    card = (
        '<div class="li-card"><div class="li-head">' + avatar +
        f'<div><div class="li-name">{html.escape(name)}</div>'
        f'<div class="li-meta">{html.escape(sub)} · Now · Public</div></div></div>'
        f'<div class="li-body">{body}</div>'
        '<div class="li-actions"><span>Like</span><span>Comment</span>'
        '<span>Repost</span><span>Send</span></div></div>'
    )
    st.markdown(card, unsafe_allow_html=True)
    n, words = len(text), len(text.split())
    color = "#CF222E" if n > LINKEDIN_CHAR_LIMIT else "#57606A"
    st.markdown(f'<div style="color:{color};font-size:.85rem;margin-top:6px">'
                f'{n:,} / {LINKEDIN_CHAR_LIMIT:,} characters · {words} words</div>',
                unsafe_allow_html=True)


def copy_button(text: str) -> None:
    payload = json.dumps(text).replace("</", "<\\/")
    components.html(
        f"""
        <button id="cp" style="width:100%;padding:8px 12px;border-radius:10px;border:1px solid #0A66C2;
        background:#fff;color:#0A66C2;font-weight:600;font-family:sans-serif;cursor:pointer">
        Copy to clipboard</button>
        <script>
        const t = {payload};
        const b = document.getElementById('cp');
        b.onclick = async () => {{
          try {{ await navigator.clipboard.writeText(t); }}
          catch (e) {{
            const a = document.createElement('textarea'); a.value = t;
            document.body.appendChild(a); a.select(); document.execCommand('copy'); a.remove();
          }}
          b.textContent = 'Copied!'; setTimeout(() => b.textContent = 'Copy to clipboard', 1500);
        }};
        </script>""",
        height=48,
    )


@st.dialog("Confirm publishing")
def publish_dialog(text: str) -> None:
    st.warning("This will publish the post below to your LinkedIn feed, visible to everyone.")
    render_preview(text)
    c1, c2 = st.columns(2)
    if c1.button("Yes, publish now", type="primary", use_container_width=True):
        try:
            with st.spinner("Publishing to LinkedIn..."):
                result = publish_to_linkedin(text)
            link = f" [View it on LinkedIn]({result['url']})" if result["url"] else ""
            flash("success", "Your post was published to LinkedIn." + link)
        except AppError as exc:
            flash("error", str(exc))
        except Exception as exc:
            logger.error("Unexpected publish error: %s", type(exc).__name__)
            flash("error", "Unexpected error while publishing. Please try again.")
        st.rerun()
    if c2.button("Cancel", use_container_width=True):
        st.rerun()


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def render_workspace() -> None:
    s = st.session_state
    st.subheader("Create Your LinkedIn Post")

    with st.container(border=True):
        c1, c2 = st.columns(2)
        c1.text_input("Post topic or subject", key="topic",
                      placeholder="e.g. Lessons from shipping my first Android app")
        c2.text_input("Target audience", key="audience",
                      placeholder="e.g. Junior developers, recruiters")
        st.text_area("Main idea, message, or rough draft", key="idea", height=110,
                     placeholder="Key points you want to cover, or paste a rough draft to polish.")
        c3, c4, c5 = st.columns([2, 1, 1])
        c3.text_input("Purpose of the post", key="purpose",
                      placeholder="e.g. Share a lesson, attract freelance clients")
        c4.selectbox("Writing tone", TONES, key="tone")
        c5.selectbox("Post length", list(LENGTHS), key="length")
        st.button("Generate Post", type="primary", use_container_width=True,
                  on_click=queue, args=("generate",))

    left, right = st.columns([1.1, 1], gap="large")

    with left:
        st.markdown("#### Edit your post")
        st.text_area("Post content", key="draft", height=420, label_visibility="collapsed",
                     placeholder="Your generated post appears here. You can also type or paste your own.")
        has_draft = bool(s.draft.strip())

        st.markdown("##### AI improvement tools")
        cols = st.columns(4)
        for i, key in enumerate(PRIMARY_TOOLS):
            cols[i % 4].button(TOOLS[key][0], key=f"tool_{key}", disabled=not has_draft,
                               use_container_width=True, on_click=queue, args=("tool", key))
        with st.expander("More editing options"):
            cols = st.columns(3)
            for i, key in enumerate(SECONDARY_TOOLS):
                cols[i % 3].button(TOOLS[key][0], key=f"tool_{key}", disabled=not has_draft,
                                   use_container_width=True, on_click=queue, args=("tool", key))
            cols[2].button("Alternative Version", key="btn_alt", disabled=not has_draft,
                           use_container_width=True, on_click=queue, args=("alternative",))
            st.button("Regenerate Post (from the brief above)", key="btn_regen",
                      use_container_width=True, on_click=queue, args=("regenerate",))

    with right:
        st.markdown("#### LinkedIn preview")
        render_preview(s.draft)
        st.write("")
        status = li_status()
        too_long = len(s.draft) > LINKEDIN_CHAR_LIMIT
        can_publish = status == "connected" and has_draft and not too_long
        if st.button("Publish to LinkedIn", type="primary", use_container_width=True,
                     disabled=not can_publish):
            publish_dialog(s.draft)
        if status != "connected":
            st.caption("Connect your LinkedIn account to enable publishing.")
            st.button("Go to LinkedIn Account", on_click=goto, args=("LinkedIn Account",),
                      key="goto_li_ws")
        elif too_long:
            st.caption("Shorten the post to fit LinkedIn's character limit.")
        if has_draft:
            copy_button(s.draft)
            stamp = datetime.now().strftime("%Y%m%d_%H%M")
            md = (f"# LinkedIn Post\n\n_Generated with {APP_NAME} on "
                  f"{datetime.now():%d %b %Y}_\n\n---\n\n{s.draft}\n")
            d1, d2 = st.columns(2)
            d1.download_button("Download .txt", s.draft, f"linkedin_post_{stamp}.txt",
                               "text/plain", use_container_width=True)
            d2.download_button("Download .md", md, f"linkedin_post_{stamp}.md",
                               "text/markdown", use_container_width=True)


def render_dashboard() -> None:
    s = st.session_state
    st.markdown(
        f'<div class="lp-hero"><h1>Welcome to {APP_NAME}</h1>'
        '<p>Turn a topic, idea or rough draft into a polished LinkedIn post. Generate, refine, '
        'preview, and publish only when you approve.</p></div>',
        unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Posts in this session", len(s.history))
    m2.metric("LinkedIn", {"connected": "Connected", "expired": "Expired",
                           "disconnected": "Not connected"}[li_status()])
    m3.metric("Groq AI", "Ready" if get_secret("GROQ_API_KEY") else "Key missing")
    render_workspace()


def load_history(entry_id: str, regenerate: bool = False) -> None:
    s = st.session_state
    entry = next((e for e in s.history if e["id"] == entry_id), None)
    if not entry:
        return
    for k, v in entry["settings"].items():
        s[k] = v
    s.draft = entry["text"]
    s.nav = "Create Post"
    if regenerate:
        queue("regenerate")


def delete_history(entry_id: str) -> None:
    s = st.session_state
    s.history = [e for e in s.history if e["id"] != entry_id]


def render_history() -> None:
    s = st.session_state
    st.subheader("Post History")
    st.caption("History lives only in this browser session; it is cleared when you close or reload the app.")
    if not s.history:
        st.info("No posts yet. Generate one on the Create Post page.")
        return
    for e in s.history:
        title = f"{e['ts']} · {e['label']} · {(e['settings'].get('topic') or 'Untitled')[:50]}"
        with st.expander(title):
            try:
                st.code(e["text"], language=None, wrap_lines=True)  # built-in copy icon
            except TypeError:
                st.code(e["text"], language=None)
            c1, c2, c3 = st.columns(3)
            c1.button("Edit", key=f"h_edit_{e['id']}", use_container_width=True,
                      on_click=load_history, args=(e["id"],))
            c2.button("Regenerate", key=f"h_regen_{e['id']}", use_container_width=True,
                      on_click=load_history, args=(e["id"], True))
            c3.button("Delete", key=f"h_del_{e['id']}", use_container_width=True,
                      on_click=delete_history, args=(e["id"],))


def render_linkedin_account() -> None:
    s = st.session_state
    st.subheader("LinkedIn Account")
    if not li_configured():
        st.error("LinkedIn credentials are missing. Add LINKEDIN_CLIENT_ID, LINKEDIN_CLIENT_SECRET "
                 "and LINKEDIN_REDIRECT_URI to your Streamlit Secrets (see the README).")
        return
    status = li_status()
    if status == "connected":
        profile = s.li_profile or {}
        c1, c2 = st.columns([1, 4])
        if profile.get("picture"):
            c1.image(profile["picture"], width=90)
        c2.markdown(f"**{profile.get('name', 'LinkedIn member')}**")
        c2.caption("Connected until "
                   f"{datetime.fromtimestamp(s.li_expires_at):%d %b %Y} "
                   "(LinkedIn access tokens last about 60 days).")
        if "w_member_social" in (s.li_scope or ""):
            st.success("Posting permission granted (w_member_social).")
        else:
            st.warning("Posting permission was not granted. Add the 'Share on LinkedIn' product "
                       "to your LinkedIn app and reconnect.")
        if st.button("Disconnect LinkedIn"):
            clear_linkedin_session()
            st.rerun()
        return
    if status == "expired":
        st.warning("Your LinkedIn connection has expired. Please reconnect.")
    else:
        st.info("Connect your LinkedIn account to preview with your profile and publish posts. "
                "LinkPilot never posts without your explicit confirmation.")
    snapshot = {k: copy.deepcopy(s[k]) for k in SNAPSHOT_KEYS}
    state = register_oauth_state(snapshot)
    st.link_button("Connect LinkedIn", build_auth_url(state), type="primary")
    st.caption("LinkedIn opens in a new tab. After you approve, you return to LINKPILOT AI in that "
               "tab and your current draft and history are carried over.")
    with st.expander("What permissions are requested?"):
        st.markdown("- `openid` and `profile`: your name and photo for the preview\n"
                    "- `w_member_social`: publish posts on your behalf, only when you confirm")


def render_settings() -> None:
    s = st.session_state
    st.subheader("Settings")
    with st.container(border=True):
        st.markdown("##### AI settings")
        st.selectbox("Groq model", GROQ_MODELS, key="model")
        st.text_input("Custom model name (optional, overrides the list)", key="custom_model",
                      placeholder="e.g. a newer model from console.groq.com/docs/models")
        st.slider("Creativity (temperature)", 0.0, 1.0, key="temperature", step=0.05)
        c1, c2 = st.columns(2)
        c1.slider("Hashtags per post", 2, 8, key="n_hashtags")
        c2.selectbox("Emoji usage", ["None", "Minimal"], key="emoji_policy")
        st.caption(f"Active model: `{effective_model()}`")
    with st.container(border=True):
        st.markdown("##### Configuration status")
        cid, csecret, redirect = li_credentials()
        rows = {
            "GROQ_API_KEY": bool(get_secret("GROQ_API_KEY")),
            "LINKEDIN_CLIENT_ID": bool(cid),
            "LINKEDIN_CLIENT_SECRET": bool(csecret),
            "LINKEDIN_REDIRECT_URI": bool(redirect),
        }
        for name, ok in rows.items():
            st.write(("✅ " if ok else "❌ ") + f"`{name}`")
        st.caption(f"LinkedIn API version: `{li_api_version()}`")
        if redirect:
            st.caption(f"Redirect URI in use: `{redirect}` (must match your LinkedIn app exactly)")
    with st.container(border=True):
        st.markdown("##### Session")
        if st.button("Clear post history"):
            s.history = []
            st.success("History cleared.")


def render_about() -> None:
    st.subheader("About LINKPILOT AI")
    st.markdown(
        "LINKPILOT AI helps you write, refine and publish professional LinkedIn posts.\n\n"
        "**How it works**\n"
        "1. Describe your topic, audience, purpose, tone and length.\n"
        "2. The Groq-hosted AI model drafts the post.\n"
        "3. Edit it, use the improvement tools, and check the live preview.\n"
        "4. Connect LinkedIn (official OAuth 2.0) and publish after an explicit confirmation.\n\n"
        "**Privacy and safety**\n"
        "- Secrets stay in Streamlit Secrets; your LinkedIn token is kept only in your session "
        "memory and never displayed or logged.\n"
        "- Nothing is ever published automatically.\n"
        "- Only the official LinkedIn API is used, with no scraping or browser automation.\n\n"
        "**Limitations**\n"
        "- Publishes text posts to your personal profile.\n"
        "- LinkedIn tokens last about 60 days and cannot be refreshed; reconnect when they expire.\n"
        "- History is session-based and not stored permanently.")


# --------------------------------------------------------------------------
# Sidebar + main
# --------------------------------------------------------------------------
def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(f'<div class="lp-logo">🚀 {APP_NAME}</div>'
                    '<div class="lp-sub">Intelligent LinkedIn Post Agent</div>',
                    unsafe_allow_html=True)
        st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed",
                 format_func=lambda p: f"{PAGE_ICONS[p]}  {p}")
        st.divider()
        status = li_status()
        if status == "connected":
            st.caption(f"🟢 LinkedIn: {(st.session_state.li_profile or {}).get('name', 'connected')}")
        elif status == "expired":
            st.caption("🟠 LinkedIn: connection expired")
        else:
            st.caption("⚪ LinkedIn: not connected")
        st.caption(f"AI model: {effective_model()}")


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    keep_widget_state()
    handle_oauth_callback()
    render_sidebar()
    run_pending_action()
    show_flash()
    page = st.session_state.nav
    if page == "Dashboard":
        render_dashboard()
    elif page == "Create Post":
        render_workspace()
    elif page == "Post History":
        render_history()
    elif page == "LinkedIn Account":
        render_linkedin_account()
    elif page == "Settings":
        render_settings()
    else:
        render_about()


main()
