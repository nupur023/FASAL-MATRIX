import pickle
import re
import time
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st
import textwrap

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Fasal Matrix | Smart Farming",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "crop_yield_model_9_features.pkl"
FEATURES_PATH = BASE_DIR / "crop_yield_features_9.pkl"

# ---------------- AGRICULTURE THEME ----------------
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Nunito', sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #f5f8ee 0%, #edf4e5 100%);
    color: #173f30;
}

.block-container {
    max-width: 1250px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.brand {
    font-size: 56px !important;
    font-weight: 900;
    color: #145c3c;
    margin-bottom: 0;
}

.tagline {
    color: #657969;
    font-size: 1rem;
    margin-top: -5px;
}

.hero {
    background: linear-gradient(120deg, #124b35, #28764b);
    color: #ffffff;
    padding: 35px;
    border-radius: 22px;
    margin: 18px 0 28px 0;
    border-bottom: 5px solid #d8b75a;
}

.hero h1 {
    color: white;
    font-size: 2.5rem;
    margin-bottom: 8px;
}

.hero p {
    color: #e5f1df;
    font-size: 1.08rem;
}

.hero-pill {
    display: inline-block;
    background: #e2edcf;
    color: #19583b;
    padding: 7px 13px;
    border-radius: 25px;
    font-weight: 800;
    margin-bottom: 12px;
}

.section-title {
    color: #185b3d;
    font-size: 1.35rem;
    font-weight: 800;
    margin: 8px 0 12px 0;
}

div[data-testid="stForm"] {
    background: #ffffff;
    padding: 24px;
    border: 1px solid #d9e7d4;
    border-radius: 20px;
    box-shadow: 0 5px 20px rgba(26, 75, 49, 0.06);
}

div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stTextInput"] label {
    color: #284d3b;
    font-weight: 700;
}

div[data-testid="stSelectbox"] > div > div,
div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input {
    border-radius: 10px;
}

/* White typing areas for email and password fields */
div[data-testid="stTextInput"] input {
    background-color: #ffffff !important;
    color: #173f30 !important;
    caret-color: #173f30 !important;
    -webkit-text-fill-color: #173f30 !important;
}
div[data-testid="stTextInput"] input::placeholder {
    color: #657969 !important;
    opacity: 1 !important;
}

.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: #21804e;
    color: white;
    border: none;
    border-radius: 11px;
    min-height: 48px;
    font-weight: 800;
    transition: 0.2s;
}

.stButton > button p,
div[data-testid="stFormSubmitButton"] > button p {
    color: inherit;
    font-weight: 800;
}

.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #145c3c;
    color: white;
    border: 1px solid #d8b75a;
}

.result-card {
    background: linear-gradient(145deg, #e1efd8, #ffffff);
    border: 1px solid #c9dfc0;
    border-radius: 20px;
    padding: 26px;
    text-align: center;
    margin-top: 12px;
}

.result-number {
    color: #155b3b;
    font-size: 2.8rem;
    font-weight: 800;
    margin: 10px 0;
}

.tip-card {
    background: #fff9e8;
    border-left: 5px solid #d4ad44;
    border-radius: 10px;
    padding: 17px;
    margin-top: 18px;
    color: #554822;
}

.footer {
    background: #124b35;
    color: #e7f0df;
    padding: 18px;
    text-align: center;
    border-radius: 13px;
    margin-top: 32px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #d9e7d4;
}

/* ---------- Login / Sign Up tabs: force readable colors in every state ---------- */
[data-testid="stTabs"] [role="tablist"],
.stTabs [data-baseweb="tab-list"] {
    gap: 8px !important;
    color: black;
}

/* Default/unselected tabs: solid green text on pale green background */
div[data-testid="stTabs"] button[role="tab"],
div[data-testid="stTabs"] button[role="tab"] span,
div[data-testid="stTabs"] button[role="tab"] p,
div[data-testid="stTabs"] button[data-baseweb="tab"],
div[data-testid="stTabs"] button[data-baseweb="tab"] span,
.stTabs button[data-baseweb="tab"],
.stTabs button[data-baseweb="tab"] span {
    background: #e2edcf !important;
    color: black !important;
    -webkit-text-fill-color: #145c3c !important;
    opacity: 1 !important;
    font-weight: 800 !important;
    font-size: 1.05rem !important;
    border-color: #21804e !important;
    text-decoration: none !important;
}

div[data-testid="stTabs"] button[role="tab"],
div[data-testid="stTabs"] button[data-baseweb="tab"],
.stTabs button[data-baseweb="tab"] {
    flex: 1 1 0 !important;
    justify-content: center !important;
    border: 1px solid #21804e !important;
    border-radius: 10px 10px 0 0 !important;
    padding: 10px 16px !important;
    min-height: 42px !important;
}

/* Explicitly override theme red/white styles for normal, hover, focus and active states */
div[data-testid="stTabs"] button[role="tab"]:hover,
div[data-testid="stTabs"] button[role="tab"]:focus,
div[data-testid="stTabs"] button[role="tab"]:focus-visible,
div[data-testid="stTabs"] button[data-baseweb="tab"]:hover,
div[data-testid="stTabs"] button[data-baseweb="tab"]:focus,
.stTabs button[data-baseweb="tab"]:hover {
    background: #d3e5bd !important;
    color: black !important;
    -webkit-text-fill-color: #145c3c !important;
    outline: none !important;
}

div[data-testid="stTabs"] button[role="tab"]:hover span,
div[data-testid="stTabs"] button[role="tab"]:focus span,
div[data-testid="stTabs"] button[role="tab"]:focus-visible span,
div[data-testid="stTabs"] button[data-baseweb="tab"]:hover span,
.stTabs button[data-baseweb="tab"]:hover span {
    color: #145c3c !important;
    -webkit-text-fill-color: #145c3c !important;
}

/* Selected tab: dark green with white text */
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] span,
div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"],
div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] span,
.stTabs button[data-baseweb="tab"][aria-selected="true"] {
    background: #21804e !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border-color: #21804e !important;
    opacity: 1 !important;
}

/* Hide Streamlit's default red/colored tab indicator */
div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
div[data-testid="stTabs"] [data-baseweb="tab-border"],
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    background: #21804e !important;
    border-color: #21804e !important;
}

/* ---------- Auth page ---------- */
.auth-brand {
    text-align: center;
    padding: 22px 0 8px;
}

.auth-brand .auth-title {
    color: #145c3c;
    font-size: 2.6rem;
    font-weight: 900;
    margin: 0;
}

.auth-brand .auth-sub {
    color: #4f6655;
    margin: 0;
}

.auth-heading {
    color: #185b3d;
    font-size: 1.15rem;
    font-weight: 800;
    margin: 6px 0 2px 0;
}

.auth-note {
    color: #4f6655;
    font-size: 0.95rem;
    margin-bottom: 8px;
}

.auth-divider {
    text-align: center;
    color: #4f6655;
    font-weight: 700;
    margin: 16px 0 8px 0;
}

/* Continue with Google: white button, clearly different from the green ones */
.st-key-google_login button {
    background: #ffffff;
    color: #1f3b2d;
    border: 2px solid #21804e;
}

.st-key-google_login button:hover {
    background: #eef6e6;
    color: #145c3c;
    border: 2px solid #145c3c;
}

/* Logout button: visible outlined button */
.st-key-logout_button button {
    background: #ffffff;
    color: #145c3c;
    border: 2px solid #21804e;
}

.st-key-logout_button button:hover {
    background: #21804e;
    color: #ffffff;
    border: 2px solid #21804e;
}

.signed-in {
    color: #4f6655;
    font-size: 0.9rem;
    text-align: right;
    margin: 6px 0 4px 0;
}

@media (max-width: 640px) {
    .brand { font-size: 36px !important; }
    .hero h1 { font-size: 1.8rem; }
    .auth-brand .auth-title { font-size: 2rem; }
}

</style>
""", unsafe_allow_html=True)


# ---------------- AUTHENTICATION ----------------
AUTH_KEY = "fasal_auth"            # Firebase email/password session (this app's own)
NOTICE_KEY = "fasal_auth_notice"   # one-time message shown on the login page
GOOGLE_PROVIDER = "google"         # name of the [auth.google] section in secrets.toml

FIREBASE_SIGNIN_URL = "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword"
FIREBASE_SIGNUP_URL = "https://identitytoolkit.googleapis.com/v1/accounts:signUp"
FIREBASE_REFRESH_URL = "https://securetoken.googleapis.com/v1/token"

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LENGTH = 6  # Firebase's minimum

FIREBASE_ERRORS = {
    "EMAIL_EXISTS": "This email is already registered. Please log in instead.",
    "INVALID_EMAIL": "Please enter a valid email address.",
    "WEAK_PASSWORD": "Password is too weak. Use at least 6 characters.",
    "EMAIL_NOT_FOUND": "Incorrect email or password.",
    "INVALID_PASSWORD": "Incorrect email or password.",
    "INVALID_LOGIN_CREDENTIALS": "Incorrect email or password.",
    "MISSING_PASSWORD": "Please enter your password.",
    "USER_DISABLED": "This account has been disabled.",
    "OPERATION_NOT_ALLOWED": "Email/Password sign-in is not enabled in the Firebase console.",
    "TOO_MANY_ATTEMPTS_TRY_LATER": "Too many attempts. Please wait a few minutes and try again.",
}


def get_firebase_api_key():
    """Return (api_key, error). The key is read only from .streamlit/secrets.toml."""
    try:
        api_key = str(st.secrets["firebase"]["api_key"]).strip()
    except (KeyError, FileNotFoundError):
        return None, (
            "Firebase is not configured. Add a [firebase] section with api_key "
            "to .streamlit/secrets.toml."
        )
    if not api_key or api_key.startswith("YOUR_"):
        return None, "Firebase api_key in .streamlit/secrets.toml is still a placeholder."
    return api_key, None
 

def firebase_post(url, *, json=None, data=None):
    """POST to a Firebase REST endpoint. Returns (payload, friendly_error)."""
    api_key, config_error = get_firebase_api_key()
    if config_error:
        return None, config_error

    try:
        # The key is sent via `params` and exceptions are not echoed to the user,
        # so the API key can never appear on the page.
        response = requests.post(url, params={"key": api_key}, json=json, data=data, timeout=20)
    except requests.exceptions.RequestException:
        return None, "Could not reach Firebase. Check your internet connection and try again."

    try:
        payload = response.json()
    except ValueError:
        payload = {}

    if response.ok:
        return payload, None

    raw_message = str(payload.get("error", {}).get("message", ""))
    code = raw_message.split(" : ")[0].strip()   # e.g. "WEAK_PASSWORD : Password should be..."

    if "API key" in raw_message or code in ("INVALID_API_KEY", "API_KEY_INVALID"):
        return None, "The Firebase API key in secrets.toml was rejected. Please check it."
    if code in FIREBASE_ERRORS:
        return None, FIREBASE_ERRORS[code]
    if code:
        return None, f"Authentication failed ({code.replace('_', ' ').lower()})."
    return None, f"Authentication failed (HTTP {response.status_code})."


def start_firebase_session(payload, fallback_email):
    st.session_state[AUTH_KEY] = {
        "provider": "firebase",
        "email": payload.get("email", fallback_email),
        "id_token": payload.get("idToken", ""),
        "refresh_token": payload.get("refreshToken", ""),
        "expires_at": time.time() + int(payload.get("expiresIn", 3600)),
    }


def refresh_firebase_session(session):
    """Refresh an expiring Firebase ID token. Returns True on success."""
    if not session.get("refresh_token"):
        return False
    payload, error = firebase_post(
        FIREBASE_REFRESH_URL,
        data={"grant_type": "refresh_token", "refresh_token": session["refresh_token"]},
    )
    if error or not payload:
        return False
    session["id_token"] = payload.get("id_token", session["id_token"])
    session["refresh_token"] = payload.get("refresh_token", session["refresh_token"])
    session["expires_at"] = time.time() + int(payload.get("expires_in", 3600))
    return True


def google_is_logged_in():
    try:
        return bool(st.user.is_logged_in)
    except AttributeError:
        return False   # Streamlit too old to provide st.user


def get_current_user():
    """Single source of truth for login status. Returns a dict or None.

    The application's Firebase session is checked first; otherwise Streamlit's
    Google OIDC session is used. Only one of them is ever treated as 'the' login.
    """
    session = st.session_state.get(AUTH_KEY)
    if session:
        if time.time() < session["expires_at"] - 60:
            return session
        if refresh_firebase_session(session):
            return session
        st.session_state.pop(AUTH_KEY, None)
        st.session_state[NOTICE_KEY] = "Your session expired. Please log in again."

    if google_is_logged_in():
        email = st.user.get("email") or st.user.get("name") or "Google user"
        return {"provider": GOOGLE_PROVIDER, "email": email}

    return None


def logout_user():
    """Clear every kind of login session this app can have."""
    had_google = google_is_logged_in()
    st.session_state.pop(AUTH_KEY, None)
    st.session_state.pop(NOTICE_KEY, None)
    if had_google:
        st.logout()   # removes the Google OIDC cookie; Streamlit reruns the script
    st.session_state.pop("page", None)

def render_firebase_login():
    st.markdown('<div class="auth-heading">Welcome back</div>'
                '<div class="auth-note">Log in with your email and password.</div>',
                unsafe_allow_html=True)
    with st.form("firebase_login_form"):
        email = st.text_input("Email", key="login_email")
        password = st.text_input("Password", type="password", key="login_password")
        submitted = st.form_submit_button("Login", use_container_width=True)

    if not submitted:
        return
    email = email.strip().lower()
    if not email or not password:
        st.error("Please enter both email and password.")
    elif not EMAIL_PATTERN.match(email):
        st.error("Please enter a valid email address.")
    else:
        payload, error = firebase_post(
            FIREBASE_SIGNIN_URL,
            json={"email": email, "password": password, "returnSecureToken": True},
        )
        if error:
            st.error(error)
        else:
            start_firebase_session(payload, email)
            st.rerun()


def render_firebase_signup():
    st.markdown('<div class="auth-heading">Create your account</div>'
                '<div class="auth-note">New to Fasal Matrix? Sign up in a few seconds.</div>',
                unsafe_allow_html=True)
    with st.form("firebase_signup_form"):
        email = st.text_input("Email", key="signup_email")
        password = st.text_input(f"Create password (min. {MIN_PASSWORD_LENGTH} characters)",
                                 type="password", key="signup_password")
        confirm = st.text_input("Confirm password", type="password", key="signup_confirm")
        submitted = st.form_submit_button("Create account", use_container_width=True)

    if not submitted:
        return
    email = email.strip().lower()
    if not email or not password or not confirm:
        st.error("Please fill in email, password and password confirmation.")
    elif not EMAIL_PATTERN.match(email):
        st.error("Please enter a valid email address.")
    elif len(password) < MIN_PASSWORD_LENGTH:
        st.error(f"Password must contain at least {MIN_PASSWORD_LENGTH} characters.")
    elif password != confirm:
        st.error("Passwords do not match.")
    else:
        payload, error = firebase_post(
            FIREBASE_SIGNUP_URL,
            json={"email": email, "password": password, "returnSecureToken": True},
        )
        if error:
            st.error(error)
        else:
            start_firebase_session(payload, email)
            st.rerun()


def check_google_config():
    """Validate Google OIDC settings in secrets.toml without exposing their values.

    Returns (provider_name_or_None, error_message_or_None).
    - If an [auth.google] section exists, st.login("google") is used and the
      client settings must live in that section.
    - Otherwise the single-provider layout is assumed: client settings live
      directly in [auth] and st.login() is called with no argument.
    """
    try:
        import authlib  # noqa: F401  (required by st.login)
    except ImportError:
        return None, "Google sign-in needs the Authlib package. Run: pip install Authlib"

    try:
        auth_cfg = st.secrets["auth"]
    except (KeyError, FileNotFoundError):
        return None, "Google sign-in is not configured: the [auth] section is missing in .streamlit/secrets.toml."

    provider = GOOGLE_PROVIDER if "google" in auth_cfg else None
    client_cfg = auth_cfg["google"] if provider else auth_cfg

    problems = []
    for key in ("redirect_uri", "cookie_secret"):
        if not str(auth_cfg.get(key, "")).strip():
            problems.append(f"[auth] {key} is missing")
    for key in ("client_id", "client_secret", "server_metadata_url"):
        value = str(client_cfg.get(key, "")).strip()
        where = "[auth.google]" if provider else "[auth]"
        if not value:
            problems.append(f"{where} {key} is missing")
        elif value.startswith("YOUR_") or value.startswith("PASTE_"):
            problems.append(f"{where} {key} is still a placeholder")
    redirect_uri = str(auth_cfg.get("redirect_uri", ""))
    if redirect_uri and not redirect_uri.endswith("/oauth2callback"):
        problems.append("[auth] redirect_uri must end with /oauth2callback")

    if problems:
        return None, "Google sign-in configuration problem: " + "; ".join(problems) + "."
    return provider, None


def start_google_login():
    provider, config_error = check_google_config()
    if config_error:
        st.error(config_error)
        return
    try:
        if provider:
            st.login(provider)
        else:
            st.login()
    except Exception as exc:
        st.error(f"Google sign-in could not start: {exc}")


def show_auth_page():
    st.markdown("""
    <div class="auth-brand">
      <div style="font-size:52px;">🌿</div>
      <p class="auth-title">Fasal Matrix</p>
      <p class="auth-sub">Smart Farming, Better Tomorrow</p>
    </div>
    """, unsafe_allow_html=True)

    _, center, _ = st.columns([1, 1.25, 1])
    with center:
        notice = st.session_state.pop(NOTICE_KEY, None)
        if notice:
            st.warning(notice)

        login_tab, signup_tab = st.tabs(["Login", "Sign Up"])
        with login_tab:
            render_firebase_login()
        with signup_tab:
            render_firebase_signup()

        st.markdown('<div class="auth-divider">— OR —</div>', unsafe_allow_html=True)
        if st.button("Continue with Google", use_container_width=True, key="google_login"):
            start_google_login()


def show_account_bar(user):
    """Signed-in email and a visible Logout button, shown at the top of the dashboard."""
    _, right = st.columns([3, 1])
    with right:
        st.markdown(f'<div class="signed-in">Signed in as <b>{user["email"]}</b></div>',
                    unsafe_allow_html=True)
        st.button("Logout", key="logout_button", on_click=logout_user,
                  use_container_width=True)


# ---------------- AUTH GATE (single) ----------------
current_user = get_current_user()
if current_user is None:
    show_auth_page()
    st.stop()


# ---------------- LOAD TRAINED MODEL ----------------
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)

    with open(FEATURES_PATH, "rb") as file:
        feature_info = pickle.load(file)

    return model, feature_info


try:
    model, feature_info = load_model()
except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()
    

# ---------------- HOME PAGE FUNCTION ----------------

def show_home_page():
    show_account_bar(current_user)
    # ---------------- CUSTOM CSS ----------------
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;500;600;700;800;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Nunito', sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #f5f8ee 0%, #edf4e5 100%);
    color: #173f30;
}

.block-container {
    max-width: 1200px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* Top account section */
.account-bar {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    margin-bottom: 25px;
}

.account-email {
    color: #284d3b;
    font-size: 14px;
    font-weight: 700;
    text-align: right;
}

/* Brand heading */
.brand {
    color: #145c3c;
    font-size: 48px;
    font-weight: 900;
    margin-bottom: 0;
}

.tagline {
    color: #657969;
    font-size: 17px;
    margin-top: -5px;
}

/* Hero card */
.hero {
    background: linear-gradient(120deg, #124b35, #28764b);
    padding: 38px;
    border-radius: 22px;
    margin: 20px 0 28px 0;
    border-bottom: 5px solid #d8b75a;
    box-shadow: 0 8px 22px rgba(18, 75, 53, 0.12);
}

.hero-label {
    color: #e2edcf;
    font-size: 17px;
    font-weight: 800;
    margin-bottom: 12px;
}

.hero h1 {
    color: #ffffff !important;
    font-size: 40px;
    font-weight: 900;
    margin: 8px 0 14px 0;
}

.hero p {
    color: #e5f1df !important;
    font-size: 17px;
    line-height: 1.8;
    margin-bottom: 10px;
}

.hero-features {
    color: #ffffff;
    font-size: 14px;
    font-weight: 700;
    margin-top: 20px;
}

/* Welcome message */
.welcome-heading {
    color: #145c3c;
    font-size: 27px;
    font-weight: 900;
    margin-top: 12px;
}

.welcome-description {
    color: #4f6655;
    font-size: 16px;
    margin-bottom: 22px;
}

/* Feature cards */
.feature-card {
    background: #ffffff;
    border: 1px solid #d9e7d4;
    border-radius: 17px;
    padding: 23px;
    min-height: 205px;
    box-shadow: 0 5px 18px rgba(26, 75, 49, 0.05);
}

.feature-icon {
    font-size: 36px;
    margin-bottom: 8px;
}

.feature-card h3 {
    color: #145c3c !important;
    font-size: 21px;
    margin: 8px 0;
}

.feature-card p {
    color: #4f6655 !important;
    font-size: 15px;
    line-height: 1.7;
}

/* Prediction information card */
.prediction-card {
    background: #e2edcf;
    padding: 25px;
    border-radius: 16px;
    border-left: 5px solid #21804e;
    margin-top: 15px;
}

.prediction-card h3 {
    color: #145c3c !important;
    margin-top: 0;
}

.prediction-card p {
    color: #284d3b !important;
    line-height: 1.8;
}

/* Streamlit buttons */
.stButton > button {
    background: #21804e !important;
    color: #ffffff !important;
    border: 2px solid #21804e !important;
    border-radius: 11px !important;
    min-height: 48px;
    font-weight: 800 !important;
}

.stButton > button:hover {
    background: #145c3c !important;
    color: #ffffff !important;
    border-color: #d8b75a !important;
}

/* Footer */
.footer {
    background: #124b35;
    color: #e7f0df;
    padding: 20px;
    text-align: center;
    border-radius: 13px;
    margin-top: 35px;
    line-height: 1.8;
}

@media (max-width: 700px) {
    .brand {
        font-size: 35px;
    }

    .hero {
        padding: 23px;
    }

    .hero h1 {
        font-size: 29px;
    }

    .welcome-heading {
        font-size: 23px;
    }
}
</style>
""", unsafe_allow_html=True)



# ---------------- BRAND ----------------
    st.markdown(
    """
    <div>
        <div class="brand">🌿 Fasal Matrix</div>
        <div class="tagline">Smart Farming, Better Tomorrow</div>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------- HERO SECTION ----------------
    hero_html = """
<div class="hero">
    <div class="hero-label">🌱 WELCOME TO FASAL MATRIX</div>
    <h1>Smart Farming, Better Tomorrow</h1>
    <p>
        Make smarter farming decisions with machine learning.
        Explore crop yield prediction and use agricultural
        information to support better farm planning.
    </p>
    <div class="hero-features">
        🌾 Better Planning | 🌦️ Weather Insights | 🌿 Smarter Farming
    </div>
</div>
"""

    st.markdown(
    textwrap.dedent(hero_html).strip(),
    unsafe_allow_html=True
)


# ---------------- WELCOME MESSAGE ----------------
    st.markdown(
    """
    <div class="welcome-heading">
        👋 Welcome to your farming workspace!
    </div>

    <div class="welcome-description">
        Your smart farming workspace is ready.
        Explore the features below to get started.
    </div>
    """,
    unsafe_allow_html=True
)

    st.divider()


# ---------------- FEATURE CARDS ----------------
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown(
        """
        <div class="feature-card">
            <div class="feature-icon">🌾</div>
            <h3>Crop Prediction</h3>
            <p>
                Estimate crop yield using farm details
                and environmental information.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    with col2:
        st.markdown(
        """
        <div class="feature-card">
            <div class="feature-icon">🌦️</div>
            <h3>Farm Conditions</h3>
            <p>
                Consider rainfall, temperature,
                soil type and weather conditions.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    with col3:
        st.markdown(
        """
        <div class="feature-card">
            <div class="feature-icon">🌱</div>
            <h3>Smart Agriculture</h3>
            <p>
                Use machine learning to support
                informed farming decisions.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ---------------- CROP PREDICTION SECTION ----------------
    st.markdown(
    """
    <div class="prediction-card">
        <h3>🚜 Crop Yield Prediction</h3>
        <p>
            Enter your farm details, including crop type, soil,
            rainfall, temperature, fertilizer and irrigation.
            Your trained machine learning model can then estimate
            the expected crop yield.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

    st.write("")

#     if st.button(
#     "🌾 Open Crop Prediction Dashboard",
#     use_container_width=True
# ):
#         st.session_state.page = "dashboard"
#         st.rerun()

    btn_col1, btn_col2 = st.columns(2, gap="medium")

    with btn_col1:
        if st.button("🌾 Open Crop Prediction Dashboard",
                     use_container_width=True, key="open_dashboard"):
            st.session_state.page = "dashboard"
            st.rerun()

    with btn_col2:
        if st.button("ℹ️ About Us",
                     use_container_width=True, key="open_about"):
            st.session_state.page = "about"
            st.rerun()


# ---------------- FOOTER ----------------
    st.markdown(
    """
    <div class="footer">
        🌿 <b>Fasal Matrix</b><br>
        Empowering Farmers with Smart Technology 🌾<br>
        <small>Smart Farming • Sustainable Future</small>
    </div>
    """,
    unsafe_allow_html=True
)


# ---------------- HEADER ----------------
def show_dashboard_page():
    show_account_bar(current_user)

    if st.button("⬅️ Back to Home", key="back_home"):
        st.session_state.page = "home"
        st.rerun()

    st.markdown("""
<div>
    <p class="brand">🌿 Fasal Matrix</p>
    <p class="tagline">Smart Farming, Better Tomorrow</p>
</div>

<div class="hero">
    <div class="hero-pill">🌱 SMART AGRICULTURE</div>
    <h1>Grow Smarter. Harvest Better.</h1>
    <p>
        Make informed farming decisions with machine learning.
        Enter your farm and environmental details to estimate
        crop yield using your trained prediction model.
    </p>
    <p>🌾 Better Planning &nbsp; | &nbsp;
       🌦️ Weather Insights &nbsp; | &nbsp;
       🌿 Smarter Farming</p>
</div>
""", unsafe_allow_html=True)


# ---------------- MAIN LAYOUT ----------------
    left, right = st.columns([1.65, 1], gap="large")

    with left:
        st.markdown(
        '<div class="section-title">🚜 Enter Your Farm Details</div>',
        unsafe_allow_html=True
    )

        st.caption(
        "Select the conditions that best describe your farm."
    )

        with st.form("crop_prediction_form"):
            st.markdown("### 🌱 Agricultural Details")

            c1, c2 = st.columns(2)

            with c1:
                region = st.selectbox(
                "🧭 Region",
                ["East", "West", "North", "South"]
            )

                crop = st.selectbox(
                "🌾 Crop",
                ["Maize", "Soybean", "Cotton",
                 "Rice", "Wheat", "Barley"]
            )

            with c2:
                soil_type = st.selectbox(
                "🪴 Soil Type",
                ["Loam", "Clay", "Sandy",
                 "Silt", "Peaty", "Chalky"]
            )

                weather = st.selectbox(
                "🌦️ Weather Condition",
                ["Rainy", "Sunny", "Cloudy"]
            )

            st.divider()
            st.markdown("### 🌤️ Environmental & Farming Details")

            c3, c4 = st.columns(2)

            with c3:
                rainfall = st.number_input(
                "💧 Rainfall (mm)",
                min_value=0.0,
                value=100.0,
                step=10.0
            )

                fertilizer = st.selectbox(
                "🌿 Fertilizer Used",
                ["Yes", "No"]
            )

            with c4:
                temperature = st.number_input(
                "🌡️ Temperature (°C)",
                value=25.0,
                step=1.0
            )

                irrigation = st.selectbox(
                "🚿 Irrigation Used",
                ["Yes", "No"]
            )

            days_to_harvest = st.number_input(
            "📅 Days to Harvest",
            min_value=1,
            value=90,
            step=1
        )

            submitted = st.form_submit_button(
            "🌾 Predict Crop Yield",
            use_container_width=True
        )


# ---------------- RIGHT PANEL ----------------
    with right:
        st.markdown("""
    <div class="result-card">
        <div style="font-size: 3rem;">🌱</div>
        <h2 style="color:#155b3b;">Your Farm, Your Future</h2>
        <p style="color:#617566;">
            Use data to support your farming decisions.
        </p>
        <hr style="border-color:#d5e5cf;">
        <h3 style="color:#276a48;">🌍 Sustainable Agriculture</h3>
        <p>
            Understand your crop conditions and explore
            data-driven ways to plan your harvest.
        </p>
        <div style="font-size:2.3rem; padding:8px;">
            🌾 🌿 🚜
        </div>
    </div>
    <div class="tip-card">
        <b>💡 Farmer's Note</b><br>
        For more reliable estimates, use realistic values
        and category labels that match your training dataset.
    </div>
    """, unsafe_allow_html=True)


# ---------------- PREDICTION ----------------
    if submitted:
        input_data = {
        "Region": region,
        "Soil_Type": soil_type,
        "Crop": crop,
        "Rainfall_mm": rainfall,
        "Temperature_Celsius": temperature,
        "Fertilizer_Used": 1 if fertilizer == "Yes" else 0,
        "Irrigation_Used": 1 if irrigation == "Yes" else 0,
        "Weather_Condition": weather,
        "Days_to_Harvest": days_to_harvest
    }

        try:
            input_df = pd.DataFrame(
            [input_data],
            columns=feature_info["features"]
        )

            prediction = model.predict(input_df)[0]

            st.divider()
            st.markdown(
            '<div class="section-title">📊 Crop Yield Estimate</div>',
            unsafe_allow_html=True
        )

            result_left, result_right = st.columns([1, 1])

            with result_left:
                st.markdown(
                f"""
                <div class="result-card">
                    <div style="font-size:2rem;">🌾</div>
                    <h3 style="color:#245b3c;">
                        Predicted Crop Yield
                    </h3>
                    <div class="result-number">
                        {prediction:,.2f}
                    </div>
                    <p style="color:#617566;">
                        In the same unit as your model's target
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            with result_right:
                st.markdown("### 🌿 Selected Farm Conditions")
                st.write(f"**Region:** {region}")
                st.write(f"**Crop:** {crop}")
                st.write(f"**Soil:** {soil_type}")
                st.write(f"**Weather:** {weather}")
                st.write(f"**Rainfall:** {rainfall} mm")
                st.write(f"**Temperature:** {temperature} °C")
                st.write(f"**Fertilizer:** {fertilizer}")
                st.write(f"**Irrigation:** {irrigation}")
                st.write(f"**Days to harvest:** {days_to_harvest}")

            st.info(
            "This is a model-based estimate, not a guaranteed harvest. "
            "Actual yield can vary with farm conditions."
        )

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ---------------- FOOTER ----------------
    st.markdown("""
<div class="footer">
    🌿 <b>Fasal Matrix</b><br>
    Empowering Farmers with Smart Technology 🌾<br>
    <small>Smart Farming • Sustainable Future</small>
</div>
""", unsafe_allow_html=True)
    
    
# ---------------- ABOUT US PAGE FUNCTION ----------------
def show_about_page():
    show_account_bar(current_user)

    nav1, nav2, _ = st.columns([1, 1, 2])
    with nav1:
        if st.button("⬅️ Back to Home", key="back_home", use_container_width=True):
            st.session_state.page = "home"
            st.rerun()
    with nav2:
        if st.button("ℹ️ About Us", key="dash_about", use_container_width=True):
            st.session_state.page = "about"
            st.rerun()

    st.markdown("""
<style>
.about-card {
    background: #ffffff;
    border: 1px solid #d9e7d4;
    border-radius: 17px;
    padding: 23px;
    min-height: 190px;
    box-shadow: 0 5px 18px rgba(26, 75, 49, 0.05);
}
.about-card h3 {
    color: #145c3c !important;
    font-size: 21px;
    margin: 8px 0;
}
.about-card p {
    color: #4f6655 !important;
    font-size: 15px;
    line-height: 1.7;
}
.about-icon {
    font-size: 36px;
}
.about-text {
    background: #e2edcf;
    padding: 25px;
    border-radius: 16px;
    border-left: 5px solid #21804e;
    margin: 18px 0;
    color: #284d3b;
    line-height: 1.8;
}
</style>

<div>
    <p class="brand">Fasal Matrix</p>
    <p class="tagline">Smart Farming, Better Tomorrow</p>
</div>

<div class="hero">
    <div class="hero-pill">ABOUT US</div>
    <h1>Technology for Every Farmer</h1>
    <p>
        Fasal Matrix helps farmers plan better by using machine learning
        to estimate crop yield from farm and weather conditions.
    </p>
</div>

<div class="about-text">
    <h3 style="color:#145c3c; margin-top:0;">🎯 Our Mission</h3>
    Our mission is to make smart farming simple and accessible.
    By combining agricultural data with machine learning, we help
    farmers take informed decisions about their crops and plan
    their harvest with more confidence.
</div>
""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        st.markdown("""
        <div class="about-card">
            <div class="about-icon">🤖</div>
            <h3>What We Do</h3>
            <p>We predict crop yield using region, crop, soil, rainfall,
            temperature, fertilizer and irrigation details.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="about-card">
            <div class="about-icon">🌱</div>
            <h3>Our Vision</h3>
            <p>A future where every farmer can use data-driven insights
            for sustainable and profitable farming.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="about-card">
            <div class="about-icon">⚙️</div>
            <h3>Technology</h3>
            <p>Built with Python, Streamlit, scikit-learn and Firebase
            authentication for secure login.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
<div class="about-text">
    <h3 style="color:#145c3c; margin-top:0;">📬 Contact</h3>
    Email: fasalmatrix@gmail.com<br>
    Team: Fasal-Matrix
</div>

<div class="footer">
    🌿 <b>Fasal Matrix</b><br>
    Empowering Farmers with Smart Technology 🌾<br>
    <small>Smart Farming • Sustainable Future</small>
</div>
""", unsafe_allow_html=True)    

# ---------------- PAGE ROUTER ----------------
if "page" not in st.session_state:
    st.session_state.page = "home"

if st.session_state.page == "home":
    show_home_page()
elif st.session_state.page == "about":
    show_about_page()
else:
    show_dashboard_page()