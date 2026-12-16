import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.optimize import linear_sum_assignment

try:
    import gspread
    from google.oauth2.service_account import Credentials
    GSHEETS_AVAILABLE = True
except ImportError:
    GSHEETS_AVAILABLE = False

st.set_page_config(layout="wide", page_title="Tank Mania Keeper Dashboard", page_icon="🏉")

# ==========================================
# STORAGE CONSTANTS
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_FILE = os.path.join(BASE_DIR, "tankmania_projections.csv")
DRAFT_FILE = os.path.join(BASE_DIR, "tankmania_draft_ledger.csv")
SETTINGS_FILE = os.path.join(BASE_DIR, "tankmania_settings.json")

WS_PROJECTIONS = "projections"
WS_DRAFT = "draft_ledger"
WS_SETTINGS = "settings"

GSHEET_SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]

PICK_COLS = ["Y1_R1", "Y1_R2", "Y1_R3", "Y2_R1", "Y2_R2", "Y2_R3", "Y3_R1", "Y3_R2", "Y3_R3"]
PICK_LABELS = {
    "Y1_R1": "Y1 Rd 1", "Y1_R2": "Y1 Rd 2", "Y1_R3": "Y1 Rd 3",
    "Y2_R1": "Y2 Rd 1", "Y2_R2": "Y2 Rd 2", "Y2_R3": "Y2 Rd 3",
    "Y3_R1": "Y3 Rd 1", "Y3_R2": "Y3 Rd 2", "Y3_R3": "Y3 Rd 3",
}

VALUATION_PROFILES = {
    "Balanced Dynasty": {"w": [0.32, 0.28, 0.22, 0.18], "long_scale": 1.0, "pick_disc": 0.85},
    "Win-Now Contender": {"w": [0.50, 0.28, 0.14, 0.08], "long_scale": 0.4, "pick_disc": 0.72},
    "Long-Term Rebuild": {"w": [0.15, 0.23, 0.29, 0.33], "long_scale": 1.5, "pick_disc": 0.92},
}

DEFAULT_MULTIPLIERS = {
    "m_dev": 1.15,
    "m_break": 1.10,
    "m_prime": 1.05,
    "m_peak": 1.00,
    "m_early_dec": 0.92,
    "m_vet_dec": 0.85,
    "m_cliff": 0.75,
    "r1_proj": 72,
    "r2_proj": 55,
    "r3_proj": 45,
    "val_profile": "Balanced Dynasty",
}

# ==========================================
# CUSTOM CSS (DESKTOP + MOBILE POLISH)
# ==========================================
st.markdown("""
<style>
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }
    div[data-testid="metric-container"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
        border: 1px solid #E2E8F0;
        border-top: 3px solid #2563EB;
        padding: 13px 16px;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        overflow-x: auto;
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px;
        white-space: nowrap;
        background-color: transparent;
        border-radius: 8px 8px 0 0;
        padding: 8px 14px;
        font-weight: 600;
        color: #64748B;
    }
    .stTabs [aria-selected="true"] {
        color: #0F172A !important;
    }
    /* Custom Pitch Card Styling */
    .tm-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 12px 14px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 8px;
    }
    .tm-card-hdr {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 8px;
        margin-bottom: 8px;
        border-bottom: 1px solid #F1F5F9;
    }
    .tm-card-title {
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .tm-card-count {
        font-size: 0.72rem;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 999px;
    }
    .tm-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 5px 0;
        border-bottom: 1px dashed #F1F5F9;
        font-size: 0.86rem;
        color: #1E293B;
    }
    .tm-row:last-of-type {
        border-bottom: none;
    }
    .tm-name {
        font-weight: 500;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        padding-right: 8px;
    }
    .tm-dpp {
        font-size: 0.66rem;
        font-weight: 700;
        color: #475569;
        background: #F1F5F9;
        padding: 1px 5px;
        border-radius: 4px;
        margin-left: 4px;
        vertical-align: middle;
    }
    .tm-score {
        font-variant-numeric: tabular-nums;
        font-weight: 700;
        font-size: 0.82rem;
        padding: 2px 7px;
        border-radius: 6px;
        background: #F8FAFC;
        color: #0F172A;
        border: 1px solid #E2E8F0;
        flex-shrink: 0;
    }
    .tm-score-elite {
        background: #EFF6FF;
        color: #1D4ED8;
        border-color: #BFDBFE;
    }
    .tm-card-ftr {
        display: flex;
        justify-content: space-between;
        margin-top: 8px;
        padding-top: 7px;
        border-top: 1px solid #F1F5F9;
        font-size: 0.75rem;
        color: #64748B;
        font-weight: 600;
    }
    .tm-bench-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        align-items: center;
        margin: 4px 0 12px 0;
    }
    .tm-bench-lbl {
        font-size: 0.75rem;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-right: 4px;
    }
    .tm-bench-chip {
        font-size: 0.78rem;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 999px;
        padding: 3px 10px;
        color: #334155;
        font-weight: 500;
    }
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1.25rem;
            padding-left: 0.75rem;
            padding-right: 0.75rem;
        }
        div[data-testid="metric-container"] {
            padding: 10px 12px;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.3rem !important;
        }
        h1 { font-size: 1.55rem !important; }
        h3 { font-size: 1.12rem !important; }
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# OPTIONAL PASSWORD GATE (FOR CLOUD PRIVACY)
# ==========================================
def get_secret_safe(key: str, default=None):
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return default

APP_PASSWORD = str(get_secret_safe("app_password", "") or "").strip()
if APP_PASSWORD:
    if not st.session_state.get("_auth_ok", False):
        st.title("🔒 Tank Mania Keeper Dashboard")
        st.caption("Private league dashboard — enter your passcode to continue.")
        pw_in = st.text_input("Passcode", type="password", key="_pw_input")
        if st.button("Unlock Dashboard", type="primary"):
            if pw_in == APP_PASSWORD:
                st.session_state["_auth_ok"] = True
                st.rerun()
            else:
                st.error("Incorrect passcode.")
        st.stop()

# ==========================================
# GOOGLE SHEETS CONNECTION & HELPERS
# ==========================================
def has_gsheet_secrets() -> bool:
    sa = get_secret_safe("gcp_service_account")
    url = get_secret_safe("gsheet_url")
    return bool(GSHEETS_AVAILABLE and sa is not None and url)

@st.cache_resource(ttl=300)
def connect_gsheet():
    """Returns (spreadsheet_obj, error_msg, service_account_email, sheet_url)."""
    if not has_gsheet_secrets():
        return None, None, None, None
    try:
        creds_dict = dict(st.secrets["gcp_service_account"])
        if "private_key" in creds_dict and isinstance(creds_dict["private_key"], str):
            creds_dict["private_key"] = creds_dict["private_key"].replace("\\n", "\n")
        client_email = creds_dict.get("client_email", "")
        sheet_ref = str(st.secrets["gsheet_url"]).strip()

        creds = Credentials.from_service_account_info(creds_dict, scopes=GSHEET_SCOPES)
        client = gspread.authorize(creds)
        if sheet_ref.startswith("http"):
            sh = client.open_by_url(sheet_ref)
            sheet_url = sheet_ref
        else:
            sh = client.open_by_key(sheet_ref)
            sheet_url = f"https://docs.google.com/spreadsheets/d/{sheet_ref}/edit"
        return sh, None, client_email, sheet_url
    except Exception as e:
        sa_email = ""
        try:
            sa_email = dict(st.secrets["gcp_service_account"]).get("client_email", "")
        except Exception:
            pass
        return None, str(e), sa_email, None

def _to_sheet_scalar(val):
    """Convert pandas/numpy values into JSON-safe Python primitives for gspread."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    try:
        if pd.isna(val):
            return ""
    except Exception:
        pass
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return float(val)
    return str(val)

def _parse_bool(val) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    return str(val).strip().lower() in ("true", "1", "yes")

def _get_or_create_ws(sh, title: str, min_rows: int = 100, min_cols: int = 15):
    try:
        ws = sh.worksheet(title)
    except Exception:
        ws = sh.add_worksheet(title=title, rows=max(min_rows, 100), cols=max(min_cols, 15))
    return ws

def _write_df_to_ws(sh, title: str, df: pd.DataFrame):
    headers = [str(c) for c in df.columns]
    rows = [headers] + [[_to_sheet_scalar(v) for v in row] for row in df.itertuples(index=False, name=None)]
    ws = _get_or_create_ws(sh, title, min_rows=len(rows) + 50, min_cols=len(headers) + 4)
    if ws.row_count < len(rows) or ws.col_count < len(headers):
        ws.resize(rows=max(ws.row_count, len(rows) + 50), cols=max(ws.col_count, len(headers) + 4))
    ws.clear()
    ws.update(range_name="A1", values=rows, value_input_option="USER_ENTERED")

def _read_df_from_ws(sh, title: str) -> pd.DataFrame:
    try:
        ws = sh.worksheet(title)
    except Exception:
        return pd.DataFrame()
    raw_rows = ws.get_all_values()
    if not raw_rows or len(raw_rows) < 2:
        return pd.DataFrame()
    headers = [h.strip() for h in raw_rows[0]]
    n_cols = len(headers)
    body = []
    for r in raw_rows[1:]:
        if not any(str(x).strip() for x in r):
            continue
        padded = list(r[:n_cols]) + [""] * max(0, n_cols - len(r))
        body.append(padded)
    if not body:
        return pd.DataFrame()
    return pd.DataFrame(body, columns=headers)

def coerce_projections_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    if "player_id" not in df.columns:
        df = make_player_ids(df)
    if "team" not in df.columns:
        df["team"] = ""
    df["team"] = df["team"].fillna("").astype(str).str.strip().str.upper()
    df["name"] = df["name"].astype(str).str.strip()
    df["owner"] = df["owner"].fillna("Free Agent").astype(str).str.strip()
    df["position"] = df["position"].fillna("MID").astype(str).str.strip()
    df["age"] = pd.to_numeric(df["age"], errors="coerce").fillna(22).astype(int)
    for col in ["projAvg", "Proj_Y1", "Proj_Y2", "Proj_Y3", "Proj_Y4"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).round(1)
        else:
            df[col] = 0.0
    if "Custom_Lock" in df.columns:
        df["Custom_Lock"] = df["Custom_Lock"].apply(_parse_bool)
    else:
        df["Custom_Lock"] = False
    return df

def coerce_draft_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["Team"] = df["Team"].astype(str).str.strip()
    for c in PICK_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
        else:
            df[c] = 1
    return df[["Team"] + PICK_COLS]

GSHEET_OBJ, GSHEET_ERR, GSHEET_EMAIL, GSHEET_URL = connect_gsheet()
USE_GSHEETS = GSHEET_OBJ is not None
STORAGE_LABEL = "Private Google Sheet" if USE_GSHEETS else "Local PC Files"

# ==========================================
# PERSISTENCE HELPERS (CLOUD SHEET OR LOCAL)
# ==========================================
def save_projections(df: pd.DataFrame):
    if USE_GSHEETS:
        try:
            _write_df_to_ws(GSHEET_OBJ, WS_PROJECTIONS, df)
        except Exception as e:
            st.error(f"Google Sheets save failed (projections): {e}")
    else:
        df.to_csv(PROJ_FILE, index=False)

def save_draft_ledger(df: pd.DataFrame):
    if USE_GSHEETS:
        try:
            _write_df_to_ws(GSHEET_OBJ, WS_DRAFT, df)
        except Exception as e:
            st.error(f"Google Sheets save failed (draft_ledger): {e}")
    else:
        df.to_csv(DRAFT_FILE, index=False)

def save_settings(settings_dict: dict):
    if USE_GSHEETS:
        try:
            rows_df = pd.DataFrame([
                {"key": str(k), "value": json.dumps(v)}
                for k, v in settings_dict.items()
            ])
            _write_df_to_ws(GSHEET_OBJ, WS_SETTINGS, rows_df)
        except Exception as e:
            st.error(f"Google Sheets save failed (settings): {e}")
    else:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(settings_dict, f, indent=2)

def load_settings() -> dict:
    out = dict(DEFAULT_MULTIPLIERS)
    out["manual_starter_overrides"] = {}
    if USE_GSHEETS:
        try:
            s_df = _read_df_from_ws(GSHEET_OBJ, WS_SETTINGS)
            if not s_df.empty and "key" in s_df.columns and "value" in s_df.columns:
                for _, r in s_df.iterrows():
                    k = str(r["key"]).strip()
                    raw_v = str(r["value"])
                    try:
                        out[k] = json.loads(raw_v)
                    except Exception:
                        out[k] = raw_v
        except Exception:
            pass
    elif os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                out.update(json.load(f))
        except Exception:
            pass
    if "manual_starter_overrides" not in out or not isinstance(out["manual_starter_overrides"], dict):
        out["manual_starter_overrides"] = {}
    return out

def load_projections() -> pd.DataFrame:
    if USE_GSHEETS:
        return coerce_projections_df(_read_df_from_ws(GSHEET_OBJ, WS_PROJECTIONS))
    if os.path.exists(PROJ_FILE):
        return coerce_projections_df(pd.read_csv(PROJ_FILE))
    return pd.DataFrame()

def load_draft_ledger() -> pd.DataFrame:
    if USE_GSHEETS:
        return coerce_draft_df(_read_df_from_ws(GSHEET_OBJ, WS_DRAFT))
    if os.path.exists(DRAFT_FILE):
        return coerce_draft_df(pd.read_csv(DRAFT_FILE))
    return pd.DataFrame()

def make_player_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Create stable unique player_id, disambiguating duplicate names (e.g. two Max Kings) via AFL club."""
    df = df.copy()
    df["name"] = df["name"].astype(str).str.strip()
    if "team" not in df.columns:
        df["team"] = ""
    df["team"] = df["team"].fillna("").astype(str).str.strip().str.upper()
    name_counts = df["name"].value_counts()
    ids = []
    for _, row in df.iterrows():
        n = row["name"]
        if name_counts[n] > 1:
            ids.append(f"{n} ({row['team']})")
        else:
            ids.append(n)
    df["player_id"] = ids
    return df

def build_default_draft_ledger(teams) -> pd.DataFrame:
    rows = []
    for t in sorted([x for x in teams if x != "Free Agent"]):
        r1_y1 = 2 if t in ["PittsBURGE Steelers", "The Dancing Muffins", "Scorched Gladiators", "Lobster King"] else 1
        rows.append({
            "Team": t,
            "Y1_R1": r1_y1, "Y1_R2": 1, "Y1_R3": 1,
            "Y2_R1": 1, "Y2_R2": 1, "Y2_R3": 1,
            "Y3_R1": 1, "Y3_R2": 1, "Y3_R3": 1,
        })
    return pd.DataFrame(rows)

def is_backup_csv(df: pd.DataFrame) -> bool:
    req = {"player_id", "name", "owner", "Proj_Y1", "Proj_Y2", "Proj_Y3", "Proj_Y4"}
    return req.issubset(set(df.columns))

def is_draft_backup_csv(df: pd.DataFrame) -> bool:
    req = {"Team"} | set(PICK_COLS)
    return req.issubset(set(df.columns))

def init_projections_from_csv(raw_df: pd.DataFrame, mult_fn) -> pd.DataFrame:
    if is_backup_csv(raw_df):
        return coerce_projections_df(raw_df)

    df = make_player_ids(raw_df)
    df["owner"] = df["owner"].fillna("Free Agent").astype(str).str.strip()
    df["position"] = df["position"].fillna("MID").astype(str).str.strip()
    df["age"] = pd.to_numeric(df["age"], errors="coerce").fillna(22).astype(int)
    df["projAvg"] = pd.to_numeric(df["projAvg"], errors="coerce").fillna(0.0)

    p1, p2, p3, p4 = [], [], [], []
    for _, row in df.iterrows():
        base = float(row["projAvg"])
        age = int(row["age"])
        y1 = round(base * mult_fn(age + 1), 1)
        y2 = round(y1 * mult_fn(age + 2), 1)
        y3 = round(y2 * mult_fn(age + 3), 1)
        y4 = round(y3 * mult_fn(age + 4), 1)
        p1.append(y1); p2.append(y2); p3.append(y3); p4.append(y4)

    keep_cols = ["player_id", "name", "team", "position", "owner", "age", "projAvg"]
    out = df[keep_cols].copy()
    out["Proj_Y1"] = p1
    out["Proj_Y2"] = p2
    out["Proj_Y3"] = p3
    out["Proj_Y4"] = p4
    out["Custom_Lock"] = False
    return out

def _norm_pos(pos_val) -> str:
    if pos_val is None or (isinstance(pos_val, float) and np.isnan(pos_val)):
        return ""
    parts = [p.strip().upper() for p in str(pos_val).split("/") if p.strip()]
    return "/".join(parts)

def sync_roster_with_saved(saved_df: pd.DataFrame, incoming_raw_df: pd.DataFrame, mult_fn, update_positions: bool = True):
    """
    Preserves ALL saved projections (Proj_Y1..Y4) for existing players.
    Updates team list ('owner'), AFL club/age metadata, and optionally positions/DPPs.
    Brand-new players (e.g. newly drafted rookies) get auto-projected from sliders.
    """
    incoming_df = make_player_ids(incoming_raw_df)
    incoming_df["owner"] = incoming_df["owner"].fillna("Free Agent").astype(str).str.strip()
    has_pos_col = "position" in incoming_df.columns
    if has_pos_col:
        incoming_df["position"] = incoming_df["position"].fillna("").astype(str).apply(_norm_pos)
    else:
        incoming_df["position"] = ""
    incoming_df["age"] = pd.to_numeric(incoming_df["age"], errors="coerce").fillna(18).astype(int)
    incoming_df["projAvg"] = pd.to_numeric(incoming_df["projAvg"], errors="coerce").fillna(0.0)

    saved_by_id = saved_df.set_index("player_id").to_dict("index")
    plain_counts = saved_df["name"].astype(str).str.strip().value_counts()
    unique_saved_by_name = {
        str(row["name"]).strip(): row["player_id"]
        for _, row in saved_df.iterrows()
        if plain_counts[str(row["name"]).strip()] == 1
    }

    trades, fa_signings, delistings, position_changes, new_players, removed_players = [], [], [], [], [], []
    matched_saved_ids = set()
    synced_rows = []
    moved_player_ids = set()
    pos_changed_map = {}

    for _, inc_row in incoming_df.iterrows():
        pid = inc_row["player_id"]
        pname = str(inc_row["name"]).strip()
        pteam = str(inc_row["team"]).strip().upper()
        new_owner = str(inc_row["owner"]).strip()
        new_pos = str(inc_row["position"]).strip()

        match_id = None
        if pid in saved_by_id:
            match_id = pid
        elif f"{pname} ({pteam})" in saved_by_id:
            match_id = f"{pname} ({pteam})"
        elif pname in unique_saved_by_name:
            match_id = unique_saved_by_name[pname]

        if match_id is not None:
            matched_saved_ids.add(match_id)
            old = saved_by_id[match_id]
            old_owner = str(old["owner"]).strip()
            old_pos = _norm_pos(old.get("position", ""))

            if old_owner != new_owner:
                moved_player_ids.add(pid)
                moved_player_ids.add(match_id)
                if old_owner == "Free Agent":
                    fa_signings.append(f"{pid}: Free Agent ➔ {new_owner}")
                elif new_owner == "Free Agent":
                    delistings.append(f"{pid}: {old_owner} ➔ Free Agent")
                else:
                    trades.append(f"{pid}: {old_owner} ➔ {new_owner}")

            merged = dict(old)
            merged["player_id"] = pid
            merged["name"] = pname
            merged["owner"] = new_owner
            merged["team"] = pteam
            merged["age"] = int(inc_row["age"])
            merged["projAvg"] = float(inc_row["projAvg"])

            if update_positions and has_pos_col and new_pos and new_pos != old_pos:
                merged["position"] = new_pos
                pos_changed_map[pid] = new_pos
                pos_changed_map[match_id] = new_pos
                owner_tag = f" ({new_owner})" if new_owner != "Free Agent" else " (FA)"
                position_changes.append(f"{pid}{owner_tag}: {old_pos or 'N/A'} ➔ {new_pos}")

            synced_rows.append(merged)
        else:
            base = float(inc_row["projAvg"])
            age = int(inc_row["age"])
            y1 = round(base * mult_fn(age + 1), 1)
            y2 = round(y1 * mult_fn(age + 2), 1)
            y3 = round(y2 * mult_fn(age + 3), 1)
            y4 = round(y3 * mult_fn(age + 4), 1)

            synced_rows.append({
                "player_id": pid,
                "name": pname,
                "team": pteam,
                "position": new_pos if new_pos else "MID",
                "owner": new_owner,
                "age": age,
                "projAvg": base,
                "Proj_Y1": y1,
                "Proj_Y2": y2,
                "Proj_Y3": y3,
                "Proj_Y4": y4,
                "Custom_Lock": False,
            })
            new_players.append(f"{pid} ({new_owner}) — Y1 Proj: {y1}")

    for old_id, old in saved_by_id.items():
        if old_id not in matched_saved_ids:
            if str(old["owner"]).strip() != "Free Agent":
                removed_players.append(f"{old_id} (was on {old['owner']})")

    synced_df = pd.DataFrame(synced_rows)
    changelog = {
        "trades": trades,
        "fa_signings": fa_signings,
        "delistings": delistings,
        "position_changes": position_changes,
        "new_players": new_players,
        "removed_players": removed_players,
        "moved_ids": moved_player_ids,
        "pos_changed_map": pos_changed_map,
    }
    return synced_df, changelog

def build_virtual_rookies(ledger_df: pd.DataFrame, r_base: dict, mult_fn) -> pd.DataFrame:
    virtual_rookies = []
    for _, row in ledger_df.iterrows():
        team_name = row["Team"]
        for rnd in ["R1", "R2", "R3"]:
            b = float(r_base[rnd])
            for c in range(int(row[f"Y1_{rnd}"])):
                y1 = round(b, 1)
                y2 = round(y1 * mult_fn(19), 1)
                y3 = round(y2 * mult_fn(20), 1)
                y4 = round(y3 * mult_fn(21), 1)
                virtual_rookies.append({
                    "player_id": f"D1_{rnd}_{c+1}_{team_name}", "name": f"D1_{rnd} Pick #{c+1}", "team": "DRAFT",
                    "owner": team_name, "position": "MID", "age": 18, "projAvg": b,
                    "Proj_Y1": y1, "Proj_Y2": y2, "Proj_Y3": y3, "Proj_Y4": y4, "Custom_Lock": False, "Is_Pick": True
                })
            for c in range(int(row[f"Y2_{rnd}"])):
                y2 = round(b, 1)
                y3 = round(y2 * mult_fn(19), 1)
                y4 = round(y3 * mult_fn(20), 1)
                virtual_rookies.append({
                    "player_id": f"D2_{rnd}_{c+1}_{team_name}", "name": f"D2_{rnd} Pick #{c+1}", "team": "DRAFT",
                    "owner": team_name, "position": "MID", "age": 17, "projAvg": b,
                    "Proj_Y1": 0.0, "Proj_Y2": y2, "Proj_Y3": y3, "Proj_Y4": y4, "Custom_Lock": False, "Is_Pick": True
                })
            for c in range(int(row[f"Y3_{rnd}"])):
                y3 = round(b, 1)
                y4 = round(y3 * mult_fn(19), 1)
                virtual_rookies.append({
                    "player_id": f"D3_{rnd}_{c+1}_{team_name}", "name": f"D3_{rnd} Pick #{c+1}", "team": "DRAFT",
                    "owner": team_name, "position": "MID", "age": 16, "projAvg": b,
                    "Proj_Y1": 0.0, "Proj_Y2": 0.0, "Proj_Y3": y3, "Proj_Y4": y4, "Custom_Lock": False, "Is_Pick": True
                })
    return pd.DataFrame(virtual_rookies) if virtual_rookies else pd.DataFrame()

# ==========================================
# STATE INITIALIZATION (AUTO-LOAD)
# ==========================================
if "settings" not in st.session_state:
    st.session_state["settings"] = load_settings()

if "master_df" not in st.session_state:
    st.session_state["master_df"] = load_projections()

if "draft_ledger" not in st.session_state:
    loaded_draft = load_draft_ledger()
    if not loaded_draft.empty:
        st.session_state["draft_ledger"] = loaded_draft
    elif not st.session_state["master_df"].empty:
        st.session_state["draft_ledger"] = build_default_draft_ledger(st.session_state["master_df"]["owner"].unique())
        save_draft_ledger(st.session_state["draft_ledger"])
    else:
        st.session_state["draft_ledger"] = pd.DataFrame()

if "last_sync_log" not in st.session_state:
    st.session_state["last_sync_log"] = None

if "_ed_ver" not in st.session_state:
    st.session_state["_ed_ver"] = 0

# ==========================================
# INTERACTIVE PLOTLY VISUALIZATION ENGINE
# ==========================================
FONT_STACK = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

PLOTLY_CONFIG = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "scrollZoom": False,
    "responsive": True,
    "modeBarButtonsToRemove": [
        "select2d", "lasso2d", "zoomIn2d", "zoomOut2d", "autoScale2d", "pan2d"
    ],
    "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "tankmania_chart"},
}

PLOTLY_STATIC_CONFIG = {
    "displayModeBar": False,
    "displaylogo": False,
    "scrollZoom": False,
    "responsive": True,
}

CURATED_PALETTE = [
    "#2563EB",  # Royal Blue
    "#059669",  # Emerald
    "#D97706",  # Amber
    "#DC2626",  # Rose Red
    "#7C3AED",  # Violet
    "#0891B2",  # Cyan
    "#DB2777",  # Pink
    "#4F46E5",  # Indigo
]

QUADRANT_STYLES = {
    "Youth Powerhouses": {"color": "#059669", "fill": "rgba(16, 185, 129, 0.055)", "text": "rgba(5, 150, 105, 0.85)"},
    "Win-Now Veterans":  {"color": "#D97706", "fill": "rgba(245, 158, 11, 0.055)", "text": "rgba(217, 119, 6, 0.85)"},
    "Rebuilding Squads": {"color": "#6366F1", "fill": "rgba(99, 102, 241, 0.055)", "text": "rgba(79, 70, 229, 0.85)"},
    "Aging Concerns":    {"color": "#DC2626", "fill": "rgba(239, 68, 68, 0.055)",  "text": "rgba(220, 38, 38, 0.85)"},
}

def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"

def _apply_base_layout(fig: go.Figure, title: str, subtitle: str = "", height: int = 470,
                       x_title: str = "", y_title: str = "", margin: dict = None) -> go.Figure:
    title_html = f"<b>{title}</b>"
    if subtitle:
        title_html += f"<br><span style='font-size:12px; color:#64748B; font-weight:400;'>{subtitle}</span>"

    default_margin = dict(l=56, r=28, t=72 if subtitle else 54, b=52)
    if margin:
        default_margin.update(margin)

    fig.update_layout(
        title=dict(text=title_html, x=0.01, xanchor="left", y=0.97, font=dict(size=17, color="#0F172A", family=FONT_STACK)),
        font=dict(family=FONT_STACK, size=12, color="#334155"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=default_margin,
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#334155",
            font=dict(family=FONT_STACK, size=12, color="#F8FAFC"),
            align="left",
        ),
        xaxis=dict(
            title=dict(text=x_title, font=dict(size=12, color="#475569")),
            showgrid=True,
            gridcolor="#F1F5F9",
            gridwidth=1,
            zeroline=False,
            linecolor="#E2E8F0",
            linewidth=1,
            tickfont=dict(size=11, color="#64748B"),
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(size=12, color="#475569")),
            showgrid=True,
            gridcolor="#F1F5F9",
            gridwidth=1,
            zeroline=False,
            linecolor="#E2E8F0",
            linewidth=1,
            tickfont=dict(size=11, color="#64748B"),
        ),
    )
    return fig

def _smart_label_positions(xs, ys):
    """Assigns non-overlapping Plotly textposition values for clustered scatter points."""
    n = len(xs)
    if n == 0:
        return []
    xs_arr = np.array(xs, dtype=float)
    ys_arr = np.array(ys, dtype=float)
    xr = max(xs_arr.max() - xs_arr.min(), 1e-6)
    yr = max(ys_arr.max() - ys_arr.min(), 1e-6)
    xn = (xs_arr - xs_arr.min()) / xr
    yn = (ys_arr - ys_arr.min()) / yr

    candidates = [
        ("top center",    (0.0,  0.09)),
        ("bottom center", (0.0, -0.09)),
        ("middle right",  (0.11, 0.0)),
        ("middle left",  (-0.11, 0.0)),
        ("top right",     (0.09, 0.07)),
        ("top left",     (-0.09, 0.07)),
        ("bottom right",  (0.09,-0.07)),
        ("bottom left",  (-0.09,-0.07)),
    ]

    placed_labels = []
    positions = []
    for i in range(n):
        best_pos = "top center"
        best_score = -1e9
        for pos_name, (dx, dy) in candidates:
            lx, ly = xn[i] + dx, yn[i] + dy
            # Keep labels inside plot bounds
            edge_pen = 0.0
            if lx < 0.04 or lx > 0.96:
                edge_pen -= 0.6
            if ly < 0.05 or ly > 0.96:
                edge_pen -= 0.6
            # Distance to all other dots
            d_pts = min(
                (np.hypot(lx - xn[j], ly - yn[j]) for j in range(n) if j != i),
                default=1.0,
            )
            # Distance to previously placed labels
            d_lbl = min(
                (np.hypot((lx - px) * 0.85, (ly - py) * 1.35) for px, py in placed_labels),
                default=1.0,
            )
            # Slight natural preference for top/bottom center when clearance is equal
            pref = 0.02 if pos_name == "top center" else (0.01 if pos_name == "bottom center" else 0.0)
            score = min(d_pts, d_lbl) + edge_pen + pref
            if score > best_score:
                best_score = score
                best_pos = pos_name
                best_xy = (lx, ly)
        placed_labels.append(best_xy)
        positions.append(best_pos)
    return positions

def _add_quadrant_backdrop(fig: go.Figure, x_min: float, x_max: float, y_min: float, y_max: float,
                           x_mean: float, y_mean: float):
    """Adds soft pastel quadrant shading, mean crosshairs, and corner watermark badges."""
    quads = [
        (x_min, x_mean, y_mean, y_max, "Youth Powerhouses"),
        (x_mean, x_max, y_mean, y_max, "Win-Now Veterans"),
        (x_min, x_mean, y_min, y_mean, "Rebuilding Squads"),
        (x_mean, x_max, y_min, y_mean, "Aging Concerns"),
    ]
    for x0, x1, y0, y1, qname in quads:
        fig.add_shape(
            type="rect", x0=x0, x1=x1, y0=y0, y1=y1,
            fillcolor=QUADRANT_STYLES[qname]["fill"],
            line=dict(width=0),
            layer="below",
        )

    # Mean crosshairs
    fig.add_vline(x=x_mean, line=dict(color="#94A3B8", width=1.2, dash="dot"), layer="below")
    fig.add_hline(y=y_mean, line=dict(color="#94A3B8", width=1.2, dash="dot"), layer="below")

    # Subtle mean reference labels
    fig.add_annotation(
        x=x_mean, y=1.0, yref="paper", yshift=-6, xshift=4,
        text=f"Avg {x_mean:.1f} yrs", showarrow=False, xanchor="left", yanchor="top",
        font=dict(size=10, color="#64748B"), bgcolor="rgba(255,255,255,0.8)",
    )
    fig.add_annotation(
        x=1.0, xref="paper", y=y_mean, xshift=-4, yshift=6,
        text=f"Avg {y_mean:,.0f} pts", showarrow=False, xanchor="right", yanchor="bottom",
        font=dict(size=10, color="#64748B"), bgcolor="rgba(255,255,255,0.8)",
    )

    # Corner quadrant labels (paper coordinates never collide with axes)
    corners = [
        (0.015, 0.975, "left",  "top",    "Youth Powerhouses"),
        (0.985, 0.975, "right", "top",    "Win-Now Veterans"),
        (0.015, 0.025, "left",  "bottom", "Rebuilding Squads"),
        (0.985, 0.025, "right", "bottom", "Aging Concerns"),
    ]
    for px, py, xa, ya, qname in corners:
        fig.add_annotation(
            x=px, y=py, xref="paper", yref="paper",
            xanchor=xa, yanchor=ya, showarrow=False,
            text=f"<b>{qname.upper()}</b>",
            font=dict(size=10, color=QUADRANT_STYLES[qname]["text"], family=FONT_STACK),
        )

def build_contention_matrix_fig(res_df: pd.DataFrame, year_idx: int, focus_team: str = "PittsBURGE Steelers") -> go.Figure:
    age_col = f"Y{year_idx}_Age"
    score_col = f"Y{year_idx}_Score"
    rank_col = f"Y{year_idx}_Rank"

    x_vals = res_df[age_col].astype(float)
    y_vals = res_df[score_col].astype(float)
    x_mean, y_mean = float(x_vals.mean()), float(y_vals.mean())

    x_span = max(float(x_vals.max() - x_vals.min()), 1.5)
    y_span = max(float(y_vals.max() - y_vals.min()), 100.0)
    x_min, x_max = float(x_vals.min()) - x_span * 0.14, float(x_vals.max()) + x_span * 0.16
    y_min, y_max = float(y_vals.min()) - y_span * 0.16, float(y_vals.max()) + y_span * 0.16

    fig = go.Figure()
    _add_quadrant_backdrop(fig, x_min, x_max, y_min, y_max, x_mean, y_mean)

    df_plot = res_df.copy().reset_index(drop=True)
    quads = []
    colors = []
    for _, r in df_plot.iterrows():
        ax_v, ay_v = float(r[age_col]), float(r[score_col])
        if ax_v <= x_mean and ay_v >= y_mean:
            q = "Youth Powerhouses"
        elif ax_v > x_mean and ay_v >= y_mean:
            q = "Win-Now Veterans"
        elif ax_v <= x_mean and ay_v < y_mean:
            q = "Rebuilding Squads"
        else:
            q = "Aging Concerns"
        quads.append(q)
        colors.append(QUADRANT_STYLES[q]["color"])

    df_plot["Quadrant"] = quads
    df_plot["Color"] = colors
    text_pos_all = _smart_label_positions(df_plot[age_col].tolist(), df_plot[score_col].tolist())
    df_plot["TextPos"] = text_pos_all

    # Non-focus clubs
    others = df_plot[df_plot["Team"] != focus_team]
    if not others.empty:
        fig.add_trace(go.Scatter(
            x=others[age_col],
            y=others[score_col],
            mode="markers+text",
            text=others["Team"],
            textposition=others["TextPos"].tolist(),
            textfont=dict(size=10.5, color="#334155", family=FONT_STACK),
            marker=dict(
                size=14,
                color=others["Color"].tolist(),
                line=dict(width=2, color="#FFFFFF"),
                opacity=0.92,
            ),
            customdata=np.stack([
                others["Team"], others["Quadrant"], others[rank_col],
                others["Total_TV"], others[score_col] - y_mean
            ], axis=-1),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "<span style='color:#94A3B8;'>%{customdata[1]}</span><br><br>"
                "Best 18 Score: <b>%{y:,.1f} pts</b> (%{customdata[4]:+.1f} vs avg)<br>"
                "Projected Rank: <b>#%{customdata[2]}</b><br>"
                "Core Age: <b>%{x:.1f} yrs</b><br>"
                "Total Asset TV: <b>%{customdata[3]:.1f}</b>"
                "<extra></extra>"
            ),
            showlegend=False,
        ))

    # Focus club highlight (halo + crisp bold dot & label)
    focus = df_plot[df_plot["Team"] == focus_team]
    if not focus.empty:
        fr = focus.iloc[0]
        fig.add_trace(go.Scatter(
            x=[fr[age_col]], y=[fr[score_col]],
            mode="markers",
            marker=dict(size=26, color="rgba(37, 99, 235, 0.16)", line=dict(width=1.5, color="rgba(37, 99, 235, 0.45)")),
            hoverinfo="skip",
            showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=[fr[age_col]], y=[fr[score_col]],
            mode="markers+text",
            text=[f"<b>{fr['Team']}</b>"],
            textposition=[fr["TextPos"]],
            textfont=dict(size=11.5, color="#1D4ED8", family=FONT_STACK),
            marker=dict(size=16, color="#2563EB", line=dict(width=2.5, color="#FFFFFF")),
            customdata=[[fr["Team"], fr["Quadrant"], fr[rank_col], fr["Total_TV"], float(fr[score_col]) - y_mean]],
            hovertemplate=(
                "<b>%{customdata[0]}</b> ★<br>"
                "<span style='color:#93C5FD;'>%{customdata[1]}</span><br><br>"
                "Best 18 Score: <b>%{y:,.1f} pts</b> (%{customdata[4]:+.1f} vs avg)<br>"
                "Projected Rank: <b>#%{customdata[2]}</b><br>"
                "Core Age: <b>%{x:.1f} yrs</b><br>"
                "Total Asset TV: <b>%{customdata[3]:.1f}</b>"
                "<extra></extra>"
            ),
            showlegend=False,
        ))

    _apply_base_layout(
        fig,
        title=f"Year {year_idx} Contention Matrix",
        subtitle="Starting 18 projected output vs. core age — hover or tap any club for breakdown",
        height=510,
        x_title=f"Average Core Age (Year {year_idx})",
        y_title="Projected Best 18 Score",
    )
    fig.update_xaxes(range=[x_min, x_max], ticksuffix="y")
    fig.update_yaxes(range=[y_min, y_max], tickformat=",d")
    return fig

def build_migration_matrix_fig(res_df: pd.DataFrame, hl_teams: list) -> go.Figure:
    all_x = pd.concat([res_df["Y1_Age"], res_df["Y4_Age"]]).astype(float)
    all_y = pd.concat([res_df["Y1_Score"], res_df["Y4_Score"]]).astype(float)
    x_mean, y_mean = float(res_df["Y1_Age"].mean()), float(res_df["Y1_Score"].mean())

    x_span = max(float(all_x.max() - all_x.min()), 2.0)
    y_span = max(float(all_y.max() - all_y.min()), 120.0)
    x_min, x_max = float(all_x.min()) - x_span * 0.12, float(all_x.max()) + x_span * 0.15
    y_min, y_max = float(all_y.min()) - y_span * 0.14, float(all_y.max()) + y_span * 0.14

    fig = go.Figure()
    _add_quadrant_backdrop(fig, x_min, x_max, y_min, y_max, x_mean, y_mean)

    # Draw non-highlighted clubs first as subtle hoverable ghost trails
    ghost_x, ghost_y = [], []
    ghost_end_rows = []
    hl_rows = []

    for _, row in res_df.iterrows():
        t = row["Team"]
        is_hl = (t in hl_teams) or (len(hl_teams) == 0)
        if is_hl:
            hl_rows.append(row)
        else:
            ghost_x.extend([float(row["Y1_Age"]), float(row["Y4_Age"]), None])
            ghost_y.extend([float(row["Y1_Score"]), float(row["Y4_Score"]), None])
            ghost_end_rows.append(row)

    if ghost_x:
        fig.add_trace(go.Scatter(
            x=ghost_x, y=ghost_y, mode="lines",
            line=dict(color="rgba(148, 163, 184, 0.28)", width=1.4),
            hoverinfo="skip", showlegend=False,
        ))
        g_df = pd.DataFrame(ghost_end_rows)
        fig.add_trace(go.Scatter(
            x=g_df["Y4_Age"], y=g_df["Y4_Score"], mode="markers",
            marker=dict(size=7, color="rgba(148, 163, 184, 0.45)", line=dict(width=1, color="#FFFFFF")),
            customdata=np.stack([
                g_df["Team"], g_df["Y1_Score"], g_df["Y4_Score"],
                g_df["Y4_Score"] - g_df["Y1_Score"], g_df["Y1_Rank"], g_df["Y4_Rank"],
                g_df["Y1_Age"], g_df["Y4_Age"]
            ], axis=-1),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Score: %{customdata[1]:,.1f} ➔ <b>%{customdata[2]:,.1f}</b> (%{customdata[3]:+.1f})<br>"
                "Rank: #%{customdata[4]} ➔ <b>#%{customdata[5]}</b><br>"
                "Age: %{customdata[6]:.1f} ➔ %{customdata[7]:.1f} yrs"
                "<extra></extra>"
            ),
            showlegend=False,
        ))

    # Smart positions for highlighted Y4 end labels
    hl_end_pos = _smart_label_positions(
        [float(r["Y4_Age"]) for r in hl_rows],
        [float(r["Y4_Score"]) for r in hl_rows],
    )

    for idx_h, row in enumerate(hl_rows):
        color = CURATED_PALETTE[idx_h % len(CURATED_PALETTE)]
        t = row["Team"]
        x1, y1 = float(row["Y1_Age"]), float(row["Y1_Score"])
        x4, y4 = float(row["Y4_Age"]), float(row["Y4_Score"])
        d_score = y4 - y1
        d_age = x4 - x1
        r1, r4 = int(row["Y1_Rank"]), int(row["Y4_Rank"])

        # Crisp vector arrow from Y1 to Y4
        fig.add_annotation(
            x=x4, y=y4, ax=x1, ay=y1,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowsize=1.15, arrowwidth=2.6,
            arrowcolor=color, standoff=8, startstandoff=6,
        )

        # Y1 open circle marker
        fig.add_trace(go.Scatter(
            x=[x1], y=[y1], mode="markers",
            marker=dict(size=10, color="#FFFFFF", line=dict(width=2.5, color=color)),
            hovertemplate=(
                f"<b>{t} — Year 1</b><br>"
                f"Score: <b>{y1:,.1f} pts</b> (#{r1})<br>"
                f"Core Age: <b>{x1:.1f} yrs</b>"
                "<extra></extra>"
            ),
            showlegend=False,
        ))

        # Y4 solid marker + crisp label
        fig.add_trace(go.Scatter(
            x=[x4], y=[y4], mode="markers+text",
            text=[f"<b>{t}</b>"],
            textposition=[hl_end_pos[idx_h]],
            textfont=dict(size=11, color=color, family=FONT_STACK),
            marker=dict(size=14, color=color, symbol="diamond", line=dict(width=2, color="#FFFFFF")),
            hovertemplate=(
                f"<b>{t} — Year 4</b><br>"
                f"Score: {y1:,.1f} ➔ <b>{y4:,.1f} pts</b> (<b>{d_score:+.1f}</b>)<br>"
                f"Rank: #{r1} ➔ <b>#{r4}</b><br>"
                f"Core Age: {x1:.1f} ➔ <b>{x4:.1f} yrs</b> ({d_age:+.1f})"
                "<extra></extra>"
            ),
            showlegend=False,
        ))

    # Clean legend entries for Start (circle) vs Finish (diamond)
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers", name="Year 1 Start",
        marker=dict(size=9, color="#FFFFFF", line=dict(width=2.2, color="#475569")),
    ))
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers", name="Year 4 Projected",
        marker=dict(size=11, color="#475569", symbol="diamond", line=dict(width=1.5, color="#FFFFFF")),
    ))

    _apply_base_layout(
        fig,
        title="Championship Window Migration (Year 1 ➔ Year 4)",
        subtitle="Open ring = Year 1 start · Diamond = Year 4 destination · Crosshairs anchored to Year 1 league averages",
        height=520,
        x_title="Average Core Age (Starting 18)",
        y_title="Projected Best 18 Score",
    )
    fig.update_layout(
        legend=dict(
            orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0,
            bgcolor="rgba(255,255,255,0.85)", font=dict(size=11, color="#475569"),
        )
    )
    fig.update_xaxes(range=[x_min, x_max], ticksuffix="y")
    fig.update_yaxes(range=[y_min, y_max], tickformat=",d")
    return fig

def build_trajectory_fig(res_df: pd.DataFrame, spotlight_teams: list) -> go.Figure:
    years = ["Year 1", "Year 2", "Year 3", "Year 4"]
    fig = go.Figure()

    # Background league envelope (non-spotlight clubs in clean muted grey)
    for _, row in res_df.iterrows():
        t = row["Team"]
        if t in spotlight_teams:
            continue
        scores = [float(row[f"Y{y}_Score"]) for y in range(1, 5)]
        ranks = [int(row[f"Y{y}_Rank"]) for y in range(1, 5)]
        fig.add_trace(go.Scatter(
            x=years, y=scores, mode="lines+markers",
            name=t,
            line=dict(color="rgba(148, 163, 184, 0.30)", width=1.5, shape="spline", smoothing=0.5),
            marker=dict(size=4, color="rgba(148, 163, 184, 0.45)"),
            customdata=np.stack([[t]*4, ranks], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b> (%{x})<br>Score: <b>%{y:,.1f} pts</b> · Rank #%{customdata[1]}<extra></extra>",
            showlegend=False,
        ))

    # Spotlight clubs with crisp curves & markers
    spot_df = res_df[res_df["Team"].isin(spotlight_teams)].copy()
    spot_df = spot_df.sort_values("Y4_Score", ascending=False)

    # Calculate non-overlapping right-side annotation y-offsets
    all_scores = res_df[["Y1_Score", "Y2_Score", "Y3_Score", "Y4_Score"]].values.flatten()
    y_min_val, y_max_val = float(all_scores.min()), float(all_scores.max())
    y_span = max(y_max_val - y_min_val, 100.0)
    min_gap = y_span * 0.055

    placed_y4 = []
    for idx_s, (_, row) in enumerate(spot_df.iterrows()):
        t = row["Team"]
        color = "#2563EB" if t == "PittsBURGE Steelers" else CURATED_PALETTE[(idx_s + 1) % len(CURATED_PALETTE)]
        scores = [float(row[f"Y{y}_Score"]) for y in range(1, 5)]
        ranks = [int(row[f"Y{y}_Rank"]) for y in range(1, 5)]
        lw = 3.4 if t == "PittsBURGE Steelers" else 2.6

        fig.add_trace(go.Scatter(
            x=years, y=scores, mode="lines+markers",
            name=t,
            line=dict(color=color, width=lw, shape="spline", smoothing=0.5),
            marker=dict(size=9, color=color, line=dict(width=2, color="#FFFFFF")),
            customdata=np.stack([[t]*4, ranks], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b> (%{x})<br>Best 18: <b>%{y:,.1f} pts</b><br>Rank: <b>#%{customdata[1]}</b><extra></extra>",
        ))

        # Direct end-of-line label on right edge
        label_y = scores[-1]
        for prev_y in placed_y4:
            if abs(label_y - prev_y) < min_gap:
                label_y = prev_y - min_gap
        placed_y4.append(label_y)

        short_name = t if len(t) <= 19 else t[:18] + "…"
        fig.add_annotation(
            x=3.04, y=label_y, xref="x", yref="y",
            text=f"<b>{short_name}</b> <span style='color:#64748B;'>{scores[-1]:,.0f}</span>",
            showarrow=False, xanchor="left", yanchor="middle",
            font=dict(size=11, color=color, family=FONT_STACK),
        )

    _apply_base_layout(
        fig,
        title="4-Year Best 18 Score Trajectory",
        subtitle="Spotlighted clubs shown in color against the full 14-team league envelope",
        height=490,
        x_title="",
        y_title="Projected Best 18 Score",
        margin=dict(l=58, r=175, t=72, b=44),
    )
    fig.update_layout(
        legend=dict(
            orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0,
            bgcolor="rgba(255,255,255,0.85)", font=dict(size=11, color="#334155"),
        )
    )
    fig.update_xaxes(range=[-0.12, 3.15], showgrid=False)
    fig.update_yaxes(range=[y_min_val - y_span * 0.10, y_max_val + y_span * 0.10], tickformat=",d")
    return fig

def build_positional_strength_fig(starters_df: pd.DataFrame, baseline_lineups: dict,
                                  selected_team: str, year_num: int) -> go.Figure:
    """Horizontal bar comparison of selected team's DEF/MID/RUC/FWD output vs 14-team league average."""
    score_col = f"Proj_Y{year_num}"
    pos_order = ["FWD", "RUC", "MID", "DEF"]
    pos_labels = {"DEF": "Defenders (5)", "MID": "Midfielders (7)", "RUC": "Ruck (1)", "FWD": "Forwards (5)"}
    pos_colors = {"DEF": "#2563EB", "MID": "#059669", "RUC": "#7C3AED", "FWD": "#DC2626"}

    # Compute league averages per line for this year
    league_pos_totals = {p: [] for p in pos_order}
    for club, l_map in baseline_lineups.items():
        st_rows = [r for r in l_map[year_num] if r["Starter"]]
        for p in pos_order:
            league_pos_totals[p].append(sum(float(r[score_col]) for r in st_rows if r["Starter_Pos"] == p))

    team_vals, avg_vals, deltas, y_lbls, bar_cols, text_lbls = [], [], [], [], [], []
    for p in pos_order:
        t_val = float(starters_df[starters_df["Starter_Pos"] == p][score_col].sum())
        l_avg = float(np.mean(league_pos_totals[p])) if league_pos_totals[p] else 0.0
        diff = t_val - l_avg
        team_vals.append(t_val)
        avg_vals.append(l_avg)
        deltas.append(diff)
        y_lbls.append(pos_labels[p])
        bar_cols.append(pos_colors[p])
        d_col = "#059669" if diff >= 0 else "#DC2626"
        text_lbls.append(f"<b>{t_val:.1f}</b> <span style='color:{d_col};'>({diff:+.1f})</span>")

    fig = go.Figure()
    # League average subtle backdrop bars
    fig.add_trace(go.Bar(
        y=y_lbls, x=avg_vals, orientation="h", name="League Avg",
        marker=dict(color="#E2E8F0", line=dict(width=0)),
        width=0.58,
        hovertemplate="<b>%{y}</b><br>League Average: <b>%{x:.1f} pts</b><extra></extra>",
    ))
    # Team actual bars overlaid cleanly
    fig.add_trace(go.Bar(
        y=y_lbls, x=team_vals, orientation="h", name=selected_team,
        marker=dict(color=bar_cols, opacity=0.92, line=dict(width=0)),
        width=0.34,
        text=text_lbls,
        textposition="outside",
        textfont=dict(size=11.5, color="#0F172A", family=FONT_STACK),
        customdata=np.stack([avg_vals, deltas], axis=-1),
        hovertemplate=(
            "<b>%{y}</b><br>"
            f"{selected_team}: <b>%{{x:.1f}} pts</b><br>"
            "League Avg: %{customdata[0]:.1f} pts<br>"
            "Edge: <b>%{customdata[1]:+.1f} pts</b>"
            "<extra></extra>"
        ),
    ))

    max_x = max(max(team_vals + avg_vals, default=100.0) * 1.24, 120.0)
    _apply_base_layout(
        fig,
        title=f"Line Strength vs. League Average (Year {year_num})",
        subtitle="Colored bar = selected squad · Grey bar = 14-team average · Parentheses = net edge",
        height=275,
        x_title="Projected Line Points",
        y_title="",
        margin=dict(l=112, r=36, t=64, b=40),
    )
    fig.update_layout(
        barmode="overlay",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
    )
    fig.update_xaxes(range=[0, max_x])
    fig.update_yaxes(showgrid=False)
    return fig

def build_trade_sim_fig(res_df: pd.DataFrame, after_res_df: pd.DataFrame,
                        involved_clubs: list, club_colors: dict) -> go.Figure:
    years_lbl = ["Year 1", "Year 2", "Year 3", "Year 4"]
    fig = go.Figure()

    for club in involved_clubs:
        col_hex = club_colors[club]
        b_r = res_df[res_df["Team"] == club].iloc[0]
        a_r = after_res_df[after_res_df["Team"] == club].iloc[0]
        b_vals = [float(b_r[f"Y{y}_Score"]) for y in range(1, 5)]
        a_vals = [float(a_r[f"Y{y}_Score"]) for y in range(1, 5)]
        deltas = [a - b for a, b in zip(a_vals, b_vals)]
        b_ranks = [int(b_r[f"Y{y}_Rank"]) for y in range(1, 5)]
        a_ranks = [int(a_r[f"Y{y}_Rank"]) for y in range(1, 5)]

        # Subtle shaded ribbon between Before & After
        fig.add_trace(go.Scatter(
            x=years_lbl + years_lbl[::-1],
            y=a_vals + b_vals[::-1],
            fill="toself",
            fillcolor=_hex_to_rgba(col_hex, 0.08),
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
        ))
        # Before curve (dashed, muted)
        fig.add_trace(go.Scatter(
            x=years_lbl, y=b_vals, mode="lines+markers",
            name=f"{club} (Before)",
            line=dict(color=_hex_to_rgba(col_hex, 0.48), width=2.0, dash="dash", shape="spline", smoothing=0.4),
            marker=dict(size=7, color="#FFFFFF", line=dict(width=2, color=_hex_to_rgba(col_hex, 0.65))),
            customdata=np.stack([[club]*4, b_ranks], axis=-1),
            hovertemplate="<b>%{customdata[0]} — Before (%{x})</b><br>Score: <b>%{y:,.1f} pts</b> (#%{customdata[1]})<extra></extra>",
        ))
        # After curve (bold solid)
        fig.add_trace(go.Scatter(
            x=years_lbl, y=a_vals, mode="lines+markers",
            name=f"{club} (After)",
            line=dict(color=col_hex, width=3.2, shape="spline", smoothing=0.4),
            marker=dict(size=10, color=col_hex, symbol="square", line=dict(width=2, color="#FFFFFF")),
            customdata=np.stack([[club]*4, b_vals, deltas, b_ranks, a_ranks], axis=-1),
            hovertemplate=(
                "<b>%{customdata[0]} — After (%{x})</b><br>"
                "Score: %{customdata[1]:,.1f} ➔ <b>%{y:,.1f} pts</b> (<b>%{customdata[2]:+.1f}</b>)<br>"
                "Rank: #%{customdata[3]} ➔ <b>#%{customdata[4]}</b>"
                "<extra></extra>"
            ),
        ))

    _apply_base_layout(
        fig,
        title="Simulated Best 18 Trajectory — Before vs. After",
        subtitle="Dashed line = pre-trade baseline · Solid line = post-trade re-optimized Best 18",
        height=440,
        x_title="",
        y_title="Projected Best 18 Score",
    )
    fig.update_layout(
        legend=dict(
            orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5,
            bgcolor="rgba(255,255,255,0.9)", font=dict(size=11, color="#334155"),
        ),
        margin=dict(l=58, r=28, t=72, b=78),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(tickformat=",d")
    return fig

def build_player_compare_fig(cmp_df: pd.DataFrame, pos_baselines: dict) -> go.Figure:
    yr_labels = ["Year 1", "Year 2", "Year 3", "Year 4"]
    fig = go.Figure()

    # Subtle reference curve for MID starter replacement level
    rep_vals = [float(pos_baselines[y]["MID"]) for y in range(1, 5)]
    fig.add_trace(go.Scatter(
        x=yr_labels, y=rep_vals, mode="lines",
        name="Starter Baseline (MID)",
        line=dict(color="#CBD5E1", width=1.6, dash="dot"),
        hovertemplate="MID Starter Baseline (%{x}): <b>%{y:.1f} pts</b><extra></extra>",
    ))

    for idx_p, (_, prow) in enumerate(cmp_df.iterrows()):
        color = CURATED_PALETTE[idx_p % len(CURATED_PALETTE)]
        ys = [float(prow[f"Proj_Y{y}"]) for y in range(1, 5)]
        ages = [int(prow["age"]) + y for y in range(1, 5)]
        fig.add_trace(go.Scatter(
            x=yr_labels, y=ys, mode="lines+markers+text",
            name=f"{prow['name']} (TV {float(prow['TV_Index']):.1f})",
            text=[f"{v:.1f}" for v in ys],
            textposition="top center",
            textfont=dict(size=10.5, color=color, family=FONT_STACK),
            line=dict(color=color, width=3.0, shape="spline", smoothing=0.45),
            marker=dict(size=9, color=color, line=dict(width=2, color="#FFFFFF")),
            customdata=np.stack([[prow["name"]]*4, ages, [prow["position"]]*4, [float(prow["TV_Index"])]*4], axis=-1),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{x})<br>"
                "Projected Avg: <b>%{y:.1f} pts</b><br>"
                "Age in %{x}: <b>%{customdata[1]}</b> · %{customdata[2]}<br>"
                "Trade Value: <b>%{customdata[3]:.1f} / 100</b>"
                "<extra></extra>"
            ),
        ))

    _apply_base_layout(
        fig,
        title="4-Year Projected Scoring Curves",
        subtitle="Projected fantasy average per season vs. league starter replacement baseline",
        height=420,
        x_title="",
        y_title="Projected Fantasy Average",
    )
    fig.update_layout(
        legend=dict(
            orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0,
            bgcolor="rgba(255,255,255,0.85)", font=dict(size=11, color="#334155"),
        )
    )
    fig.update_xaxes(showgrid=False)
    return fig

def build_balance_bar_fig(tot_a: float, tot_b: float) -> go.Figure:
    total_both = max(tot_a + tot_b, 1.0)
    share_a = tot_a / total_both * 100.0
    share_b = tot_b / total_both * 100.0

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=["Split"], x=[share_a], orientation="h", name="Package A",
        marker=dict(color="#2563EB", line=dict(width=0)),
        text=[f"<b>A · {tot_a:.1f} TV ({share_a:.0f}%)</b>" if share_a >= 16 else f"{share_a:.0f}%"],
        textposition="inside", insidetextanchor="middle",
        textfont=dict(color="#FFFFFF", size=12.5, family=FONT_STACK),
        hovertemplate=f"<b>Package A</b>: {tot_a:.1f} TV ({share_a:.1f}%)<extra></extra>",
        showlegend=False,
    ))
    fig.add_trace(go.Bar(
        y=["Split"], x=[share_b], orientation="h", name="Package B",
        marker=dict(color="#059669", line=dict(width=0)),
        text=[f"<b>B · {tot_b:.1f} TV ({share_b:.0f}%)</b>" if share_b >= 16 else f"{share_b:.0f}%"],
        textposition="inside", insidetextanchor="middle",
        textfont=dict(color="#FFFFFF", size=12.5, family=FONT_STACK),
        hovertemplate=f"<b>Package B</b>: {tot_b:.1f} TV ({share_b:.1f}%)<extra></extra>",
        showlegend=False,
    ))
    fig.add_vline(x=50, line=dict(color="#FFFFFF", width=2.5, dash="dash"))
    fig.update_layout(
        barmode="stack",
        height=88,
        margin=dict(l=4, r=4, t=12, b=16),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        xaxis=dict(range=[0, 100], visible=False),
        yaxis=dict(visible=False),
        hoverlabel=dict(bgcolor="#0F172A", font=dict(color="#FFFFFF", family=FONT_STACK, size=12)),
    )
    return fig

# ==========================================
# OPTIMIZATION & TRADE VALUE ALGORITHMS
# ==========================================
def is_elig(p_pos, target):
    if not isinstance(p_pos, str):
        return False
    parts = [p.strip().upper() for p in p_pos.split("/")]
    if target == "DEF": return "DEF" in parts or "D" in parts
    if target == "MID": return "MID" in parts or "M" in parts
    if target == "RUC": return "RUC" in parts or "R" in parts
    if target == "FWD": return "FWD" in parts or "F" in parts
    return False

def optimize_lineup(team_df: pd.DataFrame, score_col: str):
    slots = ["DEF"] * 5 + ["MID"] * 7 + ["RUC"] * 1 + ["FWD"] * 5
    n_slots = len(slots)
    players = team_df.to_dict("records")
    for p in players:
        p["Starter"] = False
        p["Starter_Pos"] = "BENCH"

    if len(players) == 0:
        return players

    cost_matrix = np.full((len(players), n_slots), 1_000_000.0)
    for i, p in enumerate(players):
        score = float(p.get(score_col, 0.0))
        if score > 0:
            for j, slot in enumerate(slots):
                if is_elig(p.get("position", ""), slot):
                    cost_matrix[i, j] = -score

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] < 0:
            players[r]["Starter_Pos"] = slots[c]
            players[r]["Starter"] = True
    return players

def evaluate_team_4yr(team_df: pd.DataFrame):
    metrics = {}
    lineups = {}
    for y in range(1, 5):
        opt = optimize_lineup(team_df, f"Proj_Y{y}")
        starters = [p for p in opt if p["Starter"]]
        metrics[f"Y{y}_Score"] = sum(float(p[f"Proj_Y{y}"]) for p in starters)
        metrics[f"Y{y}_Age"] = np.mean([float(p["age"]) + (y - 1) for p in starters]) if starters else 0.0
        lineups[y] = opt
    return metrics, lineups

def compute_trade_values(full_df: pd.DataFrame, n_teams: int, r_base: dict, mult_fn, profile_name: str):
    """
    Computes a 0-100 Trade Value Index for every player and draft pick (Y1-Y3, Rd 1-3)
    using positional scarcity (VORP), 4-year window weighting, DPP flexibility, and post-Y4 youth longevity.
    """
    prof = VALUATION_PROFILES.get(profile_name, VALUATION_PROFILES["Balanced Dynasty"])
    rep_counts = {"DEF": n_teams * 5, "MID": n_teams * 7, "RUC": n_teams * 1, "FWD": n_teams * 5}

    baselines = {}
    for y in range(1, 5):
        col = f"Proj_Y{y}"
        baselines[y] = {}
        for pos, cnt in rep_counts.items():
            elig_scores = full_df[full_df["position"].apply(lambda x: is_elig(x, pos))][col].sort_values(ascending=False).values
            idx = min(cnt - 1, len(elig_scores) - 1)
            baselines[y][pos] = float(elig_scores[idx]) if len(elig_scores) > 0 else 65.0

    def raw_tv(position, age, y_scores):
        w = prof["w"]
        long_scale = prof["long_scale"]
        pos_list = [p for p in ["DEF", "MID", "RUC", "FWD"] if is_elig(position, p)]
        if not pos_list:
            pos_list = ["MID"]
        is_dpp = len(pos_list) >= 2

        total_val = 0.0
        for y in range(1, 5):
            s = float(y_scores[y - 1])
            if s <= 0:
                continue
            best_v = max(s - baselines[y][pos] for pos in pos_list)
            val_y = max(best_v, 0.0) * 1.1 + max(s - 42.0, 0.0) * 0.28
            if is_dpp:
                val_y *= 1.04
            total_val += val_y * w[y - 1]

        y4_age = int(age) + 4
        y4_s = float(y_scores[3])
        y4_best_v = max(y4_s - baselines[4][pos] for pos in pos_list)
        y4_eff = max(y4_best_v, 0.0) * 1.1 + max(y4_s - 42.0, 0.0) * 0.28
        if y4_age <= 23: long_m = 0.36
        elif y4_age <= 25: long_m = 0.26
        elif y4_age <= 27: long_m = 0.16
        elif y4_age <= 29: long_m = 0.07
        else: long_m = 0.0
        total_val += y4_eff * long_m * long_scale
        return max(total_val, 0.0) ** 1.18

    raw_scores = [
        raw_tv(r["position"], r["age"], [r["Proj_Y1"], r["Proj_Y2"], r["Proj_Y3"], r["Proj_Y4"]])
        for _, r in full_df.iterrows()
    ]
    max_raw = max(raw_scores) if raw_scores and max(raw_scores) > 0 else 1.0

    out_df = full_df.copy()
    out_df["TV_Index"] = [round(rs / max_raw * 100.0, 1) for rs in raw_scores]

    # Pick trade values: Y1 full rookie career arc, Y2 & Y3 discounted by future delay
    pick_values = {}
    for rnd in ["R1", "R2", "R3"]:
        b = float(r_base[rnd])
        ys_y1 = [
            b,
            b * mult_fn(19),
            b * mult_fn(19) * mult_fn(20),
            b * mult_fn(19) * mult_fn(20) * mult_fn(21),
        ]
        tv_y1 = raw_tv("MID", 18, ys_y1) / max_raw * 100.0
        for dy, disc_pow in [(1, 0), (2, 1), (3, 2)]:
            pick_values[f"Y{dy}_{rnd}"] = round(tv_y1 * (prof["pick_disc"] ** disc_pow), 1)

    return out_df, pick_values, baselines

# ==========================================
# SIDEBAR CONTROLS & FILE SYNC
# ==========================================
cfg = st.session_state["settings"]

with st.sidebar:
    st.header("⚙️ Engine & Data")

    # --- STORAGE CONNECTION STATUS ---
    if USE_GSHEETS:
        st.success("☁️ Connected: Private Google Sheet")
        sc1, sc2 = st.columns(2)
        with sc1:
            if st.button("🔄 Refresh", width="stretch", help="Pull latest edits made from another device (PC/phone)."):
                st.session_state["settings"] = load_settings()
                st.session_state["master_df"] = load_projections()
                st.session_state["draft_ledger"] = load_draft_ledger()
                st.session_state["_ed_ver"] += 1
                st.toast("Synced latest data from Google Sheet!")
                st.rerun()
        with sc2:
            if GSHEET_URL:
                st.link_button("Open Sheet ↗", GSHEET_URL, width="stretch")
    elif GSHEET_ERR:
        st.error("Google Sheet connection failed — using Local Mode.")
        with st.expander("Fix Connection", expanded=True):
            st.caption(f"Error: `{GSHEET_ERR}`")
            if GSHEET_EMAIL:
                st.caption("Make sure your private Google Sheet is shared as **Editor** with:")
                st.code(GSHEET_EMAIL, language=None)
    else:
        st.info("💻 Local Mode (PC Files)")
        st.caption("Add Google Sheet secrets to enable 24/7 cloud auto-saving.")

    st.markdown("---")
    st.subheader("🔄 Roster Sync (CSV)")
    if not st.session_state["master_df"].empty:
        locked_cnt = int(st.session_state["master_df"]["Custom_Lock"].sum())
        st.caption(f"Loaded **{len(st.session_state['master_df'])}** players ({locked_cnt} custom-locked).")
    else:
        st.caption("Upload Tank Mania CSV (or your existing projections CSV) to initialize.")

    uploaded_file = st.file_uploader("Upload CSV", type="csv", label_visibility="collapsed")

    st.markdown("---")
    st.subheader("⚖️ Valuation Window")
    profile_list = list(VALUATION_PROFILES.keys())
    saved_prof = cfg.get("val_profile", "Balanced Dynasty")
    prof_idx = profile_list.index(saved_prof) if saved_prof in profile_list else 0
    val_profile = st.selectbox(
        "Trade Value Mode",
        profile_list,
        index=prof_idx,
        help="Adjusts how strongly Trade Value Index weights Y1-Y2 vs Y3-Y4, youth longevity, and future picks.",
    )

    st.markdown("---")
    st.subheader("1. Age Curve Multipliers")
    m_dev = st.slider("Under 20 (Development)", 1.00, 1.30, float(cfg["m_dev"]), step=0.01)
    m_break = st.slider("21 - 22 (Breakout)", 1.00, 1.25, float(cfg["m_break"]), step=0.01)
    m_prime = st.slider("23 - 25 (Prime Entry)", 0.95, 1.20, float(cfg["m_prime"]), step=0.01)
    m_peak = st.slider("26 - 28 (Peak Prime)", 0.90, 1.15, float(cfg["m_peak"]), step=0.01)
    m_early_dec = st.slider("29 - 30 (Early Decline)", 0.80, 1.05, float(cfg["m_early_dec"]), step=0.01)
    m_vet_dec = st.slider("31 - 32 (Veteran Decline)", 0.70, 1.00, float(cfg["m_vet_dec"]), step=0.01)
    m_cliff = st.slider("33+ (Age Cliff)", 0.50, 0.95, float(cfg["m_cliff"]), step=0.01)

    def get_multiplier(age):
        if age <= 20: return m_dev
        elif age <= 22: return m_break
        elif age <= 25: return m_prime
        elif age <= 28: return m_peak
        elif age <= 30: return m_early_dec
        elif age <= 32: return m_vet_dec
        else: return m_cliff

    st.subheader("2. Rookie Base Projections")
    r1_proj = st.slider("Round 1 Pick", 50, 95, int(cfg["r1_proj"]))
    r2_proj = st.slider("Round 2 Pick", 35, 80, int(cfg["r2_proj"]))
    r3_proj = st.slider("Round 3 Pick", 25, 65, int(cfg["r3_proj"]))

    new_slider_vals = {
        "m_dev": m_dev, "m_break": m_break, "m_prime": m_prime, "m_peak": m_peak,
        "m_early_dec": m_early_dec, "m_vet_dec": m_vet_dec, "m_cliff": m_cliff,
        "r1_proj": r1_proj, "r2_proj": r2_proj, "r3_proj": r3_proj, "val_profile": val_profile,
    }
    if any(cfg.get(k) != v for k, v in new_slider_vals.items()):
        cfg.update(new_slider_vals)
        save_settings(cfg)

    if not st.session_state["master_df"].empty:
        if st.button("Apply Sliders to Unlocked Players", width="stretch"):
            df_upd = st.session_state["master_df"].copy()
            unlocked_mask = ~df_upd["Custom_Lock"].astype(bool)
            for idx in df_upd[unlocked_mask].index:
                base = float(df_upd.at[idx, "projAvg"])
                age = int(df_upd.at[idx, "age"])
                y1 = round(base * get_multiplier(age + 1), 1)
                y2 = round(y1 * get_multiplier(age + 2), 1)
                y3 = round(y2 * get_multiplier(age + 3), 1)
                y4 = round(y3 * get_multiplier(age + 4), 1)
                df_upd.at[idx, "Proj_Y1"] = y1
                df_upd.at[idx, "Proj_Y2"] = y2
                df_upd.at[idx, "Proj_Y3"] = y3
                df_upd.at[idx, "Proj_Y4"] = y4
            st.session_state["master_df"] = df_upd
            save_projections(df_upd)
            st.session_state["_ed_ver"] += 1
            st.toast(f"Recalculated {int(unlocked_mask.sum())} unlocked players & saved!")
            st.rerun()

        st.markdown("---")
        st.subheader("💾 Backup & Export")
        csv_bytes = st.session_state["master_df"].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Saved Projections (CSV)",
            data=csv_bytes,
            file_name="tankmania_projections_backup.csv",
            mime="text/csv",
            width="stretch",
        )
        draft_bytes = st.session_state["draft_ledger"].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Draft Ledger (CSV)",
            data=draft_bytes,
            file_name="tankmania_draft_ledger_backup.csv",
            mime="text/csv",
            width="stretch",
        )

    # Handle Uploaded CSV Actions
    if uploaded_file is not None:
        raw_incoming = pd.read_csv(uploaded_file)
        if is_draft_backup_csv(raw_incoming):
            if st.button("📥 Import Draft Ledger CSV", type="primary", width="stretch"):
                d_imp = coerce_draft_df(raw_incoming)
                st.session_state["draft_ledger"] = d_imp
                save_draft_ledger(d_imp)
                st.session_state["_ed_ver"] += 1
                st.toast("Draft ledger imported & saved!")
                st.rerun()
        elif "owner" not in raw_incoming.columns or "name" not in raw_incoming.columns:
            st.error("CSV must contain 'name' and 'owner' columns (or be a draft ledger CSV).")
        elif st.session_state["master_df"].empty:
            init_df = init_projections_from_csv(raw_incoming, get_multiplier)
            st.session_state["master_df"] = init_df
            if st.session_state["draft_ledger"].empty:
                st.session_state["draft_ledger"] = build_default_draft_ledger(init_df["owner"].unique())
                save_draft_ledger(st.session_state["draft_ledger"])
            save_projections(init_df)
            save_settings(cfg)
            st.toast(f"Database initialized & saved to {STORAGE_LABEL}!")
            st.rerun()
        else:
            st.info(f"Ready: **{uploaded_file.name}**")
            sync_positions = st.checkbox(
                "Update positions / DPPs from CSV",
                value=True,
                help="Updates player positions and DPP additions from the CSV while keeping all saved Y1–Y4 projections.",
            )
            if st.button("🔄 Sync Roster (Keep Saved Projections)", type="primary", width="stretch"):
                synced_df, changelog = sync_roster_with_saved(
                    st.session_state["master_df"], raw_incoming, get_multiplier, update_positions=sync_positions
                )
                st.session_state["master_df"] = synced_df
                st.session_state["last_sync_log"] = changelog

                existing_teams = set(st.session_state["draft_ledger"]["Team"].tolist()) if not st.session_state["draft_ledger"].empty else set()
                new_teams = [t for t in synced_df["owner"].unique() if t != "Free Agent" and t not in existing_teams]
                if new_teams:
                    extra_rows = build_default_draft_ledger(new_teams)
                    st.session_state["draft_ledger"] = pd.concat([st.session_state["draft_ledger"], extra_rows], ignore_index=True)
                    save_draft_ledger(st.session_state["draft_ledger"])

                moved = changelog["moved_ids"]
                pos_map = changelog.get("pos_changed_map", {})
                if moved or pos_map:
                    overrides = cfg.get("manual_starter_overrides", {})
                    overrides_changed = False
                    for key in list(overrides.keys()):
                        for pid in list(overrides[key].keys()):
                            slot = overrides[key][pid]
                            if pid in moved:
                                del overrides[key][pid]
                                overrides_changed = True
                            elif pid in pos_map and slot in ("DEF", "MID", "RUC", "FWD") and not is_elig(pos_map[pid], slot):
                                del overrides[key][pid]
                                overrides_changed = True
                    if overrides_changed:
                        save_settings(cfg)

                save_projections(synced_df)
                st.session_state["_ed_ver"] += 1
                st.toast("Roster & positions synced! All saved projections preserved.")
                st.rerun()

            if is_backup_csv(raw_incoming):
                if st.button("📥 Restore Backup (Load All Projections)", width="stretch"):
                    restored = init_projections_from_csv(raw_incoming, get_multiplier)
                    st.session_state["master_df"] = restored
                    save_projections(restored)
                    st.session_state["_ed_ver"] += 1
                    st.toast("Backup projections restored!")
                    st.rerun()

# ==========================================
# MAIN PAGE
# ==========================================
st.title("AFL Keeper League Command Center")

if st.session_state["master_df"].empty:
    st.info(f"👈 Upload your Tank Mania player CSV (or your existing `tankmania_projections.csv` from PC) in the left sidebar to populate **{STORAGE_LABEL}**. Once uploaded, everything auto-saves and reloads automatically.")
    st.stop()

# Show Sync Changelog after a roster sync
if st.session_state["last_sync_log"] is not None:
    log = st.session_state["last_sync_log"]
    change_keys = ["trades", "fa_signings", "delistings", "position_changes", "new_players", "removed_players"]
    total_changes = sum(len(log.get(k, [])) for k in change_keys)
    with st.expander(f"🔄 Last Roster Sync Summary ({total_changes} changes detected)", expanded=True):
        if total_changes == 0:
            st.success("No roster or position changes detected — everything matches your saved database.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                if log.get("trades"):
                    st.markdown("**🔁 Trades**")
                    for item in log["trades"]: st.markdown(f"- {item}")
                if log.get("fa_signings"):
                    st.markdown("**✍️ Free Agent Signings / Drafted**")
                    for item in log["fa_signings"]: st.markdown(f"- {item}")
                if log.get("new_players"):
                    st.markdown("**🆕 Brand-New Players Added**")
                    for item in log["new_players"]: st.markdown(f"- {item}")
            with c2:
                if log.get("position_changes"):
                    st.markdown("**📍 Position / DPP Updates**")
                    for item in log["position_changes"]: st.markdown(f"- {item}")
                if log.get("delistings"):
                    st.markdown("**📤 Delistings to Free Agency**")
                    for item in log["delistings"]: st.markdown(f"- {item}")
                if log.get("removed_players"):
                    st.markdown("**🏁 Removed / Retired Players**")
                    for item in log["removed_players"]: st.markdown(f"- {item}")
        if st.button("Dismiss Sync Summary"):
            st.session_state["last_sync_log"] = None
            st.rerun()

# ==========================================
# BUILD WORKING DATASET + TRADE VALUES
# ==========================================
r_base = {"R1": r1_proj, "R2": r2_proj, "R3": r3_proj}
master_raw = st.session_state["master_df"].copy()
all_teams = sorted([t for t in master_raw["owner"].unique().tolist() if t != "Free Agent"])
n_league_teams = max(len(all_teams), 1)

master_df, pick_tv_map, pos_baselines = compute_trade_values(
    master_raw, n_league_teams, r_base, get_multiplier, val_profile
)
tv_lookup = master_df.set_index("player_id")["TV_Index"].to_dict()

active_df = master_df[master_df["owner"] != "Free Agent"].copy()
active_df["Is_Pick"] = False

rookies_df = build_virtual_rookies(st.session_state["draft_ledger"], r_base, get_multiplier)
if not rookies_df.empty:
    rookies_df["TV_Index"] = rookies_df["player_id"].apply(
        lambda x: pick_tv_map.get(f"Y{x[1]}_{x.split('_')[1]}", 0.0)
    )
working_df = pd.concat([active_df, rookies_df], ignore_index=True) if not rookies_df.empty else active_df.copy()

# ==========================================
# CALCULATE BASELINE LEAGUE METRICS & LINEUPS
# ==========================================
results = []
baseline_lineups = {}
for owner in all_teams:
    t_df = working_df[working_df["owner"] == owner].copy()
    row_res, l_map = evaluate_team_4yr(t_df)
    row_res["Team"] = owner
    # Total Asset Value (Players + Owned Draft Picks)
    p_tv = float(active_df[active_df["owner"] == owner]["TV_Index"].sum())
    l_row = st.session_state["draft_ledger"][st.session_state["draft_ledger"]["Team"] == owner]
    k_tv = sum(int(l_row.iloc[0][c]) * pick_tv_map[c] for c in PICK_COLS) if not l_row.empty else 0.0
    row_res["Total_TV"] = round(p_tv + k_tv, 1)
    results.append(row_res)
    baseline_lineups[owner] = l_map

res_df = pd.DataFrame(results)
for y in range(1, 5):
    res_df[f"Y{y}_Rank"] = res_df[f"Y{y}_Score"].rank(ascending=False).astype(int)

# ==========================================
# MAIN UI TABS
# ==========================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "🏉 Squads",
    "🤝 Trade Sim",
    "⚖️ Value & Compare",
    "🔎 Player Pool",
])

# ------------------------------------------
# TAB 1: EXECUTIVE OVERVIEW
# ------------------------------------------
with tab1:
    mat_y1, mat_y2, mat_y3, mat_y4, mat_mig, mat_traj = st.tabs([
        "Year 1", "Year 2", "Year 3", "Year 4", "Migration (Y1➔Y4)", "4-Yr Trajectory"
    ])

    default_focus = "PittsBURGE Steelers" if "PittsBURGE Steelers" in all_teams else all_teams[0]

    for tab_m, yr_i in [(mat_y1, 1), (mat_y2, 2), (mat_y3, 3), (mat_y4, 4)]:
        with tab_m:
            fig_m = build_contention_matrix_fig(res_df, yr_i, focus_team=default_focus)
            st.plotly_chart(fig_m, width="stretch", config=PLOTLY_CONFIG, theme=None)

    with mat_mig:
        default_hl = [default_focus] if default_focus in all_teams else all_teams[:1]
        hl_teams = st.multiselect("Highlight Team Trajectories:", all_teams, default=default_hl, key="mig_hl_teams")
        fig_mig = build_migration_matrix_fig(res_df, hl_teams)
        st.plotly_chart(fig_mig, width="stretch", config=PLOTLY_CONFIG, theme=None)

    with mat_traj:
        top_y1 = res_df.sort_values("Y1_Score", ascending=False)["Team"].head(2).tolist()
        top_y4 = res_df.sort_values("Y4_Score", ascending=False)["Team"].head(2).tolist()
        default_spot = list(dict.fromkeys([default_focus] + top_y1 + top_y4))[:4]
        spotlight_teams = st.multiselect(
            "Spotlight Clubs (remaining clubs shown in muted grey):",
            all_teams,
            default=default_spot,
            key="traj_spotlight",
        )
        fig_tr = build_trajectory_fig(res_df, spotlight_teams)
        st.plotly_chart(fig_tr, width="stretch", config=PLOTLY_CONFIG, theme=None)

    st.markdown("### 🏆 Projected Ladder & Total Dynasty Value")
    ladder_display = res_df[
        ["Team", "Total_TV", "Y1_Rank", "Y1_Score", "Y2_Rank", "Y2_Score", "Y3_Rank", "Y3_Score", "Y4_Rank", "Y4_Score"]
    ].sort_values("Y1_Rank")
    max_tv_team = max(float(ladder_display["Total_TV"].max()), 1.0)
    st.dataframe(
        ladder_display,
        hide_index=True,
        width="stretch",
        column_config={
            "Total_TV": st.column_config.ProgressColumn(
                "Asset TV", format="%.1f", min_value=0.0, max_value=max_tv_team,
                help="Combined Trade Value of all players + owned draft picks",
            ),
            "Y1_Score": st.column_config.NumberColumn("Y1 Pts", format="%.1f"),
            "Y2_Score": st.column_config.NumberColumn("Y2 Pts", format="%.1f"),
            "Y3_Score": st.column_config.NumberColumn("Y3 Pts", format="%.1f"),
            "Y4_Score": st.column_config.NumberColumn("Y4 Pts", format="%.1f"),
            "Y1_Rank": st.column_config.NumberColumn("Y1 #", width="small"),
            "Y2_Rank": st.column_config.NumberColumn("Y2 #", width="small"),
            "Y3_Rank": st.column_config.NumberColumn("Y3 #", width="small"),
            "Y4_Rank": st.column_config.NumberColumn("Y4 #", width="small"),
        },
    )

# ------------------------------------------
# TAB 2: SQUAD & LINEUP MANAGER
# ------------------------------------------
with tab2:
    col_sel1, col_sel2, col_sel3 = st.columns([2, 2, 2])
    default_team_idx = all_teams.index("PittsBURGE Steelers") if "PittsBURGE Steelers" in all_teams else 0
    with col_sel1:
        selected_team = st.selectbox("Select Team", all_teams, index=default_team_idx, label_visibility="collapsed")
    with col_sel2:
        view_year = st.selectbox("View Year", ["Year 1", "Year 2", "Year 3", "Year 4"], label_visibility="collapsed")
    with col_sel3:
        auto_optimize = st.toggle("🤖 Auto-Optimize Lineup", value=True)

    year_num = int(view_year.split(" ")[1])
    view_col = f"Proj_Y{year_num}"
    override_key = f"{selected_team}__{view_year}"

    team_data = working_df[working_df["owner"] == selected_team].copy()

    if auto_optimize:
        team_data = pd.DataFrame(baseline_lineups[selected_team][year_num])
    else:
        saved_overrides = cfg.get("manual_starter_overrides", {})
        if override_key not in saved_overrides:
            opt_seed = baseline_lineups[selected_team][year_num]
            saved_overrides[override_key] = {p["player_id"]: p["Starter_Pos"] for p in opt_seed}
            cfg["manual_starter_overrides"] = saved_overrides
            save_settings(cfg)
        team_data["Starter_Pos"] = team_data["player_id"].map(saved_overrides[override_key]).fillna("BENCH")
        team_data["Starter"] = team_data["Starter_Pos"].isin(["DEF", "MID", "RUC", "FWD"])

    starters = team_data[team_data["Starter"] == True]
    bench = team_data[team_data["Starter"] == False].sort_values(view_col, ascending=False).head(5)
    team_tv_total = float(res_df[res_df["Team"] == selected_team]["Total_TV"].iloc[0])

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(f"{view_year} Best 18", f"{starters[view_col].sum():.1f} pts")
    kpi2.metric(f"Core Age ({view_year})", f"{(starters['age'].mean() + (year_num - 1)):.1f} yrs" if len(starters) else "-")
    kpi3.metric("Top 5 Bench", f"{bench[view_col].sum():.1f} pts")
    kpi4.metric("Total Asset TV", f"{team_tv_total:.1f}", help=f"Total players + picks Trade Value ({val_profile})")

    st.markdown(f"### 🏟️ {selected_team} — {view_year} Starting Lineup")

    def render_position_card(title, data, color, soft_bg, target_count):
        sorted_pos = data.sort_values(view_col, ascending=False)
        line_total = float(sorted_pos[view_col].sum()) if not sorted_pos.empty else 0.0
        line_avg = float(sorted_pos[view_col].mean()) if not sorted_pos.empty else 0.0

        rows_html = ""
        if sorted_pos.empty:
            rows_html = "<div style='color:#94A3B8; font-size:0.82rem; padding:6px 0;'>No players assigned.</div>"
        else:
            for _, p in sorted_pos.iterrows():
                sc = float(p[view_col])
                is_elite = sc >= 95.0
                star = "★ " if is_elite else ""
                lock = " 🔒" if bool(p.get("Custom_Lock", False)) else ""
                pos_str = str(p.get("position", ""))
                dpp_badge = f"<span class='tm-dpp'>{pos_str}</span>" if "/" in pos_str else ""
                sc_cls = "tm-score tm-score-elite" if is_elite else "tm-score"
                rows_html += (
                    f"<div class='tm-row'>"
                    f"<span class='tm-name'>{star}{p['name']}{lock}{dpp_badge}</span>"
                    f"<span class='{sc_cls}'>{sc:.1f}</span>"
                    f"</div>"
                )

        card_html = (
            f"<div class='tm-card' style='border-top: 3px solid {color};'>"
            f"<div class='tm-card-hdr'>"
            f"<span class='tm-card-title' style='color:{color};'>{title}</span>"
            f"<span class='tm-card-count' style='background:{soft_bg}; color:{color};'>{len(sorted_pos)}/{target_count}</span>"
            f"</div>"
            f"{rows_html}"
            f"<div class='tm-card-ftr'>"
            f"<span>Total: {line_total:.1f}</span>"
            f"<span>Avg: {line_avg:.1f}</span>"
            f"</div>"
            f"</div>"
        )
        st.markdown(card_html, unsafe_allow_html=True)

    f_cols = st.columns(4)
    with f_cols[0]: render_position_card("DEFENDERS", starters[starters["Starter_Pos"] == "DEF"], "#2563EB", "#EFF6FF", 5)
    with f_cols[1]: render_position_card("MIDFIELDERS", starters[starters["Starter_Pos"] == "MID"], "#059669", "#ECFDF5", 7)
    with f_cols[2]: render_position_card("RUCKS", starters[starters["Starter_Pos"] == "RUC"], "#7C3AED", "#F5F3FF", 1)
    with f_cols[3]: render_position_card("FORWARDS", starters[starters["Starter_Pos"] == "FWD"], "#DC2626", "#FEF2F2", 5)

    if not bench.empty:
        chips_html = "".join(
            f"<span class='tm-bench-chip'>{p['name']} <b>{float(p[view_col]):.1f}</b></span>"
            for _, p in bench.iterrows()
        )
        st.markdown(
            f"<div class='tm-bench-wrap'><span class='tm-bench-lbl'>Top Bench</span>{chips_html}</div>",
            unsafe_allow_html=True,
        )

    fig_pos_str = build_positional_strength_fig(starters, baseline_lineups, selected_team, year_num)
    st.plotly_chart(fig_pos_str, width="stretch", config=PLOTLY_CONFIG, theme=None)

    with st.expander(f"🛠️ {selected_team} Draft Assets (Auto-Saved)", expanded=False):
        team_draft_mask = st.session_state["draft_ledger"]["Team"] == selected_team
        team_draft_df = st.session_state["draft_ledger"][team_draft_mask].reset_index(drop=True)
        draft_ed_key = f"draft_ed_{selected_team}_v{st.session_state['_ed_ver']}"
        edited_team_draft = st.data_editor(
            team_draft_df,
            hide_index=True,
            width="stretch",
            disabled=["Team"],
            key=draft_ed_key,
        )
        draft_edits = st.session_state.get(draft_ed_key, {}).get("edited_rows", {})
        if draft_edits:
            if not edited_team_draft.equals(team_draft_df):
                st.session_state["draft_ledger"].loc[team_draft_mask, edited_team_draft.columns] = edited_team_draft.values
                save_draft_ledger(st.session_state["draft_ledger"])
                st.toast("Draft picks saved!")
            st.session_state["_ed_ver"] += 1
            st.rerun()

    st.markdown("### 📝 Roster Projections & Position Editor")
    st.caption(f"Edits auto-save to **{STORAGE_LABEL}** and automatically lock the player against future slider recalculations.")

    slot_order = {"DEF": 0, "MID": 1, "RUC": 2, "FWD": 3, "BENCH": 4}
    team_data["_slot_sort"] = team_data["Starter_Pos"].map(slot_order).fillna(5)
    editor_source = (
        team_data.sort_values(["_slot_sort", view_col], ascending=[True, False])
        [["player_id", "name", "team", "position", "age", "TV_Index", "Starter_Pos", "Proj_Y1", "Proj_Y2", "Proj_Y3", "Proj_Y4", "Custom_Lock", "Is_Pick"]]
        .reset_index(drop=True)
    )

    roster_ed_key = f"roster_ed_{selected_team}_{view_year}_{auto_optimize}_v{st.session_state['_ed_ver']}"
    edited_team = st.data_editor(
        editor_source,
        hide_index=True,
        width="stretch",
        column_order=["name", "team", "position", "age", "TV_Index", "Starter_Pos", "Proj_Y1", "Proj_Y2", "Proj_Y3", "Proj_Y4", "Custom_Lock"],
        column_config={
            "name": st.column_config.TextColumn("Player", disabled=True),
            "team": st.column_config.TextColumn("AFL", disabled=True, width="small"),
            "position": st.column_config.TextColumn("Pos / DPP", width="small"),
            "age": st.column_config.NumberColumn("Age", disabled=True, width="small"),
            "TV_Index": st.column_config.NumberColumn("TV", format="%.1f", disabled=True, width="small"),
            "Starter_Pos": st.column_config.SelectboxColumn(
                "Slot", options=["DEF", "MID", "RUC", "FWD", "BENCH"], required=True, width="small"
            ),
            "Proj_Y1": st.column_config.NumberColumn("Y1", format="%.1f", min_value=0.0, max_value=200.0, step=0.5),
            "Proj_Y2": st.column_config.NumberColumn("Y2", format="%.1f", min_value=0.0, max_value=200.0, step=0.5),
            "Proj_Y3": st.column_config.NumberColumn("Y3", format="%.1f", min_value=0.0, max_value=200.0, step=0.5),
            "Proj_Y4": st.column_config.NumberColumn("Y4", format="%.1f", min_value=0.0, max_value=200.0, step=0.5),
            "Custom_Lock": st.column_config.CheckboxColumn("🔒 Lock", help="Locked players keep their saved projections if you re-apply age sliders."),
        },
        disabled=["Starter_Pos"] if auto_optimize else [],
        key=roster_ed_key,
    )

    roster_edits = st.session_state.get(roster_ed_key, {}).get("edited_rows", {})
    if roster_edits:
        changes_made = False
        manual_changes = False
        pick_edit_attempted = False
        master_ref = st.session_state["master_df"].copy()

        for row_idx_raw, col_changes in roster_edits.items():
            row_idx = int(row_idx_raw)
            if row_idx < 0 or row_idx >= len(editor_source):
                continue
            old_r = editor_source.iloc[row_idx]
            pid = old_r["player_id"]

            if not auto_optimize and "Starter_Pos" in col_changes and col_changes["Starter_Pos"] is not None:
                new_slot = str(col_changes["Starter_Pos"]).strip()
                if new_slot != str(old_r["Starter_Pos"]).strip():
                    cfg.setdefault("manual_starter_overrides", {}).setdefault(override_key, {})[pid] = new_slot
                    manual_changes = True

            if bool(old_r["Is_Pick"]):
                if any(c in col_changes for c in ["position", "Proj_Y1", "Proj_Y2", "Proj_Y3", "Proj_Y4", "Custom_Lock"]):
                    pick_edit_attempted = True
                continue

            mask = master_ref["player_id"] == pid
            if not mask.any():
                continue

            proj_or_pos_changed = False
            lock_changed = False

            if "position" in col_changes and col_changes["position"] is not None:
                new_pos = str(col_changes["position"]).strip().upper()
                if new_pos and new_pos != str(old_r["position"]).strip().upper():
                    master_ref.loc[mask, "position"] = new_pos
                    proj_or_pos_changed = True

            for c in ["Proj_Y1", "Proj_Y2", "Proj_Y3", "Proj_Y4"]:
                if c in col_changes and col_changes[c] is not None:
                    new_val = round(float(col_changes[c]), 1)
                    if new_val != round(float(old_r[c]), 1):
                        master_ref.loc[mask, c] = new_val
                        proj_or_pos_changed = True

            if "Custom_Lock" in col_changes and col_changes["Custom_Lock"] is not None:
                new_lock = bool(col_changes["Custom_Lock"])
                if new_lock != bool(old_r["Custom_Lock"]):
                    master_ref.loc[mask, "Custom_Lock"] = new_lock
                    lock_changed = True

            if proj_or_pos_changed:
                master_ref.loc[mask, "Custom_Lock"] = True
                changes_made = True
            elif lock_changed:
                changes_made = True

        # Increment editor key version so stale row-position edits are discarded immediately on rerun
        st.session_state["_ed_ver"] += 1
        if changes_made:
            st.session_state["master_df"] = master_ref
            save_projections(master_ref)
            st.toast("✅ Projections saved!")
        if manual_changes:
            save_settings(cfg)
            st.toast("✅ Lineup override saved!")
        if pick_edit_attempted and not changes_made and not manual_changes:
            st.toast("Use the sidebar Rookie Base sliders to adjust draft pick projections.")
        st.rerun()

    with st.expander(f"♻️ Reset {selected_team} Projections to Slider Defaults", expanded=False):
        st.caption("Unlocks every player in this squad and recalculates Y1–Y4 from their base `projAvg` using the current sidebar age-curve sliders.")
        confirm_sq_reset = st.checkbox(f"Confirm reset for {selected_team}", key=f"confirm_reset_{selected_team}")
        if st.button(f"Reset {selected_team} to Defaults", disabled=not confirm_sq_reset, key=f"btn_reset_{selected_team}"):
            df_rst = st.session_state["master_df"].copy()
            sq_mask = df_rst["owner"] == selected_team
            for idx in df_rst[sq_mask].index:
                base = float(df_rst.at[idx, "projAvg"])
                age = int(df_rst.at[idx, "age"])
                y1 = round(base * get_multiplier(age + 1), 1)
                y2 = round(y1 * get_multiplier(age + 2), 1)
                y3 = round(y2 * get_multiplier(age + 3), 1)
                y4 = round(y3 * get_multiplier(age + 4), 1)
                df_rst.at[idx, "Proj_Y1"] = y1
                df_rst.at[idx, "Proj_Y2"] = y2
                df_rst.at[idx, "Proj_Y3"] = y3
                df_rst.at[idx, "Proj_Y4"] = y4
                df_rst.at[idx, "Custom_Lock"] = False
            st.session_state["master_df"] = df_rst
            save_projections(df_rst)
            st.session_state["_ed_ver"] += 1
            st.toast(f"Reset {selected_team} projections to slider defaults!")
            st.rerun()

# ------------------------------------------
# TAB 3: TRADE SIMULATOR (2-TEAM & 3-TEAM)
# ------------------------------------------
with tab3:
    hdr_c1, hdr_c2 = st.columns([2, 1])
    with hdr_c1:
        st.markdown("### 🤝 Hypothetical Trade Simulator")
        st.caption(f"Simulates Best 18 re-optimization across Years 1–4 + Trade Value balance ({val_profile}) without altering saved rosters.")
    with hdr_c2:
        trade_mode = st.radio("Trade Format", ["2-Team Trade", "3-Team Trade"], horizontal=True, key="trade_mode_radio")

    def_idx_a = all_teams.index("PittsBURGE Steelers") if "PittsBURGE Steelers" in all_teams else 0

    if trade_mode == "2-Team Trade":
        tc1, tc2 = st.columns(2)
        with tc1:
            team_a = st.selectbox("Club A", all_teams, index=def_idx_a, key="t2_a")
        with tc2:
            team_b = st.selectbox("Club B", [t for t in all_teams if t != team_a], index=0, key="t2_b")
        involved_clubs = [team_a, team_b]
        club_colors = {team_a: "#2563EB", team_b: "#10B981"}
    else:
        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            team_a = st.selectbox("Club A", all_teams, index=def_idx_a, key="t3_a")
        rem_b = [t for t in all_teams if t != team_a]
        with tc2:
            team_b = st.selectbox("Club B", rem_b, index=0, key="t3_b")
        rem_c = [t for t in rem_b if t != team_b]
        with tc3:
            team_c = st.selectbox("Club C", rem_c, index=0, key="t3_c")
        involved_clubs = [team_a, team_b, team_c]
        club_colors = {team_a: "#2563EB", team_b: "#10B981", team_c: "#F59E0B"}

    # Collect transfers: player_moves = [(pid, from_club, to_club)], pick_moves = [(col, qty, from_club, to_club)]
    player_moves = []
    pick_moves = []

    ui_cols = st.columns(len(involved_clubs))
    for idx_club, club in enumerate(involved_clubs):
        others = [c for c in involved_clubs if c != club]
        club_players = active_df[active_df["owner"] == club].sort_values("TV_Index", ascending=False)
        id_to_label = {
            r["player_id"]: f"{r['name']} ({r['position']} • Age {int(r['age'])} • TV {float(r['TV_Index']):.1f})"
            for _, r in club_players.iterrows()
        }
        all_club_pids = list(id_to_label.keys())
        club_ledger_row = st.session_state["draft_ledger"][st.session_state["draft_ledger"]["Team"] == club].iloc[0]
        owned_pick_cols = [c for c in PICK_COLS if int(club_ledger_row[c]) > 0]

        with ui_cols[idx_club]:
            with st.container(border=True):
                st.markdown(f"<h4 style='color:{club_colors[club]}; margin-bottom:4px;'>{club} Outgoing</h4>", unsafe_allow_html=True)

                used_pids = set()
                used_picks = {c: 0 for c in owned_pick_cols}

                for dest_idx, dest_club in enumerate(others):
                    avail_pids = [pid for pid in all_club_pids if pid not in used_pids]
                    sel_pids = st.multiselect(
                        f"Players ➔ {dest_club}",
                        options=avail_pids,
                        format_func=lambda pid: id_to_label[pid],
                        key=f"tr_p_{trade_mode}_{club}_to_{dest_club}",
                    )
                    for pid in sel_pids:
                        used_pids.add(pid)
                        player_moves.append((pid, club, dest_club))

                    with st.expander(f"🎫 Picks ➔ {dest_club}", expanded=(trade_mode == "2-Team Trade")):
                        if not owned_pick_cols:
                            st.caption("No picks owned.")
                        else:
                            p_grid = st.columns(3) if trade_mode == "2-Team Trade" else st.columns(2)
                            for ci, pcol in enumerate(owned_pick_cols):
                                rem_q = int(club_ledger_row[pcol]) - used_picks[pcol]
                                if rem_q <= 0:
                                    continue
                                with p_grid[ci % len(p_grid)]:
                                    qty = st.number_input(
                                        f"{PICK_LABELS[pcol]} (TV {pick_tv_map[pcol]:.1f})",
                                        min_value=0,
                                        max_value=rem_q,
                                        value=0,
                                        step=1,
                                        key=f"tr_k_{trade_mode}_{club}_to_{dest_club}_{pcol}",
                                    )
                                    if qty > 0:
                                        used_picks[pcol] += int(qty)
                                        pick_moves.append((pcol, int(qty), club, dest_club))

    has_trade = bool(player_moves or pick_moves)

    if not has_trade:
        st.info("Select outgoing players or draft picks above to simulate the 4-year Best 18 & Trade Value impact.")
    else:
        # Apply simulated moves
        sim_active = active_df.copy()
        for pid, src, dst in player_moves:
            sim_active.loc[sim_active["player_id"] == pid, "owner"] = dst

        sim_ledger = st.session_state["draft_ledger"].copy()
        for pcol, qty, src, dst in pick_moves:
            sim_ledger.loc[sim_ledger["Team"] == src, pcol] -= qty
            sim_ledger.loc[sim_ledger["Team"] == dst, pcol] += qty

        sim_inv_ledger = sim_ledger[sim_ledger["Team"].isin(involved_clubs)]
        sim_inv_rookies = build_virtual_rookies(sim_inv_ledger, r_base, get_multiplier)
        sim_inv_working = pd.concat(
            [sim_active[sim_active["owner"].isin(involved_clubs)], sim_inv_rookies],
            ignore_index=True,
        )

        # Evaluate Before vs After & Re-Rank Entire League
        after_res_df = res_df.copy()
        after_lineups = {}
        for club in involved_clubs:
            m_after, l_after = evaluate_team_4yr(sim_inv_working[sim_inv_working["owner"] == club])
            after_lineups[club] = l_after
            for k, v in m_after.items():
                after_res_df.loc[after_res_df["Team"] == club, k] = v

        for y in range(1, 5):
            after_res_df[f"Y{y}_Rank"] = after_res_df[f"Y{y}_Score"].rank(ascending=False).astype(int)

        # Compute Trade Value Exchange per Club
        tv_in = {c: 0.0 for c in involved_clubs}
        tv_out = {c: 0.0 for c in involved_clubs}
        for pid, src, dst in player_moves:
            val = float(tv_lookup.get(pid, 0.0))
            tv_out[src] += val
            tv_in[dst] += val
        for pcol, qty, src, dst in pick_moves:
            val = float(pick_tv_map.get(pcol, 0.0)) * qty
            tv_out[src] += val
            tv_in[dst] += val

        # --- 1. TRADE VALUE BALANCE ---
        st.markdown("---")
        st.markdown(f"### ⚖️ Trade Value Balance ({val_profile})")
        tv_cols = st.columns(len(involved_clubs))
        for idx_c, club in enumerate(involved_clubs):
            net_tv = tv_in[club] - tv_out[club]
            with tv_cols[idx_c]:
                st.metric(
                    f"{club} Net TV",
                    f"{net_tv:+.1f} TV",
                    delta=f"In: {tv_in[club]:.1f} | Out: {tv_out[club]:.1f}",
                )

        # --- 2. 4-YEAR BEST 18 IMPACT ---
        st.markdown("### 📊 4-Year Best 18 Impact")
        sum_cols = st.columns(len(involved_clubs))
        for idx_s, club in enumerate(involved_clubs):
            b_row = res_df[res_df["Team"] == club].iloc[0]
            a_row = after_res_df[after_res_df["Team"] == club].iloc[0]

            b_4yr = sum(float(b_row[f"Y{y}_Score"]) for y in range(1, 5))
            a_4yr = sum(float(a_row[f"Y{y}_Score"]) for y in range(1, 5))
            d_4yr = a_4yr - b_4yr
            d_y1 = float(a_row["Y1_Score"]) - float(b_row["Y1_Score"])
            d_y4 = float(a_row["Y4_Score"]) - float(b_row["Y4_Score"])
            d_age = float(a_row["Y1_Age"]) - float(b_row["Y1_Age"])

            with sum_cols[idx_s]:
                st.markdown(f"<h4 style='color:{club_colors[club]};'>{club}</h4>", unsafe_allow_html=True)
                m1, m2 = st.columns(2)
                m1.metric("4-Yr Net Pts", f"{d_4yr:+.1f}", delta=f"{d_4yr/4:+.1f}/yr")
                m2.metric("Y1 Core Age", f"{a_row['Y1_Age']:.1f}", delta=f"{d_age:+.2f} yrs", delta_color="inverse")
                m3, m4 = st.columns(2)
                m3.metric("Y1 Score", f"{a_row['Y1_Score']:.1f}", delta=f"{d_y1:+.1f} (#{int(b_row['Y1_Rank'])}➔#{int(a_row['Y1_Rank'])})")
                m4.metric("Y4 Score", f"{a_row['Y4_Score']:.1f}", delta=f"{d_y4:+.1f} (#{int(b_row['Y4_Rank'])}➔#{int(a_row['Y4_Rank'])})")

                yr_rows = []
                for y in range(1, 5):
                    bs, as_ = float(b_row[f"Y{y}_Score"]), float(a_row[f"Y{y}_Score"])
                    br, ar = int(b_row[f"Y{y}_Rank"]), int(a_row[f"Y{y}_Rank"])
                    yr_rows.append({
                        "Year": f"Y{y}",
                        "Before": round(bs, 1),
                        "After": round(as_, 1),
                        "Delta": round(as_ - bs, 1),
                        "Rank": f"#{br}➔#{ar}",
                    })
                st.dataframe(pd.DataFrame(yr_rows), hide_index=True, width="stretch")

        # --- 3. BEFORE VS AFTER TRAJECTORY CHART ---
        fig_sim = build_trade_sim_fig(res_df, after_res_df, involved_clubs, club_colors)
        st.plotly_chart(fig_sim, width="stretch", config=PLOTLY_CONFIG, theme=None)

        # --- 4. BEST 18 LINEUP CHANGES ---
        st.markdown("### 🔍 Best 18 Lineup Changes")
        diff_year = st.radio("Inspect Starting 18 Changes For:", ["Year 1", "Year 2", "Year 3", "Year 4"], horizontal=True)
        dy = int(diff_year.split(" ")[1])
        dy_col = f"Proj_Y{dy}"

        diff_cols = st.columns(len(involved_clubs))
        for idx_d, club in enumerate(involved_clubs):
            before_starters = {p["name"]: (p["Starter_Pos"], float(p[dy_col])) for p in baseline_lineups[club][dy] if p["Starter"]}
            after_starters = {p["name"]: (p["Starter_Pos"], float(p[dy_col])) for p in after_lineups[club][dy] if p["Starter"]}

            added = [n for n in after_starters if n not in before_starters]
            dropped = [n for n in before_starters if n not in after_starters]
            shifted = [n for n in after_starters if n in before_starters and after_starters[n][0] != before_starters[n][0]]

            with diff_cols[idx_d]:
                with st.container(border=True):
                    st.markdown(f"<h5 style='color:{club_colors[club]}; margin-bottom:6px;'>{club} ({diff_year})</h5>", unsafe_allow_html=True)
                    if not added and not dropped and not shifted:
                        st.caption("No change to Best 18 starters in this year.")
                    if added:
                        st.markdown("**🟢 Into Best 18:**")
                        for n in sorted(added, key=lambda x: after_starters[x][1], reverse=True):
                            pos, sc = after_starters[n]
                            st.markdown(f"- `{pos}` **{n}** ({sc:.1f})")
                    if dropped:
                        st.markdown("**🔴 Out of Best 18:**")
                        for n in sorted(dropped, key=lambda x: before_starters[x][1], reverse=True):
                            pos, sc = before_starters[n]
                            st.markdown(f"- `{pos}` {n} ({sc:.1f})")
                    if shifted:
                        st.markdown("**🔀 DPP Shift:**")
                        for n in shifted:
                            st.markdown(f"- **{n}**: `{before_starters[n][0]}` ➔ `{after_starters[n][0]}`")

        # --- 5. OPTIONAL: COMMIT TRADE PERMANENTLY ---
        with st.expander("💾 Optional: Apply This Trade Permanently to Saved Rosters", expanded=False):
            st.warning("Only use this if the trade has officially gone through and you want to update your local database before your next Tank Mania CSV export.")
            confirm_commit = st.checkbox("Confirm: overwrite my saved team lists and draft pick ledger with this trade.", key="confirm_trade_commit")
            if st.button("Apply Trade to Saved Database", type="primary", disabled=not confirm_commit):
                m_df = st.session_state["master_df"].copy()
                moved_pids = set()
                for pid, src, dst in player_moves:
                    m_df.loc[m_df["player_id"] == pid, "owner"] = dst
                    moved_pids.add(pid)

                st.session_state["master_df"] = m_df
                st.session_state["draft_ledger"] = sim_ledger

                if moved_pids:
                    overrides = cfg.get("manual_starter_overrides", {})
                    for key in list(overrides.keys()):
                        for pid in list(overrides[key].keys()):
                            if pid in moved_pids:
                                del overrides[key][pid]
                    save_settings(cfg)

                save_projections(m_df)
                save_draft_ledger(sim_ledger)
                st.session_state["_ed_ver"] += 1
                st.toast(f"✅ Trade applied and saved to {STORAGE_LABEL}!")
                st.rerun()

# ------------------------------------------
# TAB 4: TRADE VALUE CALCULATOR & COMPARISON
# ------------------------------------------
with tab4:
    st.markdown(f"### ⚖️ Trade Value Index & Player Comparison  `{val_profile}`")
    st.caption("0–100 index combining 4-year positional VORP (scarcity across 5-7-1-5), DPP flexibility, youth runway, and draft pick discounting. Change the Valuation Window in the left sidebar.")

    sub_cmp, sub_calc, sub_board = st.tabs([
        "🆚 Player Comparison",
        "🧮 Package Value Calculator",
        "🏆 Big Board & Pick Values",
    ])

    # Build lookup labels for all players
    sorted_all = master_df.sort_values("TV_Index", ascending=False).reset_index(drop=True)
    sorted_all["Overall_Rank"] = sorted_all.index + 1
    pid_to_full_label = {
        r["player_id"]: f"#{int(r['Overall_Rank'])} {r['name']} ({r['position']} • {r['owner']} • TV {float(r['TV_Index']):.1f})"
        for _, r in sorted_all.iterrows()
    }

    # --- SUB-TAB A: PLAYER COMPARISON ---
    with sub_cmp:
        default_cmp = [p for p in ["Harley Reid", "Chad Warner", "Nick Daicos"] if p in pid_to_full_label]
        if len(default_cmp) < 2:
            default_cmp = sorted_all["player_id"].head(2).tolist()

        cmp_pids = st.multiselect(
            "Select 2 to 4 Players to Compare Head-to-Head:",
            options=list(pid_to_full_label.keys()),
            default=default_cmp,
            max_selections=4,
            format_func=lambda pid: pid_to_full_label[pid],
        )

        if len(cmp_pids) < 1:
            st.info("Select at least one player above to inspect and compare.")
        else:
            cmp_df = sorted_all[sorted_all["player_id"].isin(cmp_pids)].copy()
            cmp_cols = st.columns(len(cmp_df))
            cmp_palette = ["#2563EB", "#10B981", "#F59E0B", "#EF4444"]

            for idx_p, (_, prow) in enumerate(cmp_df.iterrows()):
                avg_4yr = np.mean([float(prow[f"Proj_Y{y}"]) for y in range(1, 5)])
                with cmp_cols[idx_p]:
                    with st.container(border=True):
                        st.markdown(f"<h4 style='color:{cmp_palette[idx_p]}; margin-bottom:2px;'>{prow['name']}</h4>", unsafe_allow_html=True)
                        st.caption(f"{prow['owner']} • {prow['team']} • {prow['position']} • Age {int(prow['age'])}")
                        st.metric("Trade Value Index", f"{float(prow['TV_Index']):.1f} / 100", delta=f"Rank #{int(prow['Overall_Rank'])}")
                        st.caption(f"4-Yr Avg: **{avg_4yr:.1f}** pts/gm")

            # 4-Year Projection Curve Comparison
            fig_cmp = build_player_compare_fig(cmp_df, pos_baselines)
            st.plotly_chart(fig_cmp, width="stretch", config=PLOTLY_CONFIG, theme=None)

            # Side-by-side table
            cmp_tbl = cmp_df[["Overall_Rank", "name", "owner", "position", "age", "TV_Index", "Proj_Y1", "Proj_Y2", "Proj_Y3", "Proj_Y4"]].copy()
            cmp_tbl["4Yr_Avg"] = cmp_tbl[["Proj_Y1", "Proj_Y2", "Proj_Y3", "Proj_Y4"]].mean(axis=1).round(1)
            st.dataframe(cmp_tbl, hide_index=True, width="stretch")

    # --- SUB-TAB B: QUICK TRADE VALUE CALCULATOR ---
    with sub_calc:
        st.caption("Quickly price any combination of players and draft picks on a unified 0–100 Trade Value scale.")
        calc_a, calc_b = st.columns(2)

        def render_value_package(side_label: str, accent: str, key_prefix: str):
            with st.container(border=True):
                st.markdown(f"<h4 style='color:{accent}; margin-bottom:6px;'>{side_label}</h4>", unsafe_allow_html=True)
                sel_players = st.multiselect(
                    "Players",
                    options=list(pid_to_full_label.keys()),
                    format_func=lambda pid: pid_to_full_label[pid],
                    key=f"{key_prefix}_players",
                )
                sel_picks = st.multiselect(
                    "Draft Picks",
                    options=PICK_COLS,
                    format_func=lambda c: f"{PICK_LABELS[c]} (TV {pick_tv_map[c]:.1f})",
                    key=f"{key_prefix}_picks",
                )
                # Allow multiples of the same pick round cleanly
                items = []
                for pid in sel_players:
                    r = sorted_all[sorted_all["player_id"] == pid].iloc[0]
                    items.append({"Asset": r["name"], "Type": f"{r['position']} (Age {int(r['age'])})", "TV": float(r["TV_Index"])})
                for pcol in sel_picks:
                    qty = st.number_input(f"Qty: {PICK_LABELS[pcol]}", min_value=1, max_value=5, value=1, step=1, key=f"{key_prefix}_qty_{pcol}")
                    for q in range(int(qty)):
                        items.append({"Asset": f"{PICK_LABELS[pcol]} Pick", "Type": "Draft Pick", "TV": float(pick_tv_map[pcol])})
                return items

        with calc_a:
            items_a = render_value_package("Package A Receives", "#2563EB", "calcA")
        with calc_b:
            items_b = render_value_package("Package B Receives", "#10B981", "calcB")

        tot_a = sum(x["TV"] for x in items_a)
        tot_b = sum(x["TV"] for x in items_b)

        if tot_a == 0 and tot_b == 0:
            st.info("Add players or draft picks to Package A and Package B above to evaluate trade fairness.")
        else:
            gap = tot_a - tot_b
            pct_diff = abs(gap) / max(tot_a, tot_b, 1.0) * 100.0
            if pct_diff <= 8.0:
                verdict = "✅ Balanced / Fair Value"
            elif gap > 0:
                verdict = f"🔵 Favors Package A (+{gap:.1f} TV)"
            else:
                verdict = f"🟢 Favors Package B (+{abs(gap):.1f} TV)"

            v1, v2, v3 = st.columns(3)
            v1.metric("Package A Value", f"{tot_a:.1f} TV")
            v2.metric("Package B Value", f"{tot_b:.1f} TV")
            v3.metric("Verdict", verdict, delta=f"{pct_diff:.1f}% gap")

            # Visual Balance Bar
            fig_bar = build_balance_bar_fig(tot_a, tot_b)
            st.plotly_chart(fig_bar, width="stretch", config=PLOTLY_STATIC_CONFIG, theme=None)

            bd_a, bd_b = st.columns(2)
            with bd_a:
                if items_a:
                    st.dataframe(pd.DataFrame(items_a), hide_index=True, width="stretch")
            with bd_b:
                if items_b:
                    st.dataframe(pd.DataFrame(items_b), hide_index=True, width="stretch")

    # --- SUB-TAB C: BIG BOARD & PICK VALUE CHART ---
    with sub_board:
        st.markdown("#### 🎫 Draft Pick Trade Value Chart")
        pick_grid_rows = []
        for dy in [1, 2, 3]:
            pick_grid_rows.append({
                "Draft Year": f"Year {dy} Draft",
                "Round 1 TV": pick_tv_map[f"Y{dy}_R1"],
                "Round 2 TV": pick_tv_map[f"Y{dy}_R2"],
                "Round 3 TV": pick_tv_map[f"Y{dy}_R3"],
            })
        st.dataframe(pd.DataFrame(pick_grid_rows), hide_index=True, width="stretch")

        st.markdown("#### 🏆 League Trade Value Big Board")
        bf1, bf2, bf3 = st.columns([2, 1, 1])
        with bf1:
            bb_search = st.text_input("Search Big Board:", placeholder="Player name...", key="bb_search")
        with bf2:
            bb_pos = st.selectbox("Position", ["All", "DEF", "MID", "RUC", "FWD"], key="bb_pos")
        with bf3:
            bb_owner = st.selectbox("Club", ["All"] + all_teams + ["Free Agent"], key="bb_owner")

        bb_df = sorted_all.copy()
        if bb_search.strip():
            bb_df = bb_df[bb_df["name"].str.contains(bb_search.strip(), case=False, na=False)]
        if bb_pos != "All":
            bb_df = bb_df[bb_df["position"].apply(lambda x: is_elig(x, bb_pos))]
        if bb_owner != "All":
            bb_df = bb_df[bb_df["owner"] == bb_owner]

        st.dataframe(
            bb_df[["Overall_Rank", "name", "team", "owner", "position", "age", "TV_Index", "Proj_Y1", "Proj_Y2", "Proj_Y3", "Proj_Y4"]].head(150),
            hide_index=True,
            width="stretch",
            column_config={
                "Overall_Rank": st.column_config.NumberColumn("#", width="small"),
                "TV_Index": st.column_config.ProgressColumn("Trade Value", min_value=0.0, max_value=100.0, format="%.1f"),
                "Proj_Y1": st.column_config.NumberColumn("Y1", format="%.1f"),
                "Proj_Y2": st.column_config.NumberColumn("Y2", format="%.1f"),
                "Proj_Y3": st.column_config.NumberColumn("Y3", format="%.1f"),
                "Proj_Y4": st.column_config.NumberColumn("Y4", format="%.1f"),
            },
        )

# ------------------------------------------
# TAB 5: FREE AGENTS & ALL PLAYERS
# ------------------------------------------
with tab5:
    st.markdown("### 🔎 Free Agents & League-Wide Projection Editor")
    st.caption("Edit and save projections for Free Agents or search across all players. Saved projections carry straight onto a team list if they are signed or drafted.")

    f1, f2 = st.columns([2, 1])
    with f1:
        search_q = st.text_input("Search player name:", placeholder="e.g., Max King, Harley Reid...")
    with f2:
        pool_filter = st.selectbox("Filter Pool:", ["Free Agents Only", "All Players"])

    pool_df = master_df.copy()
    if pool_filter == "Free Agents Only":
        pool_df = pool_df[pool_df["owner"] == "Free Agent"]
    if search_q.strip():
        pool_df = pool_df[pool_df["name"].str.contains(search_q.strip(), case=False, na=False)]

    pool_source = (
        pool_df.sort_values("Proj_Y1", ascending=False)
        [["player_id", "name", "team", "owner", "position", "age", "TV_Index", "Proj_Y1", "Proj_Y2", "Proj_Y3", "Proj_Y4", "Custom_Lock"]]
        .head(100)
        .reset_index(drop=True)
    )

    pool_ed_key = f"pool_ed_{pool_filter}_{search_q}_v{st.session_state['_ed_ver']}"
    edited_pool = st.data_editor(
        pool_source,
        hide_index=True,
        width="stretch",
        column_order=["name", "team", "owner", "position", "age", "TV_Index", "Proj_Y1", "Proj_Y2", "Proj_Y3", "Proj_Y4", "Custom_Lock"],
        column_config={
            "name": st.column_config.TextColumn("Player", disabled=True),
            "team": st.column_config.TextColumn("AFL", disabled=True, width="small"),
            "owner": st.column_config.TextColumn("Owner", disabled=True),
            "position": st.column_config.TextColumn("Pos / DPP", width="small"),
            "age": st.column_config.NumberColumn("Age", disabled=True, width="small"),
            "TV_Index": st.column_config.NumberColumn("TV", format="%.1f", disabled=True, width="small"),
            "Proj_Y1": st.column_config.NumberColumn("Y1", format="%.1f", min_value=0.0, max_value=200.0, step=0.5),
            "Proj_Y2": st.column_config.NumberColumn("Y2", format="%.1f", min_value=0.0, max_value=200.0, step=0.5),
            "Proj_Y3": st.column_config.NumberColumn("Y3", format="%.1f", min_value=0.0, max_value=200.0, step=0.5),
            "Proj_Y4": st.column_config.NumberColumn("Y4", format="%.1f", min_value=0.0, max_value=200.0, step=0.5),
            "Custom_Lock": st.column_config.CheckboxColumn("🔒 Lock"),
        },
        key=pool_ed_key,
    )

    pool_edits = st.session_state.get(pool_ed_key, {}).get("edited_rows", {})
    if pool_edits:
        pool_changed = False
        master_ref = st.session_state["master_df"].copy()

        for row_idx_raw, col_changes in pool_edits.items():
            row_idx = int(row_idx_raw)
            if row_idx < 0 or row_idx >= len(pool_source):
                continue
            old_r = pool_source.iloc[row_idx]
            pid = old_r["player_id"]
            mask = master_ref["player_id"] == pid
            if not mask.any():
                continue

            proj_or_pos_changed = False
            lock_changed = False

            if "position" in col_changes and col_changes["position"] is not None:
                new_pos = str(col_changes["position"]).strip().upper()
                if new_pos and new_pos != str(old_r["position"]).strip().upper():
                    master_ref.loc[mask, "position"] = new_pos
                    proj_or_pos_changed = True

            for c in ["Proj_Y1", "Proj_Y2", "Proj_Y3", "Proj_Y4"]:
                if c in col_changes and col_changes[c] is not None:
                    new_val = round(float(col_changes[c]), 1)
                    if new_val != round(float(old_r[c]), 1):
                        master_ref.loc[mask, c] = new_val
                        proj_or_pos_changed = True

            if "Custom_Lock" in col_changes and col_changes["Custom_Lock"] is not None:
                new_lock = bool(col_changes["Custom_Lock"])
                if new_lock != bool(old_r["Custom_Lock"]):
                    master_ref.loc[mask, "Custom_Lock"] = new_lock
                    lock_changed = True

            if proj_or_pos_changed:
                master_ref.loc[mask, "Custom_Lock"] = True
                pool_changed = True
            elif lock_changed:
                pool_changed = True

        st.session_state["_ed_ver"] += 1
        if pool_changed:
            st.session_state["master_df"] = master_ref
            save_projections(master_ref)
            st.toast("✅ Saved Free Agent / Player projections!")
        st.rerun()
