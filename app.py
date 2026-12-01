import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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
# CUSTOM CSS (DESKTOP + MOBILE FRIENDLY)
# ==========================================
st.markdown("""
<style>
    div[data-testid="metric-container"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 12px 14px;
        border-radius: 10px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 16px;
        overflow-x: auto;
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        white-space: nowrap;
        background-color: transparent;
        padding-top: 8px;
        padding-bottom: 8px;
    }
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1.5rem;
            padding-left: 0.75rem;
            padding-right: 0.75rem;
        }
        div[data-testid="metric-container"] {
            padding: 10px 12px;
        }
        h1 { font-size: 1.6rem !important; }
        h3 { font-size: 1.15rem !important; }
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

def sync_roster_with_saved(saved_df: pd.DataFrame, incoming_raw_df: pd.DataFrame, mult_fn):
    """
    Preserves ALL saved projections (Proj_Y1..Y4) and positions for existing players.
    ONLY updates team list ('owner') plus AFL club/age metadata.
    Brand-new players (e.g. newly drafted rookies) get auto-projected from sliders.
    """
    incoming_df = make_player_ids(incoming_raw_df)
    incoming_df["owner"] = incoming_df["owner"].fillna("Free Agent").astype(str).str.strip()
    incoming_df["position"] = incoming_df["position"].fillna("MID").astype(str).str.strip()
    incoming_df["age"] = pd.to_numeric(incoming_df["age"], errors="coerce").fillna(18).astype(int)
    incoming_df["projAvg"] = pd.to_numeric(incoming_df["projAvg"], errors="coerce").fillna(0.0)

    saved_by_id = saved_df.set_index("player_id").to_dict("index")
    plain_counts = saved_df["name"].astype(str).str.strip().value_counts()
    unique_saved_by_name = {
        str(row["name"]).strip(): row["player_id"]
        for _, row in saved_df.iterrows()
        if plain_counts[str(row["name"]).strip()] == 1
    }

    trades, fa_signings, delistings, new_players, removed_players = [], [], [], [], []
    matched_saved_ids = set()
    synced_rows = []
    moved_player_ids = set()

    for _, inc_row in incoming_df.iterrows():
        pid = inc_row["player_id"]
        pname = str(inc_row["name"]).strip()
        pteam = str(inc_row["team"]).strip().upper()
        new_owner = str(inc_row["owner"]).strip()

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
                "position": str(inc_row["position"]).strip(),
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
        "new_players": new_players,
        "removed_players": removed_players,
        "moved_ids": moved_player_ids,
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

# ==========================================
# SLEEK CHART THEME ENGINE
# ==========================================
def setup_sleek_plot(figsize=(9.5, 5.2)):
    fig, ax = plt.subplots(figsize=figsize, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#CBD5E1")
        ax.spines[spine].set_linewidth(1.2)
    ax.tick_params(colors="#64748B", labelsize=9)
    ax.grid(True, linestyle="--", color="#E2E8F0", alpha=0.8, zorder=0)
    return fig, ax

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
            if st.button("🔄 Sync Roster (Keep Saved Projections)", type="primary", width="stretch"):
                synced_df, changelog = sync_roster_with_saved(
                    st.session_state["master_df"], raw_incoming, get_multiplier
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
                if moved:
                    overrides = cfg.get("manual_starter_overrides", {})
                    for key in list(overrides.keys()):
                        for pid in list(overrides[key].keys()):
                            if pid in moved:
                                del overrides[key][pid]
                    save_settings(cfg)

                save_projections(synced_df)
                st.toast("Roster synced! All saved projections preserved.")
                st.rerun()

            if is_backup_csv(raw_incoming):
                if st.button("📥 Restore Backup (Load All Projections)", width="stretch"):
                    restored = init_projections_from_csv(raw_incoming, get_multiplier)
                    st.session_state["master_df"] = restored
                    save_projections(restored)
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
    total_changes = sum(len(log[k]) for k in ["trades", "fa_signings", "delistings", "new_players", "removed_players"])
    with st.expander(f"🔄 Last Roster Sync Summary ({total_changes} movements detected)", expanded=True):
        if total_changes == 0:
            st.success("No team list changes detected — all rosters match your saved file.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                if log["trades"]:
                    st.markdown("**🔁 Trades**")
                    for item in log["trades"]: st.markdown(f"- {item}")
                if log["fa_signings"]:
                    st.markdown("**✍️ Free Agent Signings / Drafted**")
                    for item in log["fa_signings"]: st.markdown(f"- {item}")
                if log["new_players"]:
                    st.markdown("**🆕 Brand-New Players Added**")
                    for item in log["new_players"]: st.markdown(f"- {item}")
            with c2:
                if log["delistings"]:
                    st.markdown("**📤 Delistings to Free Agency**")
                    for item in log["delistings"]: st.markdown(f"- {item}")
                if log["removed_players"]:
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

    def plot_matrix(year_idx):
        fig, ax = setup_sleek_plot()
        x, y = res_df[f"Y{year_idx}_Age"], res_df[f"Y{year_idx}_Score"]
        x_pad = max((x.max() - x.min()) * 0.05, 0.3)
        y_pad = max((y.max() - y.min()) * 0.06, 15)

        ax.text(x.min(), y.max() + y_pad * 0.3, "YOUTH POWERHOUSES", fontsize=9, color="#10B981", fontweight="bold", alpha=0.9)
        ax.text(x.max(), y.max() + y_pad * 0.3, "WIN-NOW VETERANS", fontsize=9, color="#F59E0B", fontweight="bold", alpha=0.9, ha="right")
        ax.text(x.min(), y.min() - y_pad * 0.3, "REBUILDING SQUADS", fontsize=9, color="#8B5CF6", fontweight="bold", alpha=0.9)
        ax.text(x.max(), y.min() - y_pad * 0.3, "AGING CONCERNS", fontsize=9, color="#EF4444", fontweight="bold", alpha=0.9, ha="right")

        ax.scatter(x, y, s=150, c="#3B82F6", edgecolors="#1E3A8A", linewidth=1.5, zorder=3)
        ax.axvline(x.mean(), color="#94A3B8", linestyle="--", alpha=0.6, zorder=1)
        ax.axhline(y.mean(), color="#94A3B8", linestyle="--", alpha=0.6, zorder=1)

        bbox_props = dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec="#CBD5E1", alpha=0.85)
        for _, row in res_df.iterrows():
            ax.annotate(
                row["Team"],
                (row[f"Y{year_idx}_Age"], row[f"Y{year_idx}_Score"]),
                xytext=(8, 4), textcoords="offset points", fontsize=8, color="#334155", bbox=bbox_props, zorder=4
            )

        ax.set_xlim(x.min() - x_pad, x.max() + x_pad * 2.2)
        ax.set_ylim(y.min() - y_pad, y.max() + y_pad)
        ax.set_title(f"Year {year_idx} Contention Matrix", fontsize=14, fontweight="bold", color="#0F172A", pad=14)
        ax.set_xlabel(f"Average Age (Starting 18) — Year {year_idx}", fontsize=10, color="#475569", labelpad=8)
        ax.set_ylabel("Projected Best 18 Score", fontsize=10, color="#475569", labelpad=8)
        return fig

    for tab_m, yr_i in [(mat_y1, 1), (mat_y2, 2), (mat_y3, 3), (mat_y4, 4)]:
        with tab_m:
            fig_m = plot_matrix(yr_i)
            st.pyplot(fig_m, width="stretch")
            plt.close(fig_m)

    with mat_mig:
        default_hl = ["PittsBURGE Steelers"] if "PittsBURGE Steelers" in all_teams else all_teams[:1]
        hl_teams = st.multiselect("Highlight Team Trajectories:", all_teams, default=default_hl)

        fig_mig, ax_mig = setup_sleek_plot()
        x_m, y_m = res_df["Y1_Age"].mean(), res_df["Y1_Score"].mean()
        ax_mig.axvline(x_m, color="#94A3B8", linestyle="--", alpha=0.5)
        ax_mig.axhline(y_m, color="#94A3B8", linestyle="--", alpha=0.5)

        palette = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#EC4899"]
        color_idx = 0
        for _, row in res_df.iterrows():
            t = row["Team"]
            is_hl = (t in hl_teams) or (len(hl_teams) == 0)
            if is_hl:
                color = palette[color_idx % len(palette)]
                color_idx += 1
                alpha, lw = 0.95, 2.5
            else:
                color = "#94A3B8"
                alpha, lw = 0.2, 1.0

            x1, y1, x4, y4 = row["Y1_Age"], row["Y1_Score"], row["Y4_Age"], row["Y4_Score"]
            ax_mig.annotate(
                "", xy=(x4, y4), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->,head_width=0.4,head_length=0.6", color=color, lw=lw, alpha=alpha)
            )
            ax_mig.scatter([x1], [y1], color=color, alpha=alpha, s=55, edgecolors="#FFFFFF", linewidth=1.2, zorder=3)
            ax_mig.scatter([x4], [y4], color=color, alpha=alpha, s=90, marker="s", edgecolors="#FFFFFF", linewidth=1.2, zorder=3)

            if is_hl:
                ax_mig.text(x1, y1 - 14, f"{t} (Y1)", fontsize=8, color="#64748B", ha="center")
                ax_mig.text(x4, y4 + 12, f"{t} (Y4)", fontsize=9, color="#0F172A", fontweight="bold", ha="center")

        ax_mig.plot([], [], marker="o", color="#64748B", ls="", label="Year 1 Start")
        ax_mig.plot([], [], marker="s", color="#64748B", ls="", label="Year 4 Projected")
        ax_mig.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9)
        ax_mig.set_title("Window Migration Matrix (Year 1 ➔ Year 4)", fontsize=14, fontweight="bold", color="#0F172A", pad=14)
        ax_mig.set_xlabel("Average Age (Starting 18)", fontsize=10, color="#475569")
        ax_mig.set_ylabel("Projected Best 18 Score", fontsize=10, color="#475569")
        st.pyplot(fig_mig, width="stretch")
        plt.close(fig_mig)

    with mat_traj:
        fig_tr, ax_tr = setup_sleek_plot()
        years = ["Year 1", "Year 2", "Year 3", "Year 4"]
        for _, row in res_df.iterrows():
            scores = [row[f"Y{y}_Score"] for y in range(1, 5)]
            if row["Team"] == "PittsBURGE Steelers":
                ax_tr.plot(years, scores, marker="o", label=row["Team"], linewidth=3.0, color="#2563EB", zorder=5)
            else:
                ax_tr.plot(years, scores, marker="o", label=row["Team"], alpha=0.45, linewidth=1.4)
        ax_tr.set_title("4-Year Best 18 Score Trajectory", fontsize=14, fontweight="bold", color="#0F172A", pad=14)
        ax_tr.set_ylabel("Projected Best 18 Score", fontsize=10, color="#475569")
        ax_tr.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8)
        st.pyplot(fig_tr, width="stretch")
        plt.close(fig_tr)

    st.markdown("### 🏆 Projected Ladder & Total Dynasty Value")
    ladder_display = res_df[
        ["Team", "Total_TV", "Y1_Rank", "Y1_Score", "Y2_Rank", "Y2_Score", "Y3_Rank", "Y3_Score", "Y4_Rank", "Y4_Score"]
    ].sort_values("Y1_Rank")
    st.dataframe(
        ladder_display,
        hide_index=True,
        width="stretch",
        column_config={
            "Total_TV": st.column_config.NumberColumn("Asset TV", format="%.1f", help="Combined Trade Value of all players + owned draft picks"),
            "Y1_Score": st.column_config.NumberColumn("Y1 Pts", format="%.1f"),
            "Y2_Score": st.column_config.NumberColumn("Y2 Pts", format="%.1f"),
            "Y3_Score": st.column_config.NumberColumn("Y3 Pts", format="%.1f"),
            "Y4_Score": st.column_config.NumberColumn("Y4 Pts", format="%.1f"),
            "Y1_Rank": st.column_config.NumberColumn("Y1 #"),
            "Y2_Rank": st.column_config.NumberColumn("Y2 #"),
            "Y3_Rank": st.column_config.NumberColumn("Y3 #"),
            "Y4_Rank": st.column_config.NumberColumn("Y4 #"),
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

    def render_position_card(title, data, color, target_count):
        with st.container(border=True):
            st.markdown(f"<h5 style='color:{color}; margin-bottom:4px;'>{title} ({len(data)}/{target_count})</h5>", unsafe_allow_html=True)
            if data.empty:
                st.caption("No players assigned.")
            for _, p in data.sort_values(view_col, ascending=False).iterrows():
                star_icon = "🌟 " if float(p[view_col]) >= 95 else ""
                lock_icon = " 🔒" if bool(p.get("Custom_Lock", False)) else ""
                st.markdown(f"**{float(p[view_col]):.1f}** • {star_icon}{p['name']}{lock_icon}")

    f_cols = st.columns(4)
    with f_cols[0]: render_position_card("DEFENDERS", starters[starters["Starter_Pos"] == "DEF"], "#3B82F6", 5)
    with f_cols[1]: render_position_card("MIDFIELDERS", starters[starters["Starter_Pos"] == "MID"], "#10B981", 7)
    with f_cols[2]: render_position_card("RUCKS", starters[starters["Starter_Pos"] == "RUC"], "#8B5CF6", 1)
    with f_cols[3]: render_position_card("FORWARDS", starters[starters["Starter_Pos"] == "FWD"], "#EF4444", 5)

    bench_str = ", ".join([f"{p['name']} ({float(p[view_col]):.1f})" for _, p in bench.iterrows()])
    st.caption(f"**Top Bench:** {bench_str if bench_str else 'None'}")

    with st.expander(f"🛠️ {selected_team} Draft Assets (Auto-Saved)", expanded=False):
        team_draft_mask = st.session_state["draft_ledger"]["Team"] == selected_team
        team_draft_df = st.session_state["draft_ledger"][team_draft_mask].reset_index(drop=True)
        edited_team_draft = st.data_editor(
            team_draft_df,
            hide_index=True,
            width="stretch",
            disabled=["Team"],
            key=f"draft_ed_{selected_team}",
        )
        if not edited_team_draft.equals(team_draft_df):
            st.session_state["draft_ledger"].loc[team_draft_mask, edited_team_draft.columns] = edited_team_draft.values
            save_draft_ledger(st.session_state["draft_ledger"])
            st.toast("Draft picks saved!")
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
        key=f"roster_ed_{selected_team}_{view_year}_{auto_optimize}",
    )

    changes_made = False
    manual_changes = False
    master_ref = st.session_state["master_df"]

    for i in range(len(edited_team)):
        old_r = editor_source.iloc[i]
        new_r = edited_team.iloc[i]
        pid = new_r["player_id"]

        if not auto_optimize and old_r["Starter_Pos"] != new_r["Starter_Pos"]:
            cfg.setdefault("manual_starter_overrides", {}).setdefault(override_key, {})[pid] = new_r["Starter_Pos"]
            manual_changes = True

        if not bool(old_r["Is_Pick"]):
            proj_changed = any(
                round(float(old_r[c]), 1) != round(float(new_r[c]), 1)
                for c in ["Proj_Y1", "Proj_Y2", "Proj_Y3", "Proj_Y4"]
            )
            pos_changed = str(old_r["position"]).strip() != str(new_r["position"]).strip()
            lock_changed = bool(old_r["Custom_Lock"]) != bool(new_r["Custom_Lock"])

            if proj_changed or pos_changed or lock_changed:
                mask = master_ref["player_id"] == pid
                master_ref.loc[mask, "position"] = str(new_r["position"]).strip().upper()
                master_ref.loc[mask, "Proj_Y1"] = round(float(new_r["Proj_Y1"]), 1)
                master_ref.loc[mask, "Proj_Y2"] = round(float(new_r["Proj_Y2"]), 1)
                master_ref.loc[mask, "Proj_Y3"] = round(float(new_r["Proj_Y3"]), 1)
                master_ref.loc[mask, "Proj_Y4"] = round(float(new_r["Proj_Y4"]), 1)
                if lock_changed and not (proj_changed or pos_changed):
                    master_ref.loc[mask, "Custom_Lock"] = bool(new_r["Custom_Lock"])
                else:
                    master_ref.loc[mask, "Custom_Lock"] = True
                changes_made = True

    if changes_made:
        st.session_state["master_df"] = master_ref
        save_projections(master_ref)
        st.toast("✅ Projections saved!")
    if manual_changes:
        save_settings(cfg)
        st.toast("✅ Lineup override saved!")
    if changes_made or manual_changes:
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
        st.markdown("### 📈 Before vs. After Trajectory Comparison")
        fig_sim, ax_sim = setup_sleek_plot(figsize=(10, 4.6))
        years_lbl = ["Year 1", "Year 2", "Year 3", "Year 4"]

        for club in involved_clubs:
            col_hex = club_colors[club]
            b_r = res_df[res_df["Team"] == club].iloc[0]
            a_r = after_res_df[after_res_df["Team"] == club].iloc[0]
            b_vals = [float(b_r[f"Y{y}_Score"]) for y in range(1, 5)]
            a_vals = [float(a_r[f"Y{y}_Score"]) for y in range(1, 5)]

            ax_sim.plot(years_lbl, b_vals, linestyle="--", marker="o", color=col_hex, alpha=0.4, linewidth=1.6, label=f"{club} (Before)")
            ax_sim.plot(years_lbl, a_vals, linestyle="-", marker="s", color=col_hex, alpha=0.95, linewidth=2.8, label=f"{club} (After)")
            ax_sim.fill_between(years_lbl, b_vals, a_vals, color=col_hex, alpha=0.07)

        ax_sim.set_title("Simulated Best 18 Score Trajectory (Dashed = Before, Solid = After)", fontsize=13, fontweight="bold", color="#0F172A", pad=12)
        ax_sim.set_ylabel("Projected Best 18 Score", fontsize=10, color="#475569")
        ax_sim.legend(loc="best", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8, ncol=len(involved_clubs))
        st.pyplot(fig_sim, width="stretch")
        plt.close(fig_sim)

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
                st.toast("✅ Trade applied and saved locally!")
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
            fig_cmp, ax_cmp = setup_sleek_plot(figsize=(9.5, 4.4))
            yr_labels = ["Year 1", "Year 2", "Year 3", "Year 4"]
            for idx_p, (_, prow) in enumerate(cmp_df.iterrows()):
                ys = [float(prow[f"Proj_Y{y}"]) for y in range(1, 5)]
                ax_cmp.plot(yr_labels, ys, marker="o", linewidth=2.8, color=cmp_palette[idx_p], label=f"{prow['name']} (TV {float(prow['TV_Index']):.1f})")
                for xi, yv in enumerate(ys):
                    ax_cmp.annotate(f"{yv:.1f}", (xi, yv), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=cmp_palette[idx_p], fontweight="bold")

            ax_cmp.set_title("4-Year Projected Scoring Trajectory", fontsize=13, fontweight="bold", color="#0F172A", pad=12)
            ax_cmp.set_ylabel("Projected Fantasy Average", fontsize=10, color="#475569")
            ax_cmp.legend(loc="best", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9)
            st.pyplot(fig_cmp, width="stretch")
            plt.close(fig_cmp)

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
            fig_bar, ax_bar = plt.subplots(figsize=(9, 1.3), facecolor="#FFFFFF")
            ax_bar.set_facecolor("#FFFFFF")
            total_both = max(tot_a + tot_b, 1.0)
            share_a = tot_a / total_both * 100.0
            share_b = tot_b / total_both * 100.0
            ax_bar.barh([0], [share_a], color="#2563EB", height=0.55)
            ax_bar.barh([0], [share_b], left=[share_a], color="#10B981", height=0.55)
            ax_bar.axvline(50, color="#FFFFFF", linestyle="--", linewidth=2)
            ax_bar.text(share_a / 2, 0, f"A: {tot_a:.1f} ({share_a:.0f}%)", va="center", ha="center", color="white", fontweight="bold", fontsize=10)
            ax_bar.text(share_a + share_b / 2, 0, f"B: {tot_b:.1f} ({share_b:.0f}%)", va="center", ha="center", color="white", fontweight="bold", fontsize=10)
            ax_bar.set_xlim(0, 100)
            ax_bar.axis("off")
            st.pyplot(fig_bar, width="stretch")
            plt.close(fig_bar)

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
        key=f"pool_ed_{pool_filter}_{search_q}",
    )

    pool_changed = False
    master_ref = st.session_state["master_df"]
    for i in range(len(edited_pool)):
        old_r = pool_source.iloc[i]
        new_r = edited_pool.iloc[i]
        pid = new_r["player_id"]

        proj_changed = any(
            round(float(old_r[c]), 1) != round(float(new_r[c]), 1)
            for c in ["Proj_Y1", "Proj_Y2", "Proj_Y3", "Proj_Y4"]
        )
        pos_changed = str(old_r["position"]).strip() != str(new_r["position"]).strip()
        lock_changed = bool(old_r["Custom_Lock"]) != bool(new_r["Custom_Lock"])

        if proj_changed or pos_changed or lock_changed:
            mask = master_ref["player_id"] == pid
            master_ref.loc[mask, "position"] = str(new_r["position"]).strip().upper()
            master_ref.loc[mask, "Proj_Y1"] = round(float(new_r["Proj_Y1"]), 1)
            master_ref.loc[mask, "Proj_Y2"] = round(float(new_r["Proj_Y2"]), 1)
            master_ref.loc[mask, "Proj_Y3"] = round(float(new_r["Proj_Y3"]), 1)
            master_ref.loc[mask, "Proj_Y4"] = round(float(new_r["Proj_Y4"]), 1)
            if lock_changed and not (proj_changed or pos_changed):
                master_ref.loc[mask, "Custom_Lock"] = bool(new_r["Custom_Lock"])
            else:
                master_ref.loc[mask, "Custom_Lock"] = True
            pool_changed = True

    if pool_changed:
        st.session_state["master_df"] = master_ref
        save_projections(master_ref)
        st.toast("✅ Saved Free Agent / Player projections!")
        st.rerun()
