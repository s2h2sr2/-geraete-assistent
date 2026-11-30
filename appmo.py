import streamlit as st
import requests
from bs4 import BeautifulSoup
from PIL import Image
import io
import urllib.parse
import numpy as np
import tensorflow as tf
from tensorflow import keras
import os

@st.cache_resource
def lade_geraete_modell():
    # Modell liegt direkt im Repo-Ordner "models/"
    modell_pfad = os.path.join(os.path.dirname(__file__), "models", "geraete_modell.h5")
    try:
        modell = keras.models.load_model(modell_pfad)
        return modell
    except Exception as e:
        st.error(f"❌ Modell nicht gefunden: {e}")
        return None
# ─────────────────────────────────────────────────────────────
# KONFIGURATION
# ─────────────────────────────────────────────────────────────

# Klassen – Reihenfolge muss exakt dem Training entsprechen!
# Prüfe mit: print(train_generator.class_indices)
GERAETE_KLASSEN = ["waschmaschine", "toaster", "kühlschrank", "airfryer"]

# GitHub Raw-URL zu deinem H5-Modell
# Ersetze USERNAME und REPO mit deinen echten Werten!
MODELL_URL = "https://raw.githubusercontent.com/s2h2sr2/-geraete-assistent/main/models/mein_model.h5"

# ─────────────────────────────────────────────────────────────
# GERÄTE-INFOS & HÄUFIGE PROBLEME (regelbasiert, kein Gemini)
# ─────────────────────────────────────────────────────────────

GERAETE_INFO = {
    "waschmaschine": {
        "emoji": "🫧",
        "beschreibung": "Waschmaschine",
        "haeufige_probleme": [
            "Schleudert nicht",
            "Wasser läuft nicht ab",
            "Fehlermeldung auf Display",
            "Macht komische Geräusche",
            "Tür lässt sich nicht öffnen",
        ],
        "basis_tipps": [
            "⚠️ **Sicherheit zuerst:** Strom ausschalten vor jeder Reparatur!",
            "Prüfe ob der Schlauch geknickt oder verstopft ist.",
            "Reinige den Filter regelmäßig (meist unten vorne hinter einer Klappe).",
            "Prüfe ob die Maschine waagerecht steht.",
            "Überlade die Maschine nicht – max. 80% der Trommel.",
        ]
    },
    "kühlschrank": {
        "emoji": "❄️",
        "beschreibung": "Kühlschrank",
        "haeufige_probleme": [
            "Kühlt nicht mehr richtig",
            "Macht Geräusche",
            "Eisbildung im Inneren",
            "Türdichtung defekt",
            "Wasser läuft aus",
        ],
        "basis_tipps": [
            "⚠️ **Sicherheit zuerst:** Stecker ziehen vor jeder Reparatur!",
            "Halte mindestens 5 cm Abstand zur Wand für Belüftung.",
            "Reinige die Kühlrippen hinten regelmäßig.",
            "Prüfe die Türdichtung auf Risse oder Undichtigkeiten.",
            "Stelle die Temperatur auf 4–7 °C (Kühlschrank) und -18 °C (Gefrierfach) ein.",
        ]
    },
    "toaster": {
        "emoji": "🍞",
        "beschreibung": "Toaster",
        "haeufige_probleme": [
            "Toast wird nicht ausgeworfen",
            "Toastet ungleichmäßig",
            "Heizt nicht auf",
            "Macht komische Geräusche",
            "Riecht verbrannt",
        ],
        "basis_tipps": [
            "⚠️ **Sicherheit zuerst:** Stecker ziehen vor jeder Reinigung!",
            "Leere die Krümelschublade regelmäßig – Brandgefahr!",
            "Führe niemals Metallgegenstände in den Toaster ein.",
            "Reinige den Toaster regelmäßig mit einem trockenen Tuch.",
            "Bei starkem Verbrennen: Sofort ausstecken, lüften.",
        ]
    },
    "airfryer": {
        "emoji": "🌀",
        "beschreibung": "Airfryer",
        "haeufige_probleme": [
            "Heizt nicht auf",
            "Lebensmittel werden nicht knusprig",
            "Macht Fehlermeldung",
            "Riecht komisch",
            "Korb lässt sich nicht herausziehen",
        ],
        "basis_tipps": [
            "⚠️ **Sicherheit zuerst:** Stecker ziehen nach dem Gebrauch!",
            "Reinige Korb und Schublade nach jeder Nutzung.",
            "Schüttele den Korb während des Garens für gleichmäßiges Ergebnis.",
            "Stelle den Airfryer auf einen hitzebeständigen, ebenen Untergrund.",
            "Verstopfe die Lüftungsschlitze nicht.",
        ]
    },
}

# Suchbegriffe pro Gerät für DuckDuckGo
SUCH_BEGRIFFE = {
    "waschmaschine": "Waschmaschine Reparatur Fehler beheben",
    "kühlschrank":   "Kühlschrank Reparatur Problem lösen",
    "toaster":       "Toaster Reparatur defekt beheben",
    "airfryer":      "Airfryer Reparatur Problem lösen",
}


# ─────────────────────────────────────────────────────────────
# MODELL LADEN
# ─────────────────────────────────────────────────────────────

@st.cache_resource
def lade_geraete_modell():
    """Lädt das H5-Modell von GitHub (nur einmal beim Start)."""
    try:
        with st.spinner("🔄 KI-Modell wird geladen ..."):
            response = requests.get(MODELL_URL, timeout=60)
            response.raise_for_status()
            modell_pfad = "/tmp/geraete_modell.h5"
            with open(modell_pfad, "wb") as f:
                f.write(response.content)
            modell = keras.models.load_model(modell_pfad)
        return modell
    except Exception as e:
        return None


# ─────────────────────────────────────────────────────────────
# HILFSFUNKTIONEN
# ─────────────────────────────────────────────────────────────

def geraet_erkennen(image: Image.Image, modell) -> tuple[str, float, list]:
    """
    Erkennt Gerät mit eigenem H5-Modell.
    Gibt (bestes_gerät, konfidenz%, alle_wahrscheinlichkeiten) zurück.
    """
    eingabe_groesse = (224, 224)
    img_resized = image.convert("RGB").resize(eingabe_groesse)
    img_array   = np.array(img_resized, dtype=np.float32) / 255.0
    img_array   = np.expand_dims(img_array, axis=0)

    vorhersage  = modell.predict(img_array, verbose=0)
    klasse_idx  = int(np.argmax(vorhersage[0]))
    konfidenz   = float(np.max(vorhersage[0])) * 100
    geraet      = GERAETE_KLASSEN[klasse_idx]

    # Alle Klassen mit Wahrscheinlichkeiten
    alle = [
        (GERAETE_KLASSEN[i], float(vorhersage[0][i]) * 100)
        for i in range(len(GERAETE_KLASSEN))
    ]
    alle.sort(key=lambda x: x[1], reverse=True)

    return geraet, konfidenz, alle


def duckduckgo_suche(suchanfrage: str, anzahl: int = 5) -> list[dict]:
    """Kostenlose Websuche über DuckDuckGo."""
    headers = {"User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )}
    encoded  = urllib.parse.quote_plus(suchanfrage)
    url      = f"https://html.duckduckgo.com/html/?q={encoded}&kl=de-de"
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
    except Exception:
        return []

    soup       = BeautifulSoup(response.text, "html.parser")
    ergebnisse = []
    for result in soup.select(".result"):
        titel_tag   = result.select_one(".result__title a")
        snippet_tag = result.select_one(".result__snippet")
        if not titel_tag:
            continue
        titel   = titel_tag.get_text(strip=True)
        link    = titel_tag.get("href", "")
        snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""
        if link.startswith("//duckduckgo.com/l/?uddg="):
            link_encoded = link.split("uddg=")[-1].split("&")[0]
            link = urllib.parse.unquote(link_encoded)
        if titel and link:
            ergebnisse.append({"titel": titel, "link": link, "snippet": snippet})
        if len(ergebnisse) >= anzahl:
            break
    return ergebnisse


def loesung_anzeigen(geraet: str, problem: str) -> tuple[str, list[dict]]:
    """
    Erstellt eine Lösung ohne KI:
    - Basis-Tipps aus der Datenbank
    - Ergänzt durch Web-Suchergebnisse
    """
    info = GERAETE_INFO.get(geraet, {})
    tipps = info.get("basis_tipps", [])

    # Online suchen
    suchbegriff = f"{geraet} {problem} Reparatur Lösung"
    suchbegriff = " ".join(suchbegriff.split()[:10])
    suchergebnisse = duckduckgo_suche(suchbegriff)

    return tipps, suchergebnisse


def cache_schluessel(geraet: str, problem: str) -> str:
    return f"{geraet.strip().lower()}|||{problem.strip().lower()}"

def cache_speichern(schluessel: str, tipps: list, quellen: list[dict]):
    if "lösungs_cache" not in st.session_state:
        st.session_state["lösungs_cache"] = {}
    st.session_state["lösungs_cache"][schluessel] = {"tipps": tipps, "quellen": quellen}

def cache_laden(schluessel: str) -> dict | None:
    return st.session_state.get("lösungs_cache", {}).get(schluessel, None)


# ─────────────────────────────────────────────────────────────
# SEITEN-KONFIGURATION
# ─────────────────────────────────────────────────────────────

st.set_page_config(page_title="Easy-Fix", page_icon="🔧", layout="wide")

# ─────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Arvo:wght@400;700&family=Pacifico&display=swap');

html, body, [class*="css"] {
    font-family: 'Arvo', serif !important;
    background-color: #EFF5FF !important;
    color: #1a1a2e !important;
}
.easy-fix-title {
    font-family: 'Pacifico', cursive !important;
    font-size: 3.2rem !important;
    color: #FF914D !important;
    text-align: center;
    letter-spacing: 2px;
    margin-bottom: 0.2rem;
}
[data-testid="stSidebar"] {
    background-color: #C3D8FF !important;
    padding: 1.5rem 1rem;
}
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    font-family: 'Arvo', serif !important;
    color: #FF914D !important;
}
[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    background-color: #FF914D !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Arvo', serif !important;
    font-weight: 700 !important;
    margin-bottom: 0.4rem;
}
.card {
    background-color: white;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    border-left: 4px solid #FF914D;
    font-family: 'Arvo', serif;
}
.card h4 { color: #FF914D; margin-top: 0; }
.stButton > button {
    background-color: #FF914D !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Arvo', serif !important;
    font-weight: 700 !important;
    padding: 0.5rem 1.5rem !important;
}
.stButton > button:hover { background-color: #e07a35 !important; }
.tag {
    display: inline-block;
    background-color: #EFF5FF;
    border: 1.5px solid #C3D8FF;
    border-radius: 20px;
    padding: 0.2rem 0.8rem;
    margin: 0.2rem;
    font-size: 0.85rem;
    font-family: 'Arvo', serif;
    color: #1a1a2e;
}
.konfidenz-box {
    background-color: #EFF5FF;
    border: 2px solid #C3D8FF;
    border-radius: 10px;
    padding: 1rem 1.5rem;
    margin: 0.5rem 0 1rem 0;
    font-family: 'Arvo', serif;
}
.tipp-box {
    background-color: white;
    border-radius: 10px;
    padding: 0.8rem 1.2rem;
    margin: 0.4rem 0;
    box-shadow: 0 1px 4px rgba(0,0,0,0.07);
    border-left: 3px solid #C3D8FF;
    font-family: 'Arvo', serif;
}
.problem-btn > button {
    background-color: #EFF5FF !important;
    color: #1a1a2e !important;
    border: 2px solid #C3D8FF !important;
    font-weight: 400 !important;
}
.problem-btn > button:hover {
    border-color: #FF914D !important;
    color: #FF914D !important;
}
hr { border-color: #C3D8FF !important; }
textarea, input {
    font-family: 'Arvo', serif !important;
    border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────

defaults = {
    "ansicht": "home",
    "zuletzt_gesucht": [],
    "upload_modal_offen": False,
    "erkanntes_geraet": None,
    "geraet_konfidenz": None,
    "alle_wahrscheinlichkeiten": [],
    "aktive_frage": None,
    "aktives_problem": None,
    "problem_input_wert": "",
    "loesung_tipps": [],
    "loesung_quellen": [],
    "oft_gefragt": [
        "Waschmaschine schleudert nicht",
        "Kühlschrank kühlt nicht mehr richtig",
        "Spülmaschine läuft nicht ab",
        "Toaster toastet ungleichmäßig",
        "Airfryer heizt nicht auf",
    ],
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# Modell laden
geraete_modell = lade_geraete_modell()


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<div class="easy-fix-title">Easy-Fix</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### 👤 Navigation")
    if st.button("Profil"):
        st.session_state["ansicht"] = "profil"
        st.session_state["upload_modal_offen"] = False
    if st.button("Historie"):
        st.session_state["ansicht"] = "historie"
        st.session_state["upload_modal_offen"] = False
    if st.button("Einstellungen"):
        st.session_state["ansicht"] = "einstellungen"
        st.session_state["upload_modal_offen"] = False

    st.markdown("---")
    st.markdown("### 🔥 Oft gefragt")
    for frage in st.session_state["oft_gefragt"]:
        st.markdown(f'<span class="tag">❓ {frage}</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🕐 Zuletzt gesucht")
    if st.session_state["zuletzt_gesucht"]:
        for eintrag in reversed(st.session_state["zuletzt_gesucht"][-5:]):
            st.markdown(f'<span class="tag">🔍 {eintrag}</span>', unsafe_allow_html=True)
    else:
        st.caption("Noch keine Suchen.")

    # Modell-Status anzeigen
    st.markdown("---")
    if geraete_modell is not None:
        st.success("✅ KI-Modell geladen")
    else:
        st.error("❌ Modell nicht geladen")
        st.caption("Prüfe die GitHub-URL in MODELL_URL")


# ─────────────────────────────────────────────────────────────
# HAUPTBEREICH
# ─────────────────────────────────────────────────────────────

st.markdown('<div class="easy-fix-title">Easy-Fix 🔧</div>', unsafe_allow_html=True)
st.markdown(
    '<p style="text-align:center; font-family: Arvo, serif; color:#555; margin-bottom:0.5rem;">'
    'Fotografiere dein Gerät – die KI findet die Lösung.</p>',
    unsafe_allow_html=True
)
st.markdown("---")

ansicht = st.session_state.get("ansicht", "home")

# ── PROFIL ──────────────────────────────────────────────────
if ansicht == "profil":
    st.markdown("## 👤 Profil")
    st.markdown('<div class="card"><h4>Dein Profil</h4><p>Gespeicherte Geräte erscheinen hier.</p></div>', unsafe_allow_html=True)
    if st.button("← Zurück"):
        st.session_state["ansicht"] = "home"

# ── HISTORIE ────────────────────────────────────────────────
elif ansicht == "historie":
    st.markdown("## 🕐 Suchverlauf")
    cache = st.session_state.get("lösungs_cache", {})
    if cache:
        for key, val in cache.items():
            geraet_teil, problem_teil = key.split("|||")
            info = GERAETE_INFO.get(geraet_teil, {})
            emoji = info.get("emoji", "🔧")
            st.markdown(
                f'<div class="card"><h4>{emoji} {geraet_teil.title()}</h4>'
                f'<p><b>Problem:</b> {problem_teil}</p></div>',
                unsafe_allow_html=True
            )
            with st.expander("Lösung anzeigen"):
                for tipp in val.get("tipps", []):
                    st.markdown(f'<div class="tipp-box">{tipp}</div>', unsafe_allow_html=True)
                if val.get("quellen"):
                    st.markdown("**🔗 Web-Quellen:**")
                    for q in val["quellen"]:
                        st.markdown(f"- [{q['titel']}]({q['link']})")
    else:
        st.info("Noch keine gespeicherten Lösungen.")
    if st.button("← Zurück"):
        st.session_state["ansicht"] = "home"

# ── EINSTELLUNGEN ────────────────────────────────────────────
elif ansicht == "einstellungen":
    st.markdown("## ⚙️ Einstellungen")
    if st.button("🗑️ Alle gespeicherten Lösungen löschen"):
        st.session_state["lösungs_cache"] = {}
        st.session_state["zuletzt_gesucht"] = []
        st.success("Cache geleert!")
    if st.button("← Zurück"):
        st.session_state["ansicht"] = "home"

# ── HAUPTSEITE ───────────────────────────────────────────────
else:
    col_links, col_rechts = st.columns([1, 2], gap="large")

    # ══════════════════════════════════════════════
    # LINKE SPALTE
    # ══════════════════════════════════════════════
    with col_links:
        st.markdown("### 🔥 Oft gefragt")
        for frage in st.session_state["oft_gefragt"]:
            if st.button(f"❓ {frage}", key=f"frage_{frage}", use_container_width=True):
                st.session_state["aktive_frage"] = frage
                st.session_state["aktives_problem"] = None
                st.session_state["upload_modal_offen"] = False
                st.session_state["erkanntes_geraet"] = None
                st.session_state["loesung_tipps"] = []
                st.session_state["loesung_quellen"] = []

        st.markdown("---")
        if st.button("📷 Foto hochladen & Problem beschreiben", use_container_width=True):
            st.session_state["upload_modal_offen"] = not st.session_state["upload_modal_offen"]
            st.session_state["aktive_frage"] = None
            st.session_state["aktives_problem"] = None

    # ══════════════════════════════════════════════
    # RECHTE SPALTE
    # ══════════════════════════════════════════════
    with col_rechts:

        # ── FALL 1: Upload offen ───────────────────
        if st.session_state["upload_modal_offen"]:
            st.markdown("### 📷 Gerät fotografieren & Problem beschreiben")

            uploaded_file = st.file_uploader(
                "Lade ein Foto deines Geräts hoch (JPG, PNG, WEBP):",
                type=["jpg", "jpeg", "png", "webp"],
                key="foto_upload"
            )

            def problem_geaendert():
                st.session_state["problem_input_wert"] = st.session_state["problem_input"]

            st.text_area(
                "Was ist das Problem?",
                placeholder=(
                    "z. B. 'Schleudert nicht mehr.'\n"
                    "z. B. 'Kühlt nicht richtig.'"
                ),
                height=100,
                key="problem_input",
                value=st.session_state["problem_input_wert"],
                on_change=problem_geaendert
            )

            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                analyse_btn = st.button("🚀 Gerät erkennen & Lösung suchen",
                                        use_container_width=True, type="primary")
            with col_btn2:
                if st.button("✖ Schließen", use_container_width=True):
                    st.session_state["upload_modal_offen"] = False
                    st.session_state["problem_input_wert"] = ""
                    st.rerun()

            if analyse_btn:
                problem_text = st.session_state["problem_input_wert"]
                if not uploaded_file:
                    st.warning("⚠️ Bitte zuerst ein Foto hochladen.")
                elif not problem_text.strip():
                    st.warning("⚠️ Bitte das Problem beschreiben.")
                elif geraete_modell is None:
                    st.error("❌ KI-Modell nicht verfügbar. Prüfe die MODELL_URL.")
                else:
                    image = Image.open(uploaded_file)
                    st.image(image, caption="Dein Gerät", use_container_width=True)

                    # ── Schritt 1: Gerät erkennen ──────────────
                    with st.spinner("🤖 Schritt 1: KI-Modell erkennt das Gerät ..."):
                        try:
                            geraet, konfidenz, alle = geraet_erkennen(image, geraete_modell)
                            st.session_state["erkanntes_geraet"]         = geraet
                            st.session_state["geraet_konfidenz"]         = konfidenz
                            st.session_state["alle_wahrscheinlichkeiten"] = alle
                        except Exception as e:
                            st.error(f"Fehler bei der Geräteerkennung: {e}")
                            st.stop()

                    info  = GERAETE_INFO.get(geraet, {})
                    emoji = info.get("emoji", "🔧")

                    st.success("✅ Gerät erkannt!")
                    st.markdown("### 🏷️ Erkanntes Gerät:")
                    st.markdown(f"""
<div class="konfidenz-box">
    <h2 style="color:#FF914D; margin:0;">{emoji} {geraet.upper()}</h2>
    <p style="margin:0.3rem 0 0 0; color:#555;">
        Konfidenz: <b>{konfidenz:.1f}%</b>
    </p>
</div>
""", unsafe_allow_html=True)

                    # Alle Wahrscheinlichkeiten anzeigen
                    with st.expander("📊 Alle Erkennungswerte anzeigen"):
                        for g, w in alle:
                            g_info  = GERAETE_INFO.get(g, {})
                            g_emoji = g_info.get("emoji", "🔧")
                            st.progress(int(w), text=f"{g_emoji} {g.title()}: {w:.1f}%")

                    # ── Schritt 2: Online-Lösung suchen ────────
                    with st.spinner("🌐 Schritt 2: Suche online nach Lösungen ..."):
                        tipps, quellen = loesung_anzeigen(geraet, problem_text)

                    # Zuletzt gesucht
                    kurz = f"{geraet}: {problem_text[:30]}..."
                    if kurz not in st.session_state["zuletzt_gesucht"]:
                        st.session_state["zuletzt_gesucht"].append(kurz)

                    cache_speichern(cache_schluessel(geraet, problem_text), tipps, quellen)

                    st.markdown("### 🛠️ Hier ist wie du es reparierst:")
                    for i, tipp in enumerate(tipps, 1):
                        st.markdown(
                            f'<div class="tipp-box"><b>Schritt {i}:</b> {tipp}</div>',
                            unsafe_allow_html=True
                        )

                    if quellen:
                        st.markdown("### 🔗 Weitere Infos im Web:")
                        for q in quellen:
                            st.markdown(f"- [{q['titel']}]({q['link']})")
                            if q.get("snippet"):
                                st.caption(q["snippet"])

        # ── FALL 2: Oft-gefragt geklickt ──────────
        elif st.session_state["aktive_frage"]:
            frage = st.session_state["aktive_frage"]
            st.markdown(f"### ❓ {frage}")
            st.markdown("---")

            # Passendes Gerät aus der Frage erkennen
            geraet_gefunden = None
            for g in GERAETE_KLASSEN:
                if g in frage.lower():
                    geraet_gefunden = g
                    break

            if geraet_gefunden:
                info  = GERAETE_INFO.get(geraet_gefunden, {})
                emoji = info.get("emoji", "🔧")
                tipps = info.get("basis_tipps", [])

                st.markdown(f"**{emoji} Gerät: {geraet_gefunden.title()}**")
                st.markdown("### 🛠️ Hier ist wie du es reparierst:")

                for i, tipp in enumerate(tipps, 1):
                    st.markdown(
                        f'<div class="tipp-box"><b>Schritt {i}:</b> {tipp}</div>',
                        unsafe_allow_html=True
                    )

                # Online-Quellen suchen
                with st.spinner("🌐 Suche weitere Infos online ..."):
                    suchbegriff = f"{geraet_gefunden} {frage} Lösung Reparatur"
                    quellen = duckduckgo_suche(suchbegriff)

                if quellen:
                    st.markdown("### 🔗 Weitere Infos im Web:")
                    for q in quellen:
                        st.markdown(f"- [{q['titel']}]({q['link']})")
                        if q.get("snippet"):
                            st.caption(q["snippet"])
            else:
                # Kein Gerät erkannt → allgemeine Tipps
                st.info("Kein spezifisches Gerät erkannt. Hier sind allgemeine Tipps:")
                with st.spinner("🌐 Suche online ..."):
                    quellen = duckduckgo_suche(frage + " Reparatur Lösung")
                if quellen:
                    for q in quellen:
                        st.markdown(f"- [{q['titel']}]({q['link']})")
                        if q.get("snippet"):
                            st.caption(q["snippet"])

            if st.button("← Zurück zur Übersicht"):
                st.session_state["aktive_frage"] = None
                st.rerun()

        # ── FALL 3: Startansicht ───────────────────
        else:
            st.markdown(
                '<div class="card">'
                '<h4>👋 Willkommen bei Easy-Fix!</h4>'
                '<p>Wähle links eine häufig gestellte Frage aus – '
                'oder lade ein Foto deines Geräts hoch, '
                'um eine persönliche Lösung zu erhalten.</p>'
                '<p>🤖 Erkannte Geräte: '
                '<b>Waschmaschine · Kühlschrank · Toaster · Airfryer</b></p>'
                '</div>',
                unsafe_allow_html=True
            )

# ─────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    '<p style="text-align:center; font-size:0.75rem; color:#888; font-family: Arvo, serif;">'
    '🤖 Eigenes KI-Modell (Teachable Machine / Keras) | '
    '🔍 DuckDuckGo Websuche | Easy-Fix App</p>',
    unsafe_allow_html=True
)
