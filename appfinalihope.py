import streamlit as st
import requests
from bs4 import BeautifulSoup
from PIL import Image
import io
import urllib.parse
import numpy as np
import base64
import os
from tensorflow import keras

# ─────────────────────────────────────────────────────────────
# KONFIGURATION
# ─────────────────────────────────────────────────────────────

HF_API_TOKEN = st.secrets.get("HF_API_TOKEN", "")
HF_API_URL   = "https://router.huggingface.co/v1/chat/completions"

# Diese Modelle werden nacheinander probiert, bis eins funktioniert
HF_MODELLE = [
    "Qwen/Qwen2.5-VL-72B-Instruct",
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "Qwen/Qwen2.5-VL-32B-Instruct",
    "Qwen/Qwen2.5-VL-72B-Instruct:hyperbolic",
    "Qwen/Qwen2.5-VL-7B-Instruct:hyperbolic",
]

# Eigenes Modell – nur 4 Klassen
GERAETE_KLASSEN = ["waschmaschine", "toaster", "kühlschrank", "airfryer"]

# ─────────────────────────────────────────────────────────────
# BASIS-TIPPS PRO GERÄTEKATEGORIE
# ─────────────────────────────────────────────────────────────

GERAETE_INFO = {
    "waschmaschine": {
        "emoji": "🫧",
        "basis_tipps": [
            "⚠️ **Sicherheit:** Strom ausschalten vor jeder Reparatur!",
            "Prüfe ob der Schlauch geknickt oder verstopft ist.",
            "Reinige den Filter regelmäßig (unten vorne hinter einer Klappe).",
            "Prüfe ob die Maschine waagerecht steht.",
            "Überlade die Maschine nicht – max. 80% der Trommel.",
        ]
    },
    "kühlschrank": {
        "emoji": "❄️",
        "basis_tipps": [
            "⚠️ **Sicherheit:** Stecker ziehen vor jeder Reparatur!",
            "Halte mindestens 5 cm Abstand zur Wand für Belüftung.",
            "Reinige die Kühlrippen hinten regelmäßig.",
            "Prüfe die Türdichtung auf Risse oder Undichtigkeiten.",
            "Stelle die Temperatur auf 4–7°C ein.",
        ]
    },
    "toaster": {
        "emoji": "🍞",
        "basis_tipps": [
            "⚠️ **Sicherheit:** Stecker ziehen vor jeder Reinigung!",
            "Leere die Krümelschublade regelmäßig – Brandgefahr!",
            "Führe niemals Metallgegenstände in den Toaster ein.",
            "Reinige regelmäßig mit einem trockenen Tuch.",
            "Bei starkem Verbrennen: Sofort ausstecken, lüften.",
        ]
    },
    "airfryer": {
        "emoji": "🌀",
        "basis_tipps": [
            "⚠️ **Sicherheit:** Stecker ziehen nach dem Gebrauch!",
            "Reinige Korb und Schublade nach jeder Nutzung.",
            "Schüttele den Korb während des Garens.",
            "Stelle den Airfryer auf einen hitzebeständigen Untergrund.",
            "Verstopfe die Lüftungsschlitze nicht.",
        ]
    },
}

ALLGEMEINE_TIPPS = [
    "⚠️ **Sicherheit zuerst:** Gerät vom Strom trennen vor jeder Reparatur!",
    "Lies die Bedienungsanleitung des Herstellers.",
    "Prüfe ob das Gerät noch Garantie hat.",
    "Bei elektrischen Problemen: Fachmann hinzuziehen.",
    "Ersatzteile nur beim Originalhersteller kaufen.",
]

# ─────────────────────────────────────────────────────────────
# MODELL LADEN (Version A – eigenes Keras-Modell)
# ─────────────────────────────────────────────────────────────

@st.cache_resource
def lade_geraete_modell():
    modell_pfad = os.path.join(os.path.dirname(__file__), "models", "mein_model.h5")
    try:
        return keras.models.load_model(modell_pfad, compile=False)
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
# HILFSFUNKTIONEN
# ─────────────────────────────────────────────────────────────

def bild_zu_base64(image: Image.Image) -> str:
    """Verkleinert das Bild und wandelt es in Base64 (JPEG) um."""
    image = image.convert("RGB")
    image.thumbnail((1024, 1024))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# ── VERSION A: Eigenes Keras-Modell (nur 4 Geräte) ───────────
def geraet_erkennen_version_a(image: Image.Image, modell):
    img_resized = image.convert("RGB").resize((224, 224))
    img_array   = np.array(img_resized, dtype=np.float32)
    img_array   = (img_array / 127.5) - 1.0
    img_array   = np.expand_dims(img_array, axis=0)

    vorhersage = modell.predict(img_array, verbose=0)
    klasse_idx = int(np.argmax(vorhersage[0]))
    konfidenz  = float(np.max(vorhersage[0])) * 100
    geraet     = GERAETE_KLASSEN[klasse_idx]

    alle = [
        (GERAETE_KLASSEN[i], float(vorhersage[0][i]) * 100)
        for i in range(len(GERAETE_KLASSEN))
    ]
    alle.sort(key=lambda x: x[1], reverse=True)
    return geraet, konfidenz, alle


# ── VERSION B: Qwen2.5-VL über Hugging Face ──────────────────
def geraet_erkennen_version_b(image: Image.Image) -> dict:
    """Erkennt Gerät, Hersteller und Modell mit Qwen2.5-VL."""
    fehler_antwort = {
        "geraet":       "Unbekannt",
        "hersteller":   "Unbekannt",
        "modell":       "Unbekannt",
        "modellnummer": "",
        "roh_antwort":  "",
        "fehler":       True,
    }

    if not HF_API_TOKEN:
        fehler_antwort["roh_antwort"] = "Kein HF_API_TOKEN gesetzt."
        return fehler_antwort

    img_b64 = bild_zu_base64(image)

    prompt = (
        "Du bist ein Experte für Haushaltsgeräte.\n"
        "Analysiere das Bild genau und beantworte auf Deutsch:\n\n"
        "1. Um welches Haushaltsgerät handelt es sich? (z.B. Waschmaschine, Kühlschrank, "
        "Staubsauger, Mikrowelle, Spülmaschine, Herd, Kaffeemaschine, Toaster, etc.)\n"
        "2. Welcher Hersteller/Marke ist es? (erkennbar an Logos, Aufklebern, Schrift)\n"
        "3. Welches genaue Modell? (erkennbar an Typenschild, Display, Aufkleber)\n"
        "4. Welche Modellnummer? (falls sichtbar)\n\n"
        "Antworte NUR in diesem Format:\n"
        "**Gerät:** ...\n"
        "**Hersteller:** ...\n"
        "**Modell:** ...\n"
        "**Modellnummer:** ...\n"
    )

    headers = {
        "Authorization": f"Bearer {HF_API_TOKEN}",
        "Content-Type":  "application/json",
    }

    text = None
    fehler_liste = []

    for modell_id in HF_MODELLE:
        payload = {
            "model": modell_id,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            }],
            "max_tokens": 400,
            "temperature": 0.2,
        }
        try:
            response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=90)
            if not response.ok:
                fehler_liste.append(f"{modell_id} → {response.status_code}: {response.text[:200]}")
                continue
            result = response.json()
            text = result["choices"][0]["message"]["content"]
            break
        except Exception as e:
            fehler_liste.append(f"{modell_id} → {e}")

    if text is None:
        fehler_antwort["roh_antwort"] = "\n".join(fehler_liste)
        return fehler_antwort

    # Werte aus Antwort extrahieren
    geraet      = "Unbekannt"
    hersteller  = "Unbekannt"
    modell_name = "Unbekannt"
    modellnr    = ""

    for zeile in text.split("\n"):
        z = zeile.replace("**", "").strip()
        if z.startswith("Gerät:"):
            geraet = z.replace("Gerät:", "").strip()
        elif z.startswith("Hersteller:"):
            hersteller = z.replace("Hersteller:", "").strip()
        elif z.startswith("Modellnummer:"):
            modellnr = z.replace("Modellnummer:", "").strip()
        elif z.startswith("Modell:"):
            modell_name = z.replace("Modell:", "").strip()

    return {
        "geraet":       geraet,
        "hersteller":   hersteller,
        "modell":       modell_name,
        "modellnummer": modellnr,
        "roh_antwort":  text,
        "fehler":       False,
    }


def duckduckgo_suche(suchanfrage: str, anzahl: int = 6) -> list:
    headers = {"User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )}
    encoded = urllib.parse.quote_plus(suchanfrage)
    url     = f"https://html.duckduckgo.com/html/?q={encoded}&kl=de-de"
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
    except Exception:
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    ergebnisse = []
    for result in soup.select(".result"):
        titel_tag   = result.select_one(".result__title a")
        snippet_tag = result.select_one(".result__snippet")
        if not titel_tag:
            continue
        titel   = titel_tag.get_text(strip=True)
        link    = titel_tag.get("href", "")
        snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""
        if "uddg=" in link:
            link = urllib.parse.unquote(link.split("uddg=")[-1].split("&")[0])
        if link.startswith("//"):
            link = "https:" + link
        if titel and link:
            ergebnisse.append({"titel": titel, "link": link, "snippet": snippet})
        if len(ergebnisse) >= anzahl:
            break
    return ergebnisse


def loesung_suchen(geraet: str, hersteller: str, modell_name: str, problem: str):
    geraet_lower = geraet.lower()
    tipps = None
    for key in GERAETE_INFO:
        if key in geraet_lower:
            tipps = GERAETE_INFO[key]["basis_tipps"]
            break
    if tipps is None:
        tipps = ALLGEMEINE_TIPPS

    such_teile = [geraet]
    if hersteller not in ("Unbekannt", "Nicht erkannt", ""):
        such_teile.append(hersteller)
    if modell_name not in ("Unbekannt", "Nicht erkannt", ""):
        such_teile.append(modell_name)
    such_teile.append(problem[:60])
    such_teile.append("Reparatur Lösung")

    suchbegriff = " ".join(" ".join(such_teile).split()[:14])
    quellen = duckduckgo_suche(suchbegriff)

    if not quellen:
        quellen = duckduckgo_suche(f"{geraet} {problem[:60]} Reparatur")

    return tipps, quellen


def cache_schluessel(geraet: str, problem: str) -> str:
    return f"{geraet.strip().lower()}|||{problem.strip().lower()}"

def cache_speichern(schluessel: str, tipps: list, quellen: list):
    if "lösungs_cache" not in st.session_state:
        st.session_state["lösungs_cache"] = {}
    st.session_state["lösungs_cache"][schluessel] = {"tipps": tipps, "quellen": quellen}


# ─────────────────────────────────────────────────────────────
# SEITEN-KONFIGURATION & CSS
# ─────────────────────────────────────────────────────────────

st.set_page_config(page_title="Easy-Fix", page_icon="🔧", layout="wide")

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
}
.modell-box {
    background-color: white;
    border: 2px solid #FF914D;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin: 0.5rem 0 1rem 0;
    box-shadow: 0 2px 8px rgba(255,145,77,0.15);
}
.tipp-box {
    background-color: white;
    border-radius: 10px;
    padding: 0.8rem 1.2rem;
    margin: 0.4rem 0;
    box-shadow: 0 1px 4px rgba(0,0,0,0.07);
    border-left: 3px solid #C3D8FF;
}
.quelle-box {
    background-color: #EFF5FF;
    border-radius: 8px;
    padding: 0.6rem 1rem;
    margin: 0.3rem 0;
    border-left: 3px solid #FF914D;
}
.version-badge-a {
    display: inline-block;
    background-color: #C3D8FF;
    color: #1a1a2e;
    border-radius: 20px;
    padding: 0.2rem 0.9rem;
    font-size: 0.8rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}
.version-badge-b {
    display: inline-block;
    background-color: #FF914D;
    color: white;
    border-radius: 20px;
    padding: 0.2rem 0.9rem;
    font-size: 0.8rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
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
    "ansicht":            "home",
    "zuletzt_gesucht":    [],
    "upload_modal_offen": False,
    "aktive_frage":       None,
    "frage_quellen":      [],
    "frage_geladen":      False,
    "oft_gefragt": [
        "Waschmaschine schleudert nicht",
        "Kühlschrank kühlt nicht mehr richtig",
        "Toaster toastet ungleichmäßig",
        "Airfryer heizt nicht auf",
        "Spülmaschine läuft nicht ab",
        "Staubsauger saugt nicht richtig",
    ],
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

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

    st.markdown("---")
    st.markdown("### ⚙️ Modell-Status")
    if geraete_modell is not None:
        st.success("✅ Version A: Eigenes Modell geladen")
    else:
        st.warning("⚠️ Version A: Modell fehlt")
    if HF_API_TOKEN:
        st.success("✅ Version B: Qwen2.5-VL bereit")
    else:
        st.error("❌ Version B: Kein HF_API_TOKEN")


# ─────────────────────────────────────────────────────────────
# HAUPTBEREICH
# ─────────────────────────────────────────────────────────────

st.markdown('<div class="easy-fix-title">Easy-Fix 🔧</div>', unsafe_allow_html=True)
st.markdown(
    '<p style="text-align:center; font-family: Arvo, serif; color:#555; margin-bottom:0.5rem;">'
    'Fotografiere dein Gerät – die KI findet Hersteller, Modell und Lösung.</p>',
    unsafe_allow_html=True
)
st.markdown("---")

ansicht = st.session_state.get("ansicht", "home")

# ── PROFIL ───────────────────────────────────────────────────
if ansicht == "profil":
    st.markdown("## 👤 Profil")
    st.markdown('<div class="card"><h4>Dein Profil</h4><p>Gespeicherte Geräte erscheinen hier.</p></div>', unsafe_allow_html=True)
    if st.button("← Zurück"):
        st.session_state["ansicht"] = "home"
        st.rerun()

# ── HISTORIE ─────────────────────────────────────────────────
elif ansicht == "historie":
    st.markdown("## 🕐 Suchverlauf")
    cache = st.session_state.get("lösungs_cache", {})
    if cache:
        for key, val in cache.items():
            geraet_teil, problem_teil = key.split("|||")
            st.markdown(
                f'<div class="card"><h4>🔧 {geraet_teil.title()}</h4>'
                f'<p><b>Problem:</b> {problem_teil}</p></div>',
                unsafe_allow_html=True
            )
            with st.expander("Lösung anzeigen"):
                for i, tipp in enumerate(val.get("tipps", []), 1):
                    st.markdown(f'<div class="tipp-box"><b>Schritt {i}:</b> {tipp}</div>', unsafe_allow_html=True)
                if val.get("quellen"):
                    st.markdown("**🔗 Web-Quellen:**")
                    for q in val["quellen"]:
                        st.markdown(f"- [{q['titel']}]({q['link']})")
    else:
        st.info("Noch keine gespeicherten Lösungen.")
    if st.button("← Zurück"):
        st.session_state["ansicht"] = "home"
        st.rerun()

# ── EINSTELLUNGEN ─────────────────────────────────────────────
elif ansicht == "einstellungen":
    st.markdown("## ⚙️ Einstellungen")
    if st.button("🗑️ Alle gespeicherten Lösungen löschen"):
        st.session_state["lösungs_cache"] = {}
        st.session_state["zuletzt_gesucht"] = []
        st.success("Cache geleert!")
    if st.button("← Zurück"):
        st.session_state["ansicht"] = "home"
        st.rerun()

# ── HAUPTSEITE ────────────────────────────────────────────────
else:
    col_links, col_rechts = st.columns([1, 2], gap="large")

    with col_links:
        st.markdown("### 🔥 Oft gefragt")
        for frage in st.session_state["oft_gefragt"]:
            if st.button(f"❓ {frage}", key=f"frage_{frage}", use_container_width=True):
                st.session_state["aktive_frage"]       = frage
                st.session_state["frage_quellen"]      = []
                st.session_state["frage_geladen"]      = False
                st.session_state["upload_modal_offen"] = False
                st.rerun()

        st.markdown("---")
        if st.button("📷 Foto hochladen & Problem beschreiben", use_container_width=True):
            st.session_state["upload_modal_offen"] = not st.session_state["upload_modal_offen"]
            st.session_state["aktive_frage"]       = None
            st.rerun()

    with col_rechts:

        # ── FALL 1: Upload ─────────────────────────
        if st.session_state["upload_modal_offen"]:
            st.markdown("### 📷 Gerät fotografieren & Problem beschreiben")

            modus = st.radio(
                "🤖 KI-Modell wählen:",
                options=["Version B: Qwen2.5-VL (alle Geräte)", "Version A: Eigenes Modell (4 Geräte)"],
                index=0,
                horizontal=True,
                help="Version B erkennt alle Haushaltsgeräte. Version A nur: Waschmaschine, Toaster, Kühlschrank, Airfryer."
            )
            version_b = "Version B" in modus

            if version_b:
                st.markdown('<span class="version-badge-b">🧠 Qwen2.5-VL – erkennt ALLE Haushaltsgeräte</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="version-badge-a">🏠 Eigenes Modell – nur 4 Geräteklassen</span>', unsafe_allow_html=True)

            uploaded_file = st.file_uploader(
                "Lade ein Foto deines Geräts hoch (JPG, PNG, WEBP):",
                type=["jpg", "jpeg", "png", "webp"],
                key="foto_upload"
            )

            problem_text = st.text_area(
                "Was ist das Problem?",
                placeholder=(
                    "z. B. 'Schleudert nicht mehr.'\n"
                    "z. B. 'Kühlt nicht richtig.'\n"
                    "z. B. 'Macht komische Geräusche.'"
                ),
                height=100,
                key="problem_input",
            )

            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                analyse_btn = st.button("🚀 Analysieren & Lösung suchen",
                                        use_container_width=True, type="primary")
            with col_btn2:
                if st.button("✖ Schließen", use_container_width=True):
                    st.session_state["upload_modal_offen"] = False
                    st.rerun()

            if analyse_btn:
                if not uploaded_file:
                    st.warning("⚠️ Bitte zuerst ein Foto hochladen.")
                elif not problem_text.strip():
                    st.warning("⚠️ Bitte das Problem beschreiben.")
                else:
                    image = Image.open(uploaded_file)
                    st.image(image, caption="Dein Gerät", use_container_width=True)
                    st.markdown("---")

                    # ════════ VERSION B ════════
                    if version_b:
                        st.markdown('<span class="version-badge-b">🧠 Version B: Qwen2.5-VL</span>', unsafe_allow_html=True)

                        if not HF_API_TOKEN:
                            st.error("❌ Kein HF_API_TOKEN in den Streamlit Secrets!")
                            st.stop()

                        with st.spinner("🧠 Qwen2.5-VL erkennt Gerät, Hersteller & Modell ..."):
                            info = geraet_erkennen_version_b(image)

                        if info["fehler"]:
                            st.error("❌ Die Erkennung hat nicht geklappt:")
                            st.code(info["roh_antwort"])
                            st.stop()

                        geraet      = info["geraet"]
                        hersteller  = info["hersteller"]
                        modell_name = info["modell"]
                        modellnr    = info.get("modellnummer", "")

                        modellnr_zeile = ""
                        if modellnr:
                            modellnr_zeile = (
                                "<tr><td style='color:#FF914D;font-weight:700;padding:5px 14px 5px 0;'>"
                                "🔢 Modellnr.</td><td>" + modellnr + "</td></tr>"
                            )

                        st.success("✅ Gerät erkannt!")
                        st.markdown("### 🏷️ Erkanntes Gerät:")
                        st.markdown(f"""
<div class="modell-box">
    <table style="width:100%; font-family: Arvo, serif;">
        <tr>
            <td style="color:#FF914D; font-weight:700; padding:5px 14px 5px 0; width:140px;">📦 Gerät</td>
            <td style="font-weight:700; font-size:1.1rem;">{geraet}</td>
        </tr>
        <tr>
            <td style="color:#FF914D; font-weight:700; padding:5px 14px 5px 0;">🏭 Hersteller</td>
            <td style="font-weight:700;">{hersteller}</td>
        </tr>
        <tr>
            <td style="color:#FF914D; font-weight:700; padding:5px 14px 5px 0;">📋 Modell</td>
            <td>{modell_name}</td>
        </tr>
        {modellnr_zeile}
    </table>
</div>
""", unsafe_allow_html=True)

                    # ════════ VERSION A ════════
                    else:
                        st.markdown('<span class="version-badge-a">🏠 Version A: Eigenes Modell</span>', unsafe_allow_html=True)

                        if geraete_modell is None:
                            st.error("❌ Eigenes Modell nicht gefunden. Prüfe den models/-Ordner.")
                            st.stop()

                        with st.spinner("🤖 Eigenes KI-Modell erkennt das Gerät ..."):
                            geraet, konfidenz, alle = geraet_erkennen_version_a(image, geraete_modell)
                            hersteller  = "Unbekannt"
                            modell_name = "Unbekannt"

                        emoji = GERAETE_INFO.get(geraet, {}).get("emoji", "🔧")
                        st.success("✅ Gerät erkannt!")
                        st.markdown("### 🏷️ Erkanntes Gerät:")
                        st.markdown(f"""
<div class="konfidenz-box">
    <h3 style="color:#FF914D; margin:0;">{emoji} {geraet.upper()}</h3>
    <p style="margin:0.4rem 0 0 0; color:#555;">
        Konfidenz: <b>{konfidenz:.1f}%</b>
    </p>
    <p style="margin:0.2rem 0 0 0; font-size:0.8rem; color:#888;">
        ⚠️ Hersteller & Modell: nur mit Version B erkennbar
    </p>
</div>
""", unsafe_allow_html=True)

                        with st.expander("📊 Alle Erkennungswerte"):
                            for g, w in alle:
                                g_emoji = GERAETE_INFO.get(g, {}).get("emoji", "🔧")
                                st.progress(int(w), text=f"{g_emoji} {g.title()}: {w:.1f}%")

                    # ════════ ONLINE-SUCHE ════════
                    with st.spinner(f"🌐 Suche online nach Lösung für {geraet} {hersteller} {modell_name} ..."):
                        tipps, quellen = loesung_suchen(geraet, hersteller, modell_name, problem_text)

                    kurz = f"{geraet}: {problem_text[:30]}..."
                    if kurz not in st.session_state["zuletzt_gesucht"]:
                        st.session_state["zuletzt_gesucht"].append(kurz)

                    cache_speichern(cache_schluessel(geraet, problem_text), tipps, quellen)

                    st.success("✅ Lösung gefunden!")
                    st.markdown("### 🛠️ Hier ist wie du es reparierst:")
                    for i, tipp in enumerate(tipps, 1):
                        st.markdown(
                            f'<div class="tipp-box"><b>Schritt {i}:</b> {tipp}</div>',
                            unsafe_allow_html=True
                        )

                    if quellen:
                        st.markdown("### 🔗 Passende Web-Quellen:")
                        for q in quellen:
                            st.markdown(
                                f'<div class="quelle-box">'
                                f'<a href="{q["link"]}" target="_blank" style="color:#FF914D; font-weight:700;">'
                                f'{q["titel"]}</a><br>'
                                f'<span style="font-size:0.85rem; color:#555;">{q.get("snippet","")}</span>'
                                f'</div>',
                                unsafe_allow_html=True
                            )
                    else:
                        st.info("Keine Web-Quellen gefunden. Versuche eine genauere Beschreibung.")

        # ── FALL 2: Oft gefragt ────────────────────
        elif st.session_state["aktive_frage"]:
            frage = st.session_state["aktive_frage"]
            st.markdown(f"### ❓ {frage}")
            st.markdown("---")

            geraet_key = None
            for key in GERAETE_INFO:
                if key in frage.lower():
                    geraet_key = key
                    break

            if geraet_key:
                info  = GERAETE_INFO[geraet_key]
                emoji = info.get("emoji", "🔧")
                tipps = info.get("basis_tipps", [])
                st.markdown(f"**{emoji} {geraet_key.title()}**")
                st.markdown("### 🛠️ Hier ist wie du es reparierst:")
            else:
                tipps = ALLGEMEINE_TIPPS
                st.markdown("### 🛠️ Allgemeine Tipps:")

            for i, tipp in enumerate(tipps, 1):
                st.markdown(
                    f'<div class="tipp-box"><b>Schritt {i}:</b> {tipp}</div>',
                    unsafe_allow_html=True
                )

            if not st.session_state["frage_geladen"]:
                with st.spinner("🌐 Suche online nach weiteren Infos ..."):
                    quellen = duckduckgo_suche(f"{frage} Reparatur Lösung")
                    st.session_state["frage_quellen"] = quellen
                    st.session_state["frage_geladen"] = True

            if st.session_state["frage_quellen"]:
                st.markdown("### 🔗 Weitere Infos im Web:")
                for q in st.session_state["frage_quellen"]:
                    st.markdown(
                        f'<div class="quelle-box">'
                        f'<a href="{q["link"]}" target="_blank" style="color:#FF914D; font-weight:700;">'
                        f'{q["titel"]}</a><br>'
                        f'<span style="font-size:0.85rem; color:#555;">{q.get("snippet","")}</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

            if st.button("← Zurück zur Übersicht"):
                st.session_state["aktive_frage"]  = None
                st.session_state["frage_quellen"] = []
                st.session_state["frage_geladen"] = False
                st.rerun()

        # ── FALL 3: Startansicht ───────────────────
        else:
            st.markdown(
                '<div class="card">'
                '<h4>👋 Willkommen bei Easy-Fix!</h4>'
                '<p>Wähle links eine häufig gestellte Frage – '
                'oder lade ein Foto hoch für eine persönliche Lösung.</p>'
                '<hr style="border-color:#EFF5FF;">'
                '<p><span class="version-badge-b">Version B</span> '
                '&nbsp;🧠 <b>Qwen2.5-VL</b> – erkennt <b>alle</b> Haushaltsgeräte + Hersteller + Modell</p>'
                '<p><span class="version-badge-a">Version A</span> '
                '&nbsp;🏠 <b>Eigenes Modell</b> – nur Waschmaschine, Toaster, Kühlschrank, Airfryer</p>'
                '</div>',
                unsafe_allow_html=True
            )

# ─────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    '<p style="text-align:center; font-size:0.75rem; color:#888; font-family: Arvo, serif;">'
    '🏠 Version A: Eigenes Keras-Modell (Teachable Machine) | '
    '🧠 Version B: Qwen2.5-VL (Hugging Face) | '
    '🔍 DuckDuckGo | Easy-Fix App</p>',
    unsafe_allow_html=True
)
