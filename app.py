"""SignFraud - Interface de vérification de signatures manuscrites (Groupe G5, ENSPD).

Lancement, depuis la racine du projet (le dossier qui contient verifsig) :
    python -m streamlit run app.py
"""

import base64                  # pour intégrer le logo directement dans la page
import io                      # lecture des images envoyées en mémoire
import re                      # tri des diapositives par numéro
from pathlib import Path       # manipulation des chemins de fichiers

import numpy as np             # calculs numériques
import plotly.graph_objects as go   # graphiques interactifs
import streamlit as st         # bibliothèque de l'interface web
from PIL import Image          # ouverture des images envoyées

from verifsig.caracteristiques import decrire         # extraction des descripteurs
from verifsig.modeles import distances                # distances par famille
from verifsig.protocole import AUTHENTIQUE, Essai    # un essai = K références + 1 requête
from verifsig.systeme import Verificateur             # système entraîné du groupe

# ---------------------------------------------------------------------------
# 1. Réglages généraux
# ---------------------------------------------------------------------------
RACINE = Path(__file__).resolve().parent
DOSSIER_MODELES = RACINE / "outputs" / "modeles"
LOGO = RACINE / "docs" / "plan_action" / "logo_enspd.png"
DOSSIERS_DIAPOS = [RACINE / "diapos", RACINE / "slides"]   # où chercher les PNG

# Palette : fond blanc pur, rose et violet
ROSE, VIOLET, ROSE_CLAIR, VIOLET_CLAIR = "#c2186b", "#5b21b6", "#fdf2f8", "#ede9fe"

# Nom affiché -> (fichier du modèle, description courte)
MODELES = {
    "Distance": ("CEDAR_distance.joblib",
                 "Calcul direct : plus la signature est proche des références, plus elle est acceptée. Aucun apprentissage."),
    "Régression logistique": ("CEDAR_logistique.joblib",
                              "Apprend un poids pour chacune des 22 dissimilarités."),
    "SVM": ("CEDAR_svm.joblib",
            "Trace une frontière courbe entre authentiques et imitations."),
}
NOM = "SignGuard"   # nom du système : à changer ici seulement
ACCUEIL, TEST = "Accueil", "Tester une signature"
MIN_REF, MAX_REF = 3, 5
FORMATS = ["png", "jpg", "jpeg"]

# Résultats du rapport (validation croisée à 5 plis sur CEDAR) : EER en %
EER = {  # nombre de références -> [Distance, Logistique, SVM]
    3: [20.56, 14.31, 13.91],
    5: [16.67, 11.97, 11.82],
    10: [14.85, 10.51, 10.53],
}
NOMS_FAMILLES = {
    "geometrie": "Géométrie", "profils": "Profils", "squelette": "Squelette",
    "hog": "HOG", "lbp": "LBP",
}

st.set_page_config(page_title=f"{NOM} - Groupe 5", layout="wide")

# ---------------------------------------------------------------------------
# 2. Style : masque la barre Streamlit (Deploy, menu) et habille la page
# ---------------------------------------------------------------------------
st.markdown(f"""
<style>
/* Suppression de tout ce qui rappelle Streamlit */
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDeployButton"],
[data-testid="stDecoration"], #MainMenu, footer {{ display: none !important; visibility: hidden; }}
.stApp {{ background: #ffffff; }}
.block-container {{ padding-top: 1.2rem; max-width: 1180px; }}
.stApp h1, .stApp h2, .stApp h3 {{ color: {VIOLET} !important; letter-spacing: -0.5px; }}

/* Bandeau d'accueil */
.hero {{ background: linear-gradient(120deg, {VIOLET} 0%, {ROSE} 100%); color: #ffffff;
        border-radius: 24px; padding: 38px 42px; display: flex; gap: 34px; align-items: center; }}
.hero .logo {{ background: #ffffff; border-radius: 20px; padding: 14px; flex: none; }}
.hero .logo img {{ height: 128px; display: block; }}
.hero .ecole {{ font-size: 15px; letter-spacing: 2px; text-transform: uppercase; opacity: .9; }}
.hero h1 {{ color: #ffffff !important; font-size: 52px; margin: 6px 0 8px; line-height: 1.1; }}
.hero p {{ font-size: 20px; margin: 0; opacity: .95; max-width: 640px; }}
.puce {{ display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.5);
        border-radius: 20px; padding: 5px 14px; margin: 14px 8px 0 0; font-size: 15px; font-weight: 600; }}

/* Textes plus grands */
.stApp, .stApp p, .stApp li, .stApp label, .stApp td, .stApp th {{ font-size: 19px; line-height: 1.6; }}
.stApp h2 {{ font-size: 2.3rem !important; margin-top: .4rem; }}
.stApp h3 {{ font-size: 1.7rem !important; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ font-size: 16.5px !important; color: #333 !important; opacity: 1 !important; }}
[data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span {{ font-size: 16px; }}
[data-testid="stFileUploaderDropzone"] button {{ font-size: 16px; }}
div.stButton > button p {{ font-size: 19px; }}
[data-testid="stCheckbox"] p {{ font-size: 19px; }}

/* Séparateurs noirs entre les grandes parties */
.sep {{ height: 4px; background: #111111; border-radius: 2px; margin: 46px 0 26px; }}

/* Grilles : toutes les cartes d'une ligne ont la même hauteur */
.grille {{ display: grid; gap: 16px; align-items: stretch; margin: 10px 0 6px; }}
.g3 {{ grid-template-columns: repeat(3, 1fr); }}
.g4 {{ grid-template-columns: repeat(4, 1fr); }}
.g5 {{ grid-template-columns: repeat(5, 1fr); }}

/* Navigation principale : grands boutons */
[data-testid="stRadio"][aria-label="Navigation"] > div, div[data-testid="stRadio"]:has(input[name="nav"]) {{ gap: 0; }}
.st-key-nav [data-testid="stRadio"] div[role="radiogroup"] {{ gap: 14px; }}
.st-key-nav [data-testid="stRadio"] label {{ border: 3px solid {VIOLET}; border-radius: 40px; padding: 12px 34px;
        background: #ffffff; cursor: pointer; }}
.st-key-nav [data-testid="stRadio"] label:has(input:checked) {{ background: {VIOLET}; }}
.st-key-nav [data-testid="stRadio"] label p {{ font-size: 22px !important; font-weight: 800; color: {VIOLET}; }}
.st-key-nav [data-testid="stRadio"] label:has(input:checked) p {{ color: #ffffff; }}
.st-key-nav [data-testid="stRadio"] label > div:first-child {{ display: none !important; }}
.st-key-nav [data-baseweb="radio"] > div:first-child {{ display: none !important; }}

/* Cartes */
.carte {{ border: 2px solid #f9a8d4; border-radius: 18px; padding: 20px 22px; height: 100%; background: #ffffff; }}
.carte h4 {{ margin: 0 0 8px; color: {ROSE}; font-size: 22px; }}
.carte p {{ margin: 0; line-height: 1.55; font-size: 18px; }}
.etape {{ border-left: 6px solid {VIOLET}; background: {VIOLET_CLAIR}; border-radius: 12px; padding: 14px 16px; height: 100%; }}
.etape b {{ color: {VIOLET}; }}
.etape {{ font-size: 18px; }}
.etape b {{ font-size: 21px; }}
.etape .n {{ color: {ROSE}; font-weight: 800; font-size: 15px; letter-spacing: 1px; }}
.chiffre {{ text-align: center; border-radius: 18px; background: {ROSE_CLAIR}; padding: 18px 8px; }}
.chiffre .v {{ font-size: 40px; font-weight: 800; color: {VIOLET}; }}
.chiffre .l {{ font-size: 17px; color: #444; }}

/* Verdict */
.verdict {{ border-radius: 22px; padding: 26px 30px; color: #ffffff; margin: 8px 0 14px; }}
.verdict.ok {{ background: linear-gradient(120deg, {VIOLET}, #7c3aed); }}
.verdict.ko {{ background: linear-gradient(120deg, {ROSE}, #9d174d); }}
.verdict .t {{ font-size: 34px; font-weight: 800; line-height: 1.1; }}
.verdict .s {{ font-size: 15px; opacity: .92; margin-top: 6px; }}

div.stButton > button {{ border-radius: 26px; font-weight: 700; padding: 0.5rem 1.6rem; }}
.pied {{ text-align: center; color: #444; font-size: 15px; margin-top: 40px; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 3. Fonctions utilitaires
# ---------------------------------------------------------------------------
def logo_base64() -> str:
    """Logo de l'école encodé pour l'intégrer dans le HTML (vide si absent)."""
    if not LOGO.exists():
        return ""
    return base64.b64encode(LOGO.read_bytes()).decode()


@st.cache_resource                          # le modèle n'est chargé qu'une fois
def charger_modele(chemin: str, date_modification: float):
    """Charge un fichier .joblib (ne charger que les fichiers du groupe)."""
    return Verificateur.charger(chemin)


def vers_gris(fichier) -> np.ndarray:
    """Convertit une image envoyée en tableau de niveaux de gris (fond blanc si transparente)."""
    image = Image.open(io.BytesIO(fichier.getvalue()))
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    return np.array(image.convert("L"), dtype=np.uint8)


def numero(chemin: Path) -> int:
    """Numéro contenu dans le nom : Diapositive12.PNG -> 12."""
    chiffres = re.findall(r"\d+", chemin.stem)
    return int(chiffres[-1]) if chiffres else 0


def lister_diapos() -> list[Path]:
    """Diapositives PNG triées par numéro, dans le premier dossier qui en contient."""
    for dossier in DOSSIERS_DIAPOS:
        images = sorted((p for p in dossier.glob("*") if p.suffix.lower() == ".png"), key=numero)
        if images:
            return images
    return []


def changer_diapo(pas: int, total: int):
    """Avance (+1) ou recule (-1) dans la présentation."""
    st.session_state.diapo = (st.session_state.diapo - 1 + pas) % total + 1


# --- Navigation (appelées par on_click : elles s'exécutent avant la réécriture de la page) ---
def aller_a(page: str):
    """Change de page."""
    st.session_state.page = page


def nouveau_test():
    """Vide les images envoyées (nouvelles clés = nouveaux champs d'envoi) et revient au test."""
    st.session_state.n_test += 1
    aller_a(TEST)


def decision(systeme, representations) -> float:
    """Écart signé au seuil calibré : >= 0 signifie authentique."""
    n = len(representations) - 1            # la dernière représentation est la requête
    essai = Essai(0, 0, tuple(range(n)), n, AUTHENTIQUE)
    return float(systeme.modele.scores(representations, [essai])[0]) - systeme.seuil


def analyser_ecarts(systeme, representations):
    """Mesure l'écart de la requête à chaque référence, famille par famille.

    Pour chaque famille de descripteurs, on calcule la distance entre toutes les
    signatures, puis on la divise par la distance MOYENNE entre les références :
        1,0 = la requête s'écarte autant qu'une référence s'écarte d'une autre
        > 1 = plus éloignée que les références entre elles (suspect).
    """
    comparateur = systeme.modele.comparateur
    n = len(representations) - 1
    indices = list(range(n + 1))
    hors_diag = ~np.eye(n, dtype=bool)
    par_famille, matrices = {}, []
    for g in comparateur.familles:
        m = comparateur._matrice(representations, indices, g)   # normalisation du modèle
        d = distances(g, m, m)                                  # matrice (n+1) x (n+1)
        intra = float(d[:n, :n][hors_diag].mean()) + 1e-6      # variation naturelle
        d_rel = d / intra
        par_famille[g] = d_rel[n, :n]                          # requête vs chaque référence
        matrices.append(d_rel)
    return par_famille, np.mean(matrices, axis=0)              # + matrice globale


def projection_2d(d: np.ndarray) -> np.ndarray:
    """Place les signatures sur un plan en conservant au mieux les distances (MDS classique)."""
    n = d.shape[0]
    centrage = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * centrage @ (d ** 2) @ centrage
    valeurs, vecteurs = np.linalg.eigh(b)
    ordre = np.argsort(valeurs)[::-1][:2]
    return vecteurs[:, ordre] * np.sqrt(np.maximum(valeurs[ordre], 0))


def figure_radar(par_famille: dict) -> go.Figure:
    """Radar : écart moyen de la requête aux références, par famille de descripteurs."""
    noms = [NOMS_FAMILLES[g] for g in par_famille]
    valeurs = [float(v.mean()) for v in par_famille.values()]
    noms, valeurs = noms + noms[:1], valeurs + valeurs[:1]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=[1.0] * len(noms), theta=noms, name="Variation naturelle (références)",
                                  line=dict(color=VIOLET, dash="dash", width=2)))
    fig.add_trace(go.Scatterpolar(r=valeurs, theta=noms, name="Signature testée", fill="toself",
                                  line=dict(color=ROSE, width=3), fillcolor="rgba(194,24,107,0.25)"))
    fig.update_layout(template="plotly_white", height=380, margin=dict(l=70, r=70, t=30, b=40),
                      polar=dict(radialaxis=dict(range=[0, max(1.6, max(valeurs) * 1.1)])),
                      legend=dict(orientation="h", y=-0.12), font=dict(color="#111111", size=16))
    return fig


def figure_carte(d: np.ndarray) -> go.Figure:
    """Carte : chaque signature est un point ; plus deux points sont proches, plus elles se ressemblent."""
    n = d.shape[0] - 1
    xy = projection_2d(d)
    fig = go.Figure()
    for i in range(n):                                    # traits requête -> références
        fig.add_trace(go.Scatter(x=[xy[n, 0], xy[i, 0]], y=[xy[n, 1], xy[i, 1]], mode="lines",
                                 line=dict(color="rgba(91,33,182,0.25)", width=1.5), showlegend=False,
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xy[:n, 0], y=xy[:n, 1], mode="markers+text", name="Références",
                             text=[f"R{i + 1}" for i in range(n)], textposition="top center",
                             marker=dict(size=18, color=VIOLET, line=dict(color="white", width=2))))
    fig.add_trace(go.Scatter(x=[xy[n, 0]], y=[xy[n, 1]], mode="markers+text", name="Signature testée",
                             text=["Test"], textposition="bottom center",
                             marker=dict(size=24, color=ROSE, symbol="diamond", line=dict(color="white", width=2))))
    fig.update_layout(template="plotly_white", height=380, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis=dict(visible=False, scaleanchor="y"), yaxis=dict(visible=False),
                      legend=dict(orientation="h", y=-0.05), font=dict(color="#111111", size=16))
    return fig


def figure_barres(par_famille: dict) -> go.Figure:
    """Barres : écart moyen de la requête à chaque référence (toutes familles confondues)."""
    n = len(next(iter(par_famille.values())))
    ecarts = np.mean(list(par_famille.values()), axis=0)
    fig = go.Figure(go.Bar(x=[f"R{i + 1}" for i in range(n)], y=ecarts,
                           marker_color=[ROSE if e > 1.0 else VIOLET for e in ecarts],
                           text=[f"{e:.2f}" for e in ecarts], textposition="outside"))
    fig.add_hline(y=1.0, line_dash="dash", line_color=VIOLET)    # variation naturelle
    fig.update_layout(template="plotly_white", height=380, margin=dict(l=10, r=10, t=30, b=10),
                      yaxis=dict(title="Écart relatif (1,0 = variation naturelle)", range=[0, max(1.6, ecarts.max() * 1.25)]),
                      font=dict(color="#111111", size=16))
    return fig


def figure_jauge(score: float) -> go.Figure:
    """Jauge : position de l'écart au seuil (0 = seuil de décision)."""
    borne = max(3.0, abs(score) * 1.2)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number=dict(valueformat="+.2f", font=dict(color=VIOLET)),
        gauge=dict(axis=dict(range=[-borne, borne]), bar=dict(color=VIOLET if score >= 0 else ROSE),
                   steps=[dict(range=[-borne, 0], color="#fce7f3"), dict(range=[0, borne], color=VIOLET_CLAIR)],
                   threshold=dict(line=dict(color="#111111", width=4), value=0)),
        title=dict(text="Écart au seuil de décision")))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10), font=dict(color="#111111", size=16))
    return fig


# ---------------------------------------------------------------------------
# 4. Bandeau d'accueil (toujours visible)
# ---------------------------------------------------------------------------
logo = logo_base64()
st.markdown(f"""
<div class="hero">
  <div class="logo">{'<img src="data:image/png;base64,' + logo + '" alt="Logo ENSPD">' if logo else ''}</div>
  <div>
    <div class="ecole">École Nationale Supérieure Polytechnique de Douala</div>
    <h1>{NOM}</h1>
    <p>Un système qui compare une signature à quelques exemples authentiques et répond :
       vraie signature, ou imitation probable.</p>
    <span class="puce">Groupe 5</span><span class="puce">Traitement d'images</span>
    <span class="puce">Master 1 SDIA</span><span class="puce">Thème 5</span>
  </div>
</div>
""", unsafe_allow_html=True)
st.write("")

# États de la session : page courante, numéro du test en cours
st.session_state.setdefault("page", ACCUEIL)
st.session_state.setdefault("n_test", 0)

# Navigation : deux grands boutons (le test est aussi proposé en fin d'accueil)
with st.container(key="nav"):
    st.radio("Navigation", [ACCUEIL, TEST], key="page", horizontal=True, label_visibility="collapsed")

# ---------------------------------------------------------------------------
# 5. Page Accueil
# ---------------------------------------------------------------------------
if st.session_state.page == ACCUEIL:
    # 5.1 Le problème
    st.header("Le problème")
    st.write("Une même personne ne signe jamais deux fois exactement pareil. Un faussaire, lui, "
             "copie la forme mais ne reproduit pas le geste. Comment décider automatiquement "
             "si une signature est authentique ou imitée, à partir d'une simple image ?")
    cartes = [("Authentique", "Le tracé varie un peu à chaque fois, mais le geste reste reconnaissable : proportions, rythme, courbes."),
              ("Imitation", "La forme est copiée, mais le tracé tremble et les proportions dérivent. C'est le cas le plus difficile."),
              ("Notre approche", "Comparer la signature à 3 à 5 références de la même personne, puis décider selon l'écart mesuré.")]
    st.markdown('<div class="grille g3">' + "".join(
        f'<div class="carte"><h4>{t}</h4><p>{x}</p></div>' for t, x in cartes) + '</div>', unsafe_allow_html=True)

    # 5.2 Chiffres clés
    st.write("")
    chiffres = [("55", "signataires (base CEDAR)"), ("2 640", "images de signatures"),
                ("22", "dissimilarités par comparaison"), ("11,8 %", "EER du meilleur modèle")]
    st.markdown('<div class="grille g4">' + "".join(
        f'<div class="chiffre"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in chiffres)
        + '</div>', unsafe_allow_html=True)

    # 5.3 La démarche
    st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
    st.header("Notre démarche")
    etapes = [
        ("01", "Prétraitement", "Niveaux de gris, filtre médian, seuillage d'Otsu, recadrage sur le tracé."),
        ("02", "Descripteurs", "Cinq familles : géométrie, profils, squelette, contours (HOG), texture (LBP)."),
        ("03", "Dissimilarités", "Écart entre la signature testée et chaque référence : 22 mesures."),
        ("04", "Décision", "Trois modèles : distance, régression logistique, SVM."),
        ("05", "Seuil", "Calibré sur l'EER, par validation croisée sur des signataires jamais vus."),
    ]
    st.markdown('<div class="grille g5">' + "".join(
        f'<div class="etape"><div class="n">ÉTAPE {n}</div><b>{titre}</b><br>{texte}</div>'
        for n, titre, texte in etapes) + '</div>', unsafe_allow_html=True)

    # 5.4 Résultats
    st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
    st.header("Résultats")
    st.caption("Erreur à égalité (EER, plus bas = mieux), validation croisée à 5 plis sur CEDAR.")
    fig = go.Figure()
    for (k, valeurs), couleur in zip(EER.items(), ["#f9a8d4", ROSE, VIOLET]):
        fig.add_trace(go.Bar(name=f"{k} références", x=list(MODELES), y=valeurs, marker_color=couleur,
                             text=[f"{v:.1f} %" for v in valeurs], textposition="outside"))
    fig.update_layout(template="plotly_white", barmode="group", height=360, yaxis=dict(title="EER (%)", range=[0, 25]),
                      margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=-0.15),
                      font=dict(color="#111111", size=16))
    st.plotly_chart(fig, width="stretch")

    # 5.5 L'équipe
    st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
    st.header("L'équipe")
    equipe = [("Martha Shecho Mana Ngano", "Lot 1 : données et prétraitement"),
              ("Audrey Nydhelle Tsague", "Lot 2 : caractéristiques"),
              ("David Meilleur Aat Ndongo", "Lot 3 : modèles de décision, intégration"),
              ("Prudencia Tako Fouodji", "Lot 4 : évaluation et protocole"),
              ("Patrick Thomas Mbonjo Etia", "Lot 5 : analyse des erreurs, rapport")]
    st.markdown('<div class="grille g5">' + "".join(
        f'<div class="carte"><h4 style="font-size:19px">{nom}</h4><p style="font-size:16px">{role}</p></div>'
        for nom, role in equipe) + '</div>', unsafe_allow_html=True)
    st.caption("Sous la supervision de M. Nkenfack Delgado. Douala, décembre 2026.")

    # 5.6 Présentation du groupe
    st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
    st.header("Notre présentation")
    diapos = lister_diapos()
    if not diapos:
        st.warning(f"Aucune diapositive trouvée. Placez les images PNG exportées de PowerPoint dans : "
                   f"{DOSSIERS_DIAPOS[0]}")
    else:
        total = len(diapos)
        st.session_state.setdefault("diapo", 1)
        _, centre, _ = st.columns([1, 10, 1])
        with centre:
            st.image(str(diapos[st.session_state.diapo - 1]), width="stretch")
        b1, b2, b3 = st.columns([2, 6, 2])
        b1.button("Précédent", on_click=changer_diapo, args=(-1, total), width="stretch")
        b2.slider("Diapositive", 1, total, key="diapo")
        b3.button("Suivant", on_click=changer_diapo, args=(1, total), width="stretch")

    # 5.7 Fin de l'accueil : le test est proposé après la présentation
    st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
    st.header("Prêt à tester une signature ?")
    st.write("Vous avez parcouru notre présentation : lancez maintenant une vérification.")
    _, milieu, _ = st.columns([1, 2, 1])
    milieu.button("Faire le test maintenant", type="primary", key="vers_test",
                  on_click=aller_a, args=(TEST,), width="stretch")

# ---------------------------------------------------------------------------
# 6. Page Test
# ---------------------------------------------------------------------------
else:
    st.header("Tester une signature")
    st.write("Trois étapes : choisissez le modèle, déposez 3 à 5 signatures authentiques, "
             "puis la signature à vérifier.")
    n_test = st.session_state.n_test        # change à chaque "nouveau test" : vide les champs

    # 6.1 Choix du modèle
    st.subheader("1. Le modèle")
    nom_modele = st.radio("Modèle", list(MODELES), horizontal=True, label_visibility="collapsed",
                          index=2)
    st.caption(MODELES[nom_modele][1])

    # 6.2 Références
    st.subheader("2. Les signatures de référence")
    references = st.file_uploader("3 à 5 images authentiques de la même personne", type=FORMATS,
                                  accept_multiple_files=True, key=f"refs_{n_test}")
    st.caption("5 références sont recommandées : les modèles ont été réglés avec 5.")
    if references:
        for colonne, fichier in zip(st.columns(len(references)), references):
            colonne.image(fichier, caption=f"R{references.index(fichier) + 1}")

    # 6.3 Requête
    st.subheader("3. La signature à vérifier")
    requete = st.file_uploader("1 image", type=FORMATS, key=f"req_{n_test}")
    if requete:
        st.image(requete, width=320)

    comparer = st.checkbox("Afficher aussi l'avis des deux autres modèles", key=f"cmp_{n_test}")

    # 6.4 Le modèle n'entre en jeu qu'après le clic
    if st.button("Soumettre", type="primary"):
        chemin_modele = DOSSIER_MODELES / MODELES[nom_modele][0]
        if not MIN_REF <= len(references) <= MAX_REF:
            st.error(f"Ajoutez entre {MIN_REF} et {MAX_REF} signatures de référence "
                     f"({len(references)} ajoutée(s)).")
        elif requete is None:
            st.error("Ajoutez la signature à vérifier.")
        elif not chemin_modele.exists():
            st.error(f"Modèle absent : outputs/modeles/{MODELES[nom_modele][0]}")
        else:
            try:
                systeme = charger_modele(str(chemin_modele), chemin_modele.stat().st_mtime)
                # Descripteurs calculés une seule fois, réutilisés par tous les modèles
                with st.spinner("Analyse en cours..."):
                    images = [vers_gris(f) for f in references] + [vers_gris(requete)]
                    representations = [decrire(img, systeme.config) for img in images]
                    score = decision(systeme, representations)
                    par_famille, d_global = analyser_ecarts(systeme, representations)
            except (ValueError, OSError) as erreur:
                st.error(f"Analyse impossible : {erreur}")
            else:
                authentique = score >= 0
                st.markdown(
                    f'<div class="verdict {"ok" if authentique else "ko"}">'
                    f'<div class="t">{"Probablement authentique" if authentique else "Probablement imitée"}</div>'
                    f'<div class="s">Modèle {nom_modele}, {len(references)} références.</div></div>',
                    unsafe_allow_html=True)

                colonne_jauge, colonne_lecture = st.columns([2, 3])
                colonne_jauge.plotly_chart(figure_jauge(score), width="stretch")
                with colonne_lecture:
                    st.markdown("**Comment lire ce résultat**")
                    st.write("L'écart au seuil est positif si la signature est acceptée, négatif si elle "
                             "est rejetée. Ce n'est pas une probabilité : plus il s'éloigne de zéro, "
                             "plus le modèle est catégorique.")
                    if comparer:
                        lignes = {}
                        for nom, (fichier, _) in MODELES.items():
                            chemin = DOSSIER_MODELES / fichier
                            if chemin.exists():
                                autre = charger_modele(str(chemin), chemin.stat().st_mtime)
                                valeur = decision(autre, representations)
                                lignes[nom] = "Authentique" if valeur >= 0 else "Imitée"
                                lignes[nom] += f" ({valeur:+.2f})"
                        st.table({"Modèle": list(lignes), "Avis (écart au seuil)": list(lignes.values())})

                # Lecture visuelle des écarts
                st.subheader("Lecture visuelle des écarts")
                st.caption("1,0 correspond à l'écart naturel entre deux de vos références. "
                           "Au-dessus de 1,0, la signature testée s'éloigne davantage que ne le "
                           "font les références entre elles.")
                g1, g2, g3 = st.columns(3)
                with g1:
                    st.markdown("**Écart par famille de descripteurs**")
                    st.plotly_chart(figure_radar(par_famille), width="stretch")
                with g2:
                    st.markdown("**Carte des signatures**")
                    st.plotly_chart(figure_carte(d_global), width="stretch")
                with g3:
                    st.markdown("**Écart à chaque référence**")
                    st.plotly_chart(figure_barres(par_famille), width="stretch")
                st.caption("Carte : plus deux points sont proches, plus les signatures se ressemblent. "
                           "Une signature testée isolée du nuage des références est suspecte. "
                           "Estimation automatique, qui ne remplace pas une expertise.")

                # Que faire ensuite : nouveau test ou retour à l'accueil
                st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                c1.button("Faire un nouveau test", type="primary", on_click=nouveau_test, width="stretch")
                c2.button("Retour à l'accueil", on_click=aller_a, args=(ACCUEIL,), width="stretch")

st.markdown(f'<div class="pied">{NOM} - Groupe 5 - ENSPD - Master 1 SDIA - 2026</div>',
            unsafe_allow_html=True)