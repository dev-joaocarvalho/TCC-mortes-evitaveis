"""
Dashboard TCC — Mortalidade por Causas Evitáveis no Brasil
IESB 2026/01 | Ciência da Computação

Alunos    : João Marcos Santos e Carvalho | Maria Clara Fontenele Silva
Orientador: Prof. Cristiano Lehrer
"""

import os
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# ─── Configuração da Página ───────────────────────────────────────────────────
st.set_page_config(
    page_title="TCC | Mortalidade Evitável — IESB 2026",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="auto",
)

# ─── Cores dos gráficos (as mesmas da versão original) ────────────────────────
COR_PRIM    = "#2563eb"
COR_NEUTRA  = "#94a3b8"
COR_SOBE    = "#ef4444"
COR_DESCE   = "#22c55e"


def grafico(fig) -> None:
    """Exibe um gráfico Plotly com vírgula decimal e sem cortar rótulos nas bordas."""
    fig.update_layout(separators=",.")
    if fig.layout.title.text is None and fig.layout.margin.t is None:
        fig.update_layout(margin=dict(t=40))
    fig.update_traces(cliponaxis=False, selector=dict(type="bar"))
    fig.update_traces(cliponaxis=False, selector=dict(type="scatter"))

    # Barras com rótulo por fora: abre espaço no eixo de valores para o rótulo caber.
    barras = [t for t in fig.data if t.type == "bar" and t.textposition == "outside"]
    if barras and fig.layout.barmode != "stack":
        horizontal = barras[0].orientation == "h"
        eixo = fig.layout.xaxis if horizontal else fig.layout.yaxis
        if eixo.range is None:
            valores = [float(v) for t in barras for v in (t.x if horizontal else t.y) if v is not None]
            if valores and min(valores) >= 0:
                eixo.range = [0, max(valores) * (1.3 if horizontal else 1.15)]
    st.plotly_chart(fig, use_container_width=True)


ROOT       = Path(__file__).parent
MODELS_DIR = ROOT / "models"
LOGO_PATH  = ROOT / "iesblogo.png"

# ─── CSS Acadêmico ────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Sidebar escura / institucional */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a1628 0%, #12294a 55%, #1a3a5c 100%);
}
section[data-testid="stSidebar"] .stRadio label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] small {
    color: #c8dff7 !important;
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #ffffff !important;
}
section[data-testid="stSidebar"] hr {
    border-color: #2e6da4 !important;
}
/* Cards métrica */
div[data-testid="metric-container"] {
    background: #f0f6ff;
    border: 1px solid #bfdbfe;
    border-radius: 10px;
    padding: 14px !important;
}
/* Cabeçalho TCC */
.tcc-hero {
    background: linear-gradient(135deg, #0a1628 0%, #1a3a5c 50%, #2563eb 100%);
    color: white;
    padding: 28px 36px;
    border-radius: 12px;
    margin-bottom: 22px;
    box-shadow: 0 4px 20px rgba(10,22,40,0.25);
}
.tcc-hero h1 { color: #ffffff !important; font-size: 22px; margin: 0 0 6px 0; line-height: 1.3; }
.tcc-hero .subtitle { color: #93c5fd; font-size: 14px; margin: 2px 0; }
.tcc-hero .authors  { color: #e0f2fe; font-size: 13px; margin-top: 10px; }
.tcc-hero .etapa {
    color: #93c5fd; font-size: 12px; font-weight: 700; letter-spacing: .08em;
    text-transform: uppercase; margin: 0 0 6px 0;
}
/* Boxes */
.box-pergunta {
    background: #eff6ff; border-left: 5px solid #2563eb;
    padding: 14px 18px; border-radius: 0 8px 8px 0; margin: 10px 0;
}
.box-hipotese {
    background: #f0fdf4; border-left: 5px solid #16a34a;
    padding: 14px 18px; border-radius: 0 8px 8px 0; margin: 10px 0;
}
.box-achado {
    background: #fefce8; border-left: 5px solid #ca8a04;
    padding: 12px 16px; border-radius: 0 8px 8px 0; margin: 6px 0;
}
.box-limitacao {
    background: #fff7ed; border-left: 5px solid #ea580c;
    padding: 12px 16px; border-radius: 0 8px 8px 0; margin: 6px 0;
}
.box-futuro {
    background: #f5f3ff; border-left: 5px solid #7c3aed;
    padding: 12px 16px; border-radius: 0 8px 8px 0; margin: 6px 0;
}
/* Caixas didáticas */
.box-leitura {
    background: #f8fafc; border: 1px solid #cbd5e1; border-left: 5px solid #0ea5e9;
    padding: 12px 16px; border-radius: 0 8px 8px 0; margin: 6px 0 16px; font-size: 15px;
}
.passo {
    background: #ffffff; border: 1px solid #dbeafe; border-radius: 10px;
    padding: 14px 16px; height: 100%;
}
.passo .n { font-weight: 700; color: #2563eb; font-size: 12px; letter-spacing: .06em; text-transform: uppercase; }
.passo h4 { margin: 4px 0 6px 0; font-size: 16px; color: #0a1628; }
.passo p { margin: 0; font-size: 14px; color: #334155; }
.cartao {
    background: #f0f6ff; border: 1px solid #bfdbfe; border-radius: 10px;
    padding: 14px 16px; height: 100%; margin-bottom: 8px;
}
.cartao .rot { font-size: 13.5px; color: #475569; line-height: 1.35; }
.cartao .val { font-size: 26px; font-weight: 700; color: #0a1628; line-height: 1.2; margin: 6px 0 4px; overflow-wrap: anywhere; }
.cartao .nota {
    display: inline-block; font-size: 12.5px; color: #1e40af; background: #dbeafe;
    border-radius: 999px; padding: 2px 10px; margin-bottom: 4px;
}
.cartao .det { font-size: 13px; color: #475569; line-height: 1.4; margin-top: 6px; }
.tabela-wrap { overflow-x: auto; margin: 4px 0 14px; }
.tabela { border-collapse: collapse; width: 100%; font-size: 14px; }
.tabela th {
    background: #eff6ff; color: #1e3a8a; text-align: left; padding: 8px 10px;
    border-bottom: 2px solid #bfdbfe; font-weight: 600;
}
.tabela td { padding: 8px 10px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }
.tabela tr:last-child td { border-bottom: 0; }
@media (max-width: 900px) { .stMarkdown table { display: block; overflow-x: auto; } }
/* Navegação entre páginas */
.nav-rotulo { font-size: 12px; color: #64748b; font-weight: 600; margin-bottom: 4px; }
div.stButton > button { width: 100%; }
/* Rodapé */
.footer-bar {
    background: #f1f5f9; border-top: 2px solid #cbd5e1;
    padding: 10px 20px; border-radius: 8px; margin-top: 30px;
    color: #475569; font-size: 12px; text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ─── Constantes ───────────────────────────────────────────────────────────────
CLUSTER_LABELS = {
    0: "Cluster 0 — Norte/NE Vulnerável",
    1: "Cluster 1 — Interior em Desenvolvimento",
    2: "Cluster 2 — Sul/SE Médio",
    3: "Cluster 3 — Grandes Centros",
}
CLUSTER_CORES = {0: "#ef4444", 1: "#f97316", 2: "#3b82f6", 3: "#22c55e"}
REGIOES = {"N": "Norte", "NE": "Nordeste", "CO": "Centro-Oeste", "SE": "Sudeste", "S": "Sul"}
REGIAO_CORES = {"Norte": "#0ea5e9", "Nordeste": "#f97316", "Centro-Oeste": "#8b5cf6",
                "Sudeste": "#22c55e", "Sul": "#ef4444"}
LBCE_CORES = {"D. Infecciosas": "#66c2a5", "D. Não Transmissíveis": "#fc8d62",
              "Imunopreveníveis": "#8da0cb", "Morte Materna": "#e78ac3"}
REGIAO_COORDS = {
    "N":  {"lat": -4.5,  "lon": -62.0},
    "NE": {"lat": -8.5,  "lon": -39.5},
    "CO": {"lat": -15.5, "lon": -52.0},
    "SE": {"lat": -20.0, "lon": -44.0},
    "S":  {"lat": -28.0, "lon": -52.0},
}
FEATURE_NOMES = {
    "const":                "Constante",
    "LOG_PIB_PER_CAPITA":   "PIB per capita (log R$)",
    "LOG_DESPESA_SAUDE_PC": "Despesa saúde p.c. (log R$)",
    "LOG_POPULACAO":        "Tamanho populacional (log)",
    "IDHM":                 "IDH Municipal",
    "GINI":                 "Índice de Gini (desigualdade)",
    "RDPC":                 "Renda domiciliar per capita",
    "PMPOB":                "% em extrema pobreza",
    "ESPVIDA":              "Esperança de vida (anos)",
    "T_ANALF15M":           "Analfabetismo 15+ (%)",
    "T_AGUA":               "Acesso à água encanada (%)",
    "REG_N":                "Região Norte",
    "REG_NE":               "Região Nordeste",
    "REG_S":                "Região Sul",
    "REG_SE":               "Região Sudeste",
    "ANO_2023":             "Ano 2023",
    "ANO_2024":             "Ano 2024",
}
DESCRICOES_CID = {
    "I64":"AVC (tipo não especificado)","I63":"Infarto cerebral (AVC isquêmico)",
    "I61":"Hemorragia intracerebral","I67":"Outras doenças cerebrovasculares",
    "I21":"Infarto agudo do miocárdio","I25":"Doença isquêmica crônica do coração",
    "I10":"Hipertensão essencial","I50":"Insuficiência cardíaca",
    "B57":"Doença de Chagas","B65":"Esquistossomose",
    "A09":"Diarreia e gastroenterite","A90":"Dengue",
    "A39":"Meningite meningocócica","B24":"HIV/AIDS",
    "A15":"Tuberculose respiratória","B18":"Hepatite viral crônica",
    "A41":"Septicemia","E11":"Diabetes mellitus tipo 2",
    "E14":"Diabetes mellitus NE","J18":"Pneumonia",
    "J43":"Enfisema pulmonar","J44":"DPOC",
    "J45":"Asma","C50":"Câncer de mama","C53":"Câncer do colo do útero",
    "C34":"Câncer de pulmão","C16":"Câncer de estômago","C18":"Câncer de cólon",
    "C61":"Câncer de próstata","K70":"Doença alcoólica do fígado",
    "K74":"Cirrose hepática","N18":"Insuficiência renal crônica",
    "O15":"Eclâmpsia","O14":"Pré-eclâmpsia",
    "E43":"Desnutrição proteico-calórica grave","E12":"Diabetes ligado à desnutrição",
    "E13":"Outros tipos de diabetes","F10":"Transtornos pelo uso de álcool",
    "G00":"Meningite bacteriana","G40":"Epilepsia",
    "I62":"Outras hemorragias intracranianas","A91":"Febre hemorrágica da dengue",
    "A04":"Outras infecções intestinais bacterianas","A08":"Infecções intestinais virais",
    "A17":"Tuberculose do sistema nervoso","A19":"Tuberculose miliar",
    "B21":"HIV com neoplasias malignas","J03":"Amigdalite aguda",
    "J06":"Infecções agudas das vias aéreas superiores","J22":"Infecção aguda das vias aéreas inferiores",
    "J40":"Bronquite não especificada","C15":"Câncer de esôfago",
    "C19":"Câncer da junção retossigmoide","C20":"Câncer do reto",
    "C25":"Câncer de pâncreas","C44":"Outras neoplasias malignas da pele",
}
NARRATIVAS_CLUSTER = {
    0: ("Municípios do Norte e Nordeste com os piores indicadores socioeconômicos. "
        "Eclâmpsia (O15), desnutrição grave (E43) e esquistossomose (B65) são as causas mais "
        "distintivas — mortes ligadas ao cuidado na gestação, à nutrição e ao saneamento."),
    1: ("Interior em desenvolvimento, sobretudo no Nordeste e no Norte. Esquistossomose (B65) e "
        "eclâmpsia (O15) marcam o perfil — parasitoses ligadas ao saneamento e complicações na gravidez."),
    2: ("Municípios de porte médio no Sul, Sudeste e Centro-Oeste. Dengue (A90) e enfisema (J43) "
        "são os principais diferenciais, com lifts moderados."),
    3: ("Grandes centros com os melhores indicadores. Nenhuma causa se destaca muito da média "
        "nacional: o perfil de causas é parecido com o do país, com AVC isquêmico (I63) e "
        "infecção meningocócica (A39) entre as mais frequentes em relação à média."),
}


# ─── Loaders ──────────────────────────────────────────────────────────────────
def _modelos_ok() -> list[str]:
    obrig = ["perfil_clusters.csv","metricas_modelos.csv","coeficientes_ols.csv",
             "importancia_features.csv","top_causas_cluster.csv","lbce_por_cluster.csv",
             "lift_causas_cluster.csv","taxa_regiao_comparacao.csv",
             "tendencia_temporal.csv","elbow_silhouette.csv"]
    return [f for f in obrig if not (MODELS_DIR / f).exists()]


@st.cache_data
def _csv(nome: str) -> pd.DataFrame:
    p = MODELS_DIR / nome
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def load_perfil() -> pd.DataFrame:
    df = _csv("perfil_clusters.csv")
    if df.empty:
        return df
    df["label"] = df["CLUSTER"].map(CLUSTER_LABELS)
    df["cor"]   = df["CLUSTER"].map(CLUSTER_CORES)
    for col in ("PIB_pc", "desp_saude_pc"):
        if col in df.columns:
            df[f"{col}_real"] = np.expm1(df[col].clip(lower=0))
    return df


def _br(x: float, casas: int = 1) -> str:
    """Número no formato brasileiro (vírgula decimal)."""
    return f"{x:.{casas}f}".replace(".", ",")


def _p_cientifico(p: float) -> str:
    """p-valor em notação científica legível, ex.: 2,10×10⁻¹⁶."""
    if p >= 0.001:
        return _br(p, 3)
    m, e = f"{p:.2e}".split("e")
    sup = str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{m.replace('.', ',')}×10{sup}"


def _rotular_cid(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["descricao"] = df["CID_CAT3"].map(DESCRICOES_CID).fillna(df["CID_CAT3"])
    return df


def como_ler(texto: str, titulo: str = "Como ler este gráfico") -> None:
    """Caixa de explicação em linguagem simples (aceita HTML)."""
    st.markdown(f'<div class="box-leitura"><strong>💡 {titulo}</strong><br>{texto}</div>',
                unsafe_allow_html=True)


def cartao(alvo, rotulo: str, valor: str, nota: str = "", detalhe: str = "") -> None:
    """Cartão de número que quebra linha em vez de cortar o texto (substitui st.metric)."""
    html = f'<div class="cartao"><div class="rot">{rotulo}</div><div class="val">{valor}</div>'
    if nota:
        html += f'<div class="nota">{nota}</div>'
    if detalhe:
        html += f'<div class="det">{detalhe}</div>'
    alvo.markdown(html + "</div>", unsafe_allow_html=True)


def tabela(df: pd.DataFrame) -> None:
    """Tabela HTML simples, com quebra de linha nas células (sem cortar texto)."""
    st.markdown('<div class="tabela-wrap">' + df.to_html(index=False, classes="tabela", border=0, escape=True)
                + "</div>", unsafe_allow_html=True)


PAGINAS = [
    "🏠 Comece aqui",
    "📚 Entenda os dados",
    "📊 Panorama Nacional",
    "🗺️ Perfis Municipais",
    "🔬 Análise de Causas",
    "📈 Modelagem Estatística",
    "📋 Conclusões",
    "❓ Perguntas frequentes",
]
PAGINAS_SEM_DADOS = ("🏠 Comece aqui", "📚 Entenda os dados", "❓ Perguntas frequentes")


def cabecalho(titulo: str, subtitulo: str) -> None:
    """Cabeçalho padrão das páginas internas."""
    etapa = PAGINAS.index(pagina) + 1
    st.markdown(
        f'<div class="tcc-hero"><p class="etapa">Parte {etapa} de {len(PAGINAS)}</p>'
        f'<h1>{titulo}</h1><p class="subtitle">{subtitulo}</p></div>',
        unsafe_allow_html=True,
    )


def _ir_para(destino: str) -> None:
    st.session_state["pagina_nav"] = destino


def rodape() -> None:
    """Botões de página anterior/próxima e rodapé institucional."""
    i = PAGINAS.index(pagina)
    st.divider()
    col_ant, _, col_prox = st.columns([1, 1, 1])
    if i > 0:
        with col_ant:
            st.markdown('<div class="nav-rotulo">Anterior</div>', unsafe_allow_html=True)
            st.button(f"← {PAGINAS[i - 1]}", key="nav_ant",
                      on_click=_ir_para, args=(PAGINAS[i - 1],))
    if i < len(PAGINAS) - 1:
        with col_prox:
            st.markdown('<div class="nav-rotulo" style="text-align:right">Próxima</div>', unsafe_allow_html=True)
            st.button(f"{PAGINAS[i + 1]} →", key="nav_prox",
                      on_click=_ir_para, args=(PAGINAS[i + 1],))
    st.markdown("""
<div class="footer-bar">
TCC · Ciência da Computação · IESB · 2026/01<br>
João Marcos Santos e Carvalho (2312130063) · Maria Clara Fontenele Silva (2312130230) · Orientador: Prof. Cristiano Lehrer<br>
Dados públicos: SIM/DATASUS, IBGE, Siconfi/Tesouro Nacional e Ipeadata
</div>
""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=110)

    st.markdown("## TCC — IESB 2026/01")
    st.markdown(
        "**Ciência da Computação**\n\n"
        "**Alunos:**  \nJoão Marcos S. Carvalho  \nMaria Clara F. Silva\n\n"
        "**Orientador:**  \nProf. Cristiano Lehrer"
    )
    st.divider()

    if "pagina_nav" not in st.session_state:
        st.session_state["pagina_nav"] = PAGINAS[0]
    pagina = st.radio("Navegação", options=PAGINAS, key="pagina_nav")

    st.divider()
    st.caption(
        "**Fontes de dados:**  \n"
        "SIM/DATASUS · IBGE Sidra  \n"
        "SICONFI/STN · IPEA Data  \n\n"
        "**Período:** 2022–2024  \n"
        "**Cobertura:** mais de 5 mil municípios"
    )

# Volta ao topo quando a página muda
if st.session_state.get("_ultima_pagina") != pagina:
    st.session_state["_ultima_pagina"] = pagina
    components.html(
        "<script>const d=window.parent.document;"
        "for(const s of ['[data-testid=\"stMain\"]','section.main','.main']){const e=d.querySelector(s);if(e){e.scrollTo(0,0);}}"
        "window.parent.scrollTo(0,0);</script>",
        height=0,
    )

# ─── Verifica se os modelos existem ────────────────────────────────────────────
faltando = _modelos_ok()
if faltando and pagina not in PAGINAS_SEM_DADOS:
    st.error(
        "**Dados não encontrados.** Execute o pipeline para gerar os modelos:\n"
        "```\npython pipeline.py\n```\n"
        "Ou copie a pasta `models/` do projeto de referência para `TCC/models/`."
    )
    st.info("As páginas **Comece aqui**, **Entenda os dados** e **Perguntas frequentes** estão disponíveis sem dados.")


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 1 — Comece aqui
# ══════════════════════════════════════════════════════════════════════════════
if pagina == "🏠 Comece aqui":

    st.markdown("""
<div class="tcc-hero">
  <h1>Plataforma de Análise de Dados para Identificar Padrões de<br>
      Mortalidade por Causas Evitáveis no Brasil</h1>
  <p class="subtitle">Trabalho de Conclusão de Curso · Ciência da Computação · IESB · 2026/01</p>
  <p class="authors">
    <strong>Alunos:</strong> João Marcos Santos e Carvalho &nbsp;|&nbsp; Maria Clara Fontenele Silva<br>
    <strong>Orientador:</strong> Prof. Cristiano Lehrer
  </p>
</div>
""", unsafe_allow_html=True)

    st.markdown(
        "Algumas mortes **não deveriam acontecer**: são as chamadas **mortes evitáveis**, que poderiam "
        "ser prevenidas com vacinação, diagnóstico precoce, tratamento adequado e um bom pré-natal no SUS. "
        "Uma ideia comum é que os municípios mais pobres, com **IDH** mais baixo, concentrem essas mortes. "
        "Este trabalho testou essa ideia com dados de **todos os municípios brasileiros entre 2022 e 2024**."
    )

    passos = [
        ("Passo 1", "Juntamos os dados",
         "Baixamos automaticamente dados públicos de 4 fontes do governo: óbitos (SIM/DATASUS), "
         "população e PIB (IBGE), gastos com saúde (Siconfi) e indicadores sociais como IDH e "
         "desigualdade (Ipeadata)."),
        ("Passo 2", "Medimos as mortes evitáveis",
         "Separamos as mortes de 5 a 74 anos que o SUS poderia ter evitado e calculamos uma taxa por "
         "100 mil habitantes <b>ajustada pela idade</b>, para comparar municípios de forma justa."),
        ("Passo 3", "Analisamos",
         "Usamos modelos de regressão (quanto os fatores sociais explicam a taxa), agrupamos municípios "
         "parecidos em 4 perfis (K-Means) e procuramos as causas mais típicas de cada perfil (lift)."),
        ("Passo 4", "Tiramos conclusões",
         "Desigualdade, renda e analfabetismo têm relação com a mortalidade evitável, mas explicam só uma "
         "parte. O que mais diferencia os municípios vulneráveis é o <b>tipo</b> de morte."),
    ]
    cols_p = st.columns(4)
    for col, (n, titulo, texto) in zip(cols_p, passos):
        col.markdown(f'<div class="passo"><div class="n">{n}</div><h4>{titulo}</h4><p>{texto}</p></div>',
                     unsafe_allow_html=True)

    _met = _csv("metricas_modelos.csv")
    _cf = _csv("coeficientes_ols.csv")
    _pf = _csv("perfil_clusters.csv")
    _lf = _csv("lift_causas_cluster.csv")
    if not (_met.empty or _cf.empty or _pf.empty or _lf.empty):
        st.markdown("### Principais resultados")
        _melhor = _met.loc[_met["R2"].idxmax()]
        _gini = _cf.set_index("feature").loc["GINI", "coef"]
        _top0 = _lf[_lf["CLUSTER"] == 0].sort_values("lift", ascending=False).iloc[0]
        r1, r2, r3, r4 = st.columns(4)
        cartao(r1, "Quanto os fatores sociais explicam", f"≈ {_br(_melhor['R2'] * 100, 0)}%",
               f"R² = {_br(_melhor['R2'], 3)} ({_melhor['modelo']})",
               "Explicam cerca de 9 de cada 100 partes da diferença entre os municípios. "
               "O resto depende de outros fatores.")
        cartao(r2, "Fator com maior coeficiente", "Desigualdade (Gini)",
               f"β = {'+' if _gini >= 0 else '−'}{_br(abs(_gini))}",
               f"Um aumento de 0,1 no Gini se associa a {_br(_gini / 10)} mortes evitáveis a mais "
               "por 100 mil habitantes.")
        cartao(r3, "Taxa ajustada pela idade nos 4 perfis",
               f"{_br(_pf['taxa_padronizada'].min())} a {_br(_pf['taxa_padronizada'].max())}",
               "mortes por 100 mil hab.",
               "Depois do ajuste pela idade, os quatro perfis de município ficam com taxas próximas.")
        cartao(r4, "Causa mais típica dos municípios vulneráveis",
               DESCRICOES_CID.get(_top0["CID_CAT3"], _top0["CID_CAT3"]),
               f"{_br(_top0['lift'], 2)}× a média do país",
               "Complicação grave da pressão alta na gravidez, evitável com um bom pré-natal.")

    st.markdown("### Como navegar")
    st.markdown("""
| Página | O que você encontra |
|---|---|
| 📚 **Entenda os dados** | O que é morte evitável, cada fator socioeconômico, as fontes e por que ajustamos pela idade |
| 📊 **Panorama Nacional** | Números gerais, a comparação entre regiões e a evolução de 2022 a 2024 |
| 🗺️ **Perfis Municipais** | Os 4 grupos de municípios parecidos e como cada um é |
| 🔬 **Análise de Causas** | As causas de morte mais comuns e as mais típicas de cada grupo |
| 📈 **Modelagem Estatística** | O que os modelos mostram, traduzido em números do dia a dia |
| 📋 **Conclusões** | Respostas, limitações e próximos passos |
| ❓ **Perguntas frequentes** | Dúvidas comuns sobre o projeto |
""")

    st.divider()
    st.markdown("## A pesquisa em detalhe")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### Pergunta de Pesquisa")
        st.markdown("""
<div class="box-pergunta">
Em que medida indicadores socioeconômicos municipais — IDH, Gini, renda,
saneamento e gasto em saúde — explicam as taxas de mortalidade por causas
evitáveis nos municípios brasileiros entre 2022 e 2024?
</div>
""", unsafe_allow_html=True)

        st.markdown("### Hipótese")
        st.markdown("""
<div class="box-hipotese">
Municípios com piores indicadores socioeconômicos (menor IDH-M, maior Gini,
menor acesso a saneamento) apresentam taxas de mortalidade evitável
significativamente maiores, mesmo após controle pela estrutura etária da
população — evidenciando iniquidades em saúde reduzíveis por políticas
públicas de atenção básica.
</div>
""", unsafe_allow_html=True)

        st.markdown("### Objetivo Geral")
        st.info(
            "Desenvolver uma plataforma computacional para ingestão, processamento e análise "
            "da correlação entre o IDH e a mortalidade evitável no Brasil, integrando dados "
            "abertos do SIM/DATASUS, IBGE, SICONFI e IPEA."
        )

    with col_b:
        st.markdown("### Pipeline Técnico")
        st.markdown("""
| Etapa | Tecnologia | Saída |
|---|---|---|
| **Extract** | FTP do DATASUS + APIs REST | Microdados brutos (.parquet) |
| **Transform** | Pandas + LBCE | feature_matrix.parquet |
| **Load** | Apache Parquet | Formato colunar otimizado |
| **Clusterização** | K-Means (k=4) | perfil_clusters.csv |
| **Regressão** | OLS + RF + XGBoost | coeficientes_ols.csv |
| **Mineração** | Lift por CID-10 | lift_causas_cluster.csv |
| **Dashboard** | Streamlit + Plotly | Esta plataforma |
""")

        st.markdown("### Objetivos Específicos")
        st.markdown("""
1. Estruturar um **pipeline ETL** automatizado via FTP do DATASUS e APIs públicas
2. Armazenar os dados processados em **formato Parquet** (colunar, comprimido)
3. Aplicar **K-Means** para agrupar municípios com perfis socioeconômicos similares
4. Quantificar a associação via **regressão OLS** com erros cluster-robust
5. Identificar **causas CID-10 distintivas** por grupo via análise de lift
6. Disponibilizar os resultados nesta **plataforma interativa**
""")

    st.divider()

    st.markdown("### Fontes de Dados")
    st.markdown("""
| Fonte | Conteúdo | Acesso |
|---|---|---|
| **SIM/DATASUS** | Microdados de óbitos com CID-10 (2022–2024) | FTP público do DATASUS |
| **IBGE Sidra** | População municipal (Censo 2022), PIB municipal | API REST |
| **SICONFI/STN** | Despesa municipal em saúde (Função 10) | API REST |
| **IPEA/Atlas DH** | IDH-M, Gini, renda, saneamento, esperança de vida | API OData do Ipeadata |
""")

    st.divider()

    st.markdown("### Lista Brasileira de Causas Evitáveis (LBCE)")
    st.markdown(
        "Classificação de Malta et al. (2007/2010) — 195 categorias CID-10 (3 caracteres), faixa etária **5–74 anos**. "
        "Causas externas (acidentes, homicídios) deliberadamente excluídas: determinantes "
        "são distintos das variáveis socioeconômicas do modelo."
    )
    lb = _csv("lbce_por_cluster.csv")

    def _faixa(col: str, casas: int) -> str:
        if lb.empty or col not in lb.columns:
            return "—"
        return f"{_br(lb[col].min(), casas)}–{_br(lb[col].max(), casas)}%"

    st.caption("Participação de cada grupo nas mortes evitáveis (faixa entre os 4 clusters, 2022–2024).")
    col_l1, col_l2, col_l3, col_l4 = st.columns(4)
    cartao(col_l1, "Imunopreveníveis", _faixa("imunoprevencao", 2), "evitáveis com vacinação")
    cartao(col_l2, "Doenças infecciosas", _faixa("doencas_infecciosas", 1), "diagnóstico e tratamento")
    cartao(col_l3, "Doenças não transmissíveis", _faixa("doencas_nao_transmissiveis", 1), "prevenção e atenção básica")
    cartao(col_l4, "Morte materna", _faixa("morte_materna", 2), "gestação e parto")


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 2 — Entenda os dados
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "📚 Entenda os dados":

    cabecalho("📚 Entenda os dados", "O que medimos, quais fatores usamos, de onde vêm os dados e por que ajustamos as taxas pela idade.")

    st.markdown(
        "Esta página explica, em linguagem simples, **cada informação usada no trabalho**: o que ela "
        "significa, de onde veio e como foi calculada. Se surgir uma dúvida nas outras páginas, a resposta "
        "provavelmente está aqui."
    )

    t_mortes, t_fatores, t_fontes, t_taxa, t_como, t_glos = st.tabs([
        "☠️ Mortes evitáveis", "🏘️ Fatores socioeconômicos", "🗂️ Fontes de dados",
        "⚖️ Taxa bruta × padronizada", "🔧 Como o trabalho foi feito", "📖 Glossário",
    ])

    # ── Mortes evitáveis ────────────────────────────────────────────────────
    with t_mortes:
        st.markdown("### O que é uma morte evitável?")
        st.markdown(
            "É uma morte que **não deveria ter acontecido** se o sistema de saúde tivesse agido a tempo: "
            "com vacina, diagnóstico precoce, tratamento adequado ou acompanhamento da gestação. "
            "Por isso ela é usada para avaliar se a saúde pública está funcionando."
        )
        st.markdown(
            "Para decidir quais mortes são evitáveis, usamos a **Lista Brasileira de Causas de Mortes "
            "Evitáveis** (Malta et al., 2007 e 2010), feita para o SUS. Cada morte tem uma **causa básica** "
            "registrada na Declaração de Óbito com um código da **CID-10** (Classificação Internacional de "
            "Doenças). Comparamos esse código com a lista, que tem 195 códigos de 3 caracteres."
        )
        lb = _csv("lbce_por_cluster.csv")

        def _fx(col: str, casas: int) -> str:
            if lb.empty or col not in lb.columns:
                return "—"
            return f"{_br(lb[col].min(), casas)} a {_br(lb[col].max(), casas)}%"

        st.markdown("#### Os 4 grupos de causas que usamos")
        st.markdown(f"""
| Grupo | Evitável com… | Exemplos | % das mortes evitáveis |
|---|---|---|---|
| **Imunoprevenção** | vacinação | tétano, difteria, coqueluche, sarampo, hepatite B | {_fx("imunoprevencao", 2)} |
| **Doenças infecciosas** | diagnóstico e tratamento | diarreia, tuberculose, dengue, HIV, doença de Chagas, esquistossomose, pneumonia | {_fx("doencas_infecciosas", 1)} |
| **Doenças não transmissíveis** | prevenção e atenção básica | infarto, AVC, hipertensão, diabetes, desnutrição, alguns cânceres, doenças do pulmão | {_fx("doencas_nao_transmissiveis", 1)} |
| **Morte materna** | pré-natal e parto seguros | eclâmpsia, pré-eclâmpsia e outras complicações da gravidez | {_fx("morte_materna", 2)} |
""")
        st.caption("A última coluna mostra a variação entre os 4 perfis de município (2022–2024).")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            como_ler(
                "A lista usada vale para quem tem <b>de 5 a 74 anos</b>. Crianças menores de 5 anos têm uma "
                "lista própria, com outras causas. Acima de 75 anos fica difícil dizer se a morte era evitável, "
                "porque as pessoas costumam ter várias doenças ao mesmo tempo.",
                "Por que só de 5 a 74 anos?")
        with col_m2:
            como_ler(
                "A lista original tem um quinto grupo: <b>causas externas</b> (acidentes, homicídios, suicídios). "
                "Ele ficou de fora porque depende de segurança pública e trânsito, e não dos fatores "
                "socioeconômicos e de saúde que este trabalho estuda.",
                "Por que acidentes e violência ficaram de fora?")

    # ── Fatores socioeconômicos ─────────────────────────────────────────────
    with t_fatores:
        st.markdown("### Os fatores socioeconômicos")
        st.markdown(
            "São as características de cada município que usamos para tentar **explicar** as diferenças na "
            "mortalidade evitável. Os indicadores sociais vêm do **Atlas do Desenvolvimento Humano** "
            "(PNUD/IPEA/FJP), calculado com o **Censo 2010**, o mais recente disponível por município. "
            "Os dados de população, PIB e gasto em saúde são mais recentes."
        )
        pf = load_perfil()

        def _faixa_cluster(col: str, fmt) -> str:
            if pf.empty or col not in pf.columns:
                return ""
            lo, hi = pf.loc[pf[col].idxmin()], pf.loc[pf[col].idxmax()]
            return (f"Nos 4 perfis de município, a média vai de **{fmt(lo[col])}** (Cluster {int(lo['CLUSTER'])}) "
                    f"a **{fmt(hi[col])}** (Cluster {int(hi['CLUSTER'])}).")

        fatores = [
            ("IDHM — Índice de Desenvolvimento Humano Municipal", "0 a 1 (quanto maior, melhor)",
             "Um resumo do desenvolvimento do município que junta três dimensões: <b>renda</b>, "
             "<b>educação</b> e <b>longevidade</b> (quanto tempo as pessoas vivem).",
             "Atlas DH · Censo 2010", "Era a hipótese principal: municípios com IDHM baixo teriam mais mortes evitáveis.",
             "IDHM", lambda v: _br(v, 3)),
            ("Índice de Gini — desigualdade de renda", "0 a 1 (quanto maior, mais desigual)",
             "Mede como a renda está distribuída. Zero seria todos ganhando igual; 1 seria uma pessoa com toda a renda.",
             "Atlas DH · Censo 2010", "Onde a renda é muito concentrada, parte da população tem menos acesso a serviços de saúde.",
             "GINI", lambda v: _br(v, 3)),
            ("Renda por pessoa", "reais por mês (valores de 2010)",
             "A renda média de cada morador, somando a renda da casa e dividindo pelo número de pessoas.",
             "Atlas DH · Censo 2010", "Renda influencia alimentação, moradia e acesso a cuidados.",
             None, None),
            ("% em extrema pobreza", "% da população",
             "Percentual de moradores com renda por pessoa muito baixa (indicador PMPOB do Atlas DH).",
             "Atlas DH · Censo 2010", "A pobreza está ligada a desnutrição, saneamento ruim e menos acesso à saúde.",
             None, None),
            ("Esperança de vida", "anos",
             "Quantos anos, em média, uma pessoa que nasce no município deve viver.",
             "Atlas DH · Censo 2010", "Resume as condições gerais de saúde e de vida do lugar.",
             "ESPVIDA", lambda v: f"{_br(v)} anos"),
            ("Analfabetismo", "% das pessoas com 15 anos ou mais",
             "Percentual de pessoas com 15 anos ou mais que não sabem ler e escrever.",
             "Atlas DH · Censo 2010", "Escolaridade ajuda a entender orientações de saúde e a procurar atendimento.",
             "ANALF15M", lambda v: f"{_br(v)}%"),
            ("Acesso à água encanada", "% da população",
             "Percentual de moradores em casas com água encanada.",
             "Atlas DH · Censo 2010", "Água tratada previne diarreias e doenças parasitárias, como a esquistossomose.",
             "T_AGUA", lambda v: f"{_br(v)}%"),
            ("PIB por habitante", "reais por habitante por ano",
             "Toda a riqueza produzida no município (PIB de 2021) dividida pela população (Censo 2022).",
             "IBGE", "Indica a capacidade econômica do município.",
             "PIB_pc_real", lambda v: f"R$ {_br(v, 0)}"),
            ("Gasto em saúde por habitante", "reais por habitante por ano",
             "Quanto a prefeitura gastou com saúde no ano (despesa liquidada), dividido pela população.",
             "Siconfi/Tesouro Nacional · 2022 a 2024", "Mostra o investimento local em saúde.",
             "desp_saude_pc_real", lambda v: f"R$ {_br(v, 0)}"),
            ("Tamanho da população", "habitantes",
             "Número de moradores do município.",
             "IBGE · Censo 2022", "Municípios maiores e menores têm estruturas de saúde e registro diferentes.",
             None, None),
        ]
        cols_f = st.columns(2)
        for i, (nome, unidade, oque, fonte, porque, col_pf, fmt) in enumerate(fatores):
            with cols_f[i % 2]:
                with st.container(border=True):
                    st.markdown(f"**{nome}**")
                    st.markdown(f"<span style='font-size:14px'>{oque}</span>", unsafe_allow_html=True)
                    st.markdown(f"📏 **Unidade:** {unidade}  \n🗂️ **Fonte:** {fonte}  \n🎯 **Por que importa:** {porque}")
                    if col_pf:
                        faixa = _faixa_cluster(col_pf, fmt)
                        if faixa:
                            st.caption(faixa)
        como_ler(
            "PIB, gasto em saúde e população variam muito: alguns municípios são enormes ou muito ricos. "
            "Nos modelos usamos o <b>logaritmo</b> desses valores, que diminui o peso dos extremos. "
            "Na prática, a pergunta passa a ser “o que acontece quando o valor <b>dobra</b>?” em vez de "
            "“quando aumenta R$ 1?”. Os valores de PIB e gasto mostrados acima são médias geométricas dos grupos.",
            "Por que alguns fatores aparecem com “log”?")

    # ── Fontes ──────────────────────────────────────────────────────────────
    with t_fontes:
        st.markdown("### De onde vêm os dados")
        st.markdown(
            "Todos os dados são **públicos e oficiais**. O programa baixa tudo automaticamente, sem "
            "nenhuma planilha montada à mão."
        )
        st.markdown("""
| Fonte | O que usamos | Período | Como foi obtido |
|---|---|---|---|
| **SIM/DATASUS** (Ministério da Saúde) | Cada óbito registrado: causa básica (CID-10), idade e município onde a pessoa morava | 2022 a 2024 | Servidor FTP público do DATASUS (81 arquivos: 27 estados × 3 anos) |
| **IBGE / Sidra** | População total e por faixa de idade; PIB municipal | Censo 2022; PIB 2021 | API do IBGE (tabelas 4714, 9514 e 5938) |
| **Siconfi / Tesouro Nacional** | Gasto das prefeituras com saúde (RREO, Anexo 2) | 2022 a 2024 | API de dados abertos do Siconfi, uma consulta por município e ano |
| **Ipeadata / Atlas DH** | IDHM, Gini, renda, pobreza, esperança de vida, analfabetismo e água encanada | Censo 2010 | API OData do Ipeadata |
""")
        como_ler(
            "Usamos o município onde a pessoa <b>morava</b>, e não onde ela morreu. Assim, uma cidade com um "
            "grande hospital não “recebe” as mortes de pacientes vindos de toda a região.",
            "Um detalhe importante")
        como_ler(
            "Os indicadores do Atlas são do Censo 2010 porque o Atlas com o Censo 2022 ainda não foi "
            "publicado. Essa é uma das limitações do trabalho, descrita na página de Conclusões.",
            "Por que dados de 2010?")

    # ── Taxa bruta × padronizada ────────────────────────────────────────────
    with t_taxa:
        st.markdown("### Por que ajustar a taxa pela idade?")
        st.markdown(
            "Para comparar municípios de tamanhos diferentes, usamos a **taxa por 100 mil habitantes**: "
            "o número de mortes evitáveis dividido pela população, vezes 100 mil. Essa é a **taxa bruta**."
        )
        st.markdown(
            "O problema é que **a idade pesa muito**. A maior parte das mortes evitáveis é por doenças como "
            "infarto, AVC e diabetes, que aparecem mais em pessoas mais velhas. Um município com muitos idosos "
            "terá mais mortes mesmo que a saúde funcione muito bem. A **taxa padronizada** corrige isso: ela "
            "calcula como seria a taxa se todos os municípios tivessem a mesma distribuição de idades "
            "(a do Brasil no Censo 2022)."
        )
        st.markdown("#### Experimente")
        st.caption("Exemplo ilustrativo com números fictícios: dois grupos de idade, com o mesmo risco em todos os municípios.")
        p_idosos = st.slider("Percentual de pessoas mais velhas no município", 5, 50, 10, step=5,
                             format="%d%%", key="slider_idosos")
        risco_j, risco_i, padrao_i = 50, 500, 30
        bruta_ex = (100 - p_idosos) / 100 * risco_j + p_idosos / 100 * risco_i
        pad_ex = (100 - padrao_i) / 100 * risco_j + padrao_i / 100 * risco_i
        e1, e2 = st.columns(2)
        cartao(e1, "Taxa bruta", f"{_br(bruta_ex, 0)} por 100 mil", "muda com a idade da população")
        cartao(e2, "Taxa padronizada", f"{_br(pad_ex, 0)} por 100 mil", "fica igual: o risco é o mesmo")
        como_ler(
            f"Neste exemplo, jovens têm risco de {risco_j} e pessoas mais velhas de {risco_i} mortes por 100 mil, "
            "em qualquer município. Arraste o controle: a <b>taxa bruta</b> sobe quando há mais pessoas velhas, "
            "mas a <b>taxa padronizada</b> não muda, porque o risco real é o mesmo. É isso que permite comparar "
            "o Norte, mais jovem, com o Sul, mais envelhecido.",
            "O que o exemplo mostra")

        rg = _csv("taxa_regiao_comparacao.csv")
        if not rg.empty and {"REGIAO", "taxa_bruta", "taxa_padronizada"} <= set(rg.columns):
            r = rg.set_index("REGIAO")
            st.markdown("#### O que aconteceu nos dados reais")
            st.markdown(
                f"Pela taxa bruta, o **Norte** parecia ter a menor mortalidade evitável do país "
                f"({_br(r.loc['N', 'taxa_bruta'])} por 100 mil) e o **Sul** uma das maiores "
                f"({_br(r.loc['S', 'taxa_bruta'])}). Depois do ajuste pela idade, o Norte sobe para "
                f"{_br(r.loc['N', 'taxa_padronizada'])} e o Sul cai para {_br(r.loc['S', 'taxa_padronizada'])}: "
                "**as diferenças entre as regiões quase desaparecem**. Por isso a taxa padronizada é a medida "
                "principal de todo o trabalho."
            )
        with st.expander("Ver a fórmula"):
            st.latex(r"TP = \sum_{f} \frac{O_f}{N_f} \times \frac{P_f}{P} \times 100.000")
            st.markdown(
                "- $O_f$: mortes evitáveis do município na faixa de idade $f$ (5–9, 10–14, …, 70–74 anos)\n"
                "- $N_f$: população do município nessa faixa\n"
                "- $P_f$: população do Brasil nessa faixa (Censo 2022)\n"
                "- $P$: população total do Brasil"
            )

    # ── Como foi feito ──────────────────────────────────────────────────────
    with t_como:
        st.markdown("### Como o trabalho foi feito")
        fluxo = ROOT / "figuras" / "figura_fluxo_trabalho.png"
        col_fl1, col_fl2 = st.columns([2, 3])
        with col_fl1:
            if fluxo.exists():
                st.image(str(fluxo), caption="Etapas do trabalho e ferramentas utilizadas (Figura 1 do artigo)")
        with col_fl2:
            st.markdown("""
**1. Extração.** Um programa em Python baixa os dados das quatro fontes pela internet (FTP e APIs).
Se a conexão cair, ele continua de onde parou, sem baixar de novo o que já tem.

**2. Transformação.** Cada óbito é conferido: a idade é calculada, ficam só as pessoas de 5 a 74 anos
e a causa é comparada com a lista de causas evitáveis. Depois contamos as mortes por município, ano,
faixa de idade e causa, e calculamos as taxas bruta e padronizada.

**3. Carga.** Tudo é juntado numa única tabela, com uma linha para cada município em cada ano,
guardada no formato Apache Parquet (compacto e rápido de ler).

**4. Análises.**
- **Regressão** (OLS, Random Forest e XGBoost): mede quanto os fatores socioeconômicos explicam a taxa.
- **Agrupamento** (K-Means): junta municípios com condições de vida parecidas em 4 perfis.
- **Mineração de causas** (lift): mostra quais causas são mais típicas de cada perfil.

**5. Resultados.** As tabelas e figuras do artigo e este site (feito com Streamlit e Plotly).
""")
        como_ler(
            "Python 3.12, pandas e NumPy (tratamento dos dados), statsmodels, scikit-learn e xgboost (modelos), "
            "Apache Parquet (armazenamento), Streamlit e Plotly (este site). O código está no GitHub.",
            "Ferramentas usadas")

    # ── Glossário ───────────────────────────────────────────────────────────
    with t_glos:
        st.markdown("### Glossário")
        st.markdown("""
- **CID-10** — Classificação Internacional de Doenças. Cada doença tem um código, por exemplo **I21** (infarto) ou **O15** (eclâmpsia).
- **Causa básica** — a doença que deu início à sequência de eventos que levou à morte.
- **Taxa por 100 mil habitantes** — quantas mortes haveria a cada 100 mil moradores. Permite comparar municípios de tamanhos diferentes.
- **Taxa padronizada** — a taxa ajustada como se todos os municípios tivessem a mesma distribuição de idades.
- **Cluster (perfil, grupo)** — conjunto de municípios com condições socioeconômicas parecidas.
- **K-Means** — técnica que separa os municípios em grupos parecidos entre si.
- **Lift** — quantas vezes uma causa aparece mais (ou menos) entre as mortes de um grupo do que no país.
- **Regressão** — técnica que mede como a taxa muda quando um fator muda.
- **Coeficiente (β)** — quanto a taxa muda quando o fator aumenta uma unidade, com os outros fatores iguais.
- **p-valor** — a chance de o resultado aparecer só por acaso. Abaixo de 0,05 dizemos que é **estatisticamente significativo**.
- **R²** — quanto da diferença entre os municípios o modelo consegue explicar (de 0 a 1, ou de 0% a 100%).
- **RMSE e MAE** — o tamanho médio do erro do modelo, em mortes por 100 mil habitantes.
- **ANOVA** — teste que verifica se as médias de vários grupos são realmente diferentes.
- **Silhueta** — nota de −1 a 1 que diz se os grupos ficaram bem separados.
- **Associação × causa** — este estudo mostra fatores que andam junto com a mortalidade; isso não prova que um causa o outro.
""")


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 3 — Panorama Nacional
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "📊 Panorama Nacional":

    cabecalho("📊 Panorama Nacional da Mortalidade Evitável", "Os números gerais, a comparação entre as regiões com e sem ajuste pela idade e a evolução de 2022 a 2024.")

    if faltando:
        st.stop()

    perfil   = load_perfil()
    tendencia = _csv("tendencia_temporal.csv")
    regiao   = _csv("taxa_regiao_comparacao.csv")

    if not regiao.empty and "REGIAO" in regiao.columns:
        regiao["regiao_nome"] = regiao["REGIAO"].map(REGIOES)

    # KPIs
    total_obitos = int(tendencia["obitos_total"].sum()) if not tendencia.empty and "obitos_total" in tendencia.columns else 0

    taxa_bruta_p = 0.0
    taxa_pad_p   = 0.0
    if not perfil.empty and "%_pop_brasil" in perfil.columns:
        if "taxa_bruta" in perfil.columns:
            taxa_bruta_p = float((perfil["taxa_bruta"] * perfil["%_pop_brasil"]).sum() / 100)
        if "taxa_padronizada" in perfil.columns:
            taxa_pad_p = float((perfil["taxa_padronizada"] * perfil["%_pop_brasil"]).sum() / 100)

    c1, c2, c3, c4 = st.columns(4)
    cartao(c1, "Municípios analisados", "Mais de 5 mil", "",
           "Todos os municípios com dados disponíveis nas quatro fontes.")
    cartao(c2, "Mortes evitáveis (3 anos)", f"{total_obitos:,}".replace(",", "."), "",
           "Pessoas de 5 a 74 anos, de 2022 a 2024.")
    cartao(c3, "Taxa bruta média", _br(taxa_bruta_p), "por 100 mil habitantes",
           "Sem ajuste pela idade (média dos 4 perfis, ponderada pela população).")
    cartao(c4, "Taxa padronizada média", _br(taxa_pad_p), "por 100 mil habitantes",
           "Ajustada pela idade, com a população do Brasil no Censo 2022.")

    como_ler(
        "<b>Taxa bruta</b> = mortes evitáveis ÷ população × 100 mil. "
        "<b>Taxa padronizada</b> = a mesma conta, ajustada pela idade, para que um município com mais idosos "
        "não pareça pior só por ser mais velho. A explicação completa está em 📚 Entenda os dados.",
        "Dois números que aparecem em todo o site")

    st.divider()

    # ── Paradoxo bruta vs padronizada ─────────────────────────────────────────
    st.subheader("O Paradoxo: Taxa Bruta vs. Padronizada por Região")
    st.markdown(
        "Municípios desenvolvidos têm populações mais envelhecidas. Como doenças crônicas "
        "matam próximo aos 70 anos, o Sul aparecia com maior mortalidade pela taxa bruta — "
        "o contrário do esperado. A padronização etária direta corrige esse viés."
    )

    if not regiao.empty and "taxa_bruta" in regiao.columns and "taxa_padronizada" in regiao.columns:
        ord_reg2 = regiao.set_index("REGIAO").reindex(["N","NE","CO","SE","S"]).reset_index()
        ord_reg2["regiao_nome"] = ord_reg2["REGIAO"].map(REGIOES)

        fig_par = go.Figure()
        fig_par.add_trace(go.Bar(
            name="Taxa bruta /100k", x=ord_reg2["regiao_nome"], y=ord_reg2["taxa_bruta"],
            marker_color=COR_NEUTRA, texttemplate="%{y:.1f}", textposition="outside",
        ))
        fig_par.add_trace(go.Bar(
            name="Taxa padronizada /100k", x=ord_reg2["regiao_nome"], y=ord_reg2["taxa_padronizada"],
            marker_color=COR_PRIM, texttemplate="%{y:.1f}", textposition="outside",
        ))
        fig_par.update_layout(
            barmode="group", height=360,
            yaxis_title="Óbitos evitáveis por 100k hab.",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        grafico(fig_par)
        como_ler(
            "Para cada região há duas barras: a <b>cinza</b> é a taxa bruta e a <b>azul</b> é a taxa ajustada "
            "pela idade. Repare que, nas cinzas, as diferenças entre regiões são grandes. Nas azuis, elas "
            "ficam bem menores. O Norte e o Nordeste têm população mais jovem, por isso a taxa sobe depois "
            "do ajuste; o Sul e o Sudeste são mais envelhecidos, por isso ela cai.")
        rg = regiao.set_index("REGIAO")
        menor_b, maior_b = rg["taxa_bruta"].idxmin(), rg["taxa_bruta"].idxmax()
        d_menor = rg.loc[menor_b, "taxa_padronizada"] - rg.loc[menor_b, "taxa_bruta"]
        d_maior = rg.loc[maior_b, "taxa_padronizada"] - rg.loc[maior_b, "taxa_bruta"]
        st.info(
            f"**{REGIOES[menor_b]}:** taxa bruta {_br(rg.loc[menor_b, 'taxa_bruta'])} (a menor do país) → "
            f"padronizada {_br(rg.loc[menor_b, 'taxa_padronizada'])} ({'+' if d_menor >= 0 else '−'}{_br(abs(d_menor))}).  \n"
            f"**{REGIOES[maior_b]}:** taxa bruta {_br(rg.loc[maior_b, 'taxa_bruta'])} (a maior) → "
            f"padronizada {_br(rg.loc[maior_b, 'taxa_padronizada'])} ({'+' if d_maior >= 0 else '−'}{_br(abs(d_maior))}).  \n"
            f"Após a padronização, as regiões ficam próximas: de {_br(rg['taxa_padronizada'].min())} a "
            f"{_br(rg['taxa_padronizada'].max())} óbitos por 100 mil habitantes."
        )

    st.divider()

    col_t, col_c = st.columns(2)

    with col_t:
        st.subheader("Evolução temporal (2022–2024)")
        if not tendencia.empty and "taxa_media" in tendencia.columns:
            fig_tend = go.Figure()
            fig_tend.add_trace(go.Scatter(
                x=tendencia["ANO"].astype(str), y=tendencia["taxa_media"],
                mode="lines+markers+text",
                marker=dict(size=14, color=COR_PRIM),
                line=dict(width=3, color=COR_PRIM),
                texttemplate="%{y:.1f}",
                textposition="top center",
                fill="tozeroy", fillcolor="rgba(37,99,235,0.08)",
            ))
            fig_tend.update_layout(
                height=290, yaxis_title="Taxa padronizada /100k",
                xaxis=dict(type="category", range=[-0.4, len(tendencia) - 0.6]),
                yaxis=dict(range=[0, float(tendencia["taxa_media"].max()) * 1.2]),
            )
            grafico(fig_tend)
            _t = tendencia.set_index("ANO")["taxa_media"]
            como_ler(
                f"Cada ponto é a média da taxa ajustada pela idade dos municípios naquele ano: "
                f"{_br(_t.iloc[0])} em {_t.index[0]}, {_br(_t.iloc[1])} em {_t.index[1]} e "
                f"{_br(_t.iloc[2])} em {_t.index[2]}. A taxa ficou relativamente estável, com leve queda "
                "em 2023 e alta em 2024.")

    with col_c:
        st.subheader("Taxa padronizada por cluster")
        if not perfil.empty and "taxa_padronizada" in perfil.columns:
            df_cl = perfil.assign(rotulo=perfil["label"].map(
                lambda t: "<br>".join([t.split(" — ")[0]] + textwrap.wrap(t.split(" — ")[-1], 12, break_long_words=False))))
            fig_cl = px.bar(
                df_cl, x="rotulo", y="taxa_padronizada", color="label",
                color_discrete_map={v: CLUSTER_CORES[k] for k, v in CLUSTER_LABELS.items()},
                labels={"taxa_padronizada":"Taxa padronizada /100k","rotulo":""},
                text_auto=".1f",
            )
            fig_cl.update_layout(showlegend=False, height=290, xaxis_tickangle=0)
            fig_cl.update_traces(textposition="outside")
            grafico(fig_cl)
            como_ler(
                "Os municípios foram separados em 4 perfis conforme suas condições de vida (veja 🗺️ Perfis "
                f"Municipais). As taxas ajustadas ficam próximas, entre {_br(perfil['taxa_padronizada'].min())} "
                f"e {_br(perfil['taxa_padronizada'].max())} por 100 mil. O grupo mais vulnerável (vermelho) "
                "tem a <b>menor</b> taxa, ao contrário do que se esperava.")

    # ── Scatter IDH × mortalidade ─────────────────────────────────────────────
    if not perfil.empty and "IDHM" in perfil.columns and "taxa_padronizada" in perfil.columns:
        st.divider()
        st.subheader("IDH Municipal × Taxa padronizada por cluster")
        fig_sc = px.scatter(
            perfil, x="IDHM", y="taxa_padronizada",
            size="n_municipios" if "n_municipios" in perfil.columns else None,
            color="label",
            color_discrete_map={v: CLUSTER_CORES[k] for k, v in CLUSTER_LABELS.items()},
            text="label",
            labels={"IDHM":"IDH Municipal","taxa_padronizada":"Taxa padronizada /100k",
                    "label":"Cluster","n_municipios":"Nº municípios"},
        )
        # Nomes dos pontos das pontas alinhados para dentro, para não saírem do quadro em telas estreitas
        _xmin, _xmax = perfil["IDHM"].min(), perfil["IDHM"].max()
        for _tr in fig_sc.data:
            _x = float(_tr.x[0])
            _tr.textposition = ("top right" if _x == _xmin else
                                "top left" if _x == _xmax else "top center")
        fig_sc.update_traces(textfont_size=10)
        _fx = (perfil["IDHM"].max() - perfil["IDHM"].min()) * 0.3
        _fy = (perfil["taxa_padronizada"].max() - perfil["taxa_padronizada"].min()) * 0.25
        fig_sc.update_layout(
            showlegend=False, height=380,
            xaxis=dict(range=[perfil["IDHM"].min() - _fx, perfil["IDHM"].max() + _fx]),
            yaxis=dict(range=[perfil["taxa_padronizada"].min() - _fy,
                              perfil["taxa_padronizada"].max() + _fy]),
        )
        grafico(fig_sc)
        st.caption("Cada ponto representa um cluster. Tamanho proporcional ao número de municípios.")
        como_ler(
            "Se fosse verdade que “quanto maior o IDH, menor a mortalidade evitável”, os pontos desceriam da "
            "esquerda para a direita. Isso não acontece: o grupo com menor IDHM tem a menor taxa ajustada e os "
            "grupos mais desenvolvidos ficam um pouco acima. Uma explicação provável é que municípios menores "
            "e mais remotos registram menos óbitos no sistema, o que diminui suas taxas (veja as limitações "
            "em 📋 Conclusões).")


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 3 — Perfis Municipais
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "🗺️ Perfis Municipais":

    cabecalho("🗺️ Perfis Municipais — Clusterização K-Means", "Os municípios foram agrupados em 4 perfis com condições de vida parecidas (K-Means). Veja como é cada perfil e qual a sua mortalidade evitável.")

    if faltando:
        st.stop()

    perfil   = load_perfil()
    lbce     = _csv("lbce_por_cluster.csv")
    comp_reg = _csv("composicao_regional_cluster.csv")
    elbow    = _csv("elbow_silhouette.csv")

    if not lbce.empty and "CLUSTER" in lbce.columns:
        lbce["label"] = lbce["CLUSTER"].map(CLUSTER_LABELS)
    if not comp_reg.empty and "CLUSTER" in comp_reg.columns:
        comp_reg["label"] = comp_reg["CLUSTER"].map(CLUSTER_LABELS)

    st.markdown(
        "**K-Means (k=4)** aplicado sobre 7 variáveis socioeconômicas padronizadas (StandardScaler). "
        "A taxa de mortalidade **não entrou** no clustering — os perfis emergem exclusivamente "
        "do contexto socioeconômico, evitando circularidade na análise."
    )
    como_ler(
        "O computador comparou os municípios por 7 características: IDHM, desigualdade (Gini), PIB por "
        "habitante, gasto em saúde por habitante, analfabetismo, acesso à água e esperança de vida. Depois "
        "juntou os municípios mais parecidos em <b>4 grupos</b> (clusters). A mortalidade <b>não</b> foi usada "
        "para formar os grupos: primeiro separamos pelas condições de vida e só depois comparamos as mortes. "
        "Os grupos estão numerados do menor IDHM (Cluster 0) para o maior (Cluster 3).",
        "Como os grupos foram formados")

    cluster_sel = st.selectbox(
        "Selecione um cluster para detalhar",
        options=list(CLUSTER_LABELS.keys()),
        format_func=lambda x: CLUSTER_LABELS[x],
    )

    if not perfil.empty and "CLUSTER" in perfil.columns:
        row = perfil[perfil["CLUSTER"] == cluster_sel]
        if not row.empty:
            row = row.iloc[0]
            cor = CLUSTER_CORES[cluster_sel]

            metricas_kpi = [
                ("n_municipios",     "Municípios",              lambda v: f"{int(v):,}".replace(",", "."), ""),
                ("%_pop_brasil",     "Parcela da população",    lambda v: f"{_br(v)}%", "do total analisado"),
                ("IDHM",             "IDH Municipal (média)",   lambda v: _br(v, 3), "0 a 1, maior é melhor"),
                ("GINI",             "Índice de Gini (média)",  lambda v: _br(v, 3), "0 a 1, maior é mais desigual"),
                ("taxa_padronizada", "Taxa padronizada",        lambda v: _br(v), "mortes por 100 mil hab."),
                ("ESPVIDA",          "Esperança de vida",       lambda v: f"{_br(v)} anos", ""),
            ]
            kpis_ok = [m for m in metricas_kpi if m[0] in perfil.columns]
            for inicio in range(0, len(kpis_ok), 3):
                cols_kpi = st.columns(3)
                for col, (campo, nome, fmt, nota) in zip(cols_kpi, kpis_ok[inicio:inicio + 3]):
                    cartao(col, nome, fmt(row[campo]), nota)

            _regs = ""
            if not comp_reg.empty and "CLUSTER" in comp_reg.columns:
                _cr = comp_reg[comp_reg["CLUSTER"] == cluster_sel]
                if not _cr.empty:
                    _s = _cr.iloc[0][[r for r in ["N", "NE", "CO", "SE", "S"] if r in _cr.columns]]
                    _s = _s.astype(float).sort_values(ascending=False).head(2)
                    _regs = " e ".join(f"{_br(v, 0)}% no {REGIOES[k]}" for k, v in _s.items())
            _n_mun = f"{int(row['n_municipios']):,}".replace(",", ".")
            st.info(
                f"**Em palavras simples:** o {CLUSTER_LABELS[cluster_sel]} reúne {_n_mun} municípios "
                f"({_br(row['%_pop_brasil'])}% da população analisada)"
                + (f", com {_regs}" if _regs else "") + ". "
                f"Em média, o IDHM é {_br(row['IDHM'], 2)}, {_br(row['ANALF15M'])}% das pessoas com 15 anos ou mais "
                f"não sabem ler, {_br(row['T_AGUA'])}% têm água encanada e a esperança de vida é de "
                f"{_br(row['ESPVIDA'])} anos. A taxa de mortes evitáveis ajustada pela idade é de "
                f"{_br(row['taxa_padronizada'])} por 100 mil habitantes.  \n\n"
                f"**Causas típicas:** {NARRATIVAS_CLUSTER[cluster_sel]}"
            )

    st.divider()

    # ── Os 4 perfis lado a lado ─────────────────────────────────────────────
    st.subheader("Os 4 perfis lado a lado")
    if not perfil.empty:
        tab_cmp = pd.DataFrame({
            "Perfil": perfil["CLUSTER"].map(lambda c: CLUSTER_LABELS[c].replace("Cluster ", "").replace(" — ", " · ")),
            "Municípios": perfil["n_municipios"].map(lambda v: f"{int(v):,}".replace(",", ".")),
            "Pop. (%)": perfil["%_pop_brasil"].map(lambda v: f"{_br(v)}%"),
            "IDHM": perfil["IDHM"].map(lambda v: _br(v, 2)),
            "Gini": perfil["GINI"].map(lambda v: _br(v, 2)),
            "Analfab.": perfil["ANALF15M"].map(lambda v: f"{_br(v)}%"),
            "Água": perfil["T_AGUA"].map(lambda v: f"{_br(v)}%"),
            "Esp. vida": perfil["ESPVIDA"].map(lambda v: f"{_br(v)} anos"),
            "Taxa bruta": perfil["taxa_bruta"].map(_br),
            "Taxa padron.": perfil["taxa_padronizada"].map(_br),
        })
        tabela(tab_cmp)
        st.caption("Pop. = parcela da população analisada · Analfab. = analfabetismo (15 anos ou mais) · "
                   "Água = população com água encanada · Esp. vida = esperança de vida · "
                   "Taxas em mortes evitáveis por 100 mil habitantes.")
        como_ler(
            "Cada linha é um grupo de municípios; cada coluna, a média do grupo. Da linha de cima para a de "
            "baixo, as condições de vida melhoram: o IDHM, a água encanada e a esperança de vida sobem, e o "
            "analfabetismo cai. As duas últimas colunas mostram as mortes evitáveis por 100 mil habitantes. "
            "Pela taxa bruta, os grupos parecem bem diferentes; depois do ajuste pela idade (taxa padronizada), "
            "eles ficam próximos.",
            "Como ler esta tabela")

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Peso da morte materna em cada perfil")
        if not lbce.empty and "morte_materna" in lbce.columns:
            df_mat = lbce[["CLUSTER", "morte_materna"]].copy()
            curto = {k: v.replace(" — ", "<br>") for k, v in CLUSTER_LABELS.items()}
            df_mat["label"] = df_mat["CLUSTER"].map(curto)
            fig_mat = px.bar(
                df_mat, x="morte_materna", y="label", orientation="h", color="label",
                color_discrete_map={curto[k]: CLUSTER_CORES[k] for k in CLUSTER_LABELS},
                labels={"morte_materna": "% das mortes evitáveis", "label": ""},
                text="morte_materna",
            )
            fig_mat.update_traces(texttemplate="%{text:.2f}%", textposition="outside", cliponaxis=False)
            fig_mat.update_layout(height=280, showlegend=False,
                                  yaxis=dict(categoryorder="array",
                                             categoryarray=[curto[c] for c in (3, 2, 1, 0)]),
                                  xaxis=dict(range=[0, float(df_mat["morte_materna"].max()) * 1.35]))
            grafico(fig_mat)
            _m = lbce.set_index("CLUSTER")["morte_materna"]
            como_ler(
                f"Entre as mortes evitáveis do Cluster 0, {_br(_m.loc[0], 2)}% são de mulheres na gravidez, "
                f"no parto ou logo depois. Nos Clusters 2 e 3 são {_br(_m.loc[2], 2)}% e {_br(_m.loc[3], 2)}%: "
                "o peso da morte materna no grupo mais vulnerável é <b>cerca do dobro</b>.")

    with col_b:
        st.subheader("Onde ficam os municípios deste perfil")
        if not comp_reg.empty and "CLUSTER" in comp_reg.columns:
            row_cr = comp_reg[comp_reg["CLUSTER"] == cluster_sel]
            if not row_cr.empty:
                regioes_disp = [r for r in ["N","NE","CO","SE","S"] if r in row_cr.columns]
                vals = [float(row_cr.iloc[0][r]) for r in regioes_disp]
                nomes = [REGIOES[r] for r in regioes_disp]
                df_pie = pd.DataFrame({"Região": nomes, "% municípios": vals})
                df_pie = df_pie[df_pie["% municípios"] > 0]
                if not df_pie.empty:
                    fig_pie = px.pie(df_pie, names="Região", values="% municípios",
                                     color="Região", color_discrete_map=REGIAO_CORES, hole=0.4)
                    fig_pie.update_traces(textinfo="percent", textposition="inside", sort=False)
                    fig_pie.update_layout(height=280, uniformtext=dict(minsize=11, mode="hide"),
                                          legend=dict(orientation="v", x=1.02, y=0.5, yanchor="middle"))
                    grafico(fig_pie)

    st.divider()

    # ── Composição regional de todos os clusters ────────────────────────────
    if not comp_reg.empty:
        st.subheader("Composição regional de todos os clusters")
        comp_melt = comp_reg.melt(
            id_vars=["CLUSTER","label"] if "label" in comp_reg.columns else ["CLUSTER"],
            value_vars=[r for r in ["N","NE","CO","SE","S"] if r in comp_reg.columns],
            var_name="REGIAO", value_name="pct",
        )
        if "label" not in comp_melt.columns:
            comp_melt["label"] = comp_melt["CLUSTER"].map(CLUSTER_LABELS)
        comp_melt["regiao_nome"] = comp_melt["REGIAO"].map(REGIOES)

        fig_reg = px.bar(
            comp_melt, x="label", y="pct", color="regiao_nome", barmode="stack",
            color_discrete_map=REGIAO_CORES,
            labels={"label":"","pct":"% dos municípios","regiao_nome":"Região"},
            text_auto=".0f",
        )
        fig_reg.update_layout(height=360)
        grafico(fig_reg)
        como_ler(
            "Cada barra é um grupo e as cores mostram de que região vêm seus municípios. O Cluster 0 é quase "
            "todo do Nordeste e do Norte; os Clusters 2 e 3 são principalmente do Sudeste e do Sul. Os grupos "
            "foram formados só pelas condições de vida, sem informar a região, e mesmo assim a geografia aparece.")

    st.divider()

    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Tipos de morte evitável no perfil")
        if not lbce.empty and "CLUSTER" in lbce.columns:
            row_l = lbce[lbce["CLUSTER"] == cluster_sel]
            if not row_l.empty:
                rl = row_l.iloc[0]
                nomes_lbce = ["D. Infecciosas","D. Não Transmissíveis","Imunopreveníveis","Morte Materna"]
                cols_lbce  = ["doencas_infecciosas","doencas_nao_transmissiveis",
                              "imunoprevencao","morte_materna"]
                vals_lbce  = [float(rl.get(c, 0)) for c in cols_lbce]
                fig_lbce = px.pie(names=nomes_lbce, values=vals_lbce, color=nomes_lbce,
                                  color_discrete_map=LBCE_CORES, hole=0.4)
                fig_lbce.update_traces(textinfo="percent", textposition="inside", sort=False)
                fig_lbce.update_layout(height=290, uniformtext=dict(minsize=11, mode="hide"),
                                       legend=dict(orientation="v", x=1.02, y=0.5, yanchor="middle"))
                grafico(fig_lbce)
                como_ler(
                    "Divide as mortes evitáveis do perfil escolhido nos 4 grupos da lista. Em todos os perfis, "
                    "cerca de 85% são doenças não transmissíveis (infarto, AVC, diabetes). As mortes maternas "
                    "são uma fatia pequena, mas é nelas que o grupo mais vulnerável se diferencia (gráfico acima).")

    with col_d:
        st.subheader("Radar comparativo — todos os clusters")
        cats   = ["taxa_padronizada","IDHM","GINI","T_AGUA","ESPVIDA"]
        labels = ["Taxa<br>padronizada","IDH-M","Gini","Água (%)","Esp. de vida"]
        cats_ok = [c for c in cats if c in perfil.columns]
        if len(cats_ok) >= 3:
            fig_rad = go.Figure()
            for _, rr in perfil.iterrows():
                idx = int(rr["CLUSTER"])
                def norm(col):
                    mn, mx = perfil[col].min(), perfil[col].max()
                    return float((rr[col] - mn) / (mx - mn + 1e-9))
                vals_r = [norm(c) for c in cats_ok] ; vals_r += [vals_r[0]]
                lbl_r  = [labels[cats.index(c)] for c in cats_ok] + [labels[cats.index(cats_ok[0])]]
                fig_rad.add_trace(go.Scatterpolar(
                    r=vals_r, theta=lbl_r,
                    name=rr.get("label", CLUSTER_LABELS[idx]),
                    fill="toself", line_color=CLUSTER_CORES[idx], opacity=0.6,
                ))
            fig_rad.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0,1])),
                height=440, margin=dict(t=40, b=10, l=70, r=70),
                legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.12, yanchor="top"),
            )
            grafico(fig_rad)
            if "taxa_padronizada" in perfil.columns:
                st.caption(
                    "Cada ponta do gráfico é um indicador; quanto mais longe do centro, maior o valor. "
                    "Cada eixo foi reescalado de 0 a 1 entre os 4 clusters (menor valor = 0, maior = 1), "
                    "o que amplia diferenças pequenas. Na taxa padronizada, os valores reais vão de "
                    f"{_br(perfil['taxa_padronizada'].min())} a {_br(perfil['taxa_padronizada'].max())} "
                    "óbitos por 100 mil habitantes."
                )

    # ── Como k=4 foi escolhido ───────────────────────────────────────────────
    with st.expander("Como o k=4 foi escolhido? — Método do Cotovelo e Silhouette"):
        if not elbow.empty:
            col_e1, col_e2 = st.columns(2)
            with col_e1:
                fig_el = go.Figure()
                fig_el.add_trace(go.Scatter(
                    x=elbow["k"], y=elbow["inertia"],
                    mode="lines+markers", marker=dict(size=8, color=COR_PRIM),
                    line=dict(width=2, color=COR_PRIM), name="Inertia (WCSS)",
                ))
                fig_el.add_vline(x=4, line_dash="dash", line_color=COR_SOBE,
                                 annotation_text="k=4 escolhido")
                fig_el.update_layout(height=260, title="Método do Cotovelo",
                                     xaxis_title="k", yaxis_title="Inertia (WCSS)")
                grafico(fig_el)

            with col_e2:
                fig_sil = go.Figure()
                fig_sil.add_trace(go.Scatter(
                    x=elbow["k"], y=elbow["silhouette"],
                    mode="lines+markers", marker=dict(size=8, color="#f97316"),
                    line=dict(width=2, color="#f97316"), name="Silhouette",
                ))
                fig_sil.add_vline(x=4, line_dash="dash", line_color=COR_SOBE,
                                  annotation_text="k=4 escolhido")
                fig_sil.update_layout(height=260, title="Silhouette Score",
                                      xaxis_title="k", yaxis_title="Silhouette médio")
                grafico(fig_sil)

            st.markdown(
                "**k=4 foi escolhido pelo equilíbrio entre separação estatística e "
                "interpretabilidade geográfica** — 4 perfis mapeiam as 4 realidades "
                "de desenvolvimento municipal no Brasil: Norte/NE vulnerável, "
                "interior em transição, cidades médias Centro-Sul e grandes centros."
            )
            _sil = elbow.set_index("k")["silhouette"]
            if 2 in _sil.index and 4 in _sil.index:
                como_ler(
                    "Testamos de 2 a 8 grupos. A <b>silhueta</b> (gráfico laranja) é uma nota de −1 a 1 que diz se os "
                    f"grupos ficaram bem separados. Ela foi maior com 2 grupos ({_br(_sil.loc[2], 2)}), mas 2 grupos só "
                    "separariam municípios “ricos” e “pobres”, sem os perfis intermediários. Com 4 grupos "
                    f"(silhueta {_br(_sil.loc[4], 2)}) os perfis ficam mais fáceis de interpretar, ainda que com alguma "
                    "sobreposição entre eles.",
                    "Em palavras simples")


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 4 — Análise de Causas
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "🔬 Análise de Causas":

    cabecalho("🔬 Padrões de Causas de Óbito por Cluster", "Quais doenças mais causam mortes evitáveis em cada perfil de município e quais são típicas de cada um (lift).")

    if faltando:
        st.stop()

    top_causas = _csv("top_causas_cluster.csv")
    lift_df    = _csv("lift_causas_cluster.csv")

    if not lift_df.empty and "CLUSTER" in lift_df.columns:
        lift_df["label"] = lift_df["CLUSTER"].map(CLUSTER_LABELS)

    como_ler(
        "Há duas formas de olhar as causas de morte de cada grupo de municípios:<br>"
        "• <b>Causas mais comuns</b> (primeira aba): as que mais matam no grupo. Elas são quase as mesmas em "
        "todo o Brasil: infarto, diabetes, pneumonia, AVC.<br>"
        "• <b>Causas mais típicas</b> (segunda aba, <b>lift</b>): as que aparecem <b>mais do que a média do país</b> "
        "naquele grupo, mesmo que não sejam as mais numerosas. É aqui que cada grupo mostra sua “assinatura”.",
        "Duas perguntas diferentes")

    tab1, tab2 = st.tabs(["📋 Causas mais comuns", "📐 Causas mais típicas (lift)"])

    with tab1:
        st.markdown(
            "Proporção de cada CID-10 no total de óbitos evitáveis do cluster. "
            "Doenças cardiovasculares e diabetes dominam em todos — transição epidemiológica brasileira."
        )
        st.caption("Cada barra mostra que fatia das mortes evitáveis do grupo foi causada por aquela doença.")
        col_f, col_g = st.columns([1, 2])
        with col_f:
            cl_tc  = st.selectbox("Cluster", list(CLUSTER_LABELS.keys()),
                                  format_func=lambda x: CLUSTER_LABELS[x], key="tc")
            n_top  = st.slider("Nº de causas", 5, 15, 10)
        with col_g:
            if not top_causas.empty:
                df_tc = top_causas[top_causas["CLUSTER"] == cl_tc].head(n_top).copy()
                df_tc = _rotular_cid(df_tc)
                if not df_tc.empty:
                    fig_tc = px.bar(
                        df_tc.sort_values("pct"), x="pct", y="descricao",
                        orientation="h",
                        color_discrete_sequence=[CLUSTER_CORES[cl_tc]],
                        text="pct",
                        labels={"pct":"% dos óbitos do cluster","descricao":""},
                        hover_data={"CID_CAT3":True,"n":True,"descricao":False},
                    )
                    fig_tc.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                    fig_tc.update_layout(height=max(300, n_top * 36), showlegend=False)
                    grafico(fig_tc)

    with tab2:
        st.markdown(
            "**Lift** = proporção da causa entre as mortes evitáveis do cluster ÷ proporção da causa "
            "entre as mortes evitáveis do país.  \n"
            "Lift = 2,0 → a causa é **2× mais frequente entre as mortes evitáveis deste cluster** do que "
            "na média nacional. O lift mede a **composição** das causas, não o risco de morrer. "
            "Só entram causas com pelo menos 50 óbitos no cluster (2022–2024)."
        )
        cl_lift = st.selectbox("Cluster", list(CLUSTER_LABELS.keys()),
                               format_func=lambda x: CLUSTER_LABELS[x], key="lift")
        st.info(NARRATIVAS_CLUSTER[cl_lift])

        if not lift_df.empty:
            df_l = lift_df[lift_df["CLUSTER"] == cl_lift].copy()
            df_l = df_l.sort_values("lift", ascending=False).head(10)
            df_l = _rotular_cid(df_l)
            df_l["label_bar"] = df_l["CID_CAT3"] + " — " + df_l["descricao"]

            fig_lift = px.bar(
                df_l.sort_values("lift"), x="lift", y="label_bar",
                orientation="h",
                color="lift", color_continuous_scale="OrRd",
                text="lift",
                labels={"lift":"Lift (razão vs. média nacional)","label_bar":""},
            )
            fig_lift.add_vline(x=1.0, line_dash="dash", line_color="#94a3b8",
                               annotation_text="Média nacional (lift = 1)")
            fig_lift.update_traces(texttemplate="%{text:.2f}×", textposition="outside")
            fig_lift.update_layout(height=420, coloraxis_showscale=False)
            grafico(fig_lift)
            st.caption("Top 10 causas com maior lift no cluster selecionado.")
            if not df_l.empty:
                _t1 = df_l.iloc[0]
                como_ler(
                    "A linha tracejada é a média do país (lift = 1). Quanto mais a barra passa dessa linha, mais "
                    f"aquela causa é típica do grupo. Exemplo: <b>{_t1['descricao']}</b> tem lift "
                    f"{_br(_t1['lift'], 2)}, ou seja, entre as mortes evitáveis deste grupo ela aparece "
                    f"{_br(_t1['lift'], 2)} vezes mais do que entre as mortes evitáveis do Brasil. Isso fala da "
                    "<b>composição</b> das mortes, e não de quantas pessoas morrem.")

    # ── Assinatura epidemiológica (resumo) ──────────────────────────────────
    st.divider()
    st.subheader("Assinatura epidemiológica por cluster")
    st.markdown(
        "**Resultado-chave da mineração:** a variação no *tipo* de causa é o que diferencia "
        "os clusters — não apenas a quantidade de óbitos."
    )
    topo = (lift_df.sort_values("lift", ascending=False).groupby("CLUSTER").head(1)
            .set_index("CLUSTER") if not lift_df.empty else pd.DataFrame())
    resumo_data = {
        "Cluster": list(CLUSTER_LABELS.values()),
        "Causa mais distintiva (lift)": [
            (f"{DESCRICOES_CID.get(topo.loc[c, 'CID_CAT3'], topo.loc[c, 'CID_CAT3'])} "
             f"({topo.loc[c, 'CID_CAT3']}) · {_br(topo.loc[c, 'lift'], 2)}×") if c in topo.index else "—"
            for c in CLUSTER_LABELS
        ],
        "Interpretação": [
            "Mortes ligadas à gestação, à nutrição e ao saneamento",
            "Parasitoses ligadas ao saneamento básico",
            "Arboviroses (dengue) em cidades médias",
            "Perfil de causas próximo da média nacional",
        ],
    }
    tabela(pd.DataFrame(resumo_data))


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 5 — Modelagem Estatística
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "📈 Modelagem Estatística":

    cabecalho("📈 Modelagem Estatística e Preditiva", "Quanto os fatores socioeconômicos explicam a mortalidade evitável, medido com OLS, Random Forest e XGBoost.")

    if faltando:
        st.stop()

    metricas = _csv("metricas_modelos.csv")
    coefs    = _csv("coeficientes_ols.csv")
    imp      = _csv("importancia_features.csv")

    if not coefs.empty:
        coefs["feature_label"] = coefs["feature"].map(FEATURE_NOMES).fillna(coefs["feature"])
    if not imp.empty:
        imp["feature_label"] = imp["feature"].map(FEATURE_NOMES).fillna(imp["feature"])

    como_ler(
        "Um <b>modelo</b> é uma fórmula que tenta prever a taxa de mortes evitáveis de um município a partir "
        "dos seus fatores socioeconômicos (IDHM, Gini, renda, analfabetismo etc.). Usamos três:<br>"
        "• <b>OLS (regressão linear)</b>: o mais simples e fácil de interpretar. Diz quanto a taxa muda quando "
        "cada fator muda.<br>"
        "• <b>Random Forest</b>: centenas de árvores de decisão (sequências de perguntas como “o analfabetismo "
        "passa de 20%?”), cuja previsão é a média de todas.<br>"
        "• <b>XGBoost</b>: árvores construídas uma depois da outra, cada uma corrigindo os erros da anterior.<br>"
        "Os modelos aprenderam com 80% dos municípios e foram testados nos outros 20%, que eles nunca tinham visto.",
        "O que é um modelo e quais usamos")

    # ── Desempenho dos modelos ──────────────────────────────────────────────
    st.subheader("Desempenho dos modelos (hold-out 20% dos municípios)")
    if not metricas.empty:
        c1, c2, c3 = st.columns(3)
        for col, (_, row) in zip([c1, c2, c3], metricas.iterrows()):
            cartao(col, row["modelo"], f"R² = {_br(row['R2'], 3)}",
                   f"RMSE {_br(row['RMSE'])} · MAE {_br(row['MAE'])}")
        _mb = metricas.loc[metricas["R2"].idxmax()]
        como_ler(
            f"<b>R²</b> é a parte das diferenças entre municípios que o modelo consegue explicar. O melhor modelo "
            f"({_mb['modelo']}) teve R² = {_br(_mb['R2'], 3)}: os fatores socioeconômicos explicam cerca de "
            f"<b>{_br(_mb['R2'] * 100, 0)}%</b> das diferenças. O resto depende de coisas que não estão nos dados, "
            "como a estrutura de saúde de cada lugar.<br>"
            f"<b>MAE</b> é o erro médio: em média, a previsão erra a taxa em cerca de {_br(_mb['MAE'], 0)} mortes por "
            f"100 mil habitantes, para mais ou para menos. O <b>RMSE</b> ({_br(_mb['RMSE'], 0)}) é parecido, mas pesa "
            "mais os erros grandes. Os três modelos ficaram praticamente empatados.",
            "Como ler esses números")

    st.warning(
        f"**R² entre {_br(metricas['R2'].min(), 3)} e {_br(metricas['R2'].max(), 3)} — esperado e não invalidante:** "
        "variáveis socioeconômicas capturam "
        "padrões estruturais mas não fatores locais (qualidade da rede de saúde, "
        "sub-registro de óbitos, comportamentos). O que importa é a **direção, magnitude "
        "e significância dos coeficientes**."
    )

    if not metricas.empty:
        fig_met = px.bar(
            metricas.melt(id_vars="modelo", value_vars=["RMSE","MAE"]),
            x="modelo", y="value", color="variable", barmode="group",
            labels={"value":"Erro (óbitos/100k)","variable":"Métrica","modelo":""},
            color_discrete_sequence=["#ef4444", "#f97316"], text_auto=".1f",
        )
        fig_met.update_layout(height=240)
        grafico(fig_met)

    st.divider()

    # ── Validação estatística dos clusters (ANOVA) ──────────────────────────
    st.subheader("Validação estatística dos clusters — ANOVA one-way")
    st.markdown(
        "H₀: as médias de mortalidade são iguais entre os 4 clusters. "
        "Rejeitar H₀ confirma que o K-Means separou grupos com mortalidade distinta."
    )
    anova = _csv("anova_clusters.csv")
    if not anova.empty:
        av = anova.set_index("medida")
        va1, va2 = st.columns(2)
        for col, chave, nome in ((va1, "taxa_bruta", "Taxa bruta"), (va2, "taxa_padronizada", "Taxa padronizada")):
            r = av.loc[chave]
            cartao(col, f"ANOVA — {nome}", f"F = {_br(r['F'], 2)}", f"p = {_p_cientifico(r['p_value'])}",
                   f"Graus de liberdade: {int(r['gl_entre'])} e {int(r['gl_dentro'])} (médias por município).")
        pf_ = load_perfil()
        st.info(
            "Os p-valores são muito pequenos: os 4 clusters têm taxas médias **estatisticamente diferentes**, "
            "mesmo que a taxa **não tenha entrado** na clusterização. Na taxa padronizada, porém, a diferença é "
            f"pequena em valores absolutos: de {_br(pf_['taxa_padronizada'].min())} a "
            f"{_br(pf_['taxa_padronizada'].max())} óbitos por 100 mil habitantes."
        )
        como_ler(
            "A ANOVA é um teste que responde: “as taxas médias dos 4 grupos são realmente diferentes, ou a "
            "diferença pode ser acaso?”. O p-valor muito pequeno diz que <b>não é acaso</b>. Mas, com mais de "
            "5 mil municípios, até diferenças pequenas ficam “estatisticamente significativas”. Por isso olhamos "
            "também o tamanho da diferença, que na taxa ajustada pela idade é pequeno.",
            "Em palavras simples")

    st.divider()
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Coeficientes OLS — impacto na taxa padronizada")
        if not coefs.empty:
            df_coef = coefs[
                (coefs["feature"] != "const") &
                (~coefs["feature"].str.startswith("ANO_", na=False)) &
                (~coefs["feature"].str.startswith("REG_", na=False))
            ].copy()
            df_coef["cor"] = df_coef["coef"].apply(lambda x: COR_SOBE if x > 0 else COR_DESCE)

            fig_coef = go.Figure()
            df_s = df_coef.sort_values("coef")
            fig_coef.add_trace(go.Bar(
                x=df_s["coef"], y=df_s["feature_label"], orientation="h",
                marker_color=df_s["cor"].tolist(),
                text=df_s.get("sig", pd.Series("", index=df_s.index)).fillna(""),
                textposition="outside",
                customdata=df_s["coef"].round(3),
                hovertemplate="<b>%{y}</b><br>Coef: %{customdata}<extra></extra>",
            ))
            fig_coef.add_vline(x=0, line_color="#94a3b8", line_dash="dash")
            fig_coef.update_traces(cliponaxis=False)
            fig_coef.update_layout(height=420, showlegend=False, margin=dict(r=48),
                                   xaxis_title="Efeito na taxa padronizada /100k")
            grafico(fig_coef)
            st.caption("🔴 aumenta mortalidade · 🟢 reduz mortalidade · *** p<0,001 · ** p<0,01 · * p<0,05")

        with st.expander("Interpretação dos principais coeficientes"):
            cf = coefs.set_index("feature")

            def _c(f):
                r = cf.loc[f]
                sig = r["sig"].replace("*", r"\*") if isinstance(r["sig"], str) and r["sig"] else "não signif."
                return r["coef"], sig

            def _s(x, casas=1):  # número com sinal: +1,0 / −1,0
                return ("+" if x >= 0 else "−") + _br(abs(x), casas)

            g, gs = _c("GINI"); e, es = _c("ESPVIDA"); po, ps = _c("LOG_POPULACAO")
            d, ds = _c("LOG_DESPESA_SAUDE_PC"); rd, rs = _c("RDPC"); i, is_ = _c("IDHM")
            st.markdown(f"""
- **Gini ({_s(g)}; {gs}):** maior efeito — um aumento de 0,1 no índice → {_s(g / 10)} óbitos/100k
- **Esperança de vida ({_s(e)}; {es}):** cada ano a mais → {_s(e)} óbitos/100k
- **Tamanho da população, log ({_s(po)}; {ps}):** municípios maiores têm taxas maiores (possivelmente melhor registro de óbitos)
- **Renda per capita ({_s(rd, 2)}; {rs}):** cada R$ 100 a mais → {_s(rd * 100)} óbitos/100k
- **IDH-M ({_s(i)}; {is_}) e despesa em saúde, log ({_s(d)}; {ds}):** sem efeito significativo quando se comparam municípios em condições semelhantes
""")

    with col_b:
        st.subheader("Importância de features — modelos de ML")
        modelo_sel = st.radio("Modelo", ["Random Forest","XGBoost"], horizontal=True)
        col_imp = "imp_rf" if modelo_sel == "Random Forest" else "imp_xgb"
        nome_imp = "Importância (MDI)" if modelo_sel == "Random Forest" else "Importância (ganho)"

        if not imp.empty and col_imp in imp.columns:
            df_imp = imp.sort_values(col_imp, ascending=False).copy()
            fig_imp = px.bar(
                df_imp.sort_values(col_imp), x=col_imp, y="feature_label",
                orientation="h", color=col_imp,
                color_continuous_scale="Blues", text_auto=".3f",
                labels={col_imp:nome_imp,"feature_label":""},
            )
            fig_imp.update_layout(height=400, coloraxis_showscale=False)
            grafico(fig_imp)
            st.caption(
                "Random Forest: redução média de impureza (MDI). XGBoost: ganho médio nas divisões das árvores. "
                "A importância mostra quanto cada variável contribui para as previsões do modelo; não indica "
                "a direção do efeito nem causalidade, e pode diferir dos coeficientes do OLS porque as "
                "variáveis socioeconômicas são correlacionadas entre si."
            )
            _top5 = ", ".join(df_imp.head(5)["feature_label"].str.lower())
            como_ler(
                f"Quanto maior a barra, mais o modelo “usou” aquele fator para prever a taxa. No {modelo_sel}, "
                f"os cinco mais usados foram: {_top5}. A importância não diz se o fator aumenta ou diminui a "
                "mortalidade, só o quanto ele ajuda a prever.")

    # ── Tradução dos coeficientes ───────────────────────────────────────────
    if not coefs.empty:
        st.divider()
        st.subheader("Os coeficientes traduzidos para o dia a dia")
        st.markdown(
            "Cada fator tem uma unidade diferente (o Gini vai de 0 a 1, a renda é em reais), então o tamanho do "
            "coeficiente sozinho não diz muito. A tabela abaixo mostra o efeito de uma **mudança realista** em "
            "cada fator, mantendo todos os outros iguais."
        )
        _cfx = coefs.set_index("feature")
        _ln2 = float(np.log(2))
        traducoes = [
            ("GINI", "a desigualdade (Gini) aumenta 0,1", 0.1),
            ("RDPC", "a renda por pessoa aumenta R$ 100 por mês", 100),
            ("T_ANALF15M", "o analfabetismo aumenta 10 pontos percentuais", 10),
            ("ESPVIDA", "a esperança de vida aumenta 1 ano", 1),
            ("PMPOB", "a % em extrema pobreza aumenta 10 pontos percentuais", 10),
            ("T_AGUA", "o acesso à água encanada aumenta 10 pontos percentuais", 10),
            ("LOG_POPULACAO", "a população dobra", _ln2),
            ("IDHM", "o IDHM aumenta 0,1", 0.1),
            ("LOG_PIB_PER_CAPITA", "o PIB por habitante dobra", _ln2),
            ("LOG_DESPESA_SAUDE_PC", "o gasto em saúde por habitante dobra", _ln2),
        ]
        linhas_tr = []
        for feat, frase, delta in traducoes:
            if feat not in _cfx.index:
                continue
            r = _cfx.loc[feat]
            efeito = r["coef"] * delta
            signif = r["p_value"] < 0.05
            linhas_tr.append({
                "Se…": frase,
                "a taxa muda (mortes por 100 mil)": ("+" if efeito >= 0 else "−") + _br(abs(efeito)),
                "Resultado": ("✅ efeito estatisticamente significativo" if signif
                              else f"⚪ sem efeito comprovado (p = {_br(r['p_value'], 3)})"),
            })
        tabela(pd.DataFrame(linhas_tr))
        como_ler(
            "Exemplo: em dois municípios iguais em tudo, exceto que um tem Gini 0,1 maior, o mais desigual tende a "
            f"ter cerca de {_br(_cfx.loc['GINI', 'coef'] / 10)} mortes evitáveis a mais por 100 mil habitantes. "
            "Alguns sinais parecem estranhos, como mais água encanada junto com mais mortes. Isso acontece porque os "
            "fatores socioeconômicos andam muito juntos (municípios com mais renda também têm mais água e menos "
            "analfabetismo), e o modelo tenta separar o efeito de cada um. Também pesa o registro: municípios mais "
            "estruturados registram melhor os óbitos. Por isso o resultado deve ser lido em conjunto: "
            "<b>desigualdade, renda e analfabetismo</b> são os fatores mais associados. E lembre: o estudo mostra "
            "<b>associação</b>, não causa.",
            "Como ler esta tabela")

    # ── IC 95% ──────────────────────────────────────────────────────────────
    if not coefs.empty and "ci_low" in coefs.columns:
        st.divider()
        st.subheader("Intervalos de confiança 95% — coeficientes OLS significativos")
        df_sig = coefs[
            coefs.get("sig", pd.Series("", index=coefs.index)).fillna("").str.len() > 0
        ].copy().sort_values("coef")

        if not df_sig.empty:
            df_sig["feature_label"] = df_sig["feature"].map(FEATURE_NOMES).fillna(df_sig["feature"])
            fig_ci = go.Figure()
            for _, r in df_sig.iterrows():
                cor = COR_SOBE if r["coef"] > 0 else COR_DESCE
                lbl = r["feature_label"]
                fig_ci.add_trace(go.Scatter(
                    x=[r["ci_low"], r["ci_high"]], y=[lbl, lbl],
                    mode="lines", line=dict(color=cor, width=4), showlegend=False,
                ))
                fig_ci.add_trace(go.Scatter(
                    x=[r["coef"]], y=[lbl],
                    mode="markers", marker=dict(color=cor, size=10),
                    showlegend=False,
                    hovertemplate=f"<b>{lbl}</b><br>Coef: {r['coef']:.3f}<br>IC 95%: [{r['ci_low']:.3f}, {r['ci_high']:.3f}]<extra></extra>",
                ))
            fig_ci.add_vline(x=0, line_dash="dash", line_color="#94a3b8")
            fig_ci.update_layout(height=400, xaxis_title="Coeficiente (IC 95%)")
            grafico(fig_ci)
            st.caption("Barras que cruzam o zero → não significativo ao nível 5%. Erros-padrão robustos agrupados por município.")
            como_ler(
                "O ponto é o valor estimado do coeficiente e a barra é a margem de incerteza (95% de confiança). "
                "Aqui aparecem só os fatores com efeito estatisticamente significativo: nenhuma barra cruza a linha "
                "do zero. Vermelho aumenta a mortalidade evitável; verde diminui.")


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 6 — Conclusões
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "📋 Conclusões":

    cabecalho("📋 Síntese e Conclusões", "A resposta à pergunta de pesquisa, os principais achados, as limitações e os próximos passos.")

    st.markdown("### Retomando a Pergunta de Pesquisa")
    st.markdown("""
<div class="box-pergunta">
<strong>Em que medida indicadores socioeconômicos municipais explicam as taxas de mortalidade
por causas evitáveis no Brasil entre 2022 e 2024?</strong>
</div>
""", unsafe_allow_html=True)

    _met_c = _csv("metricas_modelos.csv")
    _r2_c = _br(_met_c["R2"].max() * 100, 0) if not _met_c.empty else "9"
    st.markdown("### A resposta, em palavras simples")
    como_ler(
        f"<b>1. Os fatores sociais pesam, mas pouco.</b> Desigualdade de renda, renda das famílias e analfabetismo "
        f"são os fatores mais ligados às mortes evitáveis, mas explicam só cerca de {_r2_c}% das diferenças entre "
        "os municípios.<br>"
        "<b>2. Comparar sem ajustar pela idade engana.</b> Sem o ajuste, o Norte parece ter menos mortes evitáveis "
        "e o Sul mais. Com o ajuste, as regiões e os 4 perfis de município ficam com taxas parecidas.<br>"
        "<b>3. A diferença está no tipo de morte.</b> Nos municípios mais vulneráveis, pesam mais as mortes de "
        "gestantes (como a eclâmpsia), a desnutrição grave e a esquistossomose, mortes ligadas ao pré-natal, à "
        "alimentação e ao saneamento.<br>"
        "<b>4. O que fazer.</b> Esses municípios precisam principalmente de atenção básica mais forte e de cuidado "
        "com as gestantes.",
        "Resumo do trabalho")

    st.markdown("### Achados Principais")

    rg = _csv("taxa_regiao_comparacao.csv").set_index("REGIAO")
    cf = _csv("coeficientes_ols.csv").set_index("feature")
    pf_ = load_perfil()
    met = _csv("metricas_modelos.csv")
    av = _csv("anova_clusters.csv").set_index("medida")
    achados = [
        ("Paradoxo da taxa bruta",
         f"Pela taxa bruta, o Norte aparecia com a menor mortalidade ({_br(rg.loc['N', 'taxa_bruta'])}/100k). "
         f"Após a padronização etária direta, sobe para {_br(rg.loc['N', 'taxa_padronizada'])}/100k, e o Sul cai "
         f"de {_br(rg.loc['S', 'taxa_bruta'])} para {_br(rg.loc['S', 'taxa_padronizada'])}/100k: "
         "as diferenças entre as regiões praticamente desaparecem."),
        ("A desigualdade pesa mais que o nível de desenvolvimento",
         f"O Gini ({_br(cf.loc['GINI', 'coef'])}) é o coeficiente OLS de maior efeito (p < 0,001). "
         f"O IDH-M (p = {_br(cf.loc['IDHM', 'p_value'], 3)}) e o gasto em saúde "
         f"(p = {_br(cf.loc['LOG_DESPESA_SAUDE_PC', 'p_value'], 3)}) não foram significativos."),
        ("4 perfis municipais",
         f"O K-Means (k=4) separou grupos com taxas médias estatisticamente diferentes (ANOVA, "
         f"p = {_p_cientifico(av.loc['taxa_padronizada', 'p_value'])}), mas a diferença na taxa padronizada "
         f"é pequena: de {_br(pf_['taxa_padronizada'].min())} a {_br(pf_['taxa_padronizada'].max())}/100k."),
        ("Assinatura epidemiológica por cluster",
         "Eclâmpsia, desnutrição grave e esquistossomose marcam os municípios mais vulneráveis; "
         "a dengue diferencia as cidades médias; nos grandes centros o perfil de causas é próximo "
         "da média nacional."),
        ("Poder explicativo limitado",
         f"Os modelos explicam cerca de {_br(met['R2'].min() * 100, 0)}% a {_br(met['R2'].max() * 100, 0)}% "
         f"das diferenças entre municípios (R² de {_br(met['R2'].min(), 3)} a {_br(met['R2'].max(), 3)}): "
         "fatores não medidos, como a rede de saúde local e o sub-registro, também pesam."),
    ]

    for titulo, texto in achados:
        st.markdown(f"""
<div class="box-achado">
<strong>{titulo}</strong><br>{texto}
</div>
""", unsafe_allow_html=True)

    st.divider()
    col_lim, col_fut = st.columns(2)

    with col_lim:
        st.markdown("### Limitações")
        limitacoes = [
            ("Sub-registro heterogêneo",
             "Municípios remotos tendem a registrar menos óbitos no SIM, então as taxas do "
             "Cluster 0 podem estar subestimadas. Não corrigível sem dados de captura-recaptura."),
            ("Atlas DH defasado",
             "IDH-M e Gini baseados no Censo 2010 (12–14 anos de defasagem). "
             "Atlas com Censo 2022 ainda não publicado pelo PNUD/IPEA."),
            ("Falácia ecológica",
             "Análise ao nível municipal — inferências não se transferem ao nível individual."),
            ("Denominador estático",
             "Estrutura etária do Censo 2022 usada para todos os anos (2022–2024)."),
            ("Despesa em saúde",
             "O coeficiente não foi significativo; como o gasto também responde à carga de doença "
             "(causalidade reversa), seu efeito é difícil de medir com dados observacionais."),
            ("Associação, não causalidade",
             "O estudo é observacional: os coeficientes indicam associações, não efeitos causais."),
        ]
        for titulo, texto in limitacoes:
            st.markdown(f"""
<div class="box-limitacao">
<strong>{titulo}:</strong> {texto}
</div>
""", unsafe_allow_html=True)

    with col_fut:
        st.markdown("### Trabalhos Futuros")
        futuros = [
            "Incorporar rede de atenção à saúde (leitos/hab, médicos/hab, cobertura APS via CNES/DAB)",
            "Aplicar padronização indireta (SMR) para municípios pequenos (pop < 5k)",
            "Tratar sub-registro com modelos de captura-recaptura em áreas remotas",
            "Atualizar Atlas DH com Censo 2022 assim que disponível",
            "Adotar efeitos fixos municipais para variáveis que variam no tempo (despesa, PIB)",
            "Integrar dados da COVID-19 para análise do impacto pandêmico na mortalidade evitável",
        ]
        for f in futuros:
            st.markdown(f"""
<div class="box-futuro">• {f}</div>
""", unsafe_allow_html=True)

    st.divider()
    st.markdown("### Contribuições do Trabalho")
    col_c1, col_c2, col_c3 = st.columns(3)
    col_c1.success(
        "**Pipeline reprodutível**  \nIntegração de 4 fontes públicas heterogêneas "
        "via FTP do DATASUS e APIs REST, com cache e retomada automática."
    )
    col_c2.success(
        "**Evidência quantitativa**  \nGini identificado como o determinante "
        "mais forte (p < 0,001) da mortalidade evitável municipal."
    )
    col_c3.success(
        "**Plataforma aberta**  \nDashboard interativo para gestores públicos "
        "identificarem perfis municipais e orientarem políticas focadas."
    )

    st.divider()
    st.markdown("### Referências")
    st.markdown("""
- MALTA, D.C. et al. *Lista de causas de mortes evitáveis por intervenções do SUS.* Epidemiol. Serv. Saúde, 16(4):233–244, 2007.
- MALTA, D.C. et al. *Atualização da lista de causas de mortes evitáveis.* Epidemiol. Serv. Saúde, 19(2):173–176, 2010.
- PNUD/IPEA/FJP. *Atlas do Desenvolvimento Humano no Brasil.* Brasília, 2013.
- DATASUS/MS. *Sistema de Informações sobre Mortalidade (SIM).* Brasília: MS, 2024.
- IBGE. *Censo Demográfico 2022.* Rio de Janeiro: IBGE, 2023.
- BREIMAN, L. *Random Forests.* Machine Learning, 45(1):5–32, 2001.
- CHEN, T.; GUESTRIN, C. *XGBoost: A Scalable Tree Boosting System.* KDD, 2016.
- MACQUEEN, J. *Some methods for classification and analysis of multivariate observations.* Berkeley Symposium on Mathematical Statistics and Probability, 5., 1967. v. 1, p. 281–297.
- WORLD HEALTH ORGANIZATION. *World Health Statistics 2023.* Geneva: WHO, 2023.
""")


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 8 — Perguntas frequentes
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "❓ Perguntas frequentes":

    cabecalho("❓ Perguntas frequentes", "Respostas curtas para as dúvidas mais comuns sobre o projeto")

    _pf_q = _csv("perfil_clusters.csv")
    _rg_q = _csv("taxa_regiao_comparacao.csv")
    _met_q = _csv("metricas_modelos.csv")
    _faixa_q = (f"de {_br(_pf_q['taxa_padronizada'].min())} a {_br(_pf_q['taxa_padronizada'].max())}"
                if not _pf_q.empty else "próximas")
    _r2_q = _br(_met_q["R2"].max(), 3) if not _met_q.empty else "0,093"

    faq = [
        ("O que é uma morte evitável?",
         "É uma morte que poderia ter sido prevenida por ações do SUS, como vacinação, diagnóstico precoce, "
         "tratamento adequado e pré-natal. Usamos a Lista Brasileira de Causas de Mortes Evitáveis "
         "(Malta et al., 2007 e 2010), que define quais causas de morte entram nessa conta."),
        ("Por que só pessoas de 5 a 74 anos?",
         "Porque a lista brasileira de causas evitáveis usada no trabalho foi feita para essa faixa de idade. "
         "Crianças menores de 5 anos têm uma lista própria."),
        ("Acidentes e homicídios contam?",
         "Não. A lista tem um grupo de causas externas (acidentes e violência), mas ele ficou de fora porque depende "
         "de fatores como segurança pública e trânsito, e não das condições socioeconômicas e de saúde estudadas aqui."),
        ("O que são os “fatores socioeconômicos”?",
         "São as características de cada município usadas para explicar a mortalidade: IDHM, desigualdade de renda "
         "(Gini), renda por pessoa, pobreza, esperança de vida, analfabetismo, acesso à água encanada, PIB por "
         "habitante, gasto em saúde por habitante e tamanho da população. A página 📚 Entenda os dados explica cada um."),
        ("De onde vêm os dados? Alguém digitou alguma coisa?",
         "Não. Todos os dados são públicos e oficiais (DATASUS, IBGE, Tesouro Nacional e Ipeadata) e foram baixados "
         "automaticamente por um programa em Python. Nenhum número foi digitado à mão."),
        ("Por que alguns dados são de 2010?",
         "Os indicadores do Atlas do Desenvolvimento Humano (IDHM, Gini, renda, analfabetismo, água) são calculados "
         "com o Censo. O Atlas com o Censo 2022 ainda não foi publicado, então usamos o de 2010. Essa é uma das "
         "limitações do trabalho."),
        ("Por que usar a taxa padronizada e não o número de mortes?",
         "O número de mortes depende do tamanho do município, e a taxa bruta depende da idade da população: lugares "
         "com mais idosos têm mais mortes mesmo com boa saúde pública. A taxa padronizada corrige as duas coisas e "
         "permite comparar municípios de forma justa."),
        ("Então o Norte tem menos mortes evitáveis que o Sul?",
         (f"Pela taxa bruta parece que sim ({_br(_rg_q.set_index('REGIAO').loc['N', 'taxa_bruta'])} contra "
          f"{_br(_rg_q.set_index('REGIAO').loc['S', 'taxa_bruta'])} por 100 mil), mas isso acontece porque a população "
          "do Norte é mais jovem. Depois do ajuste pela idade, as regiões ficam parecidas."
          if not _rg_q.empty else
          "Pela taxa bruta parece que sim, mas isso acontece porque a população do Norte é mais jovem. Depois do "
          "ajuste pela idade, as regiões ficam parecidas.")),
        ("Por que os municípios mais pobres não têm a maior taxa?",
         f"As taxas ajustadas dos 4 perfis ficaram próximas ({_faixa_q} por 100 mil), e o grupo mais vulnerável teve "
         "a menor. Uma explicação provável é que municípios menores ou mais remotos registram menos óbitos no "
         "sistema de mortalidade, o que tende a diminuir suas taxas. Onde esses municípios se diferenciam é no tipo "
         "de morte: mais mortes maternas, por desnutrição e por esquistossomose."),
        ("Os modelos explicam só cerca de 9%. Isso quer dizer que o trabalho falhou?",
         f"Não. O R² de {_r2_q} mostra que os fatores socioeconômicos explicam uma parte pequena das diferenças entre "
         "municípios, e esse é um resultado da pesquisa. É um valor esperado em dados municipais: cada um dos mais "
         "de 5 mil municípios tem características que não aparecem nos dados, como a estrutura da rede de saúde."),
        ("Por que o IDHM não teve efeito, se ele era a hipótese principal?",
         "O IDHM é calculado a partir de renda, longevidade e escolaridade, informações que já estão no modelo "
         "(renda por pessoa, esperança de vida, analfabetismo). Por isso o efeito dele acaba distribuído entre essas "
         "variáveis, e ele sozinho não aparece como significativo."),
        ("Gastar mais com saúde não diminui as mortes?",
         "Neste estudo, o gasto municipal em saúde por habitante não mostrou relação significativa quando se comparam "
         "municípios em condições parecidas. Isso indica que as diferenças dependem mais das condições de vida da "
         "população do que do volume de dinheiro. Não quer dizer que o gasto não importa: o estudo não mede a "
         "qualidade nem a forma como o dinheiro é usado."),
        ("Isso prova que a desigualdade causa mortes evitáveis?",
         "Não. É um estudo observacional: os resultados mostram fatores que andam junto com a mortalidade evitável "
         "(associação), não relações de causa e efeito. Além disso, a análise é feita por município e não vale "
         "diretamente para cada pessoa."),
        ("O que é o lift?",
         "É uma comparação: quantas vezes uma causa aparece mais entre as mortes evitáveis de um grupo de municípios do "
         "que entre as mortes evitáveis do país. Lift 2 quer dizer o dobro; lift 1, igual à média. Só entram causas "
         "com pelo menos 50 óbitos no grupo."),
        ("Como os 4 grupos de municípios foram formados?",
         "Com a técnica K-Means, que junta municípios parecidos usando 7 características: IDHM, Gini, PIB por "
         "habitante, gasto em saúde por habitante, analfabetismo, acesso à água e esperança de vida. A mortalidade "
         "não foi usada para formar os grupos."),
        ("O que o trabalho recomenda?",
         "Os municípios do grupo mais vulnerável (Cluster 0) precisam de ações específicas, principalmente o "
         "fortalecimento da atenção básica e o cuidado com as gestantes, já que é nesse grupo que a mortalidade "
         "materna tem o maior peso."),
        ("Quais são os próximos passos da pesquisa?",
         "Incluir dados de cobertura vacinal e de Agentes Comunitários de Saúde, estender o período para 2015–2021 "
         "(para avaliar o impacto da COVID-19 e dos cortes no orçamento da saúde) e usar modelos de efeitos fixos e "
         "mistos para controlar as diferenças não observadas entre os municípios."),
    ]
    for pergunta, resposta in faq:
        with st.expander(pergunta):
            st.markdown(resposta)


# ─── Rodapé com navegação (todas as páginas) ─────────────────────────────────
rodape()
