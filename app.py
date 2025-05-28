import streamlit as st
import pandas as pd
import time
import hashlib
from streamlit_option_menu import option_menu
import plotly.graph_objects as go
from datetime import datetime
from pages.sales_analysis import render_sales_page
from pages.customer_analytics import render_customer_page
from pages.geo_analysis import render_geo_page
from pages.ml_predictions import render_ml_page
from pages.finance_analysis import render_finance_page



# Configuração da página
st.set_page_config(
    page_title="Olist Analytics Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Customizado para design moderno
st.markdown("""
<style>
    /* Tema Dark Mode Moderno */
    .stApp {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 100%);
    }
    
    /* Cards com Gradiente */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 25px;
        border-radius: 20px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        backdrop-filter: blur(4px);
        border: 1px solid rgba(255, 255, 255, 0.18);
        color: white;
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.5);
    }
    
    /* Estilo para Login */
    .login-container {
        max-width: 400px;
        margin: auto;
        padding: 40px;
        background: rgba(255, 255, 255, 0.05);
        border-radius: 20px;
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        border: 1px solid rgba(255, 255, 255, 0.18);
    }
    
    /* Botões Modernos */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 12px 30px;
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
    }
    
    /* Menu Lateral */
    .css-1d391kg {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
    }
    
    /* Animação de Loading */
    @keyframes pulse {
        0% { opacity: 0.6; }
        50% { opacity: 1; }
        100% { opacity: 0.6; }
    }
    
    .loading {
        animation: pulse 1.5s ease-in-out infinite;
    }
    
    /* Títulos com Gradiente */
    .gradient-text {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Função de hash para senha
def make_hashes(password):
    return hashlib.sha256(str.encode(password)).hexdigest()

def check_hashes(password, hashed_text):
    if make_hashes(password) == hashed_text:
        return hashed_text
    return False

# Credenciais de demo (em produção, use banco de dados)
users_db = {
    "admin": make_hashes("olist2024"),
    "demo": make_hashes("demo123")
}

# Gerenciamento de Estado de Sessão
if 'authentication_status' not in st.session_state:
    st.session_state['authentication_status'] = False
if 'username' not in st.session_state:
    st.session_state['username'] = None
if 'data_loaded' not in st.session_state:
    st.session_state['data_loaded'] = False

# Função de Login
def login():
    st.markdown('<h1 class="gradient-text" style="text-align: center;">Olist Analytics Platform</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #a0a0a0;">Sistema Avançado de Business Intelligence</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        with st.container():
            st.markdown('<div class="login-container">', unsafe_allow_html=True)
            
            username = st.text_input("👤 Usuário", placeholder="Digite seu usuário")
            password = st.text_input("🔒 Senha", type="password", placeholder="Digite sua senha")
            
            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                if st.button("🚀 Entrar", use_container_width=True):
                    if username in users_db and check_hashes(password, users_db[username]):
                        st.session_state['authentication_status'] = True
                        st.session_state['username'] = username
                        st.success("✅ Login realizado com sucesso!")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error("❌ Usuário ou senha incorretos")
            
            with col_btn2:
                if st.button("📋 Demo", use_container_width=True):
                    st.info("Usuário: demo | Senha: demo123")
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Informações adicionais
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div style="text-align: center;">
            <h3 style="color: #667eea;">📊 Análises Avançadas</h3>
            <p style="color: #a0a0a0;">Machine Learning e IA para insights preditivos</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="text-align: center;">
            <h3 style="color: #764ba2;">⚡ Real-time</h3>
            <p style="color: #a0a0a0;">Dados atualizados em tempo real</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style="text-align: center;">
            <h3 style="color: #667eea;">🔐 Segurança</h3>
            <p style="color: #a0a0a0;">Proteção completa dos dados</p>
        </div>
        """, unsafe_allow_html=True)

# Função para carregar dados com loading animado
@st.cache_data
def load_data():
    # Simulação de carregamento (em produção, carregue os CSVs reais)
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i in range(100):
        progress_bar.progress(i + 1)
        status_text.text(f'Carregando dados... {i+1}%')
        time.sleep(0.01)
    
    status_text.text('✅ Dados carregados com sucesso!')
    time.sleep(0.5)
    progress_bar.empty()
    status_text.empty()
    
    # Em produção, substitua por:
    # orders = pd.read_csv('data/olist_orders_dataset.csv')
    # order_items = pd.read_csv('data/olist_order_items_dataset.csv')
    # etc...
    
    return True

# Função principal do dashboard
def main_dashboard():
    # Sidebar com menu
    with st.sidebar:
        st.markdown(f'<h3 style="color: #667eea;">👋 Olá, {st.session_state["username"]}!</h3>', unsafe_allow_html=True)
        st.markdown("---")
        
        selected = option_menu(
            menu_title="Menu Principal",
            options=["🤖 ML & Previsões", "📊 Análise de Vendas", "👥 Customer Analytics", 
                    "📍 Análise Geográfica", "💰 Análise Financeira"],
            icons=["robot", "bar-chart", "people", "geo-alt", "cash-coin"],
            menu_icon="cast",
            default_index=0,
            styles={
                "container": {"padding": "0!important", "background-color": "transparent"},
                "icon": {"color": "#667eea", "font-size": "20px"},
                "nav-link": {
                    "font-size": "16px",
                    "text-align": "left",
                    "margin": "5px",
                    "border-radius": "10px",
                    "background-color": "rgba(255, 255, 255, 0.05)"
                },
                "nav-link-selected": {
                    "background": "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
                    "color": "white"
                }
            }
        )
        
        st.markdown("---")
        if st.button("🚪 Sair", use_container_width=True):
            st.session_state['authentication_status'] = False
            st.session_state['username'] = None
            st.rerun()
    
    # Carregar dados se ainda não foram carregados
    if not st.session_state['data_loaded']:
        with st.spinner('Preparando ambiente de análise...'):
            st.session_state['data_loaded'] = load_data()
    
    # Renderizar página selecionada
    if selected == "🤖 ML & Previsões":
        render_ml_page()
    elif selected == "📊 Análise de Vendas":
        render_sales_page()
    elif selected == "👥 Customer Analytics":
        render_customer_page()
    elif selected == "📍 Análise Geográfica":
        render_geo_page()
    elif selected == "💰 Análise Financeira":
        render_finance_page()

# Exemplo de página ML (as outras serão criadas separadamente)
def render_ml_page():
    st.markdown('<h1 class="gradient-text">🤖 Machine Learning & Previsões</h1>', unsafe_allow_html=True)
    
    # Métricas principais com animação
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        with st.container():
            st.markdown("""
            <div class="metric-card loading">
                <h4 style="margin: 0; opacity: 0.8;">Previsão de Vendas</h4>
                <h2 style="margin: 10px 0; font-size: 2.5rem;">R$ 2.3M</h2>
                <p style="margin: 0; opacity: 0.8;">+23% vs mês anterior</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        with st.container():
            st.markdown("""
            <div class="metric-card loading" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
                <h4 style="margin: 0; opacity: 0.8;">Taxa de Churn</h4>
                <h2 style="margin: 10px 0; font-size: 2.5rem;">12.5%</h2>
                <p style="margin: 0; opacity: 0.8;">-2.3% melhoria</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col3:
        with st.container():
            st.markdown("""
            <div class="metric-card loading" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
                <h4 style="margin: 0; opacity: 0.8;">LTV Médio</h4>
                <h2 style="margin: 10px 0; font-size: 2.5rem;">R$ 487</h2>
                <p style="margin: 0; opacity: 0.8;">Top 20% clientes</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col4:
        with st.container():
            st.markdown("""
            <div class="metric-card loading" style="background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);">
                <h4 style="margin: 0; opacity: 0.8;">Score NPS</h4>
                <h2 style="margin: 10px 0; font-size: 2.5rem;">72</h2>
                <p style="margin: 0; opacity: 0.8;">Excelente</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Espaçamento
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Gráfico de exemplo (placeholder)
    st.markdown("### 📈 Previsão de Receita - Próximos 90 Dias")
    
    # Criar gráfico Plotly moderno
    fig = go.Figure()
    
    # Dados de exemplo
    import numpy as np
    dates = pd.date_range(start='2024-01-01', periods=180, freq='D')
    historical = np.random.normal(100000, 20000, 90) + np.linspace(80000, 120000, 90)
    forecast = np.random.normal(130000, 15000, 90) + np.linspace(120000, 180000, 90)
    
    # Histórico
    fig.add_trace(go.Scatter(
        x=dates[:90],
        y=historical,
        mode='lines',
        name='Histórico',
        line=dict(color='#667eea', width=3),
        fill='tozeroy',
        fillcolor='rgba(102, 126, 234, 0.1)'
    ))
    
    # Previsão
    fig.add_trace(go.Scatter(
        x=dates[89:180],
        y=np.concatenate([[historical[-1]], forecast]),
        mode='lines',
        name='Previsão',
        line=dict(color='#764ba2', width=3, dash='dash'),
        fill='tozeroy',
        fillcolor='rgba(118, 75, 162, 0.1)'
    ))
    
    # Layout
    fig.update_layout(
        template='plotly_dark',
        height=400,
        hovermode='x unified',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Placeholder para mais conteúdo
    st.info("🚀 Modelos de ML em execução: Random Forest, XGBoost, LSTM para séries temporais")

# Placeholder para outras páginas
def render_sales_page():
    st.markdown('<h1 class="gradient-text">📊 Análise de Vendas</h1>', unsafe_allow_html=True)
    st.info("Página em desenvolvimento...")

def render_customer_page():
    st.markdown('<h1 class="gradient-text">👥 Customer Analytics</h1>', unsafe_allow_html=True)
    st.info("Página em desenvolvimento...")

def render_geo_page():
    st.markdown('<h1 class="gradient-text">📍 Análise Geográfica</h1>', unsafe_allow_html=True)
    st.info("Página em desenvolvimento...")

def render_finance_page():
    st.markdown('<h1 class="gradient-text">💰 Análise Financeira</h1>', unsafe_allow_html=True)
    st.info("Página em desenvolvimento...")

# Executar aplicação
if __name__ == "__main__":
    if st.session_state['authentication_status']:
        main_dashboard()
    else:
        login()