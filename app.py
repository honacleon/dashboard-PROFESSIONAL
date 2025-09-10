import streamlit as st

# Carregar CSS para ocultar elementos da interface
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

import pandas as pd
import numpy as np
import time
import hashlib
import os
from streamlit_option_menu import option_menu
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from modules.sales_analysis import render_sales_page
from modules.customer_analytics import render_customer_page
from modules.geo_analysis import render_geo_page
from modules.ml_predictions import render_ml_page
from modules.finance_analysis import render_finance_page
from modules.ai_chatbot import render_ai_chatbot_page

# Importando a função load_olist_data diretamente aqui para evitar problemas de importação
@st.cache_data
def load_olist_data(data_path='data/'):
    """
    Carrega todos os datasets de business intelligence ou gera dados simulados se necessário
    """
    try:
        # Verificar se os arquivos existem
        files_to_check = [
            'olist_orders_dataset.csv',
            'olist_order_items_dataset.csv',
            'olist_customers_dataset.csv',
            'olist_order_payments_dataset.csv',
            'olist_order_reviews_dataset.csv',
            'olist_products_dataset.csv',
            'olist_sellers_dataset.csv',
            'product_category_name_translation.csv'
        ]
        
        # Verificar se todos os arquivos existem
        all_files_exist = True
        for file in files_to_check:
            if not os.path.exists(f'{data_path}{file}'):
                all_files_exist = False
                st.warning(f"Arquivo {file} não encontrado. Usando dados simulados.")
                break
        
        if all_files_exist:
            # Carregar datasets reais
            orders = pd.read_csv(f'{data_path}olist_orders_dataset.csv')
            order_items = pd.read_csv(f'{data_path}olist_order_items_dataset.csv')
            customers = pd.read_csv(f'{data_path}olist_customers_dataset.csv')
            payments = pd.read_csv(f'{data_path}olist_order_payments_dataset.csv')
            reviews = pd.read_csv(f'{data_path}olist_order_reviews_dataset.csv')
            products = pd.read_csv(f'{data_path}olist_products_dataset.csv')
            sellers = pd.read_csv(f'{data_path}olist_sellers_dataset.csv')
            category_translation = pd.read_csv(f'{data_path}product_category_name_translation.csv')
            
            # Converter datas
            date_columns = ['order_purchase_timestamp', 'order_approved_at', 
                           'order_delivered_carrier_date', 'order_delivered_customer_date', 
                           'order_estimated_delivery_date']
            
            for col in date_columns:
                if col in orders.columns:
                    orders[col] = pd.to_datetime(orders[col])
            
            # Merge principal para análises
            df_main = orders.merge(order_items, on='order_id', how='left') \
                           .merge(customers, on='customer_id', how='left') \
                           .merge(payments, on='order_id', how='left') \
                           .merge(reviews, on='order_id', how='left') \
                           .merge(products, on='product_id', how='left') \
                           .merge(sellers, on='seller_id', how='left')
            
            # Traduzir categorias
            df_main = df_main.merge(category_translation, on='product_category_name', how='left')
            
            return {
                'orders': orders,
                'order_items': order_items,
                'customers': customers,
                'payments': payments,
                'reviews': reviews,
                'products': products,
                'sellers': sellers,
                'df_main': df_main
            }
        else:
            # Se algum arquivo estiver faltando, gerar dados simulados
            return generate_sample_data()
    
    except Exception as e:
        st.error(f"Erro ao carregar dados: {str(e)}")
        # Retornar dados simulados para demo
        return generate_sample_data()

# Função para gerar dados simulados
def generate_sample_data():
    """
    Gera dados simulados para demo quando os arquivos reais não estão disponíveis
    """
    np.random.seed(42)
    
    # Gerar IDs únicos
    num_orders = 1000
    num_customers = 500
    num_products = 200
    num_sellers = 50
    
    order_ids = [f'ORDER_{i:05d}' for i in range(num_orders)]
    customer_ids = [f'CUST_{i:05d}' for i in range(num_customers)]
    product_ids = [f'PROD_{i:05d}' for i in range(num_products)]
    seller_ids = [f'SELLER_{i:05d}' for i in range(num_sellers)]
    
    # Datas de pedido em um intervalo realista
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2023, 12, 31)
    days_range = (end_date - start_date).days
    
    # Dados de pedidos
    orders = pd.DataFrame({
        'order_id': order_ids,
        'customer_id': np.random.choice(customer_ids, num_orders),
        'order_status': np.random.choice(['delivered', 'shipped', 'canceled', 'processing'], num_orders, p=[0.7, 0.1, 0.1, 0.1]),
        'order_purchase_timestamp': [start_date + timedelta(days=np.random.randint(0, days_range)) for _ in range(num_orders)],
    })
    
    # Adicionar datas relacionadas aos pedidos
    orders['order_approved_at'] = orders['order_purchase_timestamp'] + pd.to_timedelta(np.random.randint(0, 48, num_orders), unit='h')
    orders['order_delivered_carrier_date'] = orders['order_approved_at'] + pd.to_timedelta(np.random.randint(1, 5, num_orders), unit='d')
    orders['order_delivered_customer_date'] = orders['order_delivered_carrier_date'] + pd.to_timedelta(np.random.randint(1, 15, num_orders), unit='d')
    orders['order_estimated_delivery_date'] = orders['order_purchase_timestamp'] + pd.to_timedelta(np.random.randint(15, 30, num_orders), unit='d')
    
    # Dados de clientes
    customers = pd.DataFrame({
        'customer_id': customer_ids,
        'customer_unique_id': [f'UID_{i:05d}' for i in range(num_customers)],
        'customer_zip_code_prefix': np.random.randint(10000, 99999, num_customers),
        'customer_city': np.random.choice(['São Paulo', 'Rio de Janeiro', 'Belo Horizonte', 'Porto Alegre', 'Curitiba'], num_customers),
        'customer_state': np.random.choice(['SP', 'RJ', 'MG', 'RS', 'PR'], num_customers),
    })
    
    # Dados de itens de pedido (múltiplos itens por pedido)
    num_order_items = 2000
    order_items = pd.DataFrame({
        'order_id': np.random.choice(order_ids, num_order_items),
        'order_item_id': np.random.randint(1, 5, num_order_items),
        'product_id': np.random.choice(product_ids, num_order_items),
        'seller_id': np.random.choice(seller_ids, num_order_items),
        'shipping_limit_date': pd.date_range(start='2023-01-05', periods=num_order_items),
        'price': np.random.uniform(20, 500, num_order_items),
        'freight_value': np.random.uniform(5, 50, num_order_items)
    })
    
    # Dados de pagamentos
    num_payments = 1200
    payments = pd.DataFrame({
        'order_id': np.random.choice(order_ids, num_payments),
        'payment_sequential': np.random.randint(1, 3, num_payments),
        'payment_type': np.random.choice(['credit_card', 'boleto', 'voucher', 'debit_card'], num_payments, p=[0.7, 0.2, 0.05, 0.05]),
        'payment_installments': np.random.randint(1, 10, num_payments),
        'payment_value': np.random.uniform(50, 1000, num_payments)
    })
    
    # Dados de avaliações
    num_reviews = 800
    reviews = pd.DataFrame({
        'order_id': np.random.choice(order_ids, num_reviews),
        'review_id': [f'REV_{i:05d}' for i in range(num_reviews)],
        'review_score': np.random.randint(1, 6, num_reviews),
        'review_comment_title': ['Comentário ' + str(i) for i in range(num_reviews)],
        'review_comment_message': ['Mensagem de avaliação ' + str(i) for i in range(num_reviews)],
        'review_creation_date': pd.date_range(start='2023-02-01', periods=num_reviews),
        'review_answer_timestamp': pd.date_range(start='2023-02-05', periods=num_reviews)
    })
    
    # Dados de produtos
    categories = ['cama_mesa_banho', 'beleza_saude', 'esporte_lazer', 'informatica_acessorios', 'moveis_decoracao']
    products = pd.DataFrame({
        'product_id': product_ids,
        'product_category_name': np.random.choice(categories, num_products),
        'product_name_length': np.random.randint(10, 100, num_products),
        'product_description_length': np.random.randint(100, 1000, num_products),
        'product_photos_qty': np.random.randint(1, 10, num_products),
        'product_weight_g': np.random.randint(100, 10000, num_products),
        'product_length_cm': np.random.randint(10, 100, num_products),
        'product_height_cm': np.random.randint(5, 50, num_products),
        'product_width_cm': np.random.randint(5, 50, num_products)
    })
    
    # Dados de vendedores
    sellers = pd.DataFrame({
        'seller_id': seller_ids,
        'seller_zip_code_prefix': np.random.randint(10000, 99999, num_sellers),
        'seller_city': np.random.choice(['São Paulo', 'Rio de Janeiro', 'Belo Horizonte', 'Porto Alegre', 'Curitiba'], num_sellers),
        'seller_state': np.random.choice(['SP', 'RJ', 'MG', 'RS', 'PR'], num_sellers),
    })
    
    # Tradução de categorias
    category_translation = pd.DataFrame({
        'product_category_name': categories,
        'product_category_name_english': ['bed_bath_table', 'health_beauty', 'sports_leisure', 'computers_accessories', 'furniture_decor']
    })
    
    # Merge principal para análises
    df_main = orders.merge(order_items, on='order_id', how='left') \
                   .merge(customers, on='customer_id', how='left') \
                   .merge(payments, on='order_id', how='left') \
                   .merge(reviews, on='order_id', how='left') \
                   .merge(products, on='product_id', how='left') \
                   .merge(sellers, on='seller_id', how='left')
    
    # Traduzir categorias
    df_main = df_main.merge(category_translation, on='product_category_name', how='left')
    
    return {
        'orders': orders,
        'order_items': order_items,
        'customers': customers,
        'payments': payments,
        'reviews': reviews,
        'products': products,
        'sellers': sellers,
        'df_main': df_main
    }



# Configuração da página
st.set_page_config(
    page_title="Aurum Professional - Business Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Carregar CSS para ocultar o menu superior
try:
    with open('.streamlit/hide_menu.css') as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
except Exception as e:
    pass

# CSS Customizado para design Aurum Professional
st.markdown("""
<style>
    /* Tema Aurum Professional */
    .stApp {
        background: #18181b;
        color: #ffffff;
    }
    
    /* Cards Premium Aurum */
    .metric-card {
        background: linear-gradient(135deg, #18181b 0%, #2a2a2f 100%);
        border: 2px solid transparent;
        padding: 25px;
        border-radius: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        color: white;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: transparent;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px 0 rgba(0, 0, 0, 0.3);
    }
    
    /* Container de Login Premium */
    .login-container {
        max-width: 450px;
        margin: auto;
        padding: 40px;
        background: linear-gradient(135deg, #18181b 0%, #2a2a2f 100%);
        border: 2px solid #fbbf24;
        border-radius: 20px;
        box-shadow: 0 15px 50px 0 rgba(251, 191, 36, 0.2);
    }
    
    /* Botões Aurum */
    .stButton > button {
        background: linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%);
        color: #18181b;
        border: none;
        padding: 12px 30px;
        border-radius: 10px;
        font-weight: 700;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(251, 191, 36, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(251, 191, 36, 0.5);
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
    }
    
    /* Sidebar Aurum */
    .css-1d391kg {
        background: linear-gradient(180deg, #18181b 0%, #1f1f23 100%);
        border-right: 2px solid #fbbf24;
    }
    
    /* Animação Loading Premium */
    @keyframes aurumPulse {
        0% { opacity: 0.6; box-shadow: 0 0 20px rgba(251, 191, 36, 0.3); }
        50% { opacity: 1; box-shadow: 0 0 30px rgba(251, 191, 36, 0.6); }
        100% { opacity: 0.6; box-shadow: 0 0 20px rgba(251, 191, 36, 0.3); }
    }
    
    .loading {
        animation: aurumPulse 2s ease-in-out infinite;
    }
    
    /* Títulos Aurum Professional */
    .gradient-text {
        background: linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 2rem;
        text-shadow: 0 2px 10px rgba(251, 191, 36, 0.3);
    }
    
    /* Títulos das Páginas com Contorno Dourado */
    .page-title {
        color: white;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 2rem;
        text-shadow: 
            -1px -1px 0 #fbbf24,
            1px -1px 0 #fbbf24,
            -1px 1px 0 #fbbf24,
            1px 1px 0 #fbbf24,
            0 0 10px rgba(251, 191, 36, 0.5);
    }
    
    /* Elementos de Input Premium */
    .stTextInput > div > div > input,
    .stSelectbox > div > div > select {
        background: #2a2a2f;
        border: 2px solid rgba(251, 191, 36, 0.3);
        border-radius: 10px;
        color: white;
        transition: all 0.3s ease;
    }
    
    .stTextInput > div > div > input:focus,
    .stSelectbox > div > div > select:focus {
        border-color: #fbbf24;
        box-shadow: 0 0 15px rgba(251, 191, 36, 0.4);
    }
    
    /* Métricas com Estilo Aurum */
    .metric-container {
        background: linear-gradient(135deg, #18181b 0%, #2a2a2f 100%);
        border: 1px solid #fbbf24;
        border-radius: 15px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 5px 20px rgba(251, 191, 36, 0.1);
    }
    
    /* Tabs Premium */
    .stTabs [data-baseweb="tab-list"] {
        background: linear-gradient(90deg, #18181b 0%, #2a2a2f 100%);
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border: 1px solid transparent;
        color: white;
        margin-right: 5px;
        border-radius: 8px 8px 0 0;
        text-shadow: 
            -1px -1px 0 #fbbf24,
            1px -1px 0 #fbbf24,
            -1px 1px 0 #fbbf24,
            1px 1px 0 #fbbf24,
            0 0 5px rgba(251, 191, 36, 0.3);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%);
        color: #18181b;
        border: 1px solid transparent;
        text-shadow: none;
    }
    
    /* Efeitos Premium Adicionais */
    .stMetric {
        background: linear-gradient(135deg, #18181b 0%, #2a2a2f 100%);
        border: 1px solid rgba(251, 191, 36, 0.3);
        border-radius: 15px;
        padding: 15px;
        transition: all 0.3s ease;
    }
    
    .stMetric:hover {
        border-color: #fbbf24;
        box-shadow: 0 5px 20px rgba(251, 191, 36, 0.2);
    }
    
    /* Scrollbar personalizada */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #18181b;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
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
    "demo": make_hashes("demo123"),
    "aurum": make_hashes("aurum123")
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
    st.markdown('<h1 class="gradient-text" style="text-align: center;">⚡ Aurum Professional</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #fbbf24; font-size: 1.2rem; font-weight: 600;">Advanced Business Intelligence Platform</p>', unsafe_allow_html=True)
    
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
                    st.info("Usuário: aurum | Senha: aurum123")
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Informações adicionais
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div style="text-align: center;">
            <h3 style="color: #fbbf24;">📊 Advanced Analytics</h3>
            <p style="color: #a0a0a0;">Machine Learning e AI para insights preditivos</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="text-align: center;">
            <h3 style="color: #f59e0b;">⚡ Real-time</h3>
            <p style="color: #a0a0a0;">Dados atualizados em tempo real</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style="text-align: center;">
            <h3 style="color: #fbbf24;">🛡️ Enterprise Security</h3>
            <p style="color: #a0a0a0;">Proteção corporativa de dados</p>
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
        status_text.text(f'Inicializando Aurum Professional... {i+1}%')
        time.sleep(0.01)
    
    status_text.text('✅ Aurum Professional - Sistema carregado com sucesso!')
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
    # Carregar CSS para ocultar os botões de navegação lateral
    local_css('assets/hide_sidebar_nav.css')
    
    # Sidebar com menu
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; margin-bottom: 20px;">
            <h2 style="color: #fbbf24; margin: 0;">⚡ AURUM</h2>
            <p style="color: #f59e0b; font-size: 14px; margin: 0; font-weight: 600;">PROFESSIONAL</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(f'<h3 style="color: #fbbf24;">👋 Olá, {st.session_state["username"]}!</h3>', unsafe_allow_html=True)
        st.markdown("---")
        
        selected = option_menu(
            menu_title="Menu Principal",
            options=["🤖 IA Chatbot", "🔬 ML & Previsões", "📊 Análise de Vendas", "👥 Customer Analytics", 
                    "📍 Análise Geográfica", "💰 Análise Financeira"],
            icons=["chat-dots", "robot", "bar-chart", "people", "geo-alt", "cash-coin"],
            menu_icon="lightning-charge",
            default_index=0,
            styles={
                "container": {"padding": "0!important", "background-color": "transparent"},
                "icon": {"color": "#fbbf24", "font-size": "20px"},
                "nav-link": {
                    "font-size": "16px",
                    "text-align": "left",
                    "margin": "5px",
                    "border-radius": "10px",
                    "background-color": "rgba(251, 191, 36, 0.1)",
                    "border": "1px solid rgba(251, 191, 36, 0.2)",
                    "color": "#ffffff"
                },
                "nav-link-selected": {
                    "background": "linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%)",
                    "color": "#18181b",
                    "font-weight": "600"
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
        with st.spinner('Preparando Aurum Professional Analytics...'):
            st.session_state['data_loaded'] = load_data()
    

    # Renderizar página selecionada
    if selected == "🤖 IA Chatbot":
        render_ai_chatbot_page()
    elif selected == "🔬 ML & Previsões":
        # Usar a versão inline em vez da importada do módulo pages.ml_predictions
        render_ml_page_inline()  # <-- Mudança importante aqui!
    elif selected == "📊 Análise de Vendas":
        render_sales_page()
    elif selected == "👥 Customer Analytics":
        render_customer_page()
    elif selected == "📍 Análise Geográfica":
        render_geo_page()
    elif selected == "💰 Análise Financeira":
        render_finance_page()

# Função simplificada para ML Predictions implementada diretamente aqui
# para evitar problemas de importação/carregamento de módulos

# Função para carregar dados simulados
def load_inline_data():
    # Criando dados de amostra
    import numpy as np
    import pandas as pd
    np.random.seed(42)
    
    # DataFrame simulado
    dates = pd.date_range(start='2023-01-01', periods=100)
    sales = np.random.randint(100, 1000, size=100)
    categories = np.random.choice(['Eletrônicos', 'Móveis', 'Roupas', 'Livros'], size=100)
    states = np.random.choice(['SP', 'RJ', 'MG', 'RS', 'PR'], size=100)
    
    df = pd.DataFrame({
        'date': dates,
        'sales': sales,
        'category': categories,
        'state': states
    })
    
    return {'df_main': df}

# Função para renderizar KPIs inline
def render_inline_kpis(df):
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(label="Total de Vendas", value=df['sales'].sum())
    
    with col2:
        st.metric(label="Média de Vendas", value=round(df['sales'].mean(), 2))
    
    with col3:
        st.metric(label="Categorias", value=len(df['category'].unique()))
    
    with col4:
        st.metric(label="Estados", value=len(df['state'].unique()))

# Função para renderizar KPIs de Machine Learning
def render_ml_kpis(df):
    """
    Renderiza KPIs principais de ML
    """
    st.markdown("### 🎯 KPIs de Machine Learning")
    
    # Calcular métricas
    total_predictions = 150000  # Simulado
    accuracy_avg = 92.5
    models_active = 7
    automation_rate = 78
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card loading" style="border-color: rgba(255, 255, 255, 0.3);">
            <h4 style="margin: 0; opacity: 0.8;">Previsões Realizadas</h4>
            <h2 style="margin: 10px 0; font-size: 2.5rem;">{total_predictions:,}</h2>
            <p style="margin: 0; opacity: 0.8;">Últimos 30 dias</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card loading" style="border-color: rgba(245, 158, 11, 0.6);">
            <h4 style="margin: 0; opacity: 0.8;">Acurácia Média</h4>
            <h2 style="margin: 10px 0; font-size: 2.5rem; color: #fbbf24;">{accuracy_avg}%</h2>
            <p style="margin: 0; opacity: 0.8;">Todos os modelos</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card loading" style="border-color: rgba(251, 191, 36, 0.6);">
            <h4 style="margin: 0; opacity: 0.8;">Modelos Ativos</h4>
            <h2 style="margin: 10px 0; font-size: 2.5rem; color: #f59e0b;">{models_active}</h2>
            <p style="margin: 0; opacity: 0.8;">Em produção</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card loading" style="border-color: rgba(217, 119, 6, 0.6);">
            <h4 style="margin: 0; opacity: 0.8;">Taxa de Automação</h4>
            <h2 style="margin: 10px 0; font-size: 2.5rem; color: #fbbf24;">{automation_rate}%</h2>
            <p style="margin: 0; opacity: 0.8;">Decisões automatizadas</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)

# Função para simular previsão de vendas
def render_sales_forecast(df):
    st.subheader("📈 Previsão de Vendas - Próximos 90 Dias")
    
    # Gerar dados de previsão simulados
    import numpy as np
    
    # Período para a previsão
    last_date = datetime.now()
    dates = pd.date_range(start=last_date - timedelta(days=60), periods=150, freq='D')
    
    # Dados históricos (60 dias)
    historical = np.random.normal(100000, 15000, 60) + np.linspace(80000, 120000, 60)
    
    # Previsão (90 dias)
    forecast = np.random.normal(130000, 20000, 90) + np.linspace(120000, 180000, 90)
    
    # Criar dataframe
    forecast_df = pd.DataFrame({
        'Data': dates,
        'Valor': np.concatenate([historical, forecast]),
        'Tipo': ['Histórico']*60 + ['Previsão']*90
    })
    
    # Criar o gráfico com Plotly
    fig = px.line(forecast_df, x='Data', y='Valor', color='Tipo', 
                 title='Previsão de Vendas Totais',
                 color_discrete_map={'Histórico': '#fbbf24', 'Previsão': '#f59e0b'})
    
    # Personalizar layout
    fig.update_layout(
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h"),
        height=500
    )
    
    # Adicionar intervalo de confiança para a previsão
    upper_bound = forecast_df[forecast_df['Tipo'] == 'Previsão']['Valor'] * 1.1
    lower_bound = forecast_df[forecast_df['Tipo'] == 'Previsão']['Valor'] * 0.9
    dates_forecast = forecast_df[forecast_df['Tipo'] == 'Previsão']['Data']
    
    fig.add_scatter(x=dates_forecast, y=upper_bound, mode='lines', line=dict(width=0), showlegend=False)
    fig.add_scatter(x=dates_forecast, y=lower_bound, mode='lines', line=dict(width=0), fill='tonexty', 
                   fillcolor='rgba(251, 191, 36, 0.2)', showlegend=False, name='Intervalo de Confiança')
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Informações adicionais
    col1, col2 = st.columns(2)
    with col1:
        st.info("ℹ️ **Modelo Utilizado**: XGBoost + Prophet Ensemble\n\n" + 
                "**MAPE**: 5.8%\n\n" + 
                "**Intervalo de Confiança**: 90%")
    with col2:
        st.success("🔸 **Insights**:\n\n" + 
                   "* Aumento projetado de 25% nos próximos 60 dias\n" + 
                   "* Sazonalidade detectada aos finais de semana\n" + 
                   "* Recomendação: Preparar estoque para alta prevista")

# Função para simular detecção de churn
def render_churn_detection(df):
    st.subheader("🔄 Detecção de Clientes com Risco de Churn")
    st.write("O modelo identifica clientes com alta probabilidade de abandono")
    
    # Criar dados simulados para a tabela de churn
    churn_data = pd.DataFrame({
        'ID Cliente': [f"CL-{i}" for i in range(10001, 10011)],
        'Última Compra (dias)': [45, 120, 10, 30, 60, 90, 15, 150, 25, 5],
        'Valor Médio': ["R$ 230", "R$ 450", "R$ 1.200", "R$ 320", "R$ 180", 
                      "R$ 210", "R$ 670", "R$ 195", "R$ 410", "R$ 880"],
        'Prob. Churn': ["32%", "87%", "5%", "21%", "48%", "65%", "12%", "93%", "18%", "3%"],
        'Status': ["Médio", "ALTO", "Baixo", "Baixo", "Médio", "ALTO", "Baixo", "ALTO", "Baixo", "Baixo"]
    })
    
    # Formatação condicional
    def highlight_status(s):
        return ['background-color: #282c35' if s_ == "Baixo" else 
               'background-color: #ffa07a; color: #282c35; font-weight: bold' if s_ == "Médio" else
               'background-color: #ff6347; color: white; font-weight: bold' for s_ in s]
    
    st.dataframe(churn_data.style.apply(highlight_status, subset=['Status']), height=400, use_container_width=True)
    
    # Gráfico de distribuição de risco
    st.subheader("Distribuição de Risco de Churn")
    
    risk_data = pd.DataFrame({
        'Categoria': ['Baixo Risco', 'Risco Médio', 'Alto Risco'],
        'Quantidade': [6500, 2200, 1300]
    })
    
    fig = px.pie(risk_data, values='Quantidade', names='Categoria', hole=0.5,
                color_discrete_sequence=['#10b981', '#fbbf24', '#f59e0b'])
    
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance
    st.subheader("Fatores que Influenciam o Churn")
    
    # Dados simulados de feature importance
    features = ['Dias desde última compra', 'Ticket médio', 'Freq. de compras', 
               'Número de reclamações', 'Taxa de devolução', 'Tempo para entrega']
    importance = [0.32, 0.28, 0.15, 0.12, 0.08, 0.05]
    
    # Criar gráfico de barras
    fig_imp = px.bar(x=importance, y=features, orientation='h',
                    labels={'x': 'Importância', 'y': 'Fatores'},
                    title="Importância das Variáveis para Previsão de Churn",
                    color=importance,
                    color_continuous_scale=[[0, '#18181b'], [0.5, '#fbbf24'], [1, '#f59e0b']])
    
    fig_imp.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=400
    )
    
    st.plotly_chart(fig_imp, use_container_width=True)

# Função para simular Customer LTV
def render_customer_ltv(df):
    st.subheader("💰 Previsão de Customer Lifetime Value")
    st.write("O modelo estima o valor futuro de cada cliente com base em seu histórico")
    
    # Simular distribuição de LTV
    np.random.seed(42)
    ltv_values = np.concatenate([
        np.random.normal(300, 100, 500),   # Baixo LTV
        np.random.normal(800, 150, 300),   # Médio LTV
        np.random.normal(1500, 300, 200),  # Alto LTV
    ])
    
    # Criar histogram
    fig_ltv = px.histogram(ltv_values, nbins=40, 
                         title="Distribuição de Customer Lifetime Value",
                         labels={'value': 'LTV (R$)', 'count': 'Número de Clientes'},
                         color_discrete_sequence=['#fbbf24'])
    
    fig_ltv.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=400
    )
    
    st.plotly_chart(fig_ltv, use_container_width=True)
    
    # KPIs da análise de LTV
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("LTV Médio", "R$ 671,00", "+12.5% vs 2023")
        
    with col2:
        st.metric("LTV Top 10% Clientes", "R$ 1.928,00", "+5.3% vs 2023")
        
    with col3:
        st.metric("ROI de Marketing", "3.2x", "+0.4x vs 2023")
    
    # Simular segmentação de clientes baseada em LTV
    st.subheader("Segmentação de Clientes por LTV")
    
    segments = pd.DataFrame({
        'Segmento': ['Bronze', 'Prata', 'Ouro', 'Platina', 'Diamante'],
        'LTV Médio': [320, 620, 980, 1450, 2100],
        'Freq. Compra': [1.2, 2.5, 4.1, 6.2, 8.5],
        'Retenção': ["35%", "48%", "62%", "78%", "85%"],
        'Clientes': [400, 300, 200, 80, 20]
    })
    
    st.dataframe(segments, use_container_width=True)
    
    # Evolução do LTV ao longo do tempo
    st.subheader("Evolução do LTV ao Longo do Tempo")
    
    # Criar dados simulados de evolução
    months = pd.date_range(start='2023-01-01', periods=12, freq='M')
    bronze_ltv = [300 + i*2 for i in range(12)]
    silver_ltv = [600 + i*5 for i in range(12)]
    gold_ltv = [950 + i*8 for i in range(12)]
    
    # Criar dataframe para plotagem
    ltv_evolution = pd.DataFrame({
        'Mês': months.repeat(3),
        'Segmento': np.tile(['Bronze', 'Prata', 'Ouro'], 12),
        'LTV': bronze_ltv + silver_ltv + gold_ltv
    })
    
    # Criar gráfico de linha
    fig_evol = px.line(ltv_evolution, x='Mês', y='LTV', color='Segmento',
                     title="Evolução do LTV por Segmento",
                     color_discrete_map={'Bronze': '#CD7F32', 'Prata': '#C0C0C0', 'Ouro': '#FFD700'})
    
    fig_evol.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=400
    )
    
    st.plotly_chart(fig_evol, use_container_width=True)

# Função para simular sistema de recomendação de produtos
def render_product_recommendations(df):
    st.subheader("🛒 Sistema de Recomendação de Produtos")
    st.write("O modelo recomenda produtos com base no histórico de compras e perfil do cliente")
    
    # Simulador de recomendações para clientes
    st.markdown("##### Teste o Sistema de Recomendação")
    
    # Simular perfis de clientes para escolha
    customer_profiles = {
        "Jovem Urbano": "Preferencia por eletrônicos, roupas da moda e acessórios",
        "Família com Crianças": "Interesse em brinquedos, móveis e utilidades domésticas",
        "Entusiasta de Esportes": "Foco em artigos esportivos, suplementos e vestuário fitness",
        "Profissional Home Office": "Procura por eletrônicos, móveis de escritório e decoração",
        "Cozinheiro Amador": "Interesse em utensílios de cozinha, ingredientes e eletroportáteis"
    }
    
    # Dropdown para seleção de perfil
    selected_profile = st.selectbox(
        "Selecione um perfil de cliente:",
        list(customer_profiles.keys())
    )
    
    st.write(f"**Perfil selecionado**: {selected_profile} - {customer_profiles[selected_profile]}")
    
    # Simular histórico de compras para o perfil selecionado
    if selected_profile == "Jovem Urbano":
        purchase_history = [
            "Smartphone Samsung Galaxy", 
            "Fone de Ouvido Bluetooth", 
            "Mochila Urban Style"
        ]
        recommendations = [
            "Carregador Portátil", 
            "Capa para Smartphone", 
            "Smartwatch XYZ",
            "Notebook Ultrafino",
            "Câmera Digital Compacta"
        ]
    elif selected_profile == "Família com Crianças":
        purchase_history = [
            "Lego City", 
            "Cadeira Infantil", 
            "Panela de Pressão"
        ]
        recommendations = [
            "Jogos de Tabuleiro", 
            "Roupa de Cama Infantil", 
            "Kit Pratos Infantis",
            "Bicicleta Aro 16",
            "Livros Educativos"
        ]
    elif selected_profile == "Entusiasta de Esportes":
        purchase_history = [
            "Tênis de Corrida", 
            "Garrafinha Térmica", 
            "Camiseta Dry-Fit"
        ]
        recommendations = [
            "Monitor Cardíaco", 
            "Kit Halérios", 
            "Bola de Pilates",
            "Suplemento Proteína",
            "Shorts Esportivo"
        ]
    elif selected_profile == "Profissional Home Office":
        purchase_history = [
            "Cadeira Ergonômica", 
            "Monitor Ultrawide", 
            "Teclado Mecânico"
        ]
        recommendations = [
            "Suporte para Notebook", 
            "Luminaria de Mesa LED", 
            "Mouse Sem Fio",
            "Filtro de Linha",
            "Organizado de Cabos"
        ]
    else:  # Cozinheiro Amador
        purchase_history = [
            "Conjunto de Panelas", 
            "Processador de Alimentos", 
            "Faca Chef"
        ]
        recommendations = [
            "Batedeira Planétaria", 
            "Jogo de Tigelas", 
            "Termometro Culinário",
            "Air Fryer",
            "Livro de Receitas"
        ]
    
    # Exibir histórico de compras
    st.write("##### Últimas Compras:")
    for item in purchase_history:
        st.markdown(f"* {item}")
    
    # Botão para gerar recomendações
    if st.button("Gerar Recomendações"):
        st.success("Recomendações geradas com sucesso!")
        
        # Exibir recomendações
        st.write("##### Produtos Recomendados:")
        for i, item in enumerate(recommendations, 1):
            confidence = np.random.randint(75, 99)
            st.markdown(f"**{i}. {item}** (confiança: {confidence}%)")
        
        # Explicar a recomendação
        st.info("ℹ️ **Como as recomendações foram geradas?**\n\n" +
                "As recomendações acima foram criadas usando um algoritmo de filtragem colaborativa " +
                "que combina o histórico de compras do cliente com padrões identificados em clientes similares. " +
                "Também são considerados fatores como sazonalidade e popularidade dos produtos.")
    
    # Metrics do sistema de recomendação
    st.markdown("##### Métricas do Sistema de Recomendação")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Taxa de Conversão", "18.5%", "+2.3% vs modelo anterior")
        
    with col2:
        st.metric("Precisão", "82.7%", "+5.1% vs modelo anterior")
        
    with col3:
        st.metric("Incremento em Vendas", "R$ 152K", "+12.5% mês anterior")
    
    # Mapa de calor de associação entre categorias
    st.subheader("Mapa de Associação entre Categorias")
    
    # Criar dados simulados para o mapa de calor
    categories = ["Eletrônicos", "Moda", "Casa & Decoração", "Esportes", "Beleza & Saúde"]
    corr_matrix = np.array([
        [1.0, 0.3, 0.2, 0.1, 0.15],
        [0.3, 1.0, 0.5, 0.2, 0.6],
        [0.2, 0.5, 1.0, 0.3, 0.25],
        [0.1, 0.2, 0.3, 1.0, 0.4],
        [0.15, 0.6, 0.25, 0.4, 1.0]
    ])
    
    # Criar heatmap
    fig_heatmap = px.imshow(corr_matrix, 
                          x=categories, 
                          y=categories,
                          color_continuous_scale='Viridis',
                          title="Força de Associação entre Categorias de Produtos")
    
    fig_heatmap.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=500
    )
    
    st.plotly_chart(fig_heatmap, use_container_width=True)

# Função para análise de sentimento em avaliações
def render_sentiment_analysis(df):
    st.subheader("😊 Análise de Sentimento em Avaliações")
    st.write("O modelo analisa as avaliações textuais dos clientes para identificar sentimentos e temas principais")
    
    # Dados simulados de distribuição de sentimentos
    sentiment_data = pd.DataFrame({
        'Sentimento': ['Positivo', 'Neutro', 'Negativo'],
        'Percentual': [68, 22, 10],
        'Cor': ['#4CAF50', '#FFC107', '#F44336']
    })
    
    # Gráfico de distribuição de sentimentos
    fig_sentiment = px.bar(sentiment_data, x='Sentimento', y='Percentual', 
                         title="Distribuição de Sentimentos nas Avaliações",
                         color='Sentimento',
                         color_discrete_map={
                             'Positivo': '#4CAF50',
                             'Neutro': '#FFC107',
                             'Negativo': '#F44336'
                         },
                         text=sentiment_data['Percentual'].apply(lambda x: f"{x}%"))
    
    fig_sentiment.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=400,
        xaxis_title="",
        yaxis_title="Percentual (%)"
    )
    
    # Configurar texto nas barras
    fig_sentiment.update_traces(textposition='outside')
    
    # Mostrar gráfico
    st.plotly_chart(fig_sentiment, use_container_width=True)
    
    # Nuvem de palavras para cada sentimento
    st.subheader("Termos Mais Frequentes por Sentimento")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("##### Termos Positivos")
        
        # Usando markdown para criar uma nuvem de palavras simples
        html_content = """
        <div style="background-color: #f8f9fa; padding: 15px; border-radius: 10px; text-align: center;">
            <span style="font-size: 32px; color: #4CAF50; margin: 10px;">excelente</span>
            <span style="font-size: 28px; color: #4CAF50; margin: 10px;">bom</span>
            <span style="font-size: 36px; color: #4CAF50; margin: 10px;">ótimo</span>
            <span style="font-size: 24px; color: #4CAF50; margin: 10px;">recomendo</span>
            <span style="font-size: 30px; color: #4CAF50; margin: 10px;">satisfeito</span>
            <span style="font-size: 26px; color: #4CAF50; margin: 10px;">rápido</span>
            <span style="font-size: 22px; color: #4CAF50; margin: 10px;">qualidade</span>
            <span style="font-size: 20px; color: #4CAF50; margin: 10px;">perfeito</span>
        </div>
        <p style="text-align: center; color: #666; font-style: italic; margin-top: 5px;">Palavras mais frequentes em avaliações positivas</p>
        """
        st.markdown(html_content, unsafe_allow_html=True)
    
    with col2:
        st.markdown("##### Termos Neutros")
        
        # Usando markdown para criar uma nuvem de palavras simples
        html_content = """
        <div style="background-color: #f8f9fa; padding: 15px; border-radius: 10px; text-align: center;">
            <span style="font-size: 32px; color: #FFC107; margin: 10px;">normal</span>
            <span style="font-size: 28px; color: #FFC107; margin: 10px;">razoável</span>
            <span style="font-size: 34px; color: #FFC107; margin: 10px;">comum</span>
            <span style="font-size: 24px; color: #FFC107; margin: 10px;">médio</span>
            <span style="font-size: 30px; color: #FFC107; margin: 10px;">aceitável</span>
            <span style="font-size: 26px; color: #FFC107; margin: 10px;">entrega</span>
            <span style="font-size: 22px; color: #FFC107; margin: 10px;">prazo</span>
            <span style="font-size: 20px; color: #FFC107; margin: 10px;">padrão</span>
        </div>
        <p style="text-align: center; color: #666; font-style: italic; margin-top: 5px;">Palavras mais frequentes em avaliações neutras</p>
        """
        st.markdown(html_content, unsafe_allow_html=True)
    
    with col3:
        st.markdown("##### Termos Negativos")
        
        # Usando markdown para criar uma nuvem de palavras simples
        html_content = """
        <div style="background-color: #f8f9fa; padding: 15px; border-radius: 10px; text-align: center;">
            <span style="font-size: 32px; color: #F44336; margin: 10px;">ruim</span>
            <span style="font-size: 28px; color: #F44336; margin: 10px;">péssimo</span>
            <span style="font-size: 36px; color: #F44336; margin: 10px;">atraso</span>
            <span style="font-size: 24px; color: #F44336; margin: 10px;">problema</span>
            <span style="font-size: 30px; color: #F44336; margin: 10px;">defeito</span>
            <span style="font-size: 26px; color: #F44336; margin: 10px;">insatisfeito</span>
            <span style="font-size: 22px; color: #F44336; margin: 10px;">cancelar</span>
            <span style="font-size: 20px; color: #F44336; margin: 10px;">devolvi</span>
        </div>
        <p style="text-align: center; color: #666; font-style: italic; margin-top: 5px;">Palavras mais frequentes em avaliações negativas</p>
        """
        st.markdown(html_content, unsafe_allow_html=True)
    
    # Exemplos de avaliações com análise de sentimento
    st.subheader("Exemplos de Avaliações Analisadas")
    
    # Criar dados simulados
    reviews_data = pd.DataFrame({
        'ID': [f"REV-{i:04d}" for i in range(1, 6)],
        'Avaliação': [
            "Produto excelente, entrega rápida! Super recomendo.",
            "O produto funciona bem, mas a embalagem veio um pouco danificada.",
            "Não gostei do produto, qualidade inferior ao anunciado.",
            "Entrega pontual e produto conforme descrição. Comprarei novamente.",
            "Demorou mais do que o previsto para chegar, mas o produto é bom."
        ],
        'Sentimento': ['Positivo', 'Neutro', 'Negativo', 'Positivo', 'Neutro'],
        'Score': [0.92, 0.55, 0.18, 0.88, 0.61]
    })
    
    # Função para colorir os sentimentos
    def color_sentiment(val):
        if val == 'Positivo':
            return 'background-color: rgba(76, 175, 80, 0.2); color: #4CAF50'
        elif val == 'Neutro':
            return 'background-color: rgba(255, 193, 7, 0.2); color: #FFC107'
        else:
            return 'background-color: rgba(244, 67, 54, 0.2); color: #F44336'
    
    # Mostrar tabela com estilo
    st.dataframe(reviews_data.style.applymap(color_sentiment, subset=['Sentimento']), use_container_width=True)
    
    # KPIs de análise de sentimento
    st.subheader("Métricas de Análise de Sentimento")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Score NPS", "72", "+5 vs mês anterior")
        
    with col2:
        st.metric("Precisão do Modelo", "91.5%", "+2.3% após retraining")
        
    with col3:
        st.metric("Avaliações Analisadas", "12.5K", "+18% vs mês anterior")
    
    # Insights acionaveis
    st.info("ℹ️ **Insights Acionáveis:**\n\n" +
            "* Os termos 'entrega', 'demora' e 'prazo' são frequentes em avaliações negativas, sugerindo problemas logísticos\n" +
            "* Produtos da categoria 'Eletrônicos' recebem mais avaliações negativas (18%) que a média geral (10%)\n" +
            "* Vendedores com entrega expressa têm 2.3x mais avaliações positivas")    

# Função para detecção de anomalias
def render_anomaly_detection(df):
    st.subheader("🎯 Detecção de Anomalias em Transações")
    st.write("O sistema identifica padrões incomuns nas transações, alertando para possíveis fraudes ou erros")
    
    # Dados simulados para demonstração
    np.random.seed(42)
    
    # Gerar dados normais
    normal_data = np.random.normal(100, 15, 200)
    # Adicionar outliers
    anomaly_indices = [25, 65, 110, 170]
    anomaly_values = [180, 30, 190, 20]
    
    # Combinar em um dataframe
    transaction_data = pd.DataFrame({
        'Dia': range(1, 201),
        'Valor': normal_data
    })
    
    # Inserir anomalias
    for idx, val in zip(anomaly_indices, anomaly_values):
        transaction_data.loc[idx, 'Valor'] = val
    
    # Criar coluna de status (normal ou anomalia)
    transaction_data['Status'] = 'Normal'
    transaction_data.loc[anomaly_indices, 'Status'] = 'Anomalia'
    
    # Gráfico de série temporal com anomalias destacadas
    fig_anomaly = px.scatter(transaction_data, x='Dia', y='Valor', 
                           color='Status',
                           color_discrete_map={
                               'Normal': '#4facfe',
                               'Anomalia': '#f44336'
                           },
                           title="Detecção de Anomalias em Valores de Transações",
                           size_max=10)
    
    # Adicionar linha de tendência
    fig_anomaly.add_scatter(x=transaction_data['Dia'], y=transaction_data['Valor'], 
                          mode='lines', line=dict(color='rgba(0, 0, 0, 0.2)'),
                          name='Tendência')
    
    # Limites de controle (média ± 2*desvio padrão)
    mean_value = normal_data.mean()
    std_value = normal_data.std()
    upper_limit = mean_value + 2*std_value
    lower_limit = mean_value - 2*std_value
    
    # Adicionar limites de controle
    fig_anomaly.add_shape(type='line', x0=0, x1=200, y0=upper_limit, y1=upper_limit,
                       line=dict(color='rgba(255, 0, 0, 0.4)', dash='dash'),
                       name='Limite Superior')
    fig_anomaly.add_shape(type='line', x0=0, x1=200, y0=lower_limit, y1=lower_limit,
                       line=dict(color='rgba(255, 0, 0, 0.4)', dash='dash'),
                       name='Limite Inferior')
    
    # Configurar layout
    fig_anomaly.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=500,
        xaxis_title="Dia",
        yaxis_title="Valor da Transação"
    )
    
    # Mostrar gráfico
    st.plotly_chart(fig_anomaly, use_container_width=True)
    
    # Tabela de anomalias detectadas
    st.subheader("Anomalias Detectadas")
    
    # Filtrar apenas anomalias
    anomalies = transaction_data[transaction_data['Status'] == 'Anomalia'].copy()
    
    # Adicionar informações adicionais
    anomalies['Probabilidade'] = ["97.2%", "95.8%", "98.6%", "96.1%"]
    anomalies['Tipo'] = ["Valor Alto", "Valor Baixo", "Valor Alto", "Valor Baixo"]
    anomalies['Ação Recomendada'] = [
        "Verificar histórico do cliente",
        "Investigar possível erro de preço",
        "Confirmar identidade do comprador",
        "Verificar possível devolução"
    ]
    
    # Mostrar tabela
    st.dataframe(anomalies[['Dia', 'Valor', 'Tipo', 'Probabilidade', 'Ação Recomendada']], use_container_width=True)
    
    # Métricas de desempenho do sistema
    st.subheader("Métricas do Sistema de Detecção")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Precisão", "95.3%", "+2.1% vs modelo anterior")
        
    with col2:
        st.metric("Taxa de Falsos Positivos", "3.2%", "-1.4% vs modelo anterior")
        
    with col3:
        st.metric("Economia Estimada", "R$ 230K", "Fraudes evitadas")
    
    # Tipos de anomalias detectadas
    st.subheader("Distribuição de Tipos de Anomalias")
    
    # Dados de distribuição de tipos
    anomaly_types = pd.DataFrame({
        'Tipo': ['Valor Anormal', 'Padrão Temporal', 'Comportamento do Cliente', 'Combinação de Produtos', 'Outros'],
        'Percentual': [45, 25, 15, 10, 5]
    })
    
    # Gráfico de pizza
    fig_types = px.pie(anomaly_types, values='Percentual', names='Tipo',
                     title="Tipos de Anomalias Detectadas",
                     color_discrete_sequence=px.colors.sequential.Viridis)
    
    fig_types.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=400
    )
    
    # Mostrar gráfico
    st.plotly_chart(fig_types, use_container_width=True)
    
    # Alertas e insights
    st.success("🔔 **Sistema de Alertas Ativos**\n\n" +
              "* **Alertas em Tempo Real**: 5 anomalias detectadas nas últimas 24 horas\n" +
              "* **Economia Mensal**: R$ 75.000 em fraudes potenciais evitadas\n" +
              "* **Tempo Médio de Resposta**: 2.3 minutos após a detecção")

# Função principal de ML integrada diretamente no app.py
def render_ml_page_inline():
    # Header principal do Aurum Professional apenas para ML
    st.markdown(f"""
    <div style="text-align: center; padding: 30px 0; background: linear-gradient(135deg, #18181b 0%, #2a2a2f 100%); border-radius: 20px; border: 2px solid #fbbf24; margin-bottom: 30px; box-shadow: 0 10px 30px rgba(251, 191, 36, 0.2);">
        <h1 style="background: linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 3rem; font-weight: 800; margin: 0;">⚡ AURUM PROFESSIONAL</h1>
        <p style="color: #fbbf24; font-size: 1.2rem; margin: 10px 0;">Advanced Business Intelligence Platform</p>
        <p style="color: #a0a0a0; margin: 0;">Bem-vindo, <strong style="color: #f59e0b;">{st.session_state['username']}</strong> | Última sessão: <span style="color: #fbbf24;">ativa</span></p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<h1 class="page-title">🤖 Machine Learning & Previsões</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color: #fbbf24; font-size: 1.1rem; margin-bottom: 2rem;">Powered by Aurum Professional AI Engine</p>', unsafe_allow_html=True)
    
    # Carregando dados
    with st.spinner('Carregando modelos de Machine Learning...'):
        data = load_olist_data()
        df = data['df_main']
        
        # Converter timestamps se necessário
        if 'order_purchase_timestamp' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['order_purchase_timestamp']):
            df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
    
    # Renderizar KPIs de ML
    render_ml_kpis(df)
    
    # Criar interface com abas para diferentes modelos
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📈 Previsão de Vendas",
        "🔄 Detecção de Churn",
        "💰 Customer LTV",
        "🛒 Recomendações",
        "😊 Análise Sentimento",
        "🎯 Detecção Anomalias"
    ])
    
    with tab1:
        render_sales_forecast(df)
    
    with tab2:
        render_churn_detection(df)
    
    with tab3:
        render_customer_ltv(df)
    
    with tab4:
        render_product_recommendations(df)
        
    with tab5:
        render_sentiment_analysis(df)
        
    with tab6:
        render_anomaly_detection(df)

# Estas funções são apenas marcadores no app.py para chamar as implementações reais
# A verdadeira implementação está nos arquivos separados em pages/

# A função render_customer_page() já está importada de pages.customer_analytics

# A função render_geo_page() já está importada de pages.geo_analysis

# A função render_finance_page() já está importada de pages.finance_analysis

# Executar aplicação
if __name__ == "__main__":
    if st.session_state['authentication_status']:
        main_dashboard()
    else:
        login()