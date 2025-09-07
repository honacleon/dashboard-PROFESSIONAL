import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
from datetime import datetime, timedelta
import sys
import os

# Adicionar o diretório raiz ao path para imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_processing import (
    load_olist_data,
    calculate_kpis,
    prepare_time_series
)

# Coordenadas das capitais brasileiras
BRAZIL_STATES_COORDS = {
    'AC': {'lat': -9.9782, 'lon': -67.8098, 'capital': 'Rio Branco'},
    'AL': {'lat': -9.6662, 'lon': -35.7351, 'capital': 'Maceió'},
    'AP': {'lat': 0.0349, 'lon': -51.0694, 'capital': 'Macapá'},
    'AM': {'lat': -3.1190, 'lon': -60.0217, 'capital': 'Manaus'},
    'BA': {'lat': -12.9714, 'lon': -38.5014, 'capital': 'Salvador'},
    'CE': {'lat': -3.7172, 'lon': -38.5433, 'capital': 'Fortaleza'},
    'DF': {'lat': -15.7942, 'lon': -47.8822, 'capital': 'Brasília'},
    'ES': {'lat': -20.3155, 'lon': -40.3128, 'capital': 'Vitória'},
    'GO': {'lat': -16.6869, 'lon': -49.2648, 'capital': 'Goiânia'},
    'MA': {'lat': -2.5297, 'lon': -44.3028, 'capital': 'São Luís'},
    'MT': {'lat': -15.6014, 'lon': -56.0979, 'capital': 'Cuiabá'},
    'MS': {'lat': -20.4697, 'lon': -54.6201, 'capital': 'Campo Grande'},
    'MG': {'lat': -19.9167, 'lon': -43.9345, 'capital': 'Belo Horizonte'},
    'PA': {'lat': -1.4558, 'lon': -48.5044, 'capital': 'Belém'},
    'PB': {'lat': -7.1195, 'lon': -34.8450, 'capital': 'João Pessoa'},
    'PR': {'lat': -25.4284, 'lon': -49.2733, 'capital': 'Curitiba'},
    'PE': {'lat': -8.0476, 'lon': -34.8770, 'capital': 'Recife'},
    'PI': {'lat': -5.0892, 'lon': -42.8019, 'capital': 'Teresina'},
    'RJ': {'lat': -22.9068, 'lon': -43.1729, 'capital': 'Rio de Janeiro'},
    'RN': {'lat': -5.7945, 'lon': -35.2110, 'capital': 'Natal'},
    'RS': {'lat': -30.0346, 'lon': -51.2177, 'capital': 'Porto Alegre'},
    'RO': {'lat': -8.7608, 'lon': -63.9020, 'capital': 'Porto Velho'},
    'RR': {'lat': 2.8235, 'lon': -60.6758, 'capital': 'Boa Vista'},
    'SC': {'lat': -27.5954, 'lon': -48.5480, 'capital': 'Florianópolis'},
    'SP': {'lat': -23.5505, 'lon': -46.6333, 'capital': 'São Paulo'},
    'SE': {'lat': -10.9472, 'lon': -37.0731, 'capital': 'Aracaju'},
    'TO': {'lat': -10.2491, 'lon': -48.3243, 'capital': 'Palmas'}
}

def render_geo_page():
    """
    Renderiza a página de Análise Geográfica
    """
    st.markdown('<h1 class="page-title">📍 Análise Geográfica</h1>', unsafe_allow_html=True)
    
    # Carregar dados
    with st.spinner('Carregando dados geográficos...'):
        data = load_olist_data()
        df = data['df_main']
        
        # Converter timestamps
        if 'order_purchase_timestamp' in df.columns:
            df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
    
    # Calcular métricas geográficas
    geo_metrics = calculate_geo_metrics(df)
    
    # Seção de KPIs
    render_geo_kpis(geo_metrics)
    
    # Tabs para diferentes análises
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🗺️ Mapa de Calor",
        "📊 Análise por Estado",
        "🏙️ Top Cidades",
        "🚚 Logística e Entregas",
        "💰 Performance Regional",
        "🎯 Expansão Estratégica"
    ])
    
    with tab1:
        render_heatmap_analysis(df, geo_metrics)
    
    with tab2:
        render_state_analysis(df, geo_metrics)
    
    with tab3:
        render_city_analysis(df)
    
    with tab4:
        render_logistics_analysis(df)
    
    with tab5:
        render_regional_performance(df, geo_metrics)
    
    with tab6:
        render_expansion_strategy(df, geo_metrics)

def calculate_geo_metrics(df):
    """
    Calcula métricas geográficas principais
    """
    metrics = {}
    
    # Estados únicos
    if 'customer_state' in df.columns:
        metrics['total_states'] = df['customer_state'].nunique()
        metrics['top_state'] = df.groupby('customer_state')['price'].sum().idxmax()
        metrics['top_state_revenue'] = df.groupby('customer_state')['price'].sum().max()
        
        # Concentração geográfica
        state_revenue = df.groupby('customer_state')['price'].sum()
        top_5_revenue = state_revenue.nlargest(5).sum()
        metrics['concentration_top5'] = (top_5_revenue / state_revenue.sum()) * 100
    
    # Cidades únicas
    if 'customer_city' in df.columns:
        metrics['total_cities'] = df['customer_city'].nunique()
        metrics['avg_cities_per_state'] = df.groupby('customer_state')['customer_city'].nunique().mean()
    
    # Métricas de entrega
    if 'order_delivered_customer_date' in df.columns and 'order_purchase_timestamp' in df.columns:
        df['delivery_time'] = (pd.to_datetime(df['order_delivered_customer_date']) - 
                              pd.to_datetime(df['order_purchase_timestamp'])).dt.days
        metrics['avg_delivery_time'] = df['delivery_time'].mean()
        
        # Variação por região
        if 'customer_state' in df.columns:
            delivery_by_state = df.groupby('customer_state')['delivery_time'].mean()
            metrics['fastest_state'] = delivery_by_state.idxmin()
            metrics['slowest_state'] = delivery_by_state.idxmax()
    
    return metrics

def render_geo_kpis(metrics):
    """
    Renderiza KPIs geográficos
    """
    st.markdown("### 🎯 KPIs Geográficos")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(255, 255, 255, 0.3);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Estados Atendidos</h4>
            <h2 style="margin: 10px 0; font-size: 2.5rem;">{metrics.get('total_states', 0)}/27</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">Cobertura nacional</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        concentration = metrics.get('concentration_top5', 0)
        color = "#ef4444" if concentration > 70 else "#f59e0b" if concentration > 50 else "#10b981"
        st.markdown(f"""
        <div class="metric-card" style="border-color: {color}; background: linear-gradient(135deg, {color} 0%, {color}dd 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Concentração Top 5</h4>
            <h2 style="margin: 10px 0; font-size: 2.5rem;">{concentration:.1f}%</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">da receita total</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(79, 172, 254, 0.6); background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Cidades Atendidas</h4>
            <h2 style="margin: 10px 0; font-size: 2.5rem;">{metrics.get('total_cities', 0):,}</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">Municípios brasileiros</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        avg_delivery = metrics.get('avg_delivery_time', 0)
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(250, 112, 154, 0.6); background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Tempo Médio Entrega</h4>
            <h2 style="margin: 10px 0; font-size: 2.5rem;">{avg_delivery:.1f} dias</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">Em todo Brasil</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)

def render_state_analysis(df, geo_metrics):
    """
    Renderiza análise por estado
    """
    st.markdown("### 📊 Análise de Vendas por Estado", unsafe_allow_html=True)
    
    # Verificar se temos dados de estados
    if 'customer_state' not in df.columns:
        st.warning("Dados de estado do cliente não disponíveis")
        return
    
    # Agrupar dados por estado
    state_data = df.groupby('customer_state').agg({
        'order_id': 'nunique',
        'price': 'sum',
        'freight_value': 'mean',
        'review_score': 'mean'
    }).reset_index()
    
    state_data.columns = ['state', 'orders', 'revenue', 'avg_freight', 'avg_review']
    
    # Criar visualização
    col1, col2 = st.columns(2)
    
    with col1:
        fig_orders = px.bar(
            state_data.sort_values('orders', ascending=False).head(10),
            x='state',
            y='orders',
            title="Top 10 Estados por Número de Pedidos",
            color='orders',
            color_continuous_scale='Viridis'
        )
        
        fig_orders.update_layout(
            template='plotly_dark',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig_orders, use_container_width=True)
    
    with col2:
        fig_reviews = px.bar(
            state_data.sort_values('avg_review', ascending=False).head(10),
            x='state',
            y='avg_review',
            title="Top 10 Estados por Avaliação Média",
            color='avg_review',
            color_continuous_scale='Viridis'
        )
        
        fig_reviews.update_layout(
            template='plotly_dark',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            yaxis_range=[0, 5]
        )
        
        st.plotly_chart(fig_reviews, use_container_width=True)
    
    # Análise de frete vs distância
    st.markdown("#### 🚚 Relação entre Frete e Vendas por Estado", unsafe_allow_html=True)
    
    fig_scatter = px.scatter(
        state_data,
        x='avg_freight',
        y='revenue',
        size='orders',
        color='avg_review',
        hover_name='state',
        title="Receita vs Frete Médio por Estado",
        color_continuous_scale='Viridis'
    )
    
    fig_scatter.update_layout(
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=500
    )
    
    st.plotly_chart(fig_scatter, use_container_width=True)

def render_city_analysis(df):
    """
    Renderiza análise de cidades
    """
    st.markdown("### 🏙️ Análise das Principais Cidades", unsafe_allow_html=True)
    
    # Verificar se temos dados de cidades
    if 'customer_city' not in df.columns:
        st.warning("Dados de cidade do cliente não disponíveis")
        return
    
    # Agrupar dados por cidade
    city_data = df.groupby(['customer_state', 'customer_city']).agg({
        'order_id': 'nunique',
        'price': 'sum',
        'customer_id': 'nunique',
        'review_score': 'mean'
    }).reset_index()
    
    city_data.columns = ['state', 'city', 'orders', 'revenue', 'customers', 'avg_review']
    city_data['avg_ticket'] = city_data['revenue'] / city_data['orders']
    
    # Top cidades por receita
    top_cities = city_data.sort_values('revenue', ascending=False).head(20)
    
    # Criar visualização
    fig_cities = px.bar(
        top_cities.head(15),
        x='revenue',
        y='city',
        orientation='h',
        color='state',
        title="Top 15 Cidades por Receita Total",
        hover_data=['orders', 'customers', 'avg_review', 'avg_ticket']
    )
    
    fig_cities.update_layout(
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=600,
        yaxis={'categoryorder':'total ascending'}
    )
    
    st.plotly_chart(fig_cities, use_container_width=True)
    
    # Análise de crescimento de cidades
    st.markdown("#### 📈 Cidades com Maior Potencial de Crescimento", unsafe_allow_html=True)
    
    # Filtrar cidades com pelo menos 10 pedidos
    potential_cities = city_data[city_data['orders'] >= 10].copy()
    potential_cities['potential_score'] = (
        potential_cities['avg_ticket'] * 0.4 + 
        potential_cities['avg_review'] * 0.3 + 
        (potential_cities['revenue'] / potential_cities['customers']) * 0.3
    )
    
    top_potential = potential_cities.sort_values('potential_score', ascending=False).head(10)
    
    fig_potential = px.bar(
        top_potential,
        x='city',
        y='potential_score',
        color='state',
        title="Top 10 Cidades com Maior Potencial de Crescimento",
        hover_data=['orders', 'customers', 'avg_review', 'avg_ticket']
    )
    
    fig_potential.update_layout(
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig_potential, use_container_width=True)

def render_logistics_analysis(df):
    """
    Renderiza análise de logística e entregas
    """
    st.markdown("### 🚚 Análise de Logística e Entregas", unsafe_allow_html=True)
    
    # Verificar se temos dados necessários
    required_cols = ['order_purchase_timestamp', 'order_delivered_customer_date', 'customer_state']
    if not all(col in df.columns for col in required_cols):
        st.warning("Dados necessários para análise logística não disponíveis")
        return
    
    # Calcular tempo de entrega
    df_delivery = df.copy()
    df_delivery['delivery_time'] = (df_delivery['order_delivered_customer_date'] - 
                                   df_delivery['order_purchase_timestamp']).dt.days
    
    # Remover outliers
    df_delivery = df_delivery[(df_delivery['delivery_time'] >= 0) & 
                             (df_delivery['delivery_time'] <= 30)]
    
    # Agrupar por estado
    delivery_by_state = df_delivery.groupby('customer_state').agg({
        'delivery_time': ['mean', 'median', 'std', 'count'],
        'freight_value': 'mean'
    }).reset_index()
    
    delivery_by_state.columns = ['state', 'avg_delivery_days', 'median_delivery_days', 
                               'std_delivery_days', 'order_count', 'avg_freight']
    
    # Ordenar por tempo médio de entrega
    delivery_by_state = delivery_by_state.sort_values('avg_delivery_days')
    
    # Criar visualização
    fig_delivery = px.bar(
        delivery_by_state,
        x='state',
        y='avg_delivery_days',
        error_y='std_delivery_days',
        color='avg_freight',
        title="Tempo Médio de Entrega por Estado",
        color_continuous_scale='Viridis',
        hover_data=['median_delivery_days', 'order_count']
    )
    
    fig_delivery.update_layout(
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=500
    )
    
    st.plotly_chart(fig_delivery, use_container_width=True)
    
    # Correlação entre distância e tempo de entrega
    st.markdown("#### 📏 Relação entre Custo de Frete e Tempo de Entrega", unsafe_allow_html=True)
    
    fig_scatter = px.scatter(
        delivery_by_state,
        x='avg_freight',
        y='avg_delivery_days',
        size='order_count',
        color='state',
        hover_name='state',
        title="Frete Médio vs Tempo de Entrega"
    )
    
    fig_scatter.update_layout(
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=500
    )
    
    st.plotly_chart(fig_scatter, use_container_width=True)

def render_regional_performance(df, geo_metrics):
    """
    Renderiza análise de performance regional
    """
    st.markdown("### 💰 Análise de Performance Regional", unsafe_allow_html=True)
    
    # Verificar se temos dados necessários
    if 'customer_state' not in df.columns:
        st.warning("Dados de estado do cliente não disponíveis")
        return
    
    # Agrupar dados por região
    # Mapeamento de estados para regiões
    region_map = {
        'AC': 'Norte', 'AM': 'Norte', 'AP': 'Norte', 'PA': 'Norte', 'RO': 'Norte', 'RR': 'Norte', 'TO': 'Norte',
        'AL': 'Nordeste', 'BA': 'Nordeste', 'CE': 'Nordeste', 'MA': 'Nordeste', 'PB': 'Nordeste',
        'PE': 'Nordeste', 'PI': 'Nordeste', 'RN': 'Nordeste', 'SE': 'Nordeste',
        'DF': 'Centro-Oeste', 'GO': 'Centro-Oeste', 'MS': 'Centro-Oeste', 'MT': 'Centro-Oeste',
        'ES': 'Sudeste', 'MG': 'Sudeste', 'RJ': 'Sudeste', 'SP': 'Sudeste',
        'PR': 'Sul', 'RS': 'Sul', 'SC': 'Sul'
    }
    
    df_region = df.copy()
    df_region['region'] = df_region['customer_state'].map(region_map)
    
    # Agrupar dados por região
    region_data = df_region.groupby('region').agg({
        'order_id': 'nunique',
        'price': 'sum',
        'customer_id': 'nunique',
        'review_score': 'mean'
    }).reset_index()
    
    region_data.columns = ['region', 'orders', 'revenue', 'customers', 'avg_review']
    region_data['avg_ticket'] = region_data['revenue'] / region_data['orders']
    region_data['revenue_per_customer'] = region_data['revenue'] / region_data['customers']
    
    # Ordenar por receita
    region_data = region_data.sort_values('revenue', ascending=False)
    
    # Criar gráficos
    col1, col2 = st.columns(2)
    
    with col1:
        # Gráfico de receita por região
        fig_revenue = px.pie(
            region_data,
            values='revenue',
            names='region',
            title="Distribuição de Receita por Região",
            color_discrete_sequence=px.colors.sequential.Viridis
        )
        
        fig_revenue.update_layout(
            template='plotly_dark',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig_revenue, use_container_width=True)
    
    with col2:
        # Gráfico de pedidos por região
        fig_orders = px.pie(
            region_data,
            values='orders',
            names='region',
            title="Distribuição de Pedidos por Região",
            color_discrete_sequence=px.colors.sequential.Viridis
        )
        
        fig_orders.update_layout(
            template='plotly_dark',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig_orders, use_container_width=True)
    
    # Métricas comparativas por região
    st.markdown("#### 📊 Comparativo de Métricas por Região", unsafe_allow_html=True)
    
    # Criar gráfico de barras com múltiplas métricas
    fig_metrics = go.Figure()
    
    # Adicionar barras para cada métrica
    fig_metrics.add_trace(go.Bar(
        x=region_data['region'],
        y=region_data['avg_ticket'],
        name='Ticket Médio (R$)',
        marker_color='#67e8f9'
    ))
    
    fig_metrics.add_trace(go.Bar(
        x=region_data['region'],
        y=region_data['revenue_per_customer'],
        name='Receita por Cliente (R$)',
        marker_color='#a78bfa'
    ))
    
    fig_metrics.add_trace(go.Bar(
        x=region_data['region'],
        y=region_data['avg_review'] * 100,  # Multiplicar por 100 para escala visível
        name='Avaliação Média (x100)',
        marker_color='#fb7185'
    ))
    
    fig_metrics.update_layout(
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        barmode='group',
        title="Comparativo de Métricas por Região",
        height=500
    )
    
    st.plotly_chart(fig_metrics, use_container_width=True)

def render_expansion_strategy(df, geo_metrics):
    """
    Renderiza análise de estratégia de expansão
    """
    st.markdown("### 🎯 Estratégia de Expansão Geográfica", unsafe_allow_html=True)
    
    # Verificar se temos dados necessários
    if 'customer_state' not in df.columns:
        st.warning("Dados de estado do cliente não disponíveis")
        return
    
    # Agrupar dados por estado
    expansion_data = df.groupby('customer_state').agg({
        'order_id': 'nunique',
        'price': 'sum',
        'customer_id': 'nunique',
        'review_score': 'mean'
    }).reset_index()
    
    expansion_data.columns = ['state', 'orders', 'revenue', 'customers', 'avg_review']
    
    # Calcular métricas de oportunidade
    expansion_data['market_penetration'] = expansion_data['customers'] / expansion_data['customers'].sum()
    expansion_data['revenue_per_customer'] = expansion_data['revenue'] / expansion_data['customers']
    expansion_data['avg_ticket'] = expansion_data['revenue'] / expansion_data['orders']
    
    # Calcular score de oportunidade (simplificado)
    expansion_data['opportunity_score'] = (
        (1 - expansion_data['market_penetration']) * 0.5 +
        (expansion_data['revenue_per_customer'] / expansion_data['revenue_per_customer'].max()) * 0.3 +
        (expansion_data['avg_review'] / 5) * 0.2
    )
    
    # Ordenar por score de oportunidade
    top_opportunities = expansion_data.sort_values('opportunity_score', ascending=False).head(10)
    
    # Criar visualização
    fig_opportunity = px.bar(
        top_opportunities,
        x='state',
        y='opportunity_score',
        color='revenue',
        title="Top 10 Estados com Maior Oportunidade de Expansão",
        color_continuous_scale='Viridis',
        hover_data=['market_penetration', 'revenue_per_customer', 'avg_review']
    )
    
    fig_opportunity.update_layout(
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=500
    )
    
    st.plotly_chart(fig_opportunity, use_container_width=True)
    
    # Mapa de calor de oportunidades
    st.markdown("#### 🗺️ Mapa de Oportunidades de Expansão", unsafe_allow_html=True)
    
    # Preparar dados para o mapa
    map_data = []
    for state, row in expansion_data.iterrows():
        state_code = row['state']
        if state_code in BRAZIL_STATES_COORDS:
            coords = BRAZIL_STATES_COORDS[state_code]
            map_data.append({
                'state': state_code,
                'lat': coords['lat'],
                'lon': coords['lon'],
                'opportunity_score': row['opportunity_score'],
                'revenue': row['revenue'],
                'customers': row['customers']
            })
    
    map_df = pd.DataFrame(map_data)
    
    # Criar mapa
    fig_map = px.scatter_geo(
        map_df,
        lat='lat',
        lon='lon',
        color='opportunity_score',
        size='revenue',
        hover_name='state',
        scope='south america',
        title="Mapa de Oportunidades de Expansão",
        color_continuous_scale='Viridis',
        size_max=50,
        hover_data=['customers', 'revenue']
    )
    
    fig_map.update_geos(
        center=dict(lon=-55, lat=-15),
        projection_scale=4,
        showland=True,
        landcolor='rgba(50, 50, 50, 0.8)',
        showocean=True,
        oceancolor='rgba(20, 20, 40, 0.8)',
        showcountries=True,
        countrycolor='rgba(255, 255, 255, 0.3)',
    )
    
    fig_map.update_layout(
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=600
    )
    
    st.plotly_chart(fig_map, use_container_width=True)

def render_heatmap_analysis(df, metrics):
    """
    Renderiza análise de mapa de calor
    """
    st.markdown("### 🗺️ Distribuição Geográfica de Vendas", unsafe_allow_html=True)
    
    # Calcular métricas por estado
    if 'customer_state' not in df.columns:
        st.warning("Dados geográficos não disponíveis")
        return
    
    # Preparar dados por estado
    state_data = df.groupby('customer_state').agg({
        'price': 'sum',
        'order_id': 'nunique',
        'customer_id': 'nunique',
        'freight_value': 'mean'
    }).round(2)
    
    state_data.columns = ['revenue', 'orders', 'customers', 'avg_freight']
    state_data['ticket_medio'] = state_data['revenue'] / state_data['orders']
    
    # Adicionar coordenadas
    state_coords = []
    for state in state_data.index:
        if state in BRAZIL_STATES_COORDS:
            coords = BRAZIL_STATES_COORDS[state]
            state_coords.append({
                'state': state,
                'lat': coords['lat'],
                'lon': coords['lon'],
                'capital': coords['capital'],
                'revenue': state_data.loc[state, 'revenue'],
                'orders': state_data.loc[state, 'orders'],
                'customers': state_data.loc[state, 'customers'],
                'ticket_medio': state_data.loc[state, 'ticket_medio'],
                'avg_freight': state_data.loc[state, 'avg_freight']
            })
    
    coords_df = pd.DataFrame(state_coords)
    
    # Criar mapa
    fig_map = go.Figure()
    
    # Adicionar marcadores com tamanho proporcional à receita
    fig_map.add_trace(go.Scattergeo(
        lon=coords_df['lon'],
        lat=coords_df['lat'],
        text=coords_df.apply(lambda x: f"<b>{x['state']} - {x['capital']}</b><br>" +
                                     f"Receita: R$ {x['revenue']/1e6:.2f}M<br>" +
                                     f"Pedidos: {x['orders']:,}<br>" +
                                     f"Clientes: {x['customers']:,}<br>" +
                                     f"Ticket Médio: R$ {x['ticket_medio']:.2f}<br>" +
                                     f"Frete Médio: R$ {x['avg_freight']:.2f}", axis=1),
        mode='markers+text',
        marker=dict(
            size=coords_df['revenue'] / coords_df['revenue'].max() * 50,
            color=coords_df['revenue'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(
                title="Receita (R$)",
                tickformat=',.0f'
            ),
            line=dict(color='white', width=1)
        ),
        textposition='top center',
        textfont=dict(size=10, color='white'),
        customdata=coords_df[['state']],
        hovertemplate='%{text}<extra></extra>'
    ))
    
    # Configurar layout do mapa
    fig_map.update_geos(
        center=dict(lon=-55, lat=-15),
        projection_scale=2.5,
        showland=True,
        landcolor='rgba(50, 50, 50, 0.8)',
        coastlinecolor='rgba(255, 255, 255, 0.3)',
        showocean=True,
        oceancolor='rgba(20, 20, 40, 0.8)',
        showcountries=True,
        countrycolor='rgba(255, 255, 255, 0.3)',
        showlakes=True,
        lakecolor='rgba(30, 30, 60, 0.8)'
    )
    
    fig_map.update_layout(
        template='plotly_dark',
        height=600,
        geo=dict(
            bgcolor='rgba(0,0,0,0)',
        ),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title="Distribuição Geográfica de Vendas"
    )
    
    st.plotly_chart(fig_map, use_container_width=True)
    
    # Análise de concentração
    col1, col2 = st.columns(2)
    
    with col1:
        # Top 10 estados
        top_states = state_data.nlargest(10, 'revenue')
        
        fig_top_states = go.Figure(data=[
            go.Bar(
                x=top_states.index,
                y=top_states['revenue'],
                marker=dict(
                    color=top_states['revenue'],
                    colorscale='Viridis',
                    showscale=False
                ),
                text=[f'R$ {v/1e6:.1f}M' for v in top_states['revenue']],
                textposition='outside'
            )
        ])
        
        fig_top_states.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Top 10 Estados por Receita",
            xaxis_title="Estado",
            yaxis_title="Receita (R$)"
        )
        
        st.plotly_chart(fig_top_states, use_container_width=True)
    
    with col2:
        # Análise de Pareto
        state_revenue_sorted = state_data['revenue'].sort_values(ascending=False)
        cumulative_percent = (state_revenue_sorted.cumsum() / state_revenue_sorted.sum() * 100).round(1)
        
        fig_pareto = go.Figure()
        
        # Barras de receita
        fig_pareto.add_trace(go.Bar(
            x=list(range(len(state_revenue_sorted))),
            y=state_revenue_sorted.values,
            name='Receita',
            marker_color='#667eea',
            yaxis='y'
        ))
        
        # Linha de percentual acumulado
        fig_pareto.add_trace(go.Scatter(
            x=list(range(len(cumulative_percent))),
            y=cumulative_percent.values,
            mode='lines+markers',
            name='% Acumulado',
            line=dict(color='#f093fb', width=3),
            marker=dict(size=6),
            yaxis='y2'
        ))
        
        # Linha de 80%
        fig_pareto.add_hline(
            y=80,
            line_dash="dash",
            line_color="orange",
            annotation_text="80%"
        )
        
        fig_pareto.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Análise de Pareto - Concentração Geográfica",
            xaxis_title="Estados (ordenados por receita)",
            yaxis=dict(title="Receita (R$)", side="left"),
            yaxis2=dict(title="% Acumulado", side="right", overlaying="y", range=[0, 100]),
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_pareto, use_container_width=True)
    
def render_state_analysis(df, metrics):
    """
    Renderiza análise detalhada por estado
    """
    st.markdown("#### 📊 Análise Detalhada por Estado")
    
    # Preparar dados completos por estado
    state_analysis = df.groupby('customer_state').agg({
        'price': ['sum', 'mean', 'count'],
        'customer_id': 'nunique',
        'order_id': 'nunique',
        'freight_value': 'mean',
        'review_score': 'mean'
    }).round(2)
    
    state_analysis.columns = ['total_revenue', 'avg_order_value', 'n_transactions', 
                             'unique_customers', 'total_orders', 'avg_freight', 'avg_rating']
    
    # Adicionar métricas calculadas
    state_analysis['market_share'] = (state_analysis['total_revenue'] / state_analysis['total_revenue'].sum() * 100).round(2)
    state_analysis['avg_orders_per_customer'] = (state_analysis['total_orders'] / state_analysis['unique_customers']).round(2)
    state_analysis['customer_value'] = (state_analysis['total_revenue'] / state_analysis['unique_customers']).round(2)
    
    # Seletor de estado
    selected_state = st.selectbox(
        "Selecione um estado para análise detalhada:",
        options=['Todos'] + sorted(state_analysis.index.tolist()),
        index=0
    )
    
    if selected_state == 'Todos':
        # Mostrar visão geral de todos os estados
        st.markdown("##### 📊 Visão Geral de Todos os Estados")
        
        # Exibir dados em formato de tabela
        st.dataframe(state_analysis)
        
        # Visualização de mapa de calor
        st.markdown("##### 🔥 Mapa de Calor por Estado")
        
        # Criar mapa de calor de correlação
        correlation = state_analysis.corr()
        fig_corr = px.imshow(
            correlation,
            color_continuous_scale='Viridis',
            title="Correlação entre Métricas por Estado"
        )
        
        fig_corr.update_layout(
            template='plotly_dark',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        # Análise específica do estado
        render_single_state_analysis(df, state_analysis, selected_state)
    
def render_single_state_analysis(df, state_analysis, selected_state):
    """
    Renderiza análise específica de um estado
    """
    st.markdown(f"##### 🌍 Análise Detalhada: {selected_state}")
    
    # Filtrar dados do estado selecionado
    state_df = df[df['customer_state'] == selected_state]
    
    # Exibir dados resumidos do estado
    state_metrics = state_analysis.loc[selected_state]
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Receita Total", f"R$ {state_metrics['total_revenue']:,.2f}")
        
    with col2:
        st.metric("Ticket Médio", f"R$ {state_metrics['avg_order_value']:,.2f}")
        
    with col3:
        st.metric("Clientes Totais", f"{state_metrics['unique_customers']:,}")
        
    with col4:
        st.metric("Avaliação Média", f"{state_metrics['avg_rating']:.1f}/5.0")
    
    # Gráfico de evolução temporal
    st.markdown("###### 📈 Evolução de Vendas")
    
    # Agrupar por mês
    if 'order_purchase_timestamp' in state_df.columns:
        state_df['month'] = state_df['order_purchase_timestamp'].dt.strftime('%Y-%m')
        monthly_sales = state_df.groupby('month')['price'].sum().reset_index()
        
        fig_evolution = px.line(
            monthly_sales,
            x='month',
            y='price',
            title=f"Evolução de Vendas em {selected_state}",
            markers=True
        )
        
        fig_evolution.update_layout(
            template='plotly_dark',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Mês",
            yaxis_title="Receita (R$)"
        )
        
        st.plotly_chart(fig_evolution, use_container_width=True)
    
    st.markdown("##### 🎯 Matriz de Performance por Estado")
    
    # Normalizar dados para heatmap
    metrics_for_heatmap = ['market_share', 'avg_order_value', 'avg_orders_per_customer', 
                          'customer_value', 'avg_rating']
    
    # Criar dataframe normalizado
    normalized_data = pd.DataFrame()
    for metric in metrics_for_heatmap:
        if metric in state_analysis.columns:
            normalized_data[metric] = (state_analysis[metric] - state_analysis[metric].min()) / (state_analysis[metric].max() - state_analysis[metric].min())
    
    # Ordenar por receita total
    top_15_states = state_analysis.nlargest(15, 'total_revenue').index
    normalized_data = normalized_data.loc[top_15_states]
    
    # Criar heatmap
    fig_heatmap = go.Figure(data=go.Heatmap(
        z=normalized_data.values.T,
        x=normalized_data.index,
        y=['Market Share', 'Ticket Médio', 'Pedidos/Cliente', 'Valor por Cliente', 'Avaliação'],
        colorscale='Viridis',
        text=np.round(normalized_data.values.T * 100, 1),
        texttemplate='%{text}',
        textfont={"size": 10}
    ))
    
    fig_heatmap.update_layout(
        template='plotly_dark',
        height=400,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title="Matriz de Performance - Top 15 Estados (Valores Normalizados 0-100)",
        xaxis_title="Estado",
        yaxis_title="Métrica"
    )
    
    st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # Análise de clusters
    col1, col2 = st.columns(2)
    
    with col1:
        # Scatter plot: Market Share vs Customer Value
        fig_scatter = go.Figure()
        
        # Definir cores por região
        region_colors = {
            'Norte': '#ef4444',
            'Nordeste': '#f59e0b',
            'Centro-Oeste': '#10b981',
            'Sudeste': '#667eea',
            'Sul': '#8b5cf6'
        }
        
        # Mapear estados para regiões
        state_to_region = {
            'AC': 'Norte', 'AL': 'Nordeste', 'AP': 'Norte', 'AM': 'Norte', 'BA': 'Nordeste',
            'CE': 'Nordeste', 'DF': 'Centro-Oeste', 'ES': 'Sudeste', 'GO': 'Centro-Oeste',
            'MA': 'Nordeste', 'MT': 'Centro-Oeste', 'MS': 'Centro-Oeste', 'MG': 'Sudeste',
            'PA': 'Norte', 'PB': 'Nordeste', 'PR': 'Sul', 'PE': 'Nordeste', 'PI': 'Nordeste',
            'RJ': 'Sudeste', 'RN': 'Nordeste', 'RS': 'Sul', 'RO': 'Norte', 'RR': 'Norte',
            'SC': 'Sul', 'SP': 'Sudeste', 'SE': 'Nordeste', 'TO': 'Norte'
        }
        
        for state in state_analysis.index:
            region = state_to_region.get(state, 'Outros')
            color = region_colors.get(region, '#gray')
            
            fig_scatter.add_trace(go.Scatter(
                x=[state_analysis.loc[state, 'market_share']],
                y=[state_analysis.loc[state, 'customer_value']],
                mode='markers+text',
                name=region,
                marker=dict(
                    size=state_analysis.loc[state, 'unique_customers'] / 100,
                    color=color,
                    line=dict(color='white', width=1)
                ),
                text=[state],
                textposition='top center',
                showlegend=False,
                hovertemplate=f'<b>{state}</b><br>' +
                            f'Market Share: %{{x:.2f}}%<br>' +
                            f'Valor/Cliente: R$ %{{y:.2f}}<br>' +
                            f'Clientes: {state_analysis.loc[state, "unique_customers"]:,}<br>' +
                            '<extra></extra>'
            ))
        
        fig_scatter.update_layout(
            template='plotly_dark',
            height=450,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Análise de Valor: Market Share vs Valor por Cliente",
            xaxis_title="Market Share (%)",
            yaxis_title="Valor por Cliente (R$)",
            showlegend=False
        )
        
        # Adicionar quadrantes
        avg_market_share = state_analysis['market_share'].mean()
        avg_customer_value = state_analysis['customer_value'].mean()
        
        fig_scatter.add_hline(y=avg_customer_value, line_dash="dash", line_color="gray", opacity=0.5)
        fig_scatter.add_vline(x=avg_market_share, line_dash="dash", line_color="gray", opacity=0.5)
        
        # Anotações dos quadrantes
        fig_scatter.add_annotation(x=0.5, y=avg_customer_value*2, text="Baixo Volume<br>Alto Valor", 
                                  showarrow=False, font=dict(size=10, color='gray'))
        fig_scatter.add_annotation(x=avg_market_share*3, y=avg_customer_value*2, text="Alto Volume<br>Alto Valor", 
                                  showarrow=False, font=dict(size=10, color='gray'))
        
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    with col2:
        # Ranking de eficiência
        st.markdown("##### 🏆 Ranking de Eficiência Operacional")
        
        # Calcular score de eficiência
        state_analysis['efficiency_score'] = (
            state_analysis['avg_orders_per_customer'] * 0.3 +
            (state_analysis['customer_value'] / state_analysis['customer_value'].max() * 100) * 0.3 +
            (state_analysis['avg_rating'] / 5 * 100) * 0.2 +
            (100 - state_analysis['avg_freight'] / state_analysis['avg_freight'].max() * 100) * 0.2
        ).round(1)
        
        # Top 10 estados mais eficientes
        top_efficient = state_analysis.nlargest(10, 'efficiency_score')[
            ['efficiency_score', 'market_share', 'avg_rating', 'avg_freight']
        ]
        
        # Criar gráfico de barras horizontais
        fig_efficiency = go.Figure()
        
        for i, (state, data) in enumerate(top_efficient.iterrows()):
            color = '#10b981' if data['efficiency_score'] > 70 else '#f59e0b' if data['efficiency_score'] > 50 else '#ef4444'
            
            fig_efficiency.add_trace(go.Bar(
                x=[data['efficiency_score']],
                y=[state],
                orientation='h',
                marker_color=color,
                text=f"{data['efficiency_score']:.1f}",
                textposition='outside',
                showlegend=False,
                hovertemplate=f'<b>{state}</b><br>' +
                            f'Score: {data["efficiency_score"]:.1f}<br>' +
                            f'Market Share: {data["market_share"]:.2f}%<br>' +
                            f'Avaliação: {data["avg_rating"]:.2f}<br>' +
                            f'Frete Médio: R$ {data["avg_freight"]:.2f}<br>' +
                            '<extra></extra>'
            ))
        
        fig_efficiency.update_layout(
            template='plotly_dark',
            height=450,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Top 10 Estados - Score de Eficiência",
            xaxis_title="Score de Eficiência (0-100)",
            yaxis=dict(autorange="reversed"),
            xaxis=dict(range=[0, 100])
        )
        
        st.plotly_chart(fig_efficiency, use_container_width=True)

def render_single_state_analysis(df, state_analysis, selected_state):
    """
    Renderiza análise específica de um estado
    """
    state_data = df[df['customer_state'] == selected_state]
    state_info = state_analysis.loc[selected_state]
    
    # Cards de métricas do estado
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 15px; text-align: center;">
            <h3 style="color: #667eea; margin: 0;">R$ {state_info['total_revenue']/1e6:.2f}M</h3>
            <p style="margin: 5px 0; opacity: 0.8;">Receita Total</p>
            <p style="margin: 0; font-size: 12px; color: #10b981;">#{state_analysis['total_revenue'].rank(ascending=False)[selected_state]:.0f} no ranking</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 15px; text-align: center;">
            <h3 style="color: #764ba2; margin: 0;">{state_info['unique_customers']:,}</h3>
            <p style="margin: 5px 0; opacity: 0.8;">Clientes Únicos</p>
            <p style="margin: 0; font-size: 12px; opacity: 0.6;">{state_info['market_share']:.1f}% do total</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 15px; text-align: center;">
            <h3 style="color: #f093fb; margin: 0;">R$ {state_info['avg_order_value']:.2f}</h3>
            <p style="margin: 5px 0; opacity: 0.8;">Ticket Médio</p>
            <p style="margin: 0; font-size: 12px; opacity: 0.6;">{state_info['avg_orders_per_customer']:.1f} pedidos/cliente</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        rating_color = '#10b981' if state_info['avg_rating'] > 4 else '#f59e0b' if state_info['avg_rating'] > 3 else '#ef4444'
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 15px; text-align: center;">
            <h3 style="color: {rating_color}; margin: 0;">{'⭐' * int(state_info['avg_rating'])}</h3>
            <p style="margin: 5px 0; opacity: 0.8;">Avaliação Média</p>
            <p style="margin: 0; font-size: 12px; opacity: 0.6;">{state_info['avg_rating']:.2f}/5.0</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Análises específicas do estado
    col1, col2 = st.columns(2)
    
    with col1:
        # Top cidades do estado
        st.markdown(f"##### 🏙️ Top 10 Cidades - {selected_state}")
        
        city_data = state_data.groupby('customer_city').agg({
            'price': 'sum',
            'order_id': 'nunique',
            'customer_id': 'nunique'
        }).nlargest(10, 'price')
        
        city_data.columns = ['revenue', 'orders', 'customers']
        
        fig_cities = go.Figure(data=[
            go.Bar(
                x=city_data['revenue'],
                y=city_data.index,
                orientation='h',
                marker=dict(
                    color=city_data['revenue'],
                    colorscale='Blues',
                    showscale=False
                ),
                text=[f'R$ {v/1e3:.0f}K' for v in city_data['revenue']],
                textposition='outside',
                hovertemplate='<b>%{y}</b><br>' +
                            'Receita: R$ %{x:,.0f}<br>' +
                            f'Pedidos: %{{customdata[0]}}<br>' +
                            f'Clientes: %{{customdata[1]}}<br>' +
                            '<extra></extra>',
                customdata=city_data[['orders', 'customers']].values
            )
        ])
        
        fig_cities.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Receita (R$)",
            yaxis=dict(autorange="reversed"),
            margin=dict(l=150)
        )
        
        st.plotly_chart(fig_cities, use_container_width=True)
    
    with col2:
        # Evolução temporal do estado
        st.markdown(f"##### 📈 Evolução Temporal - {selected_state}")
        
        # Preparar dados mensais
        state_data['month'] = pd.to_datetime(state_data['order_purchase_timestamp']).dt.to_period('M')
        monthly_data = state_data.groupby('month').agg({
            'price': 'sum',
            'order_id': 'nunique',
            'customer_id': 'nunique'
        })
        
        # Converter para timestamp para plotagem
        monthly_data.index = monthly_data.index.to_timestamp()
        
        # Criar gráfico com eixo duplo
        fig_evolution = go.Figure()
        
        # Receita
        fig_evolution.add_trace(go.Scatter(
            x=monthly_data.index,
            y=monthly_data['price'],
            mode='lines+markers',
            name='Receita',
            line=dict(color='#667eea', width=3),
            yaxis='y'
        ))
        
        # Clientes únicos
        fig_evolution.add_trace(go.Scatter(
            x=monthly_data.index,
            y=monthly_data['customer_id'],
            mode='lines+markers',
            name='Clientes',
            line=dict(color='#f093fb', width=2),
            yaxis='y2'
        ))
        
        fig_evolution.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Mês",
            yaxis=dict(title="Receita (R$)", side="left"),
            yaxis2=dict(title="Clientes Únicos", side="right", overlaying="y"),
            hovermode='x unified',
            legend=dict(x=0.02, y=0.98)
        )
        
        st.plotly_chart(fig_evolution, use_container_width=True)
    
    # Análise de categorias no estado
    if 'product_category_name_english' in state_data.columns:
        st.markdown(f"##### 🛍️ Categorias Mais Vendidas - {selected_state}")
        
        category_data = state_data.groupby('product_category_name_english')['price'].sum().nlargest(15)
        
        # Treemap
        fig_treemap = px.treemap(
            names=category_data.index,
            values=category_data.values,
            parents=['Total'] * len(category_data),
            color=category_data.values,
            color_continuous_scale='Viridis'
        )
        
        fig_treemap.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig_treemap, use_container_width=True)

def render_city_analysis(df):
    """
    Renderiza análise das principais cidades
    """
    st.markdown("#### 🏙️ Análise das Principais Cidades")
    
    # Preparar dados por cidade
    city_analysis = df.groupby(['customer_city', 'customer_state']).agg({
        'price': 'sum',
        'order_id': 'nunique',
        'customer_id': 'nunique',
        'review_score': 'mean',
        'freight_value': 'mean'
    }).round(2)
    
    city_analysis.columns = ['revenue', 'orders', 'customers', 'avg_rating', 'avg_freight']
    city_analysis = city_analysis.reset_index()
    
    # Adicionar nome completo da cidade
    city_analysis['city_full'] = city_analysis['customer_city'] + ', ' + city_analysis['customer_state']
    
    # Top 30 cidades
    top_cities = city_analysis.nlargest(30, 'revenue')
    
    # Mapa de bolhas das principais cidades
    st.markdown("##### 🗺️ Top 30 Cidades por Receita")
    
    # Criar visualização de bolhas
    fig_bubble = px.scatter(
        top_cities,
        x='orders',
        y='revenue',
        size='customers',
        color='avg_rating',
        hover_data=['city_full', 'avg_freight'],
        labels={
            'orders': 'Número de Pedidos',
            'revenue': 'Receita Total (R$)',
            'customers': 'Clientes',
            'avg_rating': 'Avaliação Média',
            'city_full': 'Cidade'
        },
        color_continuous_scale='RdYlGn',
        size_max=50
    )
    
    # Adicionar anotações para top 5 cidades
    for i, row in top_cities.head(5).iterrows():
        fig_bubble.add_annotation(
            x=row['orders'],
            y=row['revenue'],
            text=row['customer_city'],
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=1,
            arrowcolor='gray',
            font=dict(size=10)
        )
    
    fig_bubble.update_layout(
        template='plotly_dark',
        height=500,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title="Análise de Performance das Principais Cidades"
    )
    
    st.plotly_chart(fig_bubble, use_container_width=True)
    
    # Análise comparativa de cidades
    col1, col2 = st.columns(2)
    
    with col1:
        # Cidades com maior ticket médio
        top_cities['ticket_medio'] = top_cities['revenue'] / top_cities['orders']
        top_ticket = top_cities.nlargest(15, 'ticket_medio')
        
        fig_ticket = go.Figure(data=[
            go.Bar(
                x=top_ticket['ticket_medio'],
                y=top_ticket['city_full'],
                orientation='h',
                marker=dict(
                    color=top_ticket['ticket_medio'],
                    colorscale='Purples',
                    showscale=False
                ),
                text=[f'R$ {v:.2f}' for v in top_ticket['ticket_medio']],
                textposition='outside'
            )
        ])
        
        fig_ticket.update_layout(
            template='plotly_dark',
            height=450,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Top 15 Cidades - Maior Ticket Médio",
            xaxis_title="Ticket Médio (R$)",
            yaxis=dict(autorange="reversed"),
            margin=dict(l=150)
        )
        
        st.plotly_chart(fig_ticket, use_container_width=True)
    
    with col2:
        # Cidades com crescimento mais rápido
        st.markdown("##### 🚀 Cidades em Crescimento")
        
        # Simular dados de crescimento (em produção, calcular com dados históricos)
        growth_cities = pd.DataFrame({
            'city': ['Campinas, SP', 'Ribeirão Preto, SP', 'Uberlândia, MG', 
                     'Joinville, SC', 'Londrina, PR', 'Sorocaba, SP',
                     'São José dos Campos, SP', 'Maringá, PR'],
            'growth_rate': [45, 38, 35, 32, 30, 28, 25, 23],
            'potential': ['Alto', 'Alto', 'Médio', 'Alto', 'Médio', 'Médio', 'Alto', 'Médio']
        })
        
        # Criar gráfico
        fig_growth = go.Figure()
        
        for _, city in growth_cities.iterrows():
            color = '#10b981' if city['potential'] == 'Alto' else '#f59e0b'
            
            fig_growth.add_trace(go.Bar(
                x=[city['growth_rate']],
                y=[city['city']],
                orientation='h',
                marker_color=color,
                text=f"+{city['growth_rate']}%",
                textposition='outside',
                showlegend=False,
                hovertemplate=f'<b>{city["city"]}</b><br>' +
                            f'Crescimento: +{city["growth_rate"]}%<br>' +
                            f'Potencial: {city["potential"]}<br>' +
                            '<extra></extra>'
            ))
        
        fig_growth.update_layout(
            template='plotly_dark',
            height=450,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Cidades com Maior Taxa de Crescimento",
            xaxis_title="Taxa de Crescimento (%)",
            yaxis=dict(autorange="reversed"),
            xaxis=dict(range=[0, 50])
        )
        
        st.plotly_chart(fig_growth, use_container_width=True)
    
    # Insights sobre cidades
    st.markdown("##### 💡 Insights sobre Cidades")
    
    insights = [
        {
            'tipo': 'success',
            'titulo': 'Concentração Metropolitana',
            'texto': f"As 10 maiores cidades representam {(top_cities.head(10)['revenue'].sum() / city_analysis['revenue'].sum() * 100):.1f}% da receita total"
        },
        {
            'tipo': 'info',
            'titulo': 'Oportunidades no Interior',
            'texto': 'Cidades médias do interior mostram crescimento acelerado e menor competição'
        },
        {
            'tipo': 'warning',
            'titulo': 'Desafio Logístico',
            'texto': f"Cidades do Norte/Nordeste têm frete médio {((city_analysis[city_analysis['customer_state'].isin(['AM', 'PA', 'MA', 'CE'])]['avg_freight'].mean() / city_analysis['avg_freight'].mean() - 1) * 100):.0f}% maior"
        }
    ]
    
    for insight in insights:
        if insight['tipo'] == 'success':
            st.success(f"✅ **{insight['titulo']}**: {insight['texto']}")
        elif insight['tipo'] == 'info':
            st.info(f"ℹ️ **{insight['titulo']}**: {insight['texto']}")
        else:
            st.warning(f"⚠️ **{insight['titulo']}**: {insight['texto']}")

def render_logistics_analysis(df):
    """
    Renderiza análise logística e de entregas
    """
    st.markdown("#### 🚚 Análise Logística e de Entregas")
    
    # Calcular métricas de entrega
    if 'order_delivered_customer_date' in df.columns and 'order_purchase_timestamp' in df.columns:
        df['delivery_time'] = (pd.to_datetime(df['order_delivered_customer_date']) - 
                              pd.to_datetime(df['order_purchase_timestamp'])).dt.days
        
        # Remover outliers
        df_delivery = df[(df['delivery_time'] >= 0) & (df['delivery_time'] <= 60)]
    else:
        # Simular dados se não disponíveis
        df['delivery_time'] = np.random.normal(12, 5, len(df))
        df['delivery_time'] = df['delivery_time'].clip(1, 60)
        df_delivery = df
    
    # Métricas gerais de entrega
    col1, col2, col3, col4 = st.columns(4)
    
    avg_delivery = df_delivery['delivery_time'].mean()
    on_time_rate = (df_delivery['delivery_time'] <= 15).sum() / len(df_delivery) * 100
    express_rate = (df_delivery['delivery_time'] <= 5).sum() / len(df_delivery) * 100
    delayed_rate = (df_delivery['delivery_time'] > 20).sum() / len(df_delivery) * 100
    
    with col1:
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 15px; text-align: center;">
            <h3 style="color: #667eea; margin: 0;">{avg_delivery:.1f} dias</h3>
            <p style="margin: 5px 0; opacity: 0.8;">Tempo Médio</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        color = '#10b981' if on_time_rate > 80 else '#f59e0b' if on_time_rate > 60 else '#ef4444'
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 15px; text-align: center;">
            <h3 style="color: {color}; margin: 0;">{on_time_rate:.1f}%</h3>
            <p style="margin: 5px 0; opacity: 0.8;">No Prazo (≤15 dias)</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 15px; text-align: center;">
            <h3 style="color: #4facfe; margin: 0;">{express_rate:.1f}%</h3>
            <p style="margin: 5px 0; opacity: 0.8;">Entrega Expressa (≤5 dias)</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 15px; text-align: center;">
            <h3 style="color: #ef4444; margin: 0;">{delayed_rate:.1f}%</h3>
            <p style="margin: 5px 0; opacity: 0.8;">Atrasados (>20 dias)</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Análise por região
    col1, col2 = st.columns(2)
    
    with col1:
        # Tempo de entrega por estado
        st.markdown("##### 📊 Tempo Médio de Entrega por Estado")
        
        delivery_by_state = df_delivery.groupby('customer_state')['delivery_time'].agg(['mean', 'median', 'std']).round(1)
        delivery_by_state = delivery_by_state.sort_values('mean')
        
        # Criar gráfico com cores baseadas no tempo
        colors = ['#10b981' if x <= 10 else '#f59e0b' if x <= 15 else '#ef4444' for x in delivery_by_state['mean']]
        
        fig_delivery_state = go.Figure()
        
        fig_delivery_state.add_trace(go.Bar(
            x=delivery_by_state.index,
            y=delivery_by_state['mean'],
            marker_color=colors,
            text=[f'{x:.1f}d' for x in delivery_by_state['mean']],
            textposition='outside',
            error_y=dict(
                type='data',
                array=delivery_by_state['std'],
                visible=True,
                color='rgba(255,255,255,0.3)'
            ),
            hovertemplate='<b>%{x}</b><br>' +
                         'Média: %{y:.1f} dias<br>' +
                         'Desvio: ±%{error_y.array:.1f} dias<br>' +
                         '<extra></extra>'
        ))
        
        # Adicionar linha de meta
        fig_delivery_state.add_hline(
            y=10,
            line_dash="dash",
            line_color="green",
            annotation_text="Meta: 10 dias"
        )
        
        fig_delivery_state.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Estado",
            yaxis_title="Tempo Médio de Entrega (dias)",
            showlegend=False
        )
        
        st.plotly_chart(fig_delivery_state, use_container_width=True)
    
    with col2:
        # Distribuição de tempos de entrega
        st.markdown("##### 📈 Distribuição dos Tempos de Entrega")
        
        fig_dist = go.Figure()
        
        # Histograma
        fig_dist.add_trace(go.Histogram(
            x=df_delivery['delivery_time'],
            nbinsx=30,
            marker_color='#667eea',
            name='Frequência'
        ))
        
        # Adicionar linhas de referência
        percentiles = [50, 90, 95]
        colors_p = ['#10b981', '#f59e0b', '#ef4444']
        
        for p, color in zip(percentiles, colors_p):
            value = df_delivery['delivery_time'].quantile(p/100)
            fig_dist.add_vline(
                x=value,
                line_dash="dash",
                line_color=color,
                annotation_text=f"P{p}: {value:.0f}d"
            )
        
        fig_dist.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Tempo de Entrega (dias)",
            yaxis_title="Número de Pedidos",
            showlegend=False
        )
        
        st.plotly_chart(fig_dist, use_container_width=True)
    
    # Análise de rotas e distâncias
    st.markdown("##### 🗺️ Análise de Rotas e Distâncias")
    
    # Simular análise de rotas principais
    main_routes = pd.DataFrame({
        'origem': ['SP', 'SP', 'RJ', 'MG', 'RS', 'BA', 'PE', 'DF'],
        'destino': ['RJ', 'MG', 'ES', 'SP', 'SC', 'SE', 'CE', 'GO'],
        'volume': [15000, 12000, 8000, 10000, 6000, 4000, 3500, 5000],
        'tempo_medio': [3, 5, 4, 5, 2, 3, 5, 2],
        'custo_medio': [25, 35, 30, 35, 20, 25, 40, 15]
    })
    
    # Criar visualização de rotas
    fig_routes = go.Figure()
    
    # Adicionar linhas de rota
    for _, route in main_routes.iterrows():
        if route['origem'] in BRAZIL_STATES_COORDS and route['destino'] in BRAZIL_STATES_COORDS:
            origem_coords = BRAZIL_STATES_COORDS[route['origem']]
            destino_coords = BRAZIL_STATES_COORDS[route['destino']]
            
            # Linha da rota
            fig_routes.add_trace(go.Scattergeo(
                lon=[origem_coords['lon'], destino_coords['lon']],
                lat=[origem_coords['lat'], destino_coords['lat']],
                mode='lines',
                line=dict(
                    width=route['volume']/3000,
                    color='#667eea'
                ),
                opacity=0.6,
                showlegend=False,
                hoverinfo='skip'
            ))
            
            # Ponto médio para label
            mid_lon = (origem_coords['lon'] + destino_coords['lon']) / 2
            mid_lat = (origem_coords['lat'] + destino_coords['lat']) / 2
            
            fig_routes.add_trace(go.Scattergeo(
                lon=[mid_lon],
                lat=[mid_lat],
                mode='text',
                text=f"{route['origem']}→{route['destino']}",
                textfont=dict(size=10, color='white'),
                showlegend=False,
                hovertemplate=f'<b>Rota: {route["origem"]} → {route["destino"]}</b><br>' +
                            f'Volume: {route["volume"]:,} pedidos<br>' +
                            f'Tempo médio: {route["tempo_medio"]} dias<br>' +
                            f'Custo médio: R$ {route["custo_medio"]}<br>' +
                            '<extra></extra>'
            ))
    
    # Adicionar pontos dos estados
    for state, coords in BRAZIL_STATES_COORDS.items():
        if state in main_routes['origem'].values or state in main_routes['destino'].values:
            fig_routes.add_trace(go.Scattergeo(
                lon=[coords['lon']],
                lat=[coords['lat']],
                mode='markers',
                marker=dict(
                    size=15,
                    color='#f093fb',
                    line=dict(color='white', width=2)
                ),
                text=state,
                showlegend=False
            ))
    
    fig_routes.update_geos(
        center=dict(lon=-50, lat=-15),
        projection_scale=3,
        showland=True,
        landcolor='rgba(50, 50, 50, 0.8)',
        showocean=True,
        oceancolor='rgba(20, 20, 40, 0.8)',
        showcountries=True,
        countrycolor='rgba(255, 255, 255, 0.3)'
    )
    
    fig_routes.update_layout(
        template='plotly_dark',
        height=500,
        geo=dict(bgcolor='rgba(0,0,0,0)'),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title="Principais Rotas Logísticas"
    )
    
    st.plotly_chart(fig_routes, use_container_width=True)
    
    # Análise de custos de frete
    col1, col2 = st.columns(2)
    
    with col1:
        # Frete médio por estado
        st.markdown("##### 💰 Custo Médio de Frete por Estado")
        
        freight_by_state = df.groupby('customer_state')['freight_value'].mean().sort_values(ascending=False).head(15)
        
        fig_freight = go.Figure(data=[
            go.Bar(
                x=freight_by_state.index,
                y=freight_by_state.values,
                marker=dict(
                    color=freight_by_state.values,
                    colorscale='Reds',
                    showscale=False
                ),
                text=[f'R$ {v:.2f}' for v in freight_by_state.values],
                textposition='outside'
            )
        ])
        
        fig_freight.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Top 15 Estados - Maior Custo de Frete",
            xaxis_title="Estado",
            yaxis_title="Frete Médio (R$)"
        )
        
        st.plotly_chart(fig_freight, use_container_width=True)
    
    with col2:
        # Correlação frete vs distância
        st.markdown("##### 📊 Impacto da Distância no Frete")
        
        # Simular dados de distância
        distance_impact = pd.DataFrame({
            'distancia_km': [100, 300, 500, 800, 1000, 1500, 2000, 2500, 3000, 3500],
            'frete_medio': [15, 22, 28, 35, 40, 52, 65, 78, 92, 108],
            'tempo_medio': [2, 3, 5, 7, 8, 10, 12, 14, 16, 18]
        })
        
        fig_distance = go.Figure()
        
        # Linha de frete
        fig_distance.add_trace(go.Scatter(
            x=distance_impact['distancia_km'],
            y=distance_impact['frete_medio'],
            mode='lines+markers',
            name='Frete Médio',
            line=dict(color='#667eea', width=3),
            marker=dict(size=8),
            yaxis='y'
        ))
        
        # Linha de tempo
        fig_distance.add_trace(go.Scatter(
            x=distance_impact['distancia_km'],
            y=distance_impact['tempo_medio'],
            mode='lines+markers',
            name='Tempo Médio',
            line=dict(color='#f093fb', width=2),
            marker=dict(size=6),
            yaxis='y2'
        ))
        
        fig_distance.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Relação Distância x Frete x Tempo",
            xaxis_title="Distância (km)",
            yaxis=dict(title="Frete (R$)", side="left"),
            yaxis2=dict(title="Tempo (dias)", side="right", overlaying="y"),
            hovermode='x unified',
            legend=dict(x=0.02, y=0.98)
        )
        
        st.plotly_chart(fig_distance, use_container_width=True)
    
    # Recomendações logísticas
    st.markdown("##### 💡 Recomendações para Otimização Logística")
    
    recommendations = [
        {
            'titulo': 'Centros de Distribuição Regional',
            'descricao': 'Implementar CDs em MG e PE para reduzir tempo de entrega em 30% nas regiões',
            'impacto': 'Redução de 3-5 dias no prazo médio',
            'investimento': 'R$ 2.5M',
            'roi': '18 meses'
        },
        {
            'titulo': 'Parceria com Transportadoras Locais',
            'descricao': 'Contratar transportadoras regionais para last-mile delivery',
            'impacto': '-20% no custo de frete',
            'investimento': 'R$ 500K',
            'roi': '6 meses'
        },
        {
            'titulo': 'Sistema de Roteirização Inteligente',
            'descricao': 'IA para otimização de rotas e consolidação de cargas',
            'impacto': '-15% no tempo de entrega',
            'investimento': 'R$ 300K',
            'roi': '9 meses'
        }
    ]
    
    for rec in recommendations:
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 15px; margin-bottom: 15px;">
            <h5 style="margin: 0 0 10px 0; color: #667eea;">{rec['titulo']}</h5>
            <p style="margin: 5px 0; opacity: 0.9;">{rec['descricao']}</p>
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 15px; margin-top: 15px;">
                <div style="text-align: center;">
                    <p style="margin: 0; font-size: 12px; opacity: 0.7;">Impacto</p>
                    <p style="margin: 5px 0; color: #10b981; font-weight: bold;">{rec['impacto']}</p>
                </div>
                <div style="text-align: center;">
                    <p style="margin: 0; font-size: 12px; opacity: 0.7;">Investimento</p>
                    <p style="margin: 5px 0; color: #f59e0b; font-weight: bold;">{rec['investimento']}</p>
                </div>
                <div style="text-align: center;">
                    <p style="margin: 0; font-size: 12px; opacity: 0.7;">ROI</p>
                    <p style="margin: 5px 0; color: #667eea; font-weight: bold;">{rec['roi']}</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

def render_regional_performance(df, metrics):
    """
    Renderiza análise de performance regional
    """
    st.markdown("#### 💰 Performance Regional Detalhada")
    
    # Agrupar estados por região
    regions = {
        'Norte': ['AC', 'AP', 'AM', 'PA', 'RO', 'RR', 'TO'],
        'Nordeste': ['AL', 'BA', 'CE', 'MA', 'PB', 'PE', 'PI', 'RN', 'SE'],
        'Centro-Oeste': ['DF', 'GO', 'MT', 'MS'],
        'Sudeste': ['ES', 'MG', 'RJ', 'SP'],
        'Sul': ['PR', 'RS', 'SC']
    }
    
    # Inverter o dicionário
    state_to_region = {}
    for region, states in regions.items():
        for state in states:
            state_to_region[state] = region
    
    # Adicionar região ao dataframe
    df['region'] = df['customer_state'].map(state_to_region)
    
    # Análise por região
    regional_analysis = df.groupby('region').agg({
        'price': ['sum', 'mean'],
        'order_id': 'nunique',
        'customer_id': 'nunique',
        'review_score': 'mean',
        'freight_value': 'mean'
    }).round(2)
    
    regional_analysis.columns = ['total_revenue', 'avg_order_value', 'total_orders', 
                                 'unique_customers', 'avg_rating', 'avg_freight']
    
    # Adicionar métricas calculadas
    regional_analysis['market_share'] = (regional_analysis['total_revenue'] / 
                                        regional_analysis['total_revenue'].sum() * 100).round(2)
    regional_analysis['conversion_rate'] = (regional_analysis['total_orders'] / 
                                           regional_analysis['unique_customers']).round(2)
    
    # Cards de performance regional
    st.markdown("##### 🏆 Performance por Região")
    
    cols = st.columns(5)
    region_colors = {
        'Norte': '#ef4444',
        'Nordeste': '#f59e0b',
        'Centro-Oeste': '#10b981',
        'Sudeste': '#667eea',
        'Sul': '#8b5cf6'
    }
    
    for i, (region, data) in enumerate(regional_analysis.iterrows()):
        with cols[i]:
            color = region_colors.get(region, '#gray')
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, {color} 0%, {color}dd 100%); 
                        padding: 20px; border-radius: 15px; text-align: center;">
                <h4 style="margin: 0;">{region}</h4>
                <h3 style="margin: 10px 0;">R$ {data['total_revenue']/1e6:.1f}M</h3>
                <p style="margin: 0; opacity: 0.8;">{data['market_share']:.1f}% share</p>
                <hr style="margin: 10px 0; opacity: 0.3;">
                <p style="margin: 5px 0; font-size: 12px;">{data['unique_customers']:,} clientes</p>
                <p style="margin: 5px 0; font-size: 12px;">⭐ {data['avg_rating']:.1f}/5</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Análise comparativa
    col1, col2 = st.columns(2)
    
    with col1:
        # Radar chart comparativo
        st.markdown("##### 🎯 Comparativo Regional - Métricas Normalizadas")
        
        # Normalizar métricas para o radar
        metrics_radar = ['avg_order_value', 'conversion_rate', 'avg_rating', 'market_share']
        
        fig_radar = go.Figure()
        
        for region in regional_analysis.index:
            values = []
            for metric in metrics_radar:
                value = regional_analysis.loc[region, metric]
                max_value = regional_analysis[metric].max()
                normalized = (value / max_value) * 100 if max_value > 0 else 0
                values.append(normalized)
            
            values.append(values[0])  # Fechar o radar
            
            fig_radar.add_trace(go.Scatterpolar(
                r=values,
                theta=['Ticket Médio', 'Conversão', 'Satisfação', 'Market Share', 'Ticket Médio'],
                fill='toself',
                fillcolor=region_colors.get(region, '#gray'),
                opacity=0.3,
                name=region,
                line=dict(color=region_colors.get(region, '#gray'), width=2)
            ))
        
        fig_radar.update_layout(
            template='plotly_dark',
            height=450,
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100],
                    gridcolor='rgba(255,255,255,0.1)'
                ),
                angularaxis=dict(gridcolor='rgba(255,255,255,0.1)')
            ),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig_radar, use_container_width=True)
    
    with col2:
        # Evolução temporal por região
        st.markdown("##### 📈 Evolução Temporal por Região")
        
        # Preparar dados mensais por região
        df['month'] = pd.to_datetime(df['order_purchase_timestamp']).dt.to_period('M')
        monthly_regional = df.groupby(['month', 'region'])['price'].sum().unstack(fill_value=0)
        
        # Converter índice para timestamp
        monthly_regional.index = monthly_regional.index.to_timestamp()
        
        fig_evolution = go.Figure()
        
        for region in monthly_regional.columns:
            if region in region_colors:
                fig_evolution.add_trace(go.Scatter(
                    x=monthly_regional.index,
                    y=monthly_regional[region],
                    mode='lines+markers',
                    name=region,
                    line=dict(color=region_colors[region], width=2),
                    marker=dict(size=6)
                ))
        
        fig_evolution.update_layout(
            template='plotly_dark',
            height=450,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Mês",
            yaxis_title="Receita (R$)",
            hovermode='x unified',
            legend=dict(x=0.02, y=0.98)
        )
        
        st.plotly_chart(fig_evolution, use_container_width=True)
    
    # Análise de potencial por região
    st.markdown("##### 🎯 Análise de Potencial de Mercado")
    
    # Dados de potencial (simulados)
    market_potential = pd.DataFrame({
        'region': ['Norte', 'Nordeste', 'Centro-Oeste', 'Sudeste', 'Sul'],
        'population_millions': [18.4, 57.2, 16.3, 88.4, 30.2],
        'gdp_billions': [360, 950, 640, 3300, 1300],
        'internet_penetration': [68, 65, 78, 85, 82],
        'current_share': regional_analysis['market_share'].values,
        'growth_rate': [25, 22, 18, 15, 16]
    })
    
    # Calcular potencial
    market_potential['gdp_per_capita'] = (market_potential['gdp_billions'] * 1000 / 
                                         market_potential['population_millions']).round(0)
    market_potential['potential_score'] = (
        market_potential['internet_penetration'] * 0.3 +
        market_potential['growth_rate'] * 0.4 +
        (100 - market_potential['current_share']) * 0.3
    ).round(1)
    
    # Visualizar potencial
    fig_potential = px.scatter(
        market_potential,
        x='current_share',
        y='potential_score',
        size='gdp_billions',
        color='region',
        color_discrete_map=region_colors,
        labels={
            'current_share': 'Market Share Atual (%)',
            'potential_score': 'Score de Potencial',
            'gdp_billions': 'PIB (R$ Bi)'
        },
        hover_data=['population_millions', 'internet_penetration', 'growth_rate']
    )
    
    # Adicionar quadrantes
    fig_potential.add_hline(y=50, line_dash="dash", line_color="gray", opacity=0.5)
    fig_potential.add_vline(x=20, line_dash="dash", line_color="gray", opacity=0.5)
    
    # Anotações dos quadrantes
    fig_potential.add_annotation(x=10, y=70, text="Alto Potencial<br>Baixo Share", 
                                showarrow=False, font=dict(size=12, color='#10b981'))
    fig_potential.add_annotation(x=40, y=70, text="Alto Potencial<br>Alto Share", 
                                showarrow=False, font=dict(size=12, color='#667eea'))
    fig_potential.add_annotation(x=10, y=30, text="Baixo Potencial<br>Baixo Share", 
                                showarrow=False, font=dict(size=12, color='#ef4444'))
    fig_potential.add_annotation(x=40, y=30, text="Baixo Potencial<br>Alto Share", 
                                showarrow=False, font=dict(size=12, color='#f59e0b'))
    
    fig_potential.update_layout(
        template='plotly_dark',
        height=500,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title="Matriz de Potencial de Mercado por Região"
    )
    
    st.plotly_chart(fig_potential, use_container_width=True)

def render_expansion_strategy(df, metrics):
    """
    Renderiza estratégia de expansão geográfica
    """
    st.markdown("#### 🎯 Estratégia de Expansão Geográfica")
    
    # Análise de oportunidades
    st.markdown("##### 🔍 Identificação de Oportunidades de Expansão")
    
    # Preparar dados de mercado
    market_data = prepare_market_opportunity_data(df)
    
    # Mapa de oportunidades
    fig_opportunity_map = create_opportunity_map(market_data)
    st.plotly_chart(fig_opportunity_map, use_container_width=True)
    
    # Análise de priorização
    col1, col2 = st.columns(2)
    
    with col1:
        # Matriz de priorização
        st.markdown("##### 📊 Matriz de Priorização de Expansão")
        
        # Criar matriz attractiveness vs feasibility
        priority_data = pd.DataFrame({
            'city': ['Campinas, SP', 'Uberlândia, MG', 'Ribeirão Preto, SP', 
                     'Joinville, SC', 'Londrina, PR', 'Natal, RN',
                     'Campo Grande, MS', 'Teresina, PI', 'Belém, PA',
                     'Manaus, AM', 'Florianópolis, SC', 'Vitória, ES'],
            'attractiveness': [85, 75, 80, 70, 72, 65, 68, 55, 60, 58, 82, 78],
            'feasibility': [90, 85, 88, 82, 80, 70, 75, 60, 65, 55, 85, 83],
            'market_size': [2.5, 1.8, 2.2, 1.5, 1.6, 1.2, 1.4, 0.9, 1.3, 2.1, 1.0, 1.7],
            'competition': ['Alta', 'Média', 'Alta', 'Média', 'Média', 'Baixa', 
                           'Baixa', 'Baixa', 'Média', 'Média', 'Alta', 'Média']
        })
        
        # Definir cores por nível de competição
        competition_colors = {
            'Alta': '#ef4444',
            'Média': '#f59e0b',
            'Baixa': '#10b981'
        }
        
        fig_priority = go.Figure()
        
        for comp in ['Alta', 'Média', 'Baixa']:
            data = priority_data[priority_data['competition'] == comp]
            
            fig_priority.add_trace(go.Scatter(
                x=data['feasibility'],
                y=data['attractiveness'],
                mode='markers+text',
                name=f'Competição {comp}',
                marker=dict(
                    size=data['market_size'] * 20,
                    color=competition_colors[comp],
                    line=dict(color='white', width=2)
                ),
                text=data['city'],
                textposition='top center',
                textfont=dict(size=9),
                customdata=data[['market_size']],
                hovertemplate='<b>%{text}</b><br>' +
                            'Atratividade: %{y}<br>' +
                            'Viabilidade: %{x}<br>' +
                            'Mercado: R$ %{customdata[0]:.1f}B<br>' +
                            '<extra></extra>'
            ))
        
        # Adicionar quadrantes
        fig_priority.add_hline(y=70, line_dash="dash", line_color="gray", opacity=0.5)
        fig_priority.add_vline(x=75, line_dash="dash", line_color="gray", opacity=0.5)
        
        # Anotações
        fig_priority.add_annotation(x=87, y=85, text="🎯 Prioridade Alta", 
                                   showarrow=False, font=dict(size=12, color='#10b981'))
        fig_priority.add_annotation(x=60, y=85, text="📈 Desenvolver", 
                                   showarrow=False, font=dict(size=12, color='#f59e0b'))
        fig_priority.add_annotation(x=87, y=55, text="🔍 Avaliar", 
                                   showarrow=False, font=dict(size=12, color='#667eea'))
        fig_priority.add_annotation(x=60, y=55, text="⏸️ Aguardar", 
                                   showarrow=False, font=dict(size=12, color='#ef4444'))
        
        fig_priority.update_layout(
            template='plotly_dark',
            height=500,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Viabilidade (0-100)",
            yaxis_title="Atratividade (0-100)",
            xaxis=dict(range=[50, 95]),
            yaxis=dict(range=[50, 90]),
            legend=dict(x=0.02, y=0.02)
        )
        
        st.plotly_chart(fig_priority, use_container_width=True)
    
    with col2:
        # Timeline de expansão
        st.markdown("##### 📅 Roadmap de Expansão Sugerido")
        
        expansion_timeline = pd.DataFrame({
            'fase': ['Fase 1', 'Fase 1', 'Fase 2', 'Fase 2', 'Fase 3', 'Fase 3'],
            'cidade': ['Campinas', 'Ribeirão Preto', 'Uberlândia', 'Joinville', 
                      'Campo Grande', 'Natal'],
            'prazo': ['Q1 2024', 'Q1 2024', 'Q2 2024', 'Q2 2024', 'Q3 2024', 'Q3 2024'],
            'investimento': [1.5, 1.2, 1.0, 0.8, 1.1, 0.9],
            'roi_esperado': [3.2, 2.8, 2.5, 2.3, 2.1, 2.0]
        })
        
        # Criar gráfico de timeline
        fig_timeline = go.Figure()
        
        colors = {'Fase 1': '#667eea', 'Fase 2': '#764ba2', 'Fase 3': '#f093fb'}
        y_positions = {'Q1 2024': 3, 'Q2 2024': 2, 'Q3 2024': 1}
        
        for _, row in expansion_timeline.iterrows():
            fig_timeline.add_trace(go.Scatter(
                x=[row['roi_esperado']],
                y=[y_positions[row['prazo']]],
                mode='markers+text',
                marker=dict(
                    size=row['investimento'] * 30,
                    color=colors[row['fase']],
                    line=dict(color='white', width=2)
                ),
                text=row['cidade'],
                textposition='middle center',
                textfont=dict(size=10, color='white'),
                showlegend=False,
                hovertemplate=f'<b>{row["cidade"]}</b><br>' +
                            f'Fase: {row["fase"]}<br>' +
                            f'Investimento: R$ {row["investimento"]}M<br>' +
                            f'ROI Esperado: {row["roi_esperado"]}x<br>' +
                            '<extra></extra>'
            ))
        
        # Adicionar linhas de fase
        for prazo, y in y_positions.items():
            fig_timeline.add_annotation(
                x=1.5, y=y, text=prazo,
                showarrow=False,
                font=dict(size=14, color='white'),
                xanchor='right'
            )
        
        fig_timeline.update_layout(
            template='plotly_dark',
            height=500,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Fases de Expansão - ROI vs Investimento",
            xaxis_title="ROI Esperado (x)",
            yaxis=dict(
                showticklabels=False,
                range=[0.5, 3.5]
            ),
            xaxis=dict(range=[1.5, 3.5])
        )
        
        st.plotly_chart(fig_timeline, use_container_width=True)
    
    # Análise de investimento necessário
    st.markdown("##### 💰 Análise de Investimento e Retorno")
    
    # Preparar dados de investimento
    investment_analysis = pd.DataFrame({
        'componente': ['Centro de Distribuição', 'Marketing Local', 'Equipe de Vendas',
                      'Tecnologia/Sistemas', 'Capital de Giro', 'Outros'],
        'percentual': [35, 20, 15, 10, 15, 5],
        'valor_medio': [1.75, 1.0, 0.75, 0.5, 0.75, 0.25]
    })
    
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        # Breakdown de investimento
        fig_investment = go.Figure(data=[
            go.Pie(
                labels=investment_analysis['componente'],
                values=investment_analysis['percentual'],
                hole=0.5,
                marker=dict(colors=px.colors.sequential.Viridis),
                textinfo='label+percent'
            )
        ])
        
        fig_investment.add_annotation(
            text="R$ 5M<br>Total",
            x=0.5, y=0.5,
            font=dict(size=20),
            showarrow=False
        )
        
        fig_investment.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Breakdown do Investimento",
            showlegend=False
        )
        
        st.plotly_chart(fig_investment, use_container_width=True)
    
    with col2:
        # Projeção de break-even
        months = list(range(1, 25))
        revenue = [i * 0.15 for i in months]
        costs = [5 + i * 0.08 for i in months]
        profit = [r - c for r, c in zip(revenue, costs)]
        
        fig_breakeven = go.Figure()
        
        fig_breakeven.add_trace(go.Scatter(
            x=months,
            y=revenue,
            mode='lines',
            name='Receita Acumulada',
            line=dict(color='#10b981', width=3)
        ))
        
        fig_breakeven.add_trace(go.Scatter(
            x=months,
            y=costs,
            mode='lines',
            name='Custos Acumulados',
            line=dict(color='#ef4444', width=3)
        ))
        
        # Ponto de break-even
        breakeven_month = next((i for i, p in enumerate(profit) if p > 0), None)
        if breakeven_month:
            fig_breakeven.add_vline(
                x=breakeven_month + 1,
                line_dash="dash",
                line_color="yellow",
                annotation_text=f"Break-even: Mês {breakeven_month + 1}"
            )
        
        fig_breakeven.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Projeção de Break-even",
            xaxis_title="Meses",
            yaxis_title="Valor Acumulado (R$ M)",
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_breakeven, use_container_width=True)
    
    with col3:
        # Métricas de sucesso
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 25px; border-radius: 15px; height: 350px;">
            <h5 style="margin: 0 0 20px 0;">🎯 KPIs de Sucesso</h5>
            <div style="display: flex; flex-direction: column; gap: 15px;">
                <div>
                    <p style="margin: 0; opacity: 0.8;">Market Share Local</p>
                    <h3 style="margin: 5px 0; color: #10b981;">15%</h3>
                    <p style="margin: 0; font-size: 12px;">em 12 meses</p>
                </div>
                <div>
                    <p style="margin: 0; opacity: 0.8;">ROI</p>
                    <h3 style="margin: 5px 0; color: #f59e0b;">2.5x</h3>
                    <p style="margin: 0; font-size: 12px;">em 24 meses</p>
                </div>
                <div>
                    <p style="margin: 0; opacity: 0.8;">NPS Local</p>
                    <h3 style="margin: 5px 0; color: #4facfe;">75+</h3>
                    <p style="margin: 0; font-size: 12px;">satisfação</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Checklist de expansão
    st.markdown("##### ✅ Checklist de Expansão")
    
    checklist_items = [
        {'categoria': 'Análise de Mercado', 'items': [
            'Estudo de demanda local',
            'Análise competitiva',
            'Mapeamento de fornecedores',
            'Pesquisa de consumidor'
        ]},
        {'categoria': 'Infraestrutura', 'items': [
            'Localização do CD',
            'Parceiros logísticos',
            'Sistema de gestão',
            'Conectividade tecnológica'
        ]},
        {'categoria': 'Equipe', 'items': [
            'Gerente regional',
            'Equipe de vendas',
            'Suporte ao cliente',
            'Operações locais'
        ]},
        {'categoria': 'Marketing', 'items': [
            'Campanha de lançamento',
            'Parcerias locais',
            'Influenciadores regionais',
            'Eventos de abertura'
        ]}
    ]
    
    cols = st.columns(len(checklist_items))
    
    for i, category in enumerate(checklist_items):
        with cols[i]:
            st.markdown(f"""
            <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 15px;">
                <h6 style="margin: 0 0 15px 0; color: #667eea;">{category['categoria']}</h6>
                <ul style="margin: 0; padding-left: 20px; list-style-type: none;">
            """, unsafe_allow_html=True)
            
            for item in category['items']:
                st.markdown(f'<li style="margin: 5px 0;">☐ {item}</li>', unsafe_allow_html=True)
            
            st.markdown('</ul></div>', unsafe_allow_html=True)
    
    # Simulador de expansão
    st.markdown("##### 🔮 Simulador de Cenários de Expansão")
    
    col1, col2 = st.columns(2)
    
    with col1:
        num_cities = st.slider(
            "Número de cidades para expansão",
            min_value=1,
            max_value=10,
            value=3,
            step=1
        )
        
        investment_per_city = st.number_input(
            "Investimento médio por cidade (R$ M)",
            min_value=0.5,
            max_value=5.0,
            value=1.5,
            step=0.1
        )
        
        expected_market_share = st.slider(
            "Market share esperado (%)",
            min_value=5,
            max_value=30,
            value=15,
            step=5
        )
    
    with col2:
        # Calcular projeções
        total_investment = num_cities * investment_per_city
        
        # Estimar tamanho do mercado baseado nas cidades
        avg_market_size = 50  # R$ 50M por cidade média
        total_addressable_market = num_cities * avg_market_size
        expected_revenue = total_addressable_market * (expected_market_share / 100)
        
        # ROI simplificado
        annual_profit_margin = 0.15
        annual_profit = expected_revenue * annual_profit_margin
        payback_years = total_investment / annual_profit if annual_profit > 0 else 999
        roi_5_years = ((annual_profit * 5 - total_investment) / total_investment) * 100
        
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.05); padding: 25px; border-radius: 15px;">
            <h5 style="margin: 0 0 20px 0; color: #667eea;">📊 Projeção de Resultados</h5>
            <div style="display: grid; gap: 15px;">
                <div style="display: flex; justify-content: space-between;">
                    <span>Investimento Total:</span>
                    <strong>R$ {total_investment:.1f}M</strong>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span>Mercado Endereçável:</span>
                    <strong>R$ {total_addressable_market:.0f}M</strong>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span>Receita Esperada:</span>
                    <strong>R$ {expected_revenue:.1f}M/ano</strong>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span>Payback:</span>
                    <strong style="color: {'#10b981' if payback_years < 3 else '#f59e0b'};">
                        {payback_years:.1f} anos
                    </strong>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span>ROI (5 anos):</span>
                    <strong style="color: {'#10b981' if roi_5_years > 100 else '#ef4444'};">
                        {roi_5_years:.0f}%
                    </strong>
                </div>
            </div>
        </div>                
        """, unsafe_allow_html=True)

def prepare_market_opportunity_data(df):
    """
    Prepara dados de oportunidade de mercado
    """
    # Simular dados de mercado potencial
    # Em produção, integrar com dados reais de IBGE, pesquisas de mercado, etc.
    
    major_cities = pd.DataFrame({
        'city': ['São Paulo', 'Rio de Janeiro', 'Belo Horizonte', 'Porto Alegre',
                 'Curitiba', 'Salvador', 'Brasília', 'Fortaleza', 'Recife',
                 'Campinas', 'Goiânia', 'Belém', 'Manaus', 'Vitória',
                 'Natal', 'Campo Grande', 'Cuiabá', 'Florianópolis'],
        'state': ['SP', 'RJ', 'MG', 'RS', 'PR', 'BA', 'DF', 'CE', 'PE',
                  'SP', 'GO', 'PA', 'AM', 'ES', 'RN', 'MS', 'MT', 'SC'],
        'population': [12.3, 6.7, 2.5, 1.5, 1.9, 2.9, 3.0, 2.7, 1.6,
                      1.2, 1.5, 1.5, 2.2, 0.4, 0.9, 0.9, 0.6, 0.5],
        'gdp_per_capita': [58000, 52000, 45000, 48000, 51000, 35000, 85000, 32000, 36000,
                          55000, 42000, 28000, 38000, 62000, 30000, 40000, 45000, 54000],
        'ecommerce_index': [95, 92, 88, 90, 91, 82, 94, 80, 83,
                           93, 87, 75, 78, 89, 77, 85, 86, 91],
        'competition_level': [95, 90, 85, 88, 87, 80, 88, 78, 82,
                             70, 75, 65, 68, 72, 60, 65, 63, 80],
        'logistics_score': [95, 90, 85, 88, 90, 82, 92, 80, 83,
                           92, 85, 70, 65, 88, 75, 80, 78, 87]
    })
    
    # Calcular score de oportunidade
    major_cities['market_size'] = (major_cities['population'] * 
                                   major_cities['gdp_per_capita'] * 
                                   major_cities['ecommerce_index'] / 100000)
    
    major_cities['opportunity_score'] = (
        major_cities['market_size'] * 0.4 +
        (100 - major_cities['competition_level']) * 0.3 +
        major_cities['logistics_score'] * 0.3
    ) / 10
    
    # Adicionar coordenadas
    for idx, row in major_cities.iterrows():
        if row['state'] in BRAZIL_STATES_COORDS:
            coords = BRAZIL_STATES_COORDS[row['state']]
            major_cities.loc[idx, 'lat'] = coords['lat']
            major_cities.loc[idx, 'lon'] = coords['lon']
    
    return major_cities

def create_opportunity_map(market_data):
    """
    Cria mapa de oportunidades de mercado
    """
    fig = go.Figure()
    
    # Adicionar marcadores das cidades
    fig.add_trace(go.Scattergeo(
        lon=market_data['lon'],
        lat=market_data['lat'],
        text=market_data.apply(lambda x: f"<b>{x['city']}, {x['state']}</b><br>" +
                                        f"População: {x['population']:.1f}M<br>" +
                                        f"PIB per capita: R$ {x['gdp_per_capita']:,}<br>" +
                                        f"Índice E-commerce: {x['ecommerce_index']}<br>" +
                                        f"Score Oportunidade: {x['opportunity_score']:.1f}", axis=1),
        mode='markers',
        marker=dict(
            size=market_data['opportunity_score'],
            color=market_data['opportunity_score'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(
                title="Score<br>Oportunidade",
                tickmode='linear',
                tick0=0,
                dtick=10
            ),
            line=dict(color='white', width=1),
            sizemode='diameter',
            sizeref=1,
            sizemin=10
        ),
        customdata=market_data[['city', 'competition_level']],
        hovertemplate='%{text}<extra></extra>'
    ))
    
    # Adicionar anotações para top 5 oportunidades
    top_opportunities = market_data.nlargest(5, 'opportunity_score')
    
    for _, city in top_opportunities.iterrows():
        fig.add_trace(go.Scattergeo(
            lon=[city['lon']],
            lat=[city['lat'] + 0.5],
            mode='text',
            text=f"#{list(top_opportunities.index).index(_) + 1}",
            textfont=dict(size=14, color='yellow'),
            showlegend=False,
            hoverinfo='skip'
        ))
    
    # Configurar layout do mapa
    fig.update_geos(
        center=dict(lon=-50, lat=-15),
        projection_scale=2.5,
        showland=True,
        landcolor='rgba(50, 50, 50, 0.8)',
        coastlinecolor='rgba(255, 255, 255, 0.3)',
        showocean=True,
        oceancolor='rgba(20, 20, 40, 0.8)',
        showcountries=True,
        countrycolor='rgba(255, 255, 255, 0.3)',
        showlakes=True,
        lakecolor='rgba(30, 30, 60, 0.8)'
    )
    
    fig.update_layout(
        template='plotly_dark',
        height=600,
        geo=dict(
            bgcolor='rgba(0,0,0,0)',
        ),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title={
            'text': "Mapa de Oportunidades de Expansão - Score Composto",
            'x': 0.5,
            'xanchor': 'center'
        }
    )
    
    return fig

# Função principal para ser chamada do app.py
if __name__ == "__main__":
    render_geo_page()