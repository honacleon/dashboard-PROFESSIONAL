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
    st.markdown('<h1 class="gradient-text">📍 Análise Geográfica</h1>', unsafe_allow_html=True)
    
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
        <div class="metric-card">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Estados Atendidos</h4>
            <h2 style="margin: 10px 0; font-size: 2.5rem;">{metrics.get('total_states', 0)}/27</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">Cobertura nacional</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        concentration = metrics.get('concentration_top5', 0)
        color = "#ef4444" if concentration > 70 else "#f59e0b" if concentration > 50 else "#10b981"
        st.markdown(f"""
        <div class="metric-card" style="background: linear-gradient(135deg, {color} 0%, {color}dd 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Concentração Top 5</h4>
            <h2 style="margin: 10px 0; font-size: 2.5rem;">{concentration:.1f}%</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">da receita total</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Cidades Atendidas</h4>
            <h2 style="margin: 10px 0; font-size: 2.5rem;">{metrics.get('total_cities', 0):,}</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">Municípios brasileiros</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        avg_delivery = metrics.get('avg_delivery_time', 0)
        st.markdown(f"""
        <div class="metric-card" style="background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Tempo Médio Entrega</h4>
            <h2 style="margin: 10px 0; font-size: 2.5rem;">{avg_delivery:.1f} dias</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">Em todo Brasil</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)

def render_heatmap_analysis(df, metrics):
    """
    Renderiza análise de mapa de calor
    """
    st.markdown("#### 🗺️ Mapa de Calor - Distribuição de Vendas no Brasil")
    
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
            annotation_text="80%",
            yaxis='y2'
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