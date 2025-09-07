import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import sys
import os

# Adicionar o diretório raiz ao path para imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_processing import (
    load_olist_data,
    calculate_rfm,
    calculate_cohort_retention,
    create_customer_segments
)

from utils.ml_models import (
    train_churn_prediction_model,
    train_ltv_prediction_model,
    predict_next_purchase_date,
    sentiment_analysis_reviews
)

def render_customer_page():
    """
    Renderiza a página de Customer Analytics
    """
    st.markdown('<h1 class="page-title">👥 Customer Analytics</h1>', unsafe_allow_html=True)
    
    # Carregar dados
    with st.spinner('Carregando dados de clientes...'):
        data = load_olist_data()
        df = data['df_main']
        
        # Converter timestamps
        if 'order_purchase_timestamp' in df.columns:
            df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
    
    # Calcular métricas de cliente
    customer_metrics = calculate_customer_metrics(df)
    
    # Seção de KPIs
    render_customer_kpis(customer_metrics)
    
    # Tabs para diferentes análises
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "👤 Perfil dos Clientes",
        "🎯 Segmentação RFM",
        "📈 Análise de Cohort",
        "🔮 Previsão de Churn",
        "💰 Lifetime Value",
        "😊 Satisfação & NPS"
    ])
    
    with tab1:
        render_customer_profile(df, customer_metrics)
    
    with tab2:
        render_rfm_analysis(df)
    
    with tab3:
        render_cohort_analysis(df)
    
    with tab4:
        render_churn_analysis(df)
    
    with tab5:
        render_ltv_analysis(df)
    
    with tab6:
        render_satisfaction_analysis(df)

def calculate_customer_metrics(df):
    """
    Calcula métricas principais dos clientes
    """
    metrics = {}
    
    # Métricas básicas
    metrics['total_customers'] = df['customer_id'].nunique()
    metrics['avg_orders_per_customer'] = df.groupby('customer_id')['order_id'].nunique().mean()
    metrics['avg_revenue_per_customer'] = df.groupby('customer_id')['price'].sum().mean()
    
    # Taxa de recompra
    orders_per_customer = df.groupby('customer_id')['order_id'].nunique()
    metrics['repurchase_rate'] = (orders_per_customer > 1).sum() / len(orders_per_customer)
    
    # Clientes ativos (últimos 90 dias)
    if 'order_purchase_timestamp' in df.columns:
        latest_date = df['order_purchase_timestamp'].max()
        active_customers = df[df['order_purchase_timestamp'] >= latest_date - timedelta(days=90)]['customer_id'].nunique()
        metrics['active_rate'] = active_customers / metrics['total_customers']
    else:
        metrics['active_rate'] = 0.35  # Valor simulado
    
    # NPS
    if 'review_score' in df.columns:
        metrics['nps'] = calculate_nps(df)
    else:
        metrics['nps'] = 72
    
    # Churn rate (simulado)
    metrics['churn_rate'] = 1 - metrics['active_rate']
    
    return metrics

def calculate_nps(df):
    """
    Calcula Net Promoter Score
    """
    scores = df.groupby('customer_id')['review_score'].mean()
    promoters = (scores >= 4).sum()
    detractors = (scores <= 2).sum()
    total = len(scores)
    
    if total > 0:
        nps = ((promoters - detractors) / total) * 100
    else:
        nps = 0
    
    return round(nps, 1)

def render_customer_kpis(metrics):
    """
    Renderiza KPIs de clientes
    """
    st.markdown("### 🎯 KPIs de Clientes")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(255, 255, 255, 0.3);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Total de Clientes</h4>
            <h2 style="margin: 10px 0; font-size: 2rem;">{metrics['total_customers']:,}</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">Base total</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        active_percent = metrics['active_rate'] * 100
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(16, 185, 129, 0.6); background: linear-gradient(135deg, #10b981 0%, #059669 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Taxa de Ativação</h4>
            <h2 style="margin: 10px 0; font-size: 2rem;">{active_percent:.1f}%</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">Últimos 90 dias</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        repurchase_percent = metrics['repurchase_rate'] * 100
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(79, 172, 254, 0.6); background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Taxa de Recompra</h4>
            <h2 style="margin: 10px 0; font-size: 2rem;">{repurchase_percent:.1f}%</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">Compraram 2+ vezes</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(250, 112, 154, 0.6); background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">NPS Score</h4>
            <h2 style="margin: 10px 0; font-size: 2rem;">{metrics['nps']}</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">{"Excelente" if metrics['nps'] > 70 else "Bom"}</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)

def render_customer_profile(df, metrics):
    """
    Renderiza análise de perfil dos clientes
    """
    st.markdown("#### 👤 Perfil e Comportamento dos Clientes")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("##### 📊 Distribuição de Pedidos por Cliente")
        
        # Histograma de pedidos por cliente
        orders_per_customer = df.groupby('customer_id')['order_id'].nunique()
        
        fig_orders_dist = go.Figure()
        fig_orders_dist.add_trace(go.Histogram(
            x=orders_per_customer.values,
            nbinsx=20,
            marker=dict(
                color='#667eea',
                line=dict(color='#764ba2', width=1)
            )
        ))
        
        fig_orders_dist.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Número de Pedidos",
            yaxis_title="Quantidade de Clientes",
            showlegend=False
        )
        
        st.plotly_chart(fig_orders_dist, use_container_width=True)
        
        # Estatísticas
        st.info(f"""
        📊 **Estatísticas de Pedidos:**
        - Média: {orders_per_customer.mean():.1f} pedidos/cliente
        - Mediana: {orders_per_customer.median():.0f} pedidos/cliente
        - Máximo: {orders_per_customer.max()} pedidos
        - Clientes com 1 pedido: {(orders_per_customer == 1).sum():,} ({(orders_per_customer == 1).sum()/len(orders_per_customer)*100:.1f}%)
        """)
    
    with col2:
        st.markdown("##### 💰 Distribuição de Valor Gasto")
        
        # Distribuição de receita por cliente
        revenue_per_customer = df.groupby('customer_id')['price'].sum()
        
        # Remover outliers extremos para melhor visualização
        revenue_q95 = revenue_per_customer.quantile(0.95)
        revenue_filtered = revenue_per_customer[revenue_per_customer <= revenue_q95]
        
        fig_revenue_dist = go.Figure()
        fig_revenue_dist.add_trace(go.Histogram(
            x=revenue_filtered.values,
            nbinsx=30,
            marker=dict(
                color='#764ba2',
                line=dict(color='#f093fb', width=1)
            )
        ))
        
        # Adicionar linha de média
        mean_revenue = revenue_per_customer.mean()
        fig_revenue_dist.add_vline(
            x=mean_revenue,
            line_dash="dash",
            line_color="#f093fb",
            annotation_text=f"Média: R$ {mean_revenue:.2f}"
        )
        
        fig_revenue_dist.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Valor Total Gasto (R$)",
            yaxis_title="Quantidade de Clientes",
            showlegend=False
        )
        
        st.plotly_chart(fig_revenue_dist, use_container_width=True)
        
        # Top clientes
        top_customers = revenue_per_customer.sort_values(ascending=False).head(10)
        st.success(f"""
        💎 **Top 10 Clientes:**
        - Representam {top_customers.sum()/revenue_per_customer.sum()*100:.1f}% da receita total
        - Maior cliente: R$ {top_customers.iloc[0]:,.2f}
        """)
    
    # Análise geográfica de clientes
    st.markdown("##### 🗺️ Distribuição Geográfica dos Clientes")
    
    if 'customer_state' in df.columns:
        # Clientes únicos por estado
        customers_by_state = df.drop_duplicates('customer_id').groupby('customer_state').size().sort_values(ascending=False)
        
        # Receita média por cliente por estado
        revenue_by_state = df.groupby('customer_state')['price'].sum()
        avg_revenue_by_state = revenue_by_state / df.groupby('customer_state')['customer_id'].nunique()
        
        state_analysis = pd.DataFrame({
            'Clientes': customers_by_state,
            'Receita Média/Cliente': avg_revenue_by_state
        }).sort_values('Clientes', ascending=False).head(15)
        
        fig_states = go.Figure()
        
        # Barras para quantidade de clientes
        fig_states.add_trace(go.Bar(
            x=state_analysis.index,
            y=state_analysis['Clientes'],
            name='Quantidade de Clientes',
            marker_color='#667eea',
            yaxis='y'
        ))
        
        # Linha para receita média
        fig_states.add_trace(go.Scatter(
            x=state_analysis.index,
            y=state_analysis['Receita Média/Cliente'],
            mode='lines+markers',
            name='Receita Média/Cliente',
            line=dict(color='#f093fb', width=3),
            marker=dict(size=10),
            yaxis='y2'
        ))
        
        fig_states.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Estado",
            yaxis=dict(title="Quantidade de Clientes", side="left"),
            yaxis2=dict(title="Receita Média/Cliente (R$)", side="right", overlaying="y"),
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_states, use_container_width=True)
    
    # Análise de comportamento temporal
    st.markdown("##### ⏰ Padrões de Comportamento Temporal")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Horário preferencial de compra
        df['hour'] = df['order_purchase_timestamp'].dt.hour
        hourly_customers = df.groupby('hour')['customer_id'].nunique()
        
        fig_hourly = go.Figure()
        fig_hourly.add_trace(go.Scatter(
            x=hourly_customers.index,
            y=hourly_customers.values,
            mode='lines+markers',
            fill='tozeroy',
            fillcolor='rgba(102, 126, 234, 0.2)',
            line=dict(color='#667eea', width=2),
            marker=dict(size=8)
        ))
        
        fig_hourly.update_layout(
            template='plotly_dark',
            height=300,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Clientes Ativos por Hora",
            xaxis_title="Hora do Dia",
            yaxis_title="Clientes Únicos",
            showlegend=False
        )
        
        st.plotly_chart(fig_hourly, use_container_width=True)
    
    with col2:
        # Dia da semana preferencial
        df['weekday'] = df['order_purchase_timestamp'].dt.dayofweek
        weekday_map = {0: 'Seg', 1: 'Ter', 2: 'Qua', 3: 'Qui', 4: 'Sex', 5: 'Sáb', 6: 'Dom'}
        df['weekday_name'] = df['weekday'].map(weekday_map)
        
        weekday_customers = df.groupby('weekday_name')['customer_id'].nunique().reindex(['Seg', 'Ter', 'Qua', 'Qui', 'Sex', 'Sáb', 'Dom'])
        
        fig_weekday = go.Figure()
        fig_weekday.add_trace(go.Bar(
            x=weekday_customers.index,
            y=weekday_customers.values,
            marker=dict(
                color=weekday_customers.values,
                colorscale='Viridis',
                showscale=False
            )
        ))
        
        fig_weekday.update_layout(
            template='plotly_dark',
            height=300,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Clientes Ativos por Dia",
            xaxis_title="Dia da Semana",
            yaxis_title="Clientes Únicos",
            showlegend=False
        )
        
        st.plotly_chart(fig_weekday, use_container_width=True)

def render_rfm_analysis(df):
    """
    Renderiza análise RFM
    """
    st.markdown("#### 🎯 Segmentação RFM (Recency, Frequency, Monetary)")
    
    # Calcular RFM
    with st.spinner('Calculando segmentação RFM...'):
        rfm_df = calculate_rfm(df)
    
    # Visualização dos segmentos
    col1, col2 = st.columns(2)
    
    with col1:
        # Distribuição de segmentos
        segment_counts = rfm_df['segment'].value_counts()
        
        fig_segments = go.Figure(data=[
            go.Pie(
                labels=segment_counts.index,
                values=segment_counts.values,
                hole=0.4,
                marker=dict(colors=px.colors.sequential.Viridis),
                textinfo='label+percent'
            )
        ])
        
        fig_segments.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Distribuição de Segmentos RFM"
        )
        
        st.plotly_chart(fig_segments, use_container_width=True)
    
    with col2:
        # Valor por segmento
        segment_value = rfm_df.groupby('segment')['monetary'].agg(['sum', 'mean'])
        segment_value = segment_value.sort_values('sum', ascending=False)
        
        fig_value = go.Figure()
        fig_value.add_trace(go.Bar(
            x=segment_value.index,
            y=segment_value['sum'],
            name='Receita Total',
            marker_color='#667eea'
        ))
        
        fig_value.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Receita Total por Segmento",
            xaxis_title="Segmento",
            yaxis_title="Receita Total (R$)",
            xaxis_tickangle=-45
        )
        
        st.plotly_chart(fig_value, use_container_width=True)

        # Matriz RFM 3D
    st.markdown("##### 📊 Matriz RFM 3D")
    
    fig_3d = go.Figure(data=[
        go.Scatter3d(
            x=rfm_df['recency'],
            y=rfm_df['frequency'],
            z=rfm_df['monetary'],
            mode='markers',
            marker=dict(
                size=5,
                color=rfm_df['rfm_score'].astype(int),
                colorscale='Viridis',
                opacity=0.8,
                showscale=True,
                colorbar=dict(title="RFM Score")
            ),
            text=rfm_df['segment'],
            hovertemplate='<b>Segmento: %{text}</b><br>' +
                         'Recência: %{x} dias<br>' +
                         'Frequência: %{y} pedidos<br>' +
                         'Valor: R$ %{z:.2f}<br>' +
                         '<extra></extra>'
        )
    ])
    
    fig_3d.update_layout(
        template='plotly_dark',
        height=500,
        scene=dict(
            xaxis_title='Recência (dias)',
            yaxis_title='Frequência (pedidos)',
            zaxis_title='Valor Monetário (R$)',
            bgcolor='rgba(0,0,0,0)'
        ),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig_3d, use_container_width=True)
    
    # Recomendações por segmento
    st.markdown("##### 🎯 Estratégias Recomendadas por Segmento")
    
    segment_strategies = {
        'Champions': {
            'icon': '🏆',
            'description': 'Seus melhores clientes',
            'strategy': 'Programa VIP, acesso antecipado a produtos, atendimento prioritário'
        },
        'Loyal Customers': {
            'icon': '💎',
            'description': 'Clientes fiéis e frequentes',
            'strategy': 'Programa de pontos, benefícios exclusivos, upsell de produtos premium'
        },
        'Potential Loyalists': {
            'icon': '🌟',
            'description': 'Clientes com potencial',
            'strategy': 'Incentivos para aumentar frequência, programa de fidelidade'
        },
        'New Customers': {
            'icon': '🆕',
            'description': 'Clientes recentes',
            'strategy': 'E-mails de boas-vindas, guias de produtos, cupons de segunda compra'
        },
        'Need Attention': {
            'icon': '⚠️',
            'description': 'Clientes em risco',
            'strategy': 'Campanhas de reativação, ofertas especiais, pesquisa de satisfação'
        },
        'At Risk': {
            'icon': '🚨',
            'description': 'Prestes a churnar',
            'strategy': 'Campanhas agressivas de win-back, descontos significativos'
        }
    }
    
    for segment, info in segment_strategies.items():
        if segment in segment_counts.index:
            count = segment_counts.get(segment, 0)
            percentage = (count / len(rfm_df)) * 100
            
            st.markdown(f"""
            <div style="background: rgba(255,255,255,0.05); padding: 15px; border-radius: 10px; margin-bottom: 10px;">
                <h5 style="margin: 0;">{info['icon']} {segment} 
                    <span style="opacity: 0.6; font-size: 14px;">({count:,} clientes - {percentage:.1f}%)</span>
                </h5>
                <p style="margin: 5px 0; opacity: 0.8;">{info['description']}</p>
                <p style="margin: 5px 0; color: #667eea;">📋 {info['strategy']}</p>
            </div>
            """, unsafe_allow_html=True)

def render_cohort_analysis(df):
    """
    Renderiza análise de cohort
    """
    st.markdown("#### 📈 Análise de Cohort - Retenção de Clientes")
    
    # Calcular cohort
    with st.spinner('Calculando análise de cohort...'):
        retention_matrix = calculate_cohort_retention(df)
    
    # Limitar a 12 meses para melhor visualização
    retention_matrix = retention_matrix.iloc[:, :12]
    
    # Criar heatmap de retenção
    fig_cohort = go.Figure(data=go.Heatmap(
        z=retention_matrix.values,
        x=[f'Mês {i}' for i in range(retention_matrix.shape[1])],
        y=[str(idx) for idx in retention_matrix.index],
        colorscale='Blues',
        text=[[f'{val:.0f}%' for val in row] for row in retention_matrix.values],
        texttemplate='%{text}',
        textfont={"size": 10},
        colorbar=dict(title="Taxa de Retenção (%)")
    ))
    
    fig_cohort.update_layout(
        template='plotly_dark',
        height=600,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title="Taxa de Retenção por Cohort Mensal",
        xaxis_title="Meses desde Primeira Compra",
        yaxis_title="Cohort (Mês de Entrada)"
    )
    
    st.plotly_chart(fig_cohort, use_container_width=True)
    
    # Análise de retenção média
    col1, col2 = st.columns(2)
    
    with col1:
        # Curva de retenção média
        avg_retention = retention_matrix.mean()
        
        fig_retention_curve = go.Figure()
        fig_retention_curve.add_trace(go.Scatter(
            x=list(range(len(avg_retention))),
            y=avg_retention.values,
            mode='lines+markers',
            line=dict(color='#667eea', width=3),
            marker=dict(size=10),
            fill='tozeroy',
            fillcolor='rgba(102, 126, 234, 0.2)'
        ))
        
        fig_retention_curve.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Curva de Retenção Média",
            xaxis_title="Meses desde Primeira Compra",
            yaxis_title="Taxa de Retenção (%)",
            showlegend=False
        )
        
        st.plotly_chart(fig_retention_curve, use_container_width=True)
    
    with col2:
        # Métricas de retenção
        retention_metrics = {
            'Retenção 1º mês': avg_retention.iloc[1] if len(avg_retention) > 1 else 0,
            'Retenção 3º mês': avg_retention.iloc[3] if len(avg_retention) > 3 else 0,
            'Retenção 6º mês': avg_retention.iloc[6] if len(avg_retention) > 6 else 0,
            'Retenção 12º mês': avg_retention.iloc[11] if len(avg_retention) > 11 else 0
        }
        
        st.markdown("##### 📊 Métricas de Retenção")
        for metric, value in retention_metrics.items():
            color = "#10b981" if value > 40 else "#f59e0b" if value > 20 else "#ef4444"
            st.markdown(f"""
            <div style="background: rgba(255,255,255,0.05); padding: 10px; border-radius: 8px; margin-bottom: 8px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span>{metric}</span>
                    <span style="color: {color}; font-weight: bold; font-size: 1.2em;">{value:.1f}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Benchmark
        st.info("""
        📌 **Benchmarks de Retenção E-commerce:**
        - Excelente: >40% no 3º mês
        - Bom: 25-40% no 3º mês
        - Regular: 15-25% no 3º mês
        - Ruim: <15% no 3º mês
        """)

def train_churn_prediction_model(df):
    """
    Treina um modelo de previsão de churn usando dados de pedidos
    
    Retorna:
        model: Modelo treinado
        accuracy: Acurácia do modelo
        feature_importance: DataFrame com importância das features
        feature_names: Lista com nomes das features usadas
    """
    # Preparar dados para o modelo
    # Calcula métricas por cliente
    customer_metrics = df.groupby('customer_id').agg({
        'order_id': 'count',
        'price': ['mean', 'sum'],
        'review_score': 'mean',
        'order_purchase_timestamp': ['min', 'max']
    }).reset_index()
    
    # Renomear colunas
    customer_metrics.columns = ['customer_id', 'n_orders', 'avg_price', 'total_spent', 
                               'avg_review', 'first_order', 'last_order']
    
    # Criar features adicionais
    customer_metrics['days_since_last_order'] = (pd.Timestamp.now() - customer_metrics['last_order']).dt.days
    customer_metrics['customer_lifetime_days'] = (customer_metrics['last_order'] - customer_metrics['first_order']).dt.days
    
    # Definir churn como cliente que não comprou nos últimos 120 dias
    customer_metrics['is_churned'] = customer_metrics['days_since_last_order'] > 120
    
    # Selecionar features para o modelo
    feature_names = ['n_orders', 'avg_price', 'total_spent', 'avg_review', 
                     'days_since_last_order', 'customer_lifetime_days']
    
    # Dados para o modelo
    X = customer_metrics[feature_names].fillna(0)
    y = customer_metrics['is_churned']
    
    # Treinar um modelo simples
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    
    # Verificar se temos dados suficientes
    if len(X) < 10 or len(np.unique(y)) < 2:
        # Criar um modelo dummy se não tivermos dados suficientes
        model = DummyClassifier(strategy='prior')
        model.fit(X, y)
        accuracy = 0.5  # Acurácia esperada para um modelo aleatório
        
        # Feature importance dummy
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': [1/len(feature_names)] * len(feature_names)
        })
    else:
        # Dividir dados
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # Treinar modelo
        model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        
        # Avaliar modelo
        accuracy = model.score(X_test, y_test)
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
    
    return model, accuracy, feature_importance, feature_names

# Importações necessárias para a função acima
from sklearn.dummy import DummyClassifier
import numpy as np

def render_churn_analysis(df):
    """
    Renderiza análise de churn
    """
    st.markdown("#### 🔮 Previsão e Análise de Churn")
    
    # Treinar modelo de churn
    with st.spinner('Treinando modelo de previsão de churn...'):
        model, accuracy, feature_importance, feature_names = train_churn_prediction_model(df)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Performance do modelo
        st.markdown("##### 🎯 Performance do Modelo")
        
        # Gauge de acurácia
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=accuracy * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Acurácia do Modelo"},
            delta={'reference': 80, 'increasing': {'color': "green"}},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "#667eea"},
                'steps': [
                    {'range': [0, 50], 'color': "rgba(255,255,255,0.1)"},
                    {'range': [50, 80], 'color': "rgba(255,255,255,0.2)"},
                    {'range': [80, 100], 'color': "rgba(255,255,255,0.3)"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        
        fig_gauge.update_layout(
            template='plotly_dark',
            height=300,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig_gauge, use_container_width=True)
    
    with col2:
        # Feature importance
        st.markdown("##### 📊 Fatores de Churn")
        
        fig_importance = go.Figure()
        fig_importance.add_trace(go.Bar(
            y=feature_importance['feature'],
            x=feature_importance['importance'],
            orientation='h',
            marker=dict(
                color=feature_importance['importance'],
                colorscale='Viridis'
            )
        ))
        
        fig_importance.update_layout(
            template='plotly_dark',
            height=300,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Importância",
            yaxis=dict(autorange="reversed"),
            showlegend=False
        )
        
        st.plotly_chart(fig_importance, use_container_width=True)
    
    # Análise de risco de churn
    st.markdown("##### 🚨 Clientes em Risco de Churn")
    
    # Calcular probabilidade de churn para clientes ativos
    customer_features = df.groupby('customer_id').agg({
        'order_id': 'count',
        'price': ['mean', 'sum'],
        'review_score': 'mean',
        'order_purchase_timestamp': ['min', 'max']
    }).reset_index()
    
    customer_features.columns = ['customer_id', 'n_orders', 'avg_price', 'total_spent', 
                                'avg_review', 'first_order', 'last_order']
    
    customer_features['days_since_last_order'] = (pd.Timestamp.now() - customer_features['last_order']).dt.days
    customer_features['customer_lifetime_days'] = (customer_features['last_order'] - customer_features['first_order']).dt.days
    
    # Preparar features para previsão
    X_predict = customer_features[feature_names].fillna(0)
    
    # Verificar se o modelo retorna duas colunas de probabilidades
    # Alguns modelos como DummyClassifier podem retornar apenas uma coluna
    try:
        # Tentar acessar a segunda coluna (probabilidade de churn)
        churn_probabilities = model.predict_proba(X_predict)[:, 1]
    except IndexError:
        # Se houver erro, usar as previsões diretas
        churn_probabilities = model.predict(X_predict).astype(float)
        
    customer_features['churn_probability'] = churn_probabilities
    
    # Segmentar por risco
    customer_features['risk_level'] = pd.cut(
        customer_features['churn_probability'],
        bins=[0, 0.3, 0.7, 1.0],
        labels=['Baixo Risco', 'Médio Risco', 'Alto Risco']
    )
    
    # Visualizar distribuição de risco
    risk_distribution = customer_features['risk_level'].value_counts()
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_risk = go.Figure(data=[
            go.Pie(
                labels=risk_distribution.index,
                values=risk_distribution.values,
                hole=0.4,
                marker=dict(colors=['#10b981', '#f59e0b', '#ef4444']),
                textinfo='label+percent'
            )
        ])
        
        fig_risk.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Distribuição de Risco de Churn"
        )
        
        st.plotly_chart(fig_risk, use_container_width=True)
    
    with col2:
        # Métricas de risco
        high_risk_customers = customer_features[customer_features['risk_level'] == 'Alto Risco']
        high_risk_revenue = high_risk_customers['total_spent'].sum()
        total_revenue = customer_features['total_spent'].sum()
        
        st.error(f"""
        ⚠️ **Alerta de Churn:**
        - {len(high_risk_customers):,} clientes em alto risco
        - R$ {high_risk_revenue/1e6:.2f}M em risco ({high_risk_revenue/total_revenue*100:.1f}% da receita)
        - Tempo médio sem comprar: {high_risk_customers['days_since_last_order'].mean():.0f} dias
        """)
        
        st.success("""
        💡 **Ações Recomendadas:**
        - Campanha de reativação urgente
        - Oferta personalizada de 20% desconto
        - Contato direto via telefone/WhatsApp
        - Pesquisa de satisfação
        """)

def train_ltv_prediction_model(df):
    """
    Treina um modelo de previsão de LTV (Lifetime Value) dos clientes
    
    Retorna:
        model: Modelo treinado
        r2_score: Score R2 do modelo
        feature_names: Lista com nomes das features usadas
    """
    # Preparar dados para o modelo
    # Calcula métricas por cliente
    customer_metrics = df.groupby('customer_id').agg({
        'order_id': 'count',
        'price': ['mean', 'sum', 'std'],
        'review_score': 'mean',
        'order_purchase_timestamp': ['min', 'max'],
        'payment_installments': 'mean',
        'freight_value': 'mean'
    }).reset_index()
    
    # Achatar MultiIndex
    column_names = ['customer_id', 'n_orders', 'avg_order', 'total_spent', 'order_std',
                   'avg_review', 'first_order', 'last_order', 'avg_installments', 'avg_freight']
    customer_metrics.columns = column_names
    
    # Criar features temporais
    customer_metrics['days_as_customer'] = (customer_metrics['last_order'] - customer_metrics['first_order']).dt.days + 1
    customer_metrics['purchase_frequency'] = customer_metrics['n_orders'] / customer_metrics['days_as_customer']
    customer_metrics['avg_order_value'] = customer_metrics['total_spent'] / customer_metrics['n_orders']
    
    # Target: LTV atual (pode ser ajustado para projeção futura)
    customer_metrics['current_ltv'] = customer_metrics['total_spent']
    
    # Selecionar features para o modelo
    feature_names = ['n_orders', 'avg_order', 'order_std', 'avg_review', 'days_as_customer',
                     'purchase_frequency', 'avg_order_value', 'avg_installments', 'avg_freight']
    
    # Dados para o modelo
    X = customer_metrics[feature_names].fillna(0)
    y = customer_metrics['current_ltv']
    
    # Verificar se temos dados suficientes
    if len(X) < 10:
        # Criar modelo dummy para poucos dados
        from sklearn.dummy import DummyRegressor
        model = DummyRegressor(strategy='mean')
        model.fit(X, y)
        r2_score = 0.0
    else:
        # Treinar modelo
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import train_test_split
        
        # Dividir dados
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # Treinar modelo
        model = RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42)
        model.fit(X_train, y_train)
        
        # Avaliar modelo
        from sklearn.metrics import r2_score as r2_score_metric
        y_pred = model.predict(X_test)
        r2_score = r2_score_metric(y_test, y_pred)
    
    return model, r2_score, feature_names

def render_ltv_analysis(df):
    """
    Renderiza análise de Lifetime Value
    """
    st.markdown("#### 💰 Análise de Customer Lifetime Value (CLV/LTV)")
    
    # Calcular LTV para todos os clientes
    customer_ltv_data = df.groupby('customer_id').agg({
        'order_id': 'count',
        'price': ['sum', 'mean', 'std'],
        'review_score': 'mean',
        'order_purchase_timestamp': ['min', 'max'],
        'payment_installments': 'mean',
        'freight_value': 'mean'
    }).reset_index()
    
    # Renomear colunas usando os mesmos nomes que na função train_ltv_prediction_model
    column_names = ['customer_id', 'n_orders', 'avg_order', 'total_spent', 'order_std',
                   'avg_review', 'first_order', 'last_order', 'avg_installments', 'avg_freight']
    customer_ltv_data.columns = column_names
    
    # Criar features adicionais
    customer_ltv_data['days_as_customer'] = (customer_ltv_data['last_order'] - customer_ltv_data['first_order']).dt.days + 1
    customer_ltv_data['purchase_frequency'] = customer_ltv_data['n_orders'] / customer_ltv_data['days_as_customer']
    customer_ltv_data['avg_order_value'] = customer_ltv_data['total_spent'] / customer_ltv_data['n_orders']
    
    # Garantir valores válidos
    customer_ltv_data = customer_ltv_data.fillna(0).replace([np.inf, -np.inf], 0)
    
    # Treinar modelo LTV
    with st.spinner('Calculando Lifetime Value dos clientes...'):
        ltv_model, r2_score, feature_names = train_ltv_prediction_model(df)
    
    # Prever LTV - garantindo que as colunas existam
    required_columns = ['n_orders', 'avg_order', 'order_std', 'avg_review', 'days_as_customer',
                        'purchase_frequency', 'avg_order_value', 'avg_installments', 'avg_freight']
    
    # Verificar se todas as colunas necessárias existem
    for col in required_columns:
        if col not in customer_ltv_data.columns:
            customer_ltv_data[col] = 0
            
    # Usar as colunas que sabemos que estão disponíveis
    X_ltv = customer_ltv_data[required_columns].fillna(0)
    customer_ltv_data['predicted_ltv'] = ltv_model.predict(X_ltv)
    
    # Segmentar por LTV
    customer_ltv_data['ltv_segment'] = pd.qcut(
        customer_ltv_data['predicted_ltv'],
        q=4,
        labels=['Bronze', 'Prata', 'Ouro', 'Diamante']
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Distribuição de LTV
        fig_ltv_dist = go.Figure()
        
        # Remover outliers para melhor visualização
        ltv_q95 = customer_ltv_data['predicted_ltv'].quantile(0.95)
        ltv_filtered = customer_ltv_data[customer_ltv_data['predicted_ltv'] <= ltv_q95]
        
        fig_ltv_dist.add_trace(go.Histogram(
            x=ltv_filtered['predicted_ltv'],
            nbinsx=50,
            marker=dict(
                color='#667eea',
                line=dict(color='#764ba2', width=1)
            )
        ))
        
        # Adicionar média
        mean_ltv = customer_ltv_data['predicted_ltv'].mean()
        fig_ltv_dist.add_vline(
            x=mean_ltv,
            line_dash="dash",
            line_color="#f093fb",
            annotation_text=f"Média: R$ {mean_ltv:.2f}"
        )
        
        fig_ltv_dist.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Distribuição de Customer Lifetime Value",
            xaxis_title="LTV Previsto (R$)",
            yaxis_title="Quantidade de Clientes",
            showlegend=False
        )
        
        st.plotly_chart(fig_ltv_dist, use_container_width=True)
    
    with col2:
        # Segmentos de LTV
        ltv_segment_analysis = customer_ltv_data.groupby('ltv_segment').agg({
            'predicted_ltv': ['mean', 'sum', 'count']
        })
        
        ltv_segment_analysis.columns = ['LTV Médio', 'LTV Total', 'Quantidade']
        
        fig_segments = go.Figure()
        
        # Barras para LTV total
        fig_segments.add_trace(go.Bar(
            x=ltv_segment_analysis.index,
            y=ltv_segment_analysis['LTV Total'],
            name='LTV Total',
            marker=dict(
                color=['#cd7f32', '#c0c0c0', '#ffd700', '#b9f2ff'],
                line=dict(color='rgba(0,0,0,0.3)', width=2)
            )
        ))
        
        fig_segments.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Valor Total por Segmento LTV",
            xaxis_title="Segmento",
            yaxis_title="LTV Total (R$)",
            showlegend=False
        )
        
        st.plotly_chart(fig_segments, use_container_width=True)
    
    # Análise detalhada por segmento
    st.markdown("##### 💎 Análise Detalhada por Segmento LTV")
    
    for segment in ['Diamante', 'Ouro', 'Prata', 'Bronze']:
        segment_data = customer_ltv_data[customer_ltv_data['ltv_segment'] == segment]
        segment_stats = ltv_segment_analysis.loc[segment]
        
        icon = {'Diamante': '💎', 'Ouro': '🥇', 'Prata': '🥈', 'Bronze': '🥉'}[segment]
        color = {'Diamante': '#b9f2ff', 'Ouro': '#ffd700', 'Prata': '#c0c0c0', 'Bronze': '#cd7f32'}[segment]
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div style="text-align: center;">
                <h3 style="color: {color};">{icon} {segment}</h3>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.metric(
                "Clientes",
                f"{int(segment_stats['Quantidade']):,}",
                f"{segment_stats['Quantidade']/len(customer_ltv_data)*100:.1f}%"
            )
        
        with col3:
            st.metric(
                "LTV Médio",
                f"R$ {segment_stats['LTV Médio']:.2f}",
                f"{segment_data['n_orders'].mean():.1f} pedidos"
            )
        
        with col4:
            st.metric(
                "Valor Total",
                f"R$ {segment_stats['LTV Total']/1e6:.2f}M",
                f"{segment_stats['LTV Total']/customer_ltv_data['predicted_ltv'].sum()*100:.1f}%"
            )

def render_satisfaction_analysis(df):
    """
    Renderiza análise de satisfação e NPS
    """
    st.markdown("#### 😊 Análise de Satisfação e NPS")
    
    if 'review_score' not in df.columns:
        st.warning("Dados de avaliação não disponíveis")
        return
    
    # Análise de sentimento
    sentiment_percentages, problematic_categories = sentiment_analysis_reviews(df)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Distribuição de notas
        review_distribution = df['review_score'].value_counts().sort_index()
        
        fig_reviews = go.Figure()
        fig_reviews.add_trace(go.Bar(
            x=review_distribution.index,
            y=review_distribution.values,
            marker=dict(
                color=review_distribution.index,
                colorscale=[[0, '#ef4444'], [0.5, '#f59e0b'], [1, '#10b981']],
                cmin=1,
                cmax=5
            ),
            text=review_distribution.values,
            textposition='outside'
        ))
        
        fig_reviews.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Distribuição de Avaliações",
            xaxis_title="Nota",
            yaxis_title="Quantidade",
            showlegend=False
        )
        
        st.plotly_chart(fig_reviews, use_container_width=True)
    
    with col2:
        # Cálculo NPS
        nps_score = calculate_nps(df)
        
        # Gauge NPS
        fig_nps = go.Figure(go.Indicator(
            mode="gauge+number",
            value=nps_score,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Net Promoter Score"},
            gauge={
                'axis': {'range': [-100, 100]},
                'bar': {'color': "#667eea" if nps_score > 0 else "#ef4444"},
                'steps': [
                    {'range': [-100, 0], 'color': "rgba(239, 68, 68, 0.3)"},
                    {'range': [0, 50], 'color': "rgba(245, 158, 11, 0.3)"},
                    {'range': [50, 100], 'color': "rgba(16, 185, 129, 0.3)"}
                ],
                'threshold': {
                    'line': {'color': "white", 'width': 4},
                    'thickness': 0.75,
                    'value': 70
                }
            }
        ))
        
        fig_nps.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            annotations=[dict(
                text=f"{'Excelente' if nps_score > 70 else 'Bom' if nps_score > 30 else 'Precisa Melhorar'}",
                x=0.5, y=0.2,
                font=dict(size=16),
                showarrow=False
            )]
        )
        
        st.plotly_chart(fig_nps, use_container_width=True)
    
    # Análise por categoria
    st.markdown("##### 📊 Satisfação por Categoria de Produto")
    
    if 'product_category_name_english' in df.columns and not sentiment_percentages.empty:
        # Preparar dados para visualização
        sentiment_data = sentiment_percentages.reset_index()
        sentiment_data = sentiment_data.melt(
            id_vars=['product_category_name_english'],
            value_vars=['Positivo', 'Neutro', 'Negativo'],
            var_name='Sentimento',
            value_name='Percentual'
        )
        
        # Top 10 categorias por volume
        top_categories = df['product_category_name_english'].value_counts().head(10).index
        sentiment_data_filtered = sentiment_data[sentiment_data['product_category_name_english'].isin(top_categories)]
        
        fig_sentiment = go.Figure()
        
        colors = {'Positivo': '#10b981', 'Neutro': '#f59e0b', 'Negativo': '#ef4444'}
        
        for sentiment in ['Positivo', 'Neutro', 'Negativo']:
            data = sentiment_data_filtered[sentiment_data_filtered['Sentimento'] == sentiment]
            fig_sentiment.add_trace(go.Bar(
                x=data['product_category_name_english'],
                y=data['Percentual'],
                name=sentiment,
                marker_color=colors[sentiment]
            ))
        
        fig_sentiment.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Análise de Sentimento por Categoria",
            xaxis_title="Categoria",
            yaxis_title="Percentual (%)",
            barmode='stack',
            xaxis_tickangle=-45
        )
        
        st.plotly_chart(fig_sentiment, use_container_width=True)
        
        # Alerta para categorias problemáticas
        if problematic_categories:
            st.warning(f"""
            ⚠️ **Categorias que precisam de atenção** (>20% avaliações negativas):
            {', '.join(problematic_categories[:5])}
            """)
    
    # Evolução temporal do NPS
    st.markdown("##### 📈 Evolução do NPS ao Longo do Tempo")
    
    # Calcular NPS mensal
    df['month'] = df['order_purchase_timestamp'].dt.to_period('M')
    monthly_nps = []
    
    for month in df['month'].unique():
        month_data = df[df['month'] == month]
        if len(month_data) > 10:  # Mínimo de avaliações para calcular
            month_nps = calculate_nps(month_data)
            monthly_nps.append({
                'month': month,
                'nps': month_nps,
                'count': len(month_data)
            })
    
    if monthly_nps:
        nps_df = pd.DataFrame(monthly_nps).sort_values('month')
        
        fig_nps_evolution = go.Figure()
        
        fig_nps_evolution.add_trace(go.Scatter(
            x=nps_df['month'].astype(str),
            y=nps_df['nps'],
            mode='lines+markers',
            line=dict(color='#667eea', width=3),
            marker=dict(size=10),
            name='NPS'
        ))
        
        # Adicionar linha de referência
        fig_nps_evolution.add_hline(
            y=70,
            line_dash="dash",
            line_color="green",
            annotation_text="Meta: 70"
        )
        
        fig_nps_evolution.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Mês",
            yaxis_title="NPS Score",
            showlegend=False
        )
        
        st.plotly_chart(fig_nps_evolution, use_container_width=True)
    
    # Recomendações finais
    st.markdown("##### 💡 Recomendações para Melhorar a Satisfação")
    
    recommendations = [
        "Implementar programa de follow-up pós-venda para coletar mais feedback",
        "Criar processo de resolução rápida para clientes insatisfeitos",
        "Desenvolver programa de benefícios para promotores (NPS 9-10)",
        "Focar em melhorias nas categorias com alta taxa de avaliações negativas",
        "Implementar chatbot para suporte 24/7 e reduzir tempo de resposta"
    ]
    
    for i, rec in enumerate(recommendations, 1):
        st.markdown(f"{i}. {rec}")

# Função principal para ser chamada do app.py
if __name__ == "__main__":
    render_customer_page()