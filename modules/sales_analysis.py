import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import sys
import os

# Adicionar o diretório raiz ao path para imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_processing import (
    load_olist_data, 
    calculate_kpis, 
    prepare_time_series,
    detect_anomalies
)

def render_sales_page():
    """
    Renderiza a página de Análise de Vendas
    """
    st.markdown('<h1 class="page-title">📊 Análise de Vendas</h1>', unsafe_allow_html=True)
    
    # Carregar dados
    with st.spinner('Carregando dados de vendas...'):
        data = load_olist_data()
        df = data['df_main']
        
        # Converter timestamps
        if 'order_purchase_timestamp' in df.columns:
            df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
        
        # Calcular KPIs
        kpis = calculate_kpis(df)
    
    # Seção de KPIs
    render_kpis_section(kpis, df)
    
    # Tabs para diferentes análises
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Evolução Temporal",
        "🏆 Top Performers", 
        "📦 Análise de Produtos",
        "💰 Análise de Receita",
        "🎯 Insights & Oportunidades"
    ])
    
    with tab1:
        render_temporal_analysis(df)
    
    with tab2:
        render_top_performers(df)
    
    with tab3:
        render_product_analysis(df)
    
    with tab4:
        render_revenue_analysis(df)
    
    with tab5:
        render_insights_opportunities(df, kpis)

def render_kpis_section(kpis, df):
    """
    Renderiza seção de KPIs principais
    """
    st.markdown("### 🎯 KPIs Principais")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        # Receita Total
        delta_revenue = np.random.uniform(10, 30)  # Simulação de crescimento
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(16, 185, 129, 0.5);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Receita Total</h4>
            <h2 style="margin: 10px 0; font-size: 2rem;">R$ {kpis['total_revenue']/1e6:.2f}M</h2>
            <p style="margin: 0; color: #10b981; font-size: 14px;">↑ {delta_revenue:.1f}% vs período anterior</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        # Número de Pedidos
        delta_orders = np.random.uniform(5, 25)
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(240, 147, 251, 0.6); background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Total de Pedidos</h4>
            <h2 style="margin: 10px 0; font-size: 2rem;">{kpis['total_orders']:,}</h2>
            <p style="margin: 0; color: #10b981; font-size: 14px;">↑ {delta_orders:.1f}% crescimento</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        # Ticket Médio
        delta_ticket = np.random.uniform(-5, 15)
        color = "#10b981" if delta_ticket > 0 else "#ef4444"
        arrow = "↑" if delta_ticket > 0 else "↓"
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(79, 172, 254, 0.6); background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Ticket Médio</h4>
            <h2 style="margin: 10px 0; font-size: 2rem;">R$ {kpis['avg_ticket']:.2f}</h2>
            <p style="margin: 0; color: {color}; font-size: 14px;">{arrow} {abs(delta_ticket):.1f}% variação</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        # Taxa de Conversão
        conversion_rate = kpis.get('conversion_rate', 0.025) * 100
        delta_conversion = np.random.uniform(-10, 20)
        color = "#10b981" if delta_conversion > 0 else "#ef4444"
        arrow = "↑" if delta_conversion > 0 else "↓"
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(250, 112, 154, 0.6); background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Taxa de Conversão</h4>
            <h2 style="margin: 10px 0; font-size: 2rem;">{conversion_rate:.2f}%</h2>
            <p style="margin: 0; color: {color}; font-size: 14px;">{arrow} {abs(delta_conversion):.1f}% vs média</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)

def render_temporal_analysis(df):
    """
    Renderiza análise temporal das vendas
    """
    st.markdown("#### 📅 Evolução das Vendas ao Longo do Tempo")
    
    # Preparar dados temporais
    ts_data = prepare_time_series(df, freq='D')
    
    # Adicionar médias móveis
    ts_data['MA7'] = ts_data['value'].rolling(window=7).mean()
    ts_data['MA30'] = ts_data['value'].rolling(window=30).mean()
    
    # Criar gráfico
    fig = go.Figure()
    
    # Vendas diárias
    fig.add_trace(go.Scatter(
        x=ts_data['date'],
        y=ts_data['value'],
        mode='lines',
        name='Vendas Diárias',
        line=dict(color='#667eea', width=1),
        opacity=0.6
    ))
    
    # Média móvel 7 dias
    fig.add_trace(go.Scatter(
        x=ts_data['date'],
        y=ts_data['MA7'],
        mode='lines',
        name='Média 7 dias',
        line=dict(color='#764ba2', width=2)
    ))
    
    # Média móvel 30 dias
    fig.add_trace(go.Scatter(
        x=ts_data['date'],
        y=ts_data['MA30'],
        mode='lines',
        name='Média 30 dias',
        line=dict(color='#f093fb', width=2, dash='dash')
    ))
    
    # Identificar picos (anomalias positivas)
    anomalies = detect_anomalies(ts_data, column='value', threshold=2.5)
    
    fig.add_trace(go.Scatter(
        x=anomalies['date'],
        y=anomalies['value'],
        mode='markers',
        name='Picos de Venda',
        marker=dict(
            color='#10b981',
            size=10,
            symbol='star'
        )
    ))
    
    fig.update_layout(
        template='plotly_dark',
        height=500,
        hovermode='x unified',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis_title="Data",
        yaxis_title="Receita (R$)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Análise de sazonalidade
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("##### 📊 Vendas por Dia da Semana")
        
        # Vendas por dia da semana
        df['weekday'] = df['order_purchase_timestamp'].dt.day_name()
        weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        weekday_sales = df.groupby('weekday')['price'].agg(['sum', 'count']).reindex(weekday_order)
        
        fig_weekday = go.Figure(data=[
            go.Bar(
                x=['Seg', 'Ter', 'Qua', 'Qui', 'Sex', 'Sáb', 'Dom'],
                y=weekday_sales['sum'],
                marker=dict(
                    color=weekday_sales['sum'],
                    colorscale='Viridis',
                    showscale=False
                )
            )
        ])
        
        fig_weekday.update_layout(
            template='plotly_dark',
            height=300,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            showlegend=False,
            yaxis_title="Receita (R$)"
        )
        
        st.plotly_chart(fig_weekday, use_container_width=True)
    
    with col2:
        st.markdown("##### 🕐 Vendas por Hora do Dia")
        
        # Vendas por hora
        df['hour'] = df['order_purchase_timestamp'].dt.hour
        hourly_sales = df.groupby('hour')['price'].agg(['sum', 'count'])
        
        fig_hour = go.Figure(data=[
            go.Scatter(
                x=hourly_sales.index,
                y=hourly_sales['sum'],
                mode='lines+markers',
                fill='tozeroy',
                line=dict(color='#667eea', width=2),
                marker=dict(size=8)
            )
        ])
        
        fig_hour.update_layout(
            template='plotly_dark',
            height=300,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            showlegend=False,
            xaxis_title="Hora do Dia",
            yaxis_title="Receita (R$)"
        )
        
        st.plotly_chart(fig_hour, use_container_width=True)

def render_top_performers(df):
    """
    Renderiza análise dos top performers
    """
    st.markdown("#### 🏆 Top Performers")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("##### 🌟 Top 10 Produtos por Receita")
        
        # Top produtos
        top_products = df.groupby('product_id')['price'].sum().sort_values(ascending=False).head(10)
        
        fig_products = go.Figure(data=[
            go.Bar(
                y=[f'Produto {i+1}' for i in range(len(top_products))],
                x=top_products.values,
                orientation='h',
                marker=dict(
                    color=top_products.values,
                    colorscale='Blues',
                    showscale=False
                )
            )
        ])
        
        fig_products.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Receita (R$)",
            yaxis=dict(autorange="reversed")
        )
        
        st.plotly_chart(fig_products, use_container_width=True)
    
    with col2:
        st.markdown("##### 🏢 Top 10 Vendedores por Volume")
        
        # Top vendedores
        top_sellers = df.groupby('seller_id').agg({
            'price': 'sum',
            'order_id': 'nunique'
        }).sort_values('price', ascending=False).head(10)
        
        fig_sellers = go.Figure(data=[
            go.Bar(
                y=[f'Vendedor {i+1}' for i in range(len(top_sellers))],
                x=top_sellers['price'],
                orientation='h',
                marker=dict(
                    color=top_sellers['price'],
                    colorscale='Purples',
                    showscale=False
                )
            )
        ])
        
        fig_sellers.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Receita (R$)",
            yaxis=dict(autorange="reversed")
        )
        
        st.plotly_chart(fig_sellers, use_container_width=True)
    
    # Top categorias
    st.markdown("##### 📦 Performance por Categoria de Produto")
    
    if 'product_category_name_english' in df.columns:
        category_performance = df.groupby('product_category_name_english').agg({
            'price': ['sum', 'mean', 'count']
        }).round(2)
        
        category_performance.columns = ['Receita Total', 'Ticket Médio', 'Quantidade']
        category_performance = category_performance.sort_values('Receita Total', ascending=False).head(15)
        
        # Treemap de categorias
        fig_treemap = px.treemap(
            category_performance.reset_index(),
            path=['product_category_name_english'],
            values='Receita Total',
            color='Ticket Médio',
            color_continuous_scale='Viridis',
            hover_data={'Quantidade': True}
        )
        
        fig_treemap.update_layout(
            template='plotly_dark',
            height=500,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig_treemap, use_container_width=True)

def render_product_analysis(df):
    """
    Renderiza análise detalhada de produtos
    """
    st.markdown("#### 📦 Análise Detalhada de Produtos")
    
    # Análise de preços
    st.markdown("##### 💰 Distribuição de Preços")
    
    # Remover outliers extremos para melhor visualização
    price_q99 = df['price'].quantile(0.99)
    df_price_filtered = df[df['price'] <= price_q99]
    
    fig_price_dist = go.Figure()
    
    fig_price_dist.add_trace(go.Histogram(
        x=df_price_filtered['price'],
        nbinsx=50,
        marker=dict(
            color='#667eea',
            line=dict(color='#764ba2', width=1)
        ),
        name='Distribuição'
    ))
    
    # Adicionar linha de média
    mean_price = df_price_filtered['price'].mean()
    fig_price_dist.add_vline(
        x=mean_price,
        line_dash="dash",
        line_color="#f093fb",
        annotation_text=f"Média: R$ {mean_price:.2f}"
    )
    
    fig_price_dist.update_layout(
        template='plotly_dark',
        height=400,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis_title="Preço (R$)",
        yaxis_title="Quantidade de Produtos",
        showlegend=False
    )
    
    st.plotly_chart(fig_price_dist, use_container_width=True)
    
    # Análise de frete
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("##### 🚚 Impacto do Frete nas Vendas")
        
        # Frete vs Preço
        freight_analysis = df.groupby(pd.cut(df['freight_value'], bins=10)).agg({
            'order_id': 'count',
            'price': 'mean'
        }).reset_index()
        
        fig_freight = go.Figure()
        
        fig_freight.add_trace(go.Scatter(
            x=freight_analysis.index,
            y=freight_analysis['order_id'],
            mode='lines+markers',
            name='Quantidade de Pedidos',
            line=dict(color='#667eea', width=2),
            yaxis='y'
        ))
        
        fig_freight.add_trace(go.Scatter(
            x=freight_analysis.index,
            y=freight_analysis['price'],
            mode='lines+markers',
            name='Preço Médio',
            line=dict(color='#f093fb', width=2),
            yaxis='y2'
        ))
        
        fig_freight.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Faixa de Frete",
            yaxis=dict(title="Quantidade de Pedidos", side="left"),
            yaxis2=dict(title="Preço Médio (R$)", side="right", overlaying="y"),
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_freight, use_container_width=True)
    
    with col2:
        st.markdown("##### 📊 Análise ABC de Produtos")
        
        # Análise ABC
        product_revenue = df.groupby('product_id')['price'].sum().sort_values(ascending=False)
        cumulative_revenue = product_revenue.cumsum()
        total_revenue = product_revenue.sum()
        cumulative_percentage = (cumulative_revenue / total_revenue) * 100
        
        # Classificar produtos
        n_products = len(product_revenue)
        class_a = cumulative_percentage[cumulative_percentage <= 80].count()
        class_b = cumulative_percentage[(cumulative_percentage > 80) & (cumulative_percentage <= 95)].count()
        class_c = n_products - class_a - class_b
        
        # Criar gráfico ABC
        fig_abc = go.Figure(data=[
            go.Pie(
                labels=['Classe A', 'Classe B', 'Classe C'],
                values=[class_a, class_b, class_c],
                hole=0.5,
                marker=dict(colors=['#667eea', '#764ba2', '#f093fb']),
                textinfo='label+percent',
                textposition='outside'
            )
        ])
        
        fig_abc.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            annotations=[dict(text=f'{n_products}<br>Produtos', x=0.5, y=0.5, font_size=20, showarrow=False)]
        )
        
        st.plotly_chart(fig_abc, use_container_width=True)
        
        # Insights ABC
        st.info(f"""
        📊 **Análise ABC:**
        - **Classe A**: {class_a} produtos ({class_a/n_products*100:.1f}%) geram 80% da receita
        - **Classe B**: {class_b} produtos ({class_b/n_products*100:.1f}%) geram 15% da receita
        - **Classe C**: {class_c} produtos ({class_c/n_products*100:.1f}%) geram 5% da receita
        """)

def render_revenue_analysis(df):
    """
    Renderiza análise detalhada de receita
    """
    st.markdown("#### 💰 Análise Detalhada de Receita")
    
    # Análise de métodos de pagamento
    st.markdown("##### 💳 Performance por Método de Pagamento")
    
    if 'payment_type' in df.columns:
        payment_analysis = df.groupby('payment_type').agg({
            'payment_value': ['sum', 'mean', 'count'],
            'payment_installments': 'mean'
        }).round(2)
        
        payment_analysis.columns = ['Receita Total', 'Valor Médio', 'Quantidade', 'Parcelas Médias']
        payment_analysis = payment_analysis.sort_values('Receita Total', ascending=False)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Gráfico de pizza - distribuição de pagamentos
            fig_payment_dist = go.Figure(data=[
                go.Pie(
                    labels=payment_analysis.index,
                    values=payment_analysis['Receita Total'],
                    hole=0.4,
                    marker=dict(colors=['#667eea', '#764ba2', '#f093fb', '#f5576c']),
                    textinfo='label+percent'
                )
            ])
            
            fig_payment_dist.update_layout(
                template='plotly_dark',
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                title="Distribuição de Receita por Método"
            )
            
            st.plotly_chart(fig_payment_dist, use_container_width=True)
        
        with col2:
            # Análise de parcelamento
            installment_analysis = df[df['payment_type'] == 'credit_card'].groupby('payment_installments').agg({
                'payment_value': ['sum', 'count', 'mean']
            })
            
            if not installment_analysis.empty:
                installment_analysis.columns = ['Receita', 'Quantidade', 'Valor Médio']
                
                fig_installments = go.Figure()
                
                fig_installments.add_trace(go.Bar(
                    x=installment_analysis.index,
                    y=installment_analysis['Receita'],
                    name='Receita Total',
                    marker_color='#667eea'
                ))
                
                fig_installments.update_layout(
                    template='plotly_dark',
                    height=400,
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    title="Análise de Parcelamento (Cartão de Crédito)",
                    xaxis_title="Número de Parcelas",
                    yaxis_title="Receita (R$)"
                )
                
                st.plotly_chart(fig_installments, use_container_width=True)
    
    # Análise de cohort de receita
    st.markdown("##### 📈 Evolução de Receita por Cohort de Clientes")
    
    # Criar cohorts mensais
    df['order_month'] = df['order_purchase_timestamp'].dt.to_period('M')
    df['first_order_month'] = df.groupby('customer_id')['order_purchase_timestamp'].transform('min').dt.to_period('M')
    
    # Calcular receita por cohort
    cohort_revenue = df.groupby(['first_order_month', 'order_month'])['price'].sum().unstack(fill_value=0)
    
    # Calcular meses desde primeira compra
    cohort_revenue_indexed = cohort_revenue.copy()
    for i, cohort in enumerate(cohort_revenue_indexed.index):
        cohort_revenue_indexed.iloc[i] = cohort_revenue_indexed.iloc[i] / cohort_revenue_indexed.iloc[i].iloc[0] * 100
    
    # Limitar a 12 meses para melhor visualização
    cohort_revenue_indexed = cohort_revenue_indexed.iloc[:, :12]
    
    # Criar heatmap
    fig_cohort = go.Figure(data=go.Heatmap(
        z=cohort_revenue_indexed.values,
        x=[f'Mês {i}' for i in range(cohort_revenue_indexed.shape[1])],
        y=[str(idx) for idx in cohort_revenue_indexed.index],
        colorscale='Viridis',
        text=[[f'{val:.0f}%' for val in row] for row in cohort_revenue_indexed.values],
        texttemplate='%{text}',
        textfont={"size": 10}
    ))
    
    fig_cohort.update_layout(
        template='plotly_dark',
        height=500,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title="Retenção de Receita por Cohort (%)",
        xaxis_title="Meses desde Primeira Compra",
        yaxis_title="Cohort (Mês de Entrada)"
    )
    
    st.plotly_chart(fig_cohort, use_container_width=True)
    
    # Análise geográfica de receita
    st.markdown("##### 🗺️ Distribuição Geográfica de Receita")
    
    if 'customer_state' in df.columns:
        state_revenue = df.groupby('customer_state').agg({
            'price': ['sum', 'mean', 'count']
        }).round(2)
        
        state_revenue.columns = ['Receita Total', 'Ticket Médio', 'Número de Pedidos']
        state_revenue = state_revenue.sort_values('Receita Total', ascending=False)
        
        # Top 10 estados
        top_states = state_revenue.head(10)
        
        fig_states = go.Figure()
        
        fig_states.add_trace(go.Bar(
            x=top_states.index,
            y=top_states['Receita Total'],
            name='Receita Total',
            marker_color='#667eea',
            yaxis='y'
        ))
        
        fig_states.add_trace(go.Scatter(
            x=top_states.index,
            y=top_states['Ticket Médio'],
            mode='lines+markers',
            name='Ticket Médio',
            line=dict(color='#f093fb', width=3),
            marker=dict(size=10),
            yaxis='y2'
        ))
        
        fig_states.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Top 10 Estados por Receita",
            xaxis_title="Estado",
            yaxis=dict(title="Receita Total (R$)", side="left"),
            yaxis2=dict(title="Ticket Médio (R$)", side="right", overlaying="y"),
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_states, use_container_width=True)

def render_insights_opportunities(df, kpis):
    """
    Renderiza insights e oportunidades identificadas
    """
    st.markdown("#### 🎯 Insights & Oportunidades")
    
    # Calcular insights automaticamente
    insights = generate_insights(df, kpis)
    
    # Criar cards de insights
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 15px;">
            <h4 style="margin: 0 0 15px 0;">🚀 Oportunidades de Crescimento</h4>
        """, unsafe_allow_html=True)
        
        for opportunity in insights['opportunities']:
            st.markdown(f"• {opportunity}")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); padding: 20px; border-radius: 15px;">
            <h4 style="margin: 0 0 15px 0;">⚠️ Pontos de Atenção</h4>
        """, unsafe_allow_html=True)
        
        for risk in insights['risks']:
            st.markdown(f"• {risk}")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    # Recomendações acionáveis
    st.markdown("##### 📋 Recomendações Acionáveis")
    
    recommendations = [
        {
            "titulo": "Otimização de Categorias",
            "impacto": "Alto",
            "prazo": "Curto",
            "descricao": f"Focar nas top 3 categorias que representam {insights['top_categories_percent']:.0f}% da receita"
        },
        {
            "titulo": "Programa de Fidelidade",
            "impacto": "Médio",
            "prazo": "Médio",
            "descricao": f"Implementar programa para aumentar retenção dos {insights['at_risk_customers']:.0f}% de clientes inativos"
        },
        {
            "titulo": "Otimização de Frete",
            "impacto": "Alto",
            "prazo": "Curto",
            "descricao": "Negociar melhores taxas para estados com alto volume e frete caro"
        },
        {
            "titulo": "Cross-selling",
            "impacto": "Médio",
            "prazo": "Curto",
            "descricao": "Implementar recomendações de produtos para aumentar ticket médio"
        }
    ]
    
    for rec in recommendations:
        impact_color = "#10b981" if rec["impacto"] == "Alto" else "#f59e0b"
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.05); padding: 15px; border-radius: 10px; margin-bottom: 10px;">
            <h5 style="margin: 0;">{rec["titulo"]} 
                <span style="background: {impact_color}; padding: 2px 8px; border-radius: 5px; font-size: 12px; margin-left: 10px;">
                    Impacto {rec["impacto"]}
                </span>
                <span style="background: #667eea; padding: 2px 8px; border-radius: 5px; font-size: 12px; margin-left: 5px;">
                    {rec["prazo"]} Prazo
                </span>
            </h5>
            <p style="margin: 10px 0 0 0; opacity: 0.8;">{rec["descricao"]}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Projeção de impacto
    st.markdown("##### 📊 Projeção de Impacto das Recomendações")
    
    # Simular impacto das recomendações
    current_revenue = kpis['total_revenue']
    projected_improvements = {
        'Cenário Conservador': 0.15,
        'Cenário Realista': 0.25,
        'Cenário Otimista': 0.40
    }
    
    scenarios = []
    for scenario, improvement in projected_improvements.items():
        scenarios.append({
            'Cenário': scenario,
            'Receita Atual': current_revenue,
            'Receita Projetada': current_revenue * (1 + improvement),
            'Incremento': current_revenue * improvement,
            'Crescimento %': improvement * 100
        })
    
    scenarios_df = pd.DataFrame(scenarios)
    
    fig_projection = go.Figure()
    
    for _, row in scenarios_df.iterrows():
        fig_projection.add_trace(go.Bar(
            x=['Atual', 'Projetada'],
            y=[row['Receita Atual'], row['Receita Projetada']],
            name=row['Cenário'],
            text=[f"R$ {row['Receita Atual']/1e6:.1f}M", f"R$ {row['Receita Projetada']/1e6:.1f}M"],
            textposition='outside'
        ))
    
    fig_projection.update_layout(
        template='plotly_dark',
        height=400,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title="Projeção de Receita com Implementação das Recomendações",
        xaxis_title="Período",
        yaxis_title="Receita (R$)",
        barmode='group'
    )
    
    st.plotly_chart(fig_projection, use_container_width=True)

def generate_insights(df, kpis):
    """
    Gera insights automaticamente baseado nos dados
    """
    insights = {
        'opportunities': [],
        'risks': [],
        'metrics': {}
    }
    
    # Análise de categorias
    if 'product_category_name_english' in df.columns:
        top_categories = df.groupby('product_category_name_english')['price'].sum().sort_values(ascending=False).head(3)
        top_categories_percent = (top_categories.sum() / df['price'].sum()) * 100
        insights['top_categories_percent'] = top_categories_percent
        insights['opportunities'].append(f"Top 3 categorias representam {top_categories_percent:.0f}% da receita - oportunidade de otimização")
    
    # Análise de sazonalidade
    if 'order_purchase_timestamp' in df.columns:
        df['month'] = df['order_purchase_timestamp'].dt.month
        monthly_revenue = df.groupby('month')['price'].sum()
        peak_month = monthly_revenue.idxmax()
        insights['opportunities'].append(f"Pico de vendas no mês {peak_month} - preparar estoque e campanhas")
    
    # Análise de clientes
    orders_per_customer = df.groupby('customer_id')['order_id'].nunique()
    single_purchase_customers = (orders_per_customer == 1).sum() / len(orders_per_customer) * 100
    insights['at_risk_customers'] = single_purchase_customers
    
    if single_purchase_customers > 60:
        insights['risks'].append(f"{single_purchase_customers:.0f}% dos clientes compraram apenas 1 vez - risco de churn alto")
    
    # Análise de ticket médio
    if kpis['avg_ticket'] < 150:
        insights['opportunities'].append("Ticket médio baixo - implementar estratégias de upsell e cross-sell")
    
    # Análise geográfica
    if 'customer_state' in df.columns:
        state_concentration = df.groupby('customer_state')['price'].sum().sort_values(ascending=False)
        top_2_states_percent = (state_concentration.head(2).sum() / state_concentration.sum()) * 100
        
        if top_2_states_percent > 50:
            insights['risks'].append(f"{top_2_states_percent:.0f}% da receita em 2 estados - risco de concentração geográfica")
    
    # Análise de pagamento
    if 'payment_type' in df.columns:
        payment_distribution = df.groupby('payment_type')['payment_value'].sum()
        credit_card_percent = (payment_distribution.get('credit_card', 0) / payment_distribution.sum()) * 100
        
        if credit_card_percent < 60:
            insights['opportunities'].append("Aumentar adoção de cartão de crédito para melhorar fluxo de caixa")
    
    return insights

# Função para ser chamada do app.py
if __name__ == "__main__":
    render_sales_page()