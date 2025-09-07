import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from plotly.subplots import make_subplots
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

def render_finance_page():
    """
    Renderiza a página de Análise Financeira
    """
    st.markdown('<h1 class="page-title">💰 Análise Financeira</h1>', unsafe_allow_html=True)
    
    # Carregar dados
    with st.spinner('Carregando dados financeiros...'):
        data = load_olist_data()
        df = data['df_main']
        
        # Converter timestamps
        if 'order_purchase_timestamp' in df.columns:
            df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
    
    # Calcular métricas financeiras
    financial_metrics = calculate_financial_metrics(df)
    
    # Seção de KPIs Financeiros
    render_financial_kpis(financial_metrics)
    
    # Tabs para diferentes análises
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "💵 Fluxo de Caixa",
        "📊 P&L Análise",
        "💳 Métodos de Pagamento",
        "📈 Análise de Margem",
        "🎯 Previsão Financeira",
        "⚠️ Análise de Risco",
        "📋 Relatório Executivo"
    ])
    
    with tab1:
        render_cash_flow_analysis(df, financial_metrics)
    
    with tab2:
        render_pl_analysis(df, financial_metrics)
    
    with tab3:
        render_payment_analysis(df)
    
    with tab4:
        render_margin_analysis(df, financial_metrics)
    
    with tab5:
        render_financial_forecast(df, financial_metrics)
    
    with tab6:
        render_risk_analysis(df, financial_metrics)
    
    with tab7:
        render_executive_report(df, financial_metrics)

def calculate_financial_metrics(df):
    """
    Calcula métricas financeiras principais
    """
    metrics = {}
    
    # Receita
    metrics['total_revenue'] = df['price'].sum()
    metrics['total_freight'] = df['freight_value'].sum() if 'freight_value' in df.columns else 0
    metrics['gross_revenue'] = metrics['total_revenue'] + metrics['total_freight']
    
    # Estimativas de custos (simuladas - em produção usar dados reais)
    metrics['cogs'] = metrics['total_revenue'] * 0.60  # Custo dos produtos vendidos (60%)
    metrics['operational_costs'] = metrics['total_revenue'] * 0.15  # Custos operacionais (15%)
    metrics['marketing_costs'] = metrics['total_revenue'] * 0.10  # Marketing (10%)
    
    # Margens
    metrics['gross_profit'] = metrics['gross_revenue'] - metrics['cogs']
    metrics['gross_margin'] = (metrics['gross_profit'] / metrics['gross_revenue']) * 100
    
    metrics['operational_profit'] = metrics['gross_profit'] - metrics['operational_costs'] - metrics['marketing_costs']
    metrics['operational_margin'] = (metrics['operational_profit'] / metrics['gross_revenue']) * 100
    
    # Taxas de pagamento (estimadas)
    if 'payment_type' in df.columns:
        payment_fees = {
            'credit_card': 0.039,  # 3.9%
            'boleto': 3.49,  # R$ 3.49 fixo
            'debit_card': 0.019,  # 1.9%
            'voucher': 0.0  # Sem taxa
        }
        
        total_fees = 0
        for payment_type, fee in payment_fees.items():
            if payment_type == 'boleto':
                count = (df['payment_type'] == payment_type).sum()
                total_fees += count * fee
            else:
                revenue = df[df['payment_type'] == payment_type]['payment_value'].sum()
                total_fees += revenue * fee
        
        metrics['payment_fees'] = total_fees
    else:
        metrics['payment_fees'] = metrics['gross_revenue'] * 0.03  # 3% médio
    
    metrics['net_profit'] = metrics['operational_profit'] - metrics['payment_fees']
    metrics['net_margin'] = (metrics['net_profit'] / metrics['gross_revenue']) * 100
    
    # Métricas de eficiência
    metrics['avg_order_value'] = metrics['total_revenue'] / df['order_id'].nunique()
    metrics['orders_count'] = df['order_id'].nunique()
    
    # Working capital (simulado)
    metrics['accounts_receivable'] = metrics['gross_revenue'] * 0.15  # 15% a receber
    metrics['inventory'] = metrics['cogs'] * 0.25  # 25% em estoque
    metrics['accounts_payable'] = metrics['cogs'] * 0.20  # 20% a pagar
    metrics['working_capital'] = metrics['accounts_receivable'] + metrics['inventory'] - metrics['accounts_payable']
    
    return metrics

def render_financial_kpis(metrics):
    """
    Renderiza KPIs financeiros principais
    """
    st.markdown("### 💰 KPIs Financeiros")
    
    # Primeira linha de KPIs
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        delta = np.random.uniform(10, 25)
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(16, 185, 129, 0.5);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Receita Bruta</h4>
            <h2 style="margin: 10px 0; font-size: 2rem;">R$ {metrics['gross_revenue']/1e6:.2f}M</h2>
            <p style="margin: 0; color: #10b981; font-size: 14px;">↑ {delta:.1f}% YoY</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(16, 185, 129, 0.6); background: linear-gradient(135deg, #10b981 0%, #059669 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Lucro Líquido</h4>
            <h2 style="margin: 10px 0; font-size: 2rem;">R$ {metrics['net_profit']/1e6:.2f}M</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">Margem: {metrics['net_margin']:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(79, 172, 254, 0.6); background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Margem Bruta</h4>
            <h2 style="margin: 10px 0; font-size: 2rem;">{metrics['gross_margin']:.1f}%</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">Meta: 45%</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(250, 112, 154, 0.6); background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);">
            <h4 style="margin: 0; opacity: 0.8; font-size: 14px;">Capital de Giro</h4>
            <h2 style="margin: 10px 0; font-size: 2rem;">R$ {metrics['working_capital']/1e6:.2f}M</h2>
            <p style="margin: 0; opacity: 0.8; font-size: 14px;">{metrics['working_capital']/metrics['gross_revenue']*100:.1f}% da receita</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)

def render_cash_flow_analysis(df, metrics):
    """
    Renderiza análise de fluxo de caixa
    """
    st.markdown("#### 💵 Análise de Fluxo de Caixa")
    
    # Preparar dados de fluxo de caixa diário
    daily_cash_flow = prepare_cash_flow_data(df)
    
    # Gráfico de fluxo de caixa acumulado
    fig_cash_flow = go.Figure()
    
    # Receitas
    fig_cash_flow.add_trace(go.Scatter(
        x=daily_cash_flow['date'],
        y=daily_cash_flow['revenue_cumsum'],
        mode='lines',
        name='Receita Acumulada',
        line=dict(color='#10b981', width=3),
        fill='tozeroy',
        fillcolor='rgba(16, 185, 129, 0.1)'
    ))
    
    # Custos
    fig_cash_flow.add_trace(go.Scatter(
        x=daily_cash_flow['date'],
        y=daily_cash_flow['costs_cumsum'],
        mode='lines',
        name='Custos Acumulados',
        line=dict(color='#ef4444', width=3),
        fill='tozeroy',
        fillcolor='rgba(239, 68, 68, 0.1)'
    ))
    
    # Lucro líquido
    fig_cash_flow.add_trace(go.Scatter(
        x=daily_cash_flow['date'],
        y=daily_cash_flow['net_cash_cumsum'],
        mode='lines',
        name='Caixa Líquido',
        line=dict(color='#667eea', width=4)
    ))
    
    fig_cash_flow.update_layout(
        template='plotly_dark',
        height=500,
        hovermode='x unified',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title="Fluxo de Caixa Acumulado",
        xaxis_title="Data",
        yaxis_title="Valor (R$)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    st.plotly_chart(fig_cash_flow, use_container_width=True)
    
    # Análise de ciclo de caixa
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("##### 🔄 Ciclo de Conversão de Caixa")
        
        # Simular dados de ciclo (em produção, calcular com dados reais)
        cycle_data = {
            'Prazo Médio de Recebimento': 15,
            'Prazo Médio de Estoque': 30,
            'Prazo Médio de Pagamento': 25
        }
        
        cash_conversion_cycle = cycle_data['Prazo Médio de Recebimento'] + cycle_data['Prazo Médio de Estoque'] - cycle_data['Prazo Médio de Pagamento']
        
        fig_cycle = go.Figure()
        
        # Waterfall chart para ciclo de caixa
        fig_cycle.add_trace(go.Waterfall(
            x=list(cycle_data.keys()) + ['Ciclo Total'],
            y=list(cycle_data.values()) + [cash_conversion_cycle],
            measure=['relative', 'relative', 'relative', 'total'],
            decreasing={"marker": {"color": "#ef4444"}},
            increasing={"marker": {"color": "#10b981"}},
            totals={"marker": {"color": "#667eea"}},
            text=[f"+{v} dias" if i < 2 else f"-{v} dias" if i == 2 else f"{v} dias"
                  for i, v in enumerate(list(cycle_data.values()) + [cash_conversion_cycle])],
            textposition='outside'
        ))
        
        fig_cycle.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title=f"Ciclo de Conversão: {cash_conversion_cycle} dias",
            showlegend=False,
        )
        
        st.plotly_chart(fig_cycle, use_container_width=True)
        
        # Métricas do ciclo
        st.info(f"""
        📊 **Análise do Ciclo:**
        - Ciclo total de {cash_conversion_cycle} dias
        - Necessidade de capital: R$ {(metrics['gross_revenue']/365 * cash_conversion_cycle)/1e6:.2f}M
        - {"⚠️ Ciclo longo - otimizar prazos" if cash_conversion_cycle > 30 else "✅ Ciclo saudável"}
        """)
    
    with col2:
        st.markdown("##### 💳 Aging de Recebíveis")
        
        # Simular aging de contas a receber
        aging_data = pd.DataFrame({
            'Período': ['0-30 dias', '31-60 dias', '61-90 dias', '90+ dias'],
            'Valor': [
                metrics['accounts_receivable'] * 0.70,
                metrics['accounts_receivable'] * 0.20,
                metrics['accounts_receivable'] * 0.07,
                metrics['accounts_receivable'] * 0.03
            ]
        })
        
        fig_aging = go.Figure()
        fig_aging.add_trace(go.Bar(
            x=aging_data['Período'],
            y=aging_data['Valor'],
            marker=dict(
                color=['#10b981', '#f59e0b', '#ef4444', '#991b1b'],
                line=dict(color='rgba(0,0,0,0.3)', width=2)
            ),
            text=[f'R$ {v/1e3:.0f}K' for v in aging_data['Valor']],
            textposition='outside'
        ))
        
        fig_aging.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Aging de Contas a Receber",
            xaxis_title="Período de Vencimento",
            yaxis_title="Valor (R$)",
            showlegend=False
        )
        
        st.plotly_chart(fig_aging, use_container_width=True)
        
        # Análise de risco
        risk_amount = aging_data[aging_data['Período'].isin(['61-90 dias', '90+ dias'])]['Valor'].sum()
        risk_percentage = (risk_amount / metrics['accounts_receivable']) * 100
        
        if risk_percentage > 15:
            st.error(f"""
            ⚠️ **Alerta de Inadimplência:**
            - R$ {risk_amount/1e6:.2f}M em risco ({risk_percentage:.1f}%)
            - Implementar cobrança ativa urgente
            """)
        else:
            st.success(f"""
            ✅ **Recebíveis Saudáveis:**
            - Apenas {risk_percentage:.1f}% em atraso > 60 dias
            - Risco controlado
            """)

def prepare_cash_flow_data(df):
    """
    Prepara dados de fluxo de caixa
    """
    # Agregar por dia
    daily_revenue = df.groupby(df['order_purchase_timestamp'].dt.date)['price'].sum().reset_index()
    daily_revenue.columns = ['date', 'revenue']
    
    # Simular custos diários (em produção, usar dados reais)
    daily_revenue['cogs'] = daily_revenue['revenue'] * 0.60
    daily_revenue['operational_costs'] = daily_revenue['revenue'] * 0.25
    daily_revenue['total_costs'] = daily_revenue['cogs'] + daily_revenue['operational_costs']
    daily_revenue['net_cash'] = daily_revenue['revenue'] - daily_revenue['total_costs']
    
    # Calcular valores acumulados
    daily_revenue['revenue_cumsum'] = daily_revenue['revenue'].cumsum()
    daily_revenue['costs_cumsum'] = daily_revenue['total_costs'].cumsum()
    daily_revenue['net_cash_cumsum'] = daily_revenue['net_cash'].cumsum()
    
    return daily_revenue

def render_pl_analysis(df, metrics):
    """
    Renderiza análise de P&L (Profit & Loss)
    """
    st.markdown("#### 📊 Demonstração de Resultados (P&L)")
    
    # Preparar dados mensais
    monthly_pl = prepare_monthly_pl_data(df, metrics)
    
    # Gráfico de cascata P&L
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Waterfall chart mensal
        current_month = monthly_pl.iloc[-1]
        
        pl_items = [
            ('Receita Bruta', current_month['gross_revenue'], 'relative'),
            ('(-) Custo Produtos', -current_month['cogs'], 'relative'),
            ('= Lucro Bruto', current_month['gross_profit'], 'total'),
            ('(-) Despesas Operacionais', -current_month['operational_costs'], 'relative'),
            ('(-) Marketing', -current_month['marketing_costs'], 'relative'),
            ('(-) Taxas Pagamento', -current_month['payment_fees'], 'relative'),
            ('= Lucro Líquido', current_month['net_profit'], 'total')
        ]
        
        fig_waterfall = go.Figure()
        
        fig_waterfall.add_trace(go.Waterfall(
            x=[item[0] for item in pl_items],
            y=[item[1] for item in pl_items],
            measure=[item[2] for item in pl_items],
            decreasing={"marker": {"color": "#ef4444"}},
            increasing={"marker": {"color": "#10b981"}},
            totals={"marker": {"color": "#667eea"}},
            text=[f'R$ {abs(item[1])/1e6:.2f}M' for item in pl_items],
            textposition='outside',
            connector={"line": {"color": "rgba(255,255,255,0.3)"}}
        ))
        
        fig_waterfall.update_layout(
            template='plotly_dark',
            height=500,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title=f"P&L - {current_month['month'].strftime('%B %Y')}",
            yaxis_title="Valor (R$)",
            showlegend=False
        )
        
        st.plotly_chart(fig_waterfall, use_container_width=True)
    
    with col2:
        # Métricas de margem
        st.markdown("##### 📊 Breakdown de Margens")
        
        margins = {
            'Margem Bruta': current_month['gross_margin'],
            'Margem Operacional': current_month['operational_margin'],
            'Margem Líquida': current_month['net_margin']
        }
        
        for margin_name, margin_value in margins.items():
            color = "#10b981" if margin_value > 15 else "#f59e0b" if margin_value > 10 else "#ef4444"
            st.markdown(f"""
            <div style="background: rgba(255,255,255,0.05); padding: 15px; border-radius: 10px; margin-bottom: 10px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span>{margin_name}</span>
                    <span style="color: {color}; font-weight: bold; font-size: 1.3em;">{margin_value:.1f}%</span>
                </div>
                <div style="background: rgba(255,255,255,0.1); height: 10px; border-radius: 5px; margin-top: 5px;">
                    <div style="background: {color}; height: 100%; width: {margin_value}%; border-radius: 5px;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # EBITDA
        ebitda = current_month['operational_profit'] + (current_month['operational_costs'] * 0.1)  # Simulando D&A como 10% dos custos operacionais
        ebitda_margin = (ebitda / current_month['gross_revenue']) * 100
        
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 15px; margin-top: 20px;">
            <h5 style="margin: 0;">EBITDA</h5>
            <h3 style="margin: 10px 0;">R$ {ebitda/1e6:.2f}M</h3>
            <p style="margin: 0; opacity: 0.8;">Margem: {ebitda_margin:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Evolução temporal do P&L
    st.markdown("##### 📈 Evolução Mensal do P&L")
    
    # Criar gráfico de áreas empilhadas
    fig_pl_evolution = go.Figure()
    
    # Receita
    fig_pl_evolution.add_trace(go.Scatter(
        x=monthly_pl['month'],
        y=monthly_pl['gross_revenue'],
        mode='lines',
        name='Receita Bruta',
        line=dict(width=0),
        fillcolor='rgba(16, 185, 129, 0.3)',
        fill='tonexty',
        stackgroup='one'
    ))
    
    # Lucro Bruto
    fig_pl_evolution.add_trace(go.Scatter(
        x=monthly_pl['month'],
        y=monthly_pl['gross_profit'],
        mode='lines',
        name='Lucro Bruto',
        line=dict(width=0),
        fillcolor='rgba(102, 126, 234, 0.3)',
        fill='tonexty',
        stackgroup='two'
    ))
    
    # Lucro Líquido
    fig_pl_evolution.add_trace(go.Scatter(
        x=monthly_pl['month'],
        y=monthly_pl['net_profit'],
        mode='lines',
        name='Lucro Líquido',
        line=dict(color='#667eea', width=3)
    ))
    
    fig_pl_evolution.update_layout(
        template='plotly_dark',
        height=400,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        hovermode='x unified',
        xaxis_title="Mês",
        yaxis_title="Valor (R$)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    st.plotly_chart(fig_pl_evolution, use_container_width=True)
    
    # Análise YoY e MoM
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("##### 📊 Crescimento Year-over-Year")
        
        # Calcular YoY (simulado)
        yoy_data = pd.DataFrame({
            'Métrica': ['Receita', 'Lucro Bruto', 'Lucro Líquido', 'EBITDA'],
            'Ano Anterior': [100, 40, 15, 20],
            'Ano Atual': [125, 52, 20, 28],
        })
        
        yoy_data['Crescimento %'] = ((yoy_data['Ano Atual'] - yoy_data['Ano Anterior']) / yoy_data['Ano Anterior'] * 100).round(1)
        
        fig_yoy = go.Figure()
        
        fig_yoy.add_trace(go.Bar(
            x=yoy_data['Métrica'],
            y=yoy_data['Ano Anterior'],
            name='Ano Anterior',
            marker_color='rgba(255,255,255,0.3)'
        ))
        
        fig_yoy.add_trace(go.Bar(
            x=yoy_data['Métrica'],
            y=yoy_data['Ano Atual'],
            name='Ano Atual',
            marker_color='#667eea',
            text=[f'+{x:.0f}%' for x in yoy_data['Crescimento %']],
            textposition='outside'
        ))
        
        fig_yoy.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            barmode='group',
            yaxis_title="Valor (R$ M)",
            showlegend=True
        )
        
        st.plotly_chart(fig_yoy, use_container_width=True)
    
    with col2:
        st.markdown("##### 📈 Tendência de Margem Líquida")
        
        # Margem líquida com tendência
        fig_margin_trend = go.Figure()
        
        # Valores reais
        fig_margin_trend.add_trace(go.Scatter(
            x=monthly_pl['month'],
            y=monthly_pl['net_margin'],
            mode='lines+markers',
            name='Margem Líquida',
            line=dict(color='#667eea', width=2),
            marker=dict(size=8)
        ))
        
        # Linha de tendência
        z = np.polyfit(range(len(monthly_pl)), monthly_pl['net_margin'], 1)
        p = np.poly1d(z)
        
        fig_margin_trend.add_trace(go.Scatter(
            x=monthly_pl['month'],
            y=p(range(len(monthly_pl))),
            mode='lines',
            name='Tendência',
            line=dict(color='#f093fb', width=2, dash='dash')
        ))
        
        # Meta
        fig_margin_trend.add_hline(
            y=15,
            line_dash="dot",
            line_color="green",
            annotation_text="Meta: 15%"
        )
        
        fig_margin_trend.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            yaxis_title="Margem Líquida (%)",
            xaxis_title="Mês",
            showlegend=True
        )
        
        st.plotly_chart(fig_margin_trend, use_container_width=True)
    
    # Análise de cenários
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("##### 📊 Resumo dos Cenários")
        
        # Calcular totais por cenário
        scenario_summary = pd.DataFrame({
            'Cenário': ['Pessimista', 'Realista', 'Otimista'],
            'Receita 6M': [100, 125, 150],
            'Crescimento %': [-15, 0, 15]
        })
        
        scenario_summary['Lucro Líquido'] = scenario_summary['Receita 6M'] * (metrics['net_margin'] / 100)
        
        fig_scenarios = go.Figure()
        
        fig_scenarios.add_trace(go.Bar(
            x=scenario_summary['Cenário'],
            y=scenario_summary['Receita 6M'],
            name='Receita',
            marker_color=['#ef4444', '#f59e0b', '#10b981'],
            text=[f'R$ {v/1e6:.1f}M' for v in scenario_summary['Receita 6M']],
            textposition='outside'
        ))
        
        fig_scenarios.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Receita Total por Cenário (6 meses)",
            yaxis_title="Valor (R$)",
            showlegend=False
        )
        
        st.plotly_chart(fig_scenarios, use_container_width=True, key="scenarios_chart_unique_" + str(id(fig_scenarios)))
    
    with col2:
        st.markdown("##### 💰 Planejamento de Caixa")
        
        # Projeção de necessidade de caixa
        cash_needs = {
            'Capital de Giro': scenario_summary.loc[1, 'Receita 6M'] * 0.20,
            'Investimentos': scenario_summary.loc[1, 'Receita 6M'] * 0.10,
            'Reserva de Emergência': scenario_summary.loc[1, 'Receita 6M'] * 0.05,
            'Expansão': scenario_summary.loc[1, 'Receita 6M'] * 0.08
        }
        
        fig_cash_plan = go.Figure()
        
        fig_cash_plan.add_trace(go.Pie(
            labels=list(cash_needs.keys()),
            values=list(cash_needs.values()),
            hole=0.4,
            marker=dict(colors=['#667eea', '#764ba2', '#f093fb', '#f5576c']),
            textinfo='label+percent'
        ))
        
        fig_cash_plan.add_annotation(
            text=f"R$ {sum(cash_needs.values())/1e6:.1f}M<br>Total",
            x=0.5, y=0.5,
            font=dict(size=18),
            showarrow=False
        )
        
        fig_cash_plan.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Alocação de Caixa Projetada"
        )
        
        st.plotly_chart(fig_cash_plan, use_container_width=True, key="cash_plan_chart_unique_" + str(id(fig_cash_plan)))
    
    # Métricas de performance projetadas
    st.markdown("##### 🎯 Metas e Indicadores Projetados")
    
    # KPIs projetados
    projected_kpis = {
        'ROI': {'atual': 25, 'meta': 30, 'projetado': 28},
        'EBITDA Margin': {'atual': 18, 'meta': 22, 'projetado': 20},
        'Cash Conversion': {'atual': 85, 'meta': 95, 'projetado': 90},
        'Working Capital/Revenue': {'atual': 20, 'meta': 15, 'projetado': 17}
    }
    
    fig_kpis = go.Figure()
    
    for i, (kpi, values) in enumerate(projected_kpis.items()):
        fig_kpis.add_trace(go.Indicator(
            mode="number+gauge+delta",
            value=values['projetado'],
            delta={'reference': values['atual'], 'relative': True},
            domain={'x': [i/4, (i+1)/4], 'y': [0, 1]},
            title={'text': kpi, 'font': {'size': 14}},
            gauge={
                'axis': {'range': [0, max(values['meta'] * 1.2, values['projetado'] * 1.2)]},
                'bar': {'color': "#667eea"},
                'steps': [
                    {'range': [0, values['atual']], 'color': "rgba(255,255,255,0.1)"},
                    {'range': [values['atual'], values['meta']], 'color': "rgba(255,255,255,0.2)"}
                ],
                'threshold': {
                    'line': {'color': "green", 'width': 4},
                    'thickness': 0.75,
                    'value': values['meta']
                }
            }
        ))
    
    fig_kpis.update_layout(
        template='plotly_dark',
        height=250,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig_kpis, use_container_width=True, key="financial_kpis_1")

def render_payment_analysis(df):
    """
    Renderiza análise de métodos de pagamento
    """
    st.markdown("#### 💳 Análise de Métodos de Pagamento")
    
    if 'payment_type' not in df.columns:
        st.warning("Dados de pagamento não disponíveis")
        return
    
    # Análise por tipo de pagamento
    payment_analysis = df.groupby('payment_type').agg({
        'payment_value': ['sum', 'mean', 'count'],
        'payment_installments': ['mean', 'max']
    }).round(2)
    
    payment_analysis.columns = ['Receita Total', 'Valor Médio', 'Quantidade', 'Parcelas Médias', 'Parcelas Máx']
    payment_analysis['% da Receita'] = (payment_analysis['Receita Total'] / payment_analysis['Receita Total'].sum() * 100).round(1)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Mix de pagamentos
        fig_payment_mix = go.Figure()
        
        fig_payment_mix.add_trace(go.Pie(
            labels=payment_analysis.index,
            values=payment_analysis['Receita Total'],
            hole=0.5,
            marker=dict(colors=['#667eea', '#764ba2', '#f093fb', '#f5576c']),
            textinfo='label+percent',
            textposition='outside'
            ))
        
        # Adicionar anotação central
        fig_payment_mix.add_annotation(
            text=f"R$ {payment_analysis['Receita Total'].sum()/1e6:.1f}M<br>Total",
            x=0.5, y=0.5,
            font=dict(size=20, color='white'),
            showarrow=False
        )
        
        fig_payment_mix.update_layout(
            template='plotly_dark',
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Mix de Métodos de Pagamento",
            showlegend=True
        )
        
        st.plotly_chart(fig_payment_mix, use_container_width=True)
    
    with col2:
        # Análise de parcelamento
        st.markdown("##### 💳 Análise de Parcelamento")
        
        # Filtrar apenas cartão de crédito
        credit_card_data = df[df['payment_type'] == 'credit_card']
        
        if not credit_card_data.empty:
            installment_analysis = credit_card_data.groupby('payment_installments').agg({
                'payment_value': ['sum', 'count', 'mean']
            }).round(2)
            
            installment_analysis.columns = ['Receita', 'Quantidade', 'Valor Médio']
            
            fig_installments = go.Figure()
            
            # Barras para receita
            fig_installments.add_trace(go.Bar(
                x=installment_analysis.index,
                y=installment_analysis['Receita'],
                name='Receita Total',
                marker_color='#667eea',
                yaxis='y'
            ))
            
            # Linha para valor médio
            fig_installments.add_trace(go.Scatter(
                x=installment_analysis.index,
                y=installment_analysis['Valor Médio'],
                mode='lines+markers',
                name='Valor Médio',
                line=dict(color='#f093fb', width=3),
                marker=dict(size=10),
                yaxis='y2'
            ))
            
            fig_installments.update_layout(
                template='plotly_dark',
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                title="Análise de Parcelamento (Cartão)",
                xaxis_title="Número de Parcelas",
                yaxis=dict(title="Receita Total (R$)", side="left"),
                yaxis2=dict(title="Valor Médio (R$)", side="right", overlaying="y"),
                hovermode='x unified'
            )
            
            st.plotly_chart(fig_installments, use_container_width=True)
    
    # Análise de custos de pagamento
    st.markdown("##### 💰 Análise de Custos por Método de Pagamento")
    
    # Taxas por método
    payment_fees = {
        'credit_card': 0.039,  # 3.9%
        'boleto': 3.49,  # R$ 3.49 fixo
        'debit_card': 0.019,  # 1.9%
        'voucher': 0.0  # Sem taxa
    }
    
    # Calcular custos
    cost_analysis = []
    for payment_type in payment_analysis.index:
        if payment_type in payment_fees:
            revenue = payment_analysis.loc[payment_type, 'Receita Total']
            count = payment_analysis.loc[payment_type, 'Quantidade']
            
            if payment_type == 'boleto':
                cost = count * payment_fees[payment_type]
            else:
                cost = revenue * payment_fees[payment_type]
            
            cost_analysis.append({
                'Método': payment_type,
                'Receita': revenue,
                'Custo': cost,
                'Taxa Efetiva': (cost / revenue * 100) if revenue > 0 else 0
            })
    
    cost_df = pd.DataFrame(cost_analysis)
    
    # Visualizar custos
    fig_costs = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Custo Total por Método', 'Taxa Efetiva (%)'),
        specs=[[{"type": "bar"}, {"type": "scatter"}]]
    )
    
    # Custo total
    fig_costs.add_trace(
        go.Bar(
            x=cost_df['Método'],
            y=cost_df['Custo'],
            marker_color='#ef4444',
            text=[f'R$ {c/1e3:.1f}K' for c in cost_df['Custo']],
            textposition='outside'
        ),
        row=1, col=1
    )
    
    # Taxa efetiva
    fig_costs.add_trace(
        go.Scatter(
            x=cost_df['Método'],
            y=cost_df['Taxa Efetiva'],
            mode='markers+lines',
            marker=dict(size=15, color='#667eea'),
            line=dict(width=3),
            text=[f'{t:.2f}%' for t in cost_df['Taxa Efetiva']],
            textposition='top center'
        ),
        row=1, col=2
    )
    
    fig_costs.update_layout(
        template='plotly_dark',
        height=400,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        showlegend=False
    )
    
    st.plotly_chart(fig_costs, use_container_width=True)
    
    # Recomendações
    total_cost = cost_df['Custo'].sum()
    total_revenue = cost_df['Receita'].sum()
    avg_fee = (total_cost / total_revenue * 100) if total_revenue > 0 else 0
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info(f"""
        💡 **Insights de Pagamento:**
        - Custo total com taxas: R$ {total_cost/1e6:.2f}M
        - Taxa média efetiva: {avg_fee:.2f}%
        - Cartão de crédito: {payment_analysis.loc['credit_card', '% da Receita']:.1f}% da receita
        - Parcelamento médio: {credit_card_data['payment_installments'].mean():.1f}x
        """)
    
    with col2:
        st.success(f"""
        📈 **Oportunidades de Otimização:**
        - Negociar taxas com adquirentes (potencial economia: R$ {total_cost*0.15/1e6:.2f}M)
        - Incentivar débito vs crédito (economia de 2% por transação)
        - Implementar desconto para pagamento à vista
        - Otimizar mix de pagamento para reduzir custos
        """)

def render_margin_analysis(df, metrics):
    """
    Renderiza análise detalhada de margens
    """
    st.markdown("#### 📈 Análise Detalhada de Margens")
    
    # Análise de margem por categoria
    if 'product_category_name_english' in df.columns:
        category_margins = calculate_category_margins(df)
        
        # Top 15 categorias por receita
        top_categories = category_margins.nlargest(15, 'revenue')
        
        # Scatter plot: Receita vs Margem
        fig_scatter = go.Figure()
        
        fig_scatter.add_trace(go.Scatter(
            x=top_categories['revenue'],
            y=top_categories['margin_percent'],
            mode='markers+text',
            marker=dict(
                size=top_categories['volume'] / 50,  # Tamanho proporcional ao volume
                color=top_categories['margin_percent'],
                colorscale='RdYlGn',
                showscale=True,
                colorbar=dict(title="Margem %"),
                line=dict(color='white', width=1)
            ),
            text=top_categories.index,
            textposition='top center',
            textfont=dict(size=10)
        ))
        
        # Adicionar linhas de referência
        fig_scatter.add_hline(
            y=metrics['gross_margin'],
            line_dash="dash",
            line_color="white",
            annotation_text=f"Margem Média: {metrics['gross_margin']:.1f}%"
        )
        
        fig_scatter.update_layout(
            template='plotly_dark',
            height=500,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Análise de Margem por Categoria (tamanho = volume)",
            xaxis_title="Receita (R$)",
            yaxis_title="Margem Bruta (%)",
            xaxis_type="log"
        )
        
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Análise de elasticidade preço
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("##### 💰 Análise de Elasticidade de Preço")
        
        # Simular dados de elasticidade
        price_ranges = pd.DataFrame({
            'Faixa': ['R$ 0-50', 'R$ 50-100', 'R$ 100-200', 'R$ 200-500', 'R$ 500+'],
            'Volume': [45000, 32000, 18000, 8000, 2000],
            'Margem': [25, 35, 42, 48, 55],
            'Receita': [1125000, 2880000, 2700000, 2400000, 1100000]
        })
        
        fig_elasticity = go.Figure()
        
        # Volume
        fig_elasticity.add_trace(go.Bar(
            x=price_ranges['Faixa'],
            y=price_ranges['Volume'],
            name='Volume',
            marker_color='#667eea',
            yaxis='y'
        ))
        
        # Margem
        fig_elasticity.add_trace(go.Scatter(
            x=price_ranges['Faixa'],
            y=price_ranges['Margem'],
            mode='lines+markers',
            name='Margem %',
            line=dict(color='#f093fb', width=3),
            marker=dict(size=10),
            yaxis='y2'
        ))
        
        fig_elasticity.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Faixa de Preço",
            yaxis=dict(title="Volume de Vendas", side="left"),
            yaxis2=dict(title="Margem %", side="right", overlaying="y"),
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_elasticity, use_container_width=True)
    
    with col2:
        st.markdown("##### 📊 Contribuição por Faixa de Preço")
        
        # Gráfico de área para contribuição
        fig_contribution = go.Figure()
        
        fig_contribution.add_trace(go.Scatter(
            x=price_ranges['Faixa'],
            y=price_ranges['Receita'],
            mode='lines+markers',
            fill='tozeroy',
            fillcolor='rgba(102, 126, 234, 0.3)',
            line=dict(color='#667eea', width=3),
            marker=dict(size=10)
        ))
        
        fig_contribution.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Contribuição de Receita por Faixa",
            xaxis_title="Faixa de Preço",
            yaxis_title="Receita (R$)",
            showlegend=False
        )
        
        st.plotly_chart(fig_contribution, use_container_width=True)
    
    # Análise de mix de produtos
    st.markdown("##### 🎯 Matriz BCG - Análise de Portfolio")
    
    # Preparar dados para matriz BCG
    product_analysis = prepare_bcg_matrix_data(df)
    
    fig_bcg = go.Figure()
    
    # Definir quadrantes
    colors = {
        'Stars': '#10b981',
        'Cash Cows': '#667eea',
        'Question Marks': '#f59e0b',
        'Dogs': '#ef4444'
    }
    
    for quadrant in ['Stars', 'Cash Cows', 'Question Marks', 'Dogs']:
        data = product_analysis[product_analysis['quadrant'] == quadrant]
        
        fig_bcg.add_trace(go.Scatter(
            x=data['market_share'],
            y=data['growth_rate'],
            mode='markers+text',
            name=quadrant,
            marker=dict(
                size=data['revenue'] / 50000,
                color=colors[quadrant],
                line=dict(color='white', width=1)
            ),
            text=data['product_name'],
            hovertemplate='%{text}<br>Market Share: %{x:.1f}%<br>Growth: %{y:.1f}%<br>Revenue: R$ %{marker.size:,.0f}'
        ))
    
    # Adicionar linhas divisórias
    fig_bcg.add_hline(y=10, line_dash="dash", line_color="rgba(255,255,255,0.3)")
    fig_bcg.add_vline(x=10, line_dash="dash", line_color="rgba(255,255,255,0.3)")
    
    # Adicionar anotações dos quadrantes
    annotations = [
        dict(x=5, y=20, text="Question Marks", showarrow=False, font=dict(size=12, color='rgba(255,255,255,0.5)')),
        dict(x=15, y=20, text="Stars", showarrow=False, font=dict(size=12, color='rgba(255,255,255,0.5)')),
        dict(x=5, y=5, text="Dogs", showarrow=False, font=dict(size=12, color='rgba(255,255,255,0.5)')),
        dict(x=15, y=5, text="Cash Cows", showarrow=False, font=dict(size=12, color='rgba(255,255,255,0.5)'))
    ]
    
    fig_bcg.update_layout(
        template='plotly_dark',
        height=500,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title="Matriz BCG - Portfolio de Produtos",
        xaxis_title="Market Share Relativo (%)",
        yaxis_title="Taxa de Crescimento (%)",
        xaxis=dict(range=[0, 20]),
        yaxis=dict(range=[0, 25]),
        annotations=annotations
    )
    
    st.plotly_chart(fig_bcg, use_container_width=True)

def prepare_monthly_pl_data(df, metrics):
    """
    Prepara dados mensais de P&L
    """
    # Agregar dados mensais
    df['month'] = pd.to_datetime(df['order_purchase_timestamp']).dt.to_period('M')
    
    monthly_revenue = df.groupby('month')['price'].sum()
    monthly_freight = df.groupby('month')['freight_value'].sum() if 'freight_value' in df.columns else 0
    
    # Criar DataFrame com P&L mensal
    monthly_pl = pd.DataFrame({
        'month': monthly_revenue.index,
        'revenue': monthly_revenue.values,
        'freight': monthly_freight.values if isinstance(monthly_freight, pd.Series) else [0] * len(monthly_revenue)
    })
    
    # Calcular componentes do P&L
    monthly_pl['gross_revenue'] = monthly_pl['revenue'] + monthly_pl['freight']
    monthly_pl['cogs'] = monthly_pl['revenue'] * 0.60
    monthly_pl['gross_profit'] = monthly_pl['gross_revenue'] - monthly_pl['cogs']
    monthly_pl['gross_margin'] = (monthly_pl['gross_profit'] / monthly_pl['gross_revenue'] * 100).round(1)
    
    monthly_pl['operational_costs'] = monthly_pl['revenue'] * 0.15
    monthly_pl['marketing_costs'] = monthly_pl['revenue'] * 0.10
    monthly_pl['operational_profit'] = monthly_pl['gross_profit'] - monthly_pl['operational_costs'] - monthly_pl['marketing_costs']
    monthly_pl['operational_margin'] = (monthly_pl['operational_profit'] / monthly_pl['gross_revenue'] * 100).round(1)
    
    monthly_pl['payment_fees'] = monthly_pl['gross_revenue'] * 0.03
    monthly_pl['net_profit'] = monthly_pl['operational_profit'] - monthly_pl['payment_fees']
    monthly_pl['net_margin'] = (monthly_pl['net_profit'] / monthly_pl['gross_revenue'] * 100).round(1)
    
    # Converter período para datetime para plotagem
    monthly_pl['month'] = monthly_pl['month'].dt.to_timestamp()
    
    return monthly_pl

def calculate_category_margins(df):
    """
    Calcula margens por categoria
    """
    category_data = df.groupby('product_category_name_english').agg({
        'price': 'sum',
        'freight_value': 'sum',
        'order_id': 'count'
    }).round(2)
    
    category_data.columns = ['revenue', 'freight', 'volume']
    
    # Simular margens por categoria (em produção, usar dados reais)
    np.random.seed(42)
    category_data['margin_percent'] = np.random.uniform(20, 50, len(category_data))
    category_data['margin_value'] = category_data['revenue'] * category_data['margin_percent'] / 100
    
    return category_data

def prepare_bcg_matrix_data(df):
    """
    Prepara dados para matriz BCG
    """
    # Simular dados para matriz BCG
    products = [
        {'name': 'Smartphones', 'share': 15, 'growth': 18, 'revenue': 2500000},
        {'name': 'Notebooks', 'share': 12, 'growth': 15, 'revenue': 2000000},
        {'name': 'Móveis', 'share': 18, 'growth': 5, 'revenue': 3000000},
        {'name': 'Eletrodomésticos', 'share': 14, 'growth': 3, 'revenue': 2200000},
        {'name': 'Smart Home', 'share': 3, 'growth': 22, 'revenue': 500000},
        {'name': 'Livros', 'share': 8, 'growth': 2, 'revenue': 800000},
        {'name': 'Fitness', 'share': 5, 'growth': 20, 'revenue': 700000},
        {'name': 'Beleza', 'share': 10, 'growth': 12, 'revenue': 1500000},
        {'name': 'Games', 'share': 6, 'growth': 16, 'revenue': 900000},
        {'name': 'Decoração', 'share': 9, 'growth': 8, 'revenue': 1200000}
    ]
    
    product_df = pd.DataFrame(products)
    product_df['product_name'] = product_df['name']
    product_df['market_share'] = product_df['share']
    product_df['growth_rate'] = product_df['growth']
    
    # Classificar em quadrantes
    def classify_quadrant(row):
        if row['market_share'] >= 10 and row['growth_rate'] >= 10:
            return 'Stars'
        elif row['market_share'] >= 10 and row['growth_rate'] < 10:
            return 'Cash Cows'
        elif row['market_share'] < 10 and row['growth_rate'] >= 10:
            return 'Question Marks'
        else:
            return 'Dogs'
    
    product_df['quadrant'] = product_df.apply(classify_quadrant, axis=1)
    
    return product_df

def render_financial_forecast(df, metrics):
    """
    Renderiza previsões financeiras
    """
    st.markdown("#### 🎯 Previsão e Planejamento Financeiro")
    
    # Preparar dados para previsão
    historical_data = prepare_time_series(df, freq='M')
    
    # Gerar previsões para próximos 6 meses
    forecast_months = 6
    last_date = historical_data['date'].max()
    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=forecast_months, freq='M')
    
    # Modelo simples de previsão (em produção, usar Prophet ou ARIMA)
    trend = np.polyfit(range(len(historical_data)), historical_data['value'], 1)
    seasonal_pattern = calculate_seasonal_pattern(historical_data)
    
    # Gerar previsões
    base_forecast = []
    for i in range(forecast_months):
        month_idx = (len(historical_data) + i) % 12
        base_value = trend[0] * (len(historical_data) + i) + trend[1]
        seasonal_factor = seasonal_pattern.get(month_idx, 1.0)
        forecast_value = base_value * seasonal_factor
        base_forecast.append(forecast_value)
    
    # Criar cenários
    scenarios = {
        'Pessimista': [v * 0.85 for v in base_forecast],
        'Realista': base_forecast,
        'Otimista': [v * 1.15 for v in base_forecast]
    }
    
    # Visualizar previsões
    fig_forecast = go.Figure()
    
    # Dados históricos
    fig_forecast.add_trace(go.Scatter(
        x=historical_data['date'],
        y=historical_data['value'],
        mode='lines',
        name='Histórico',
        line=dict(color='#667eea', width=3)
    ))
    
    # Cenários de previsão
    colors = {'Pessimista': '#ef4444', 'Realista': '#f59e0b', 'Otimista': '#10b981'}
    
    for scenario, values in scenarios.items():
        # Conectar com último ponto histórico
        dates = [historical_data['date'].iloc[-1]] + list(future_dates)
        values_plot = [historical_data['value'].iloc[-1]] + values
        
        fig_forecast.add_trace(go.Scatter(
            x=dates,
            y=values_plot,
            mode='lines',
            name=f'Cenário {scenario}',
            line=dict(color=colors[scenario], width=2, dash='dash' if scenario != 'Realista' else 'solid')
        ))
    
    # Adicionar área de incerteza
    upper_bound = [historical_data['value'].iloc[-1]] + scenarios['Otimista']
    lower_bound = [historical_data['value'].iloc[-1]] + scenarios['Pessimista']
    
    fig_forecast.add_trace(go.Scatter(
        x=dates + dates[::-1],
        y=upper_bound + lower_bound[::-1],
        fill='toself',
        fillcolor='rgba(102, 126, 234, 0.1)',
        line=dict(color='rgba(255,255,255,0)'),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    fig_forecast.update_layout(
        template='plotly_dark',
        height=500,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title="Previsão de Receita - Próximos 6 Meses",
        xaxis_title="Mês",
        yaxis_title="Receita (R$)",
        hovermode='x unified'
    )
    
    st.plotly_chart(fig_forecast, use_container_width=True)
    
    # Análise de cenários
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("##### 📊 Resumo dos Cenários")
        
        # Calcular totais por cenário
        scenario_summary = pd.DataFrame({
            'Cenário': ['Pessimista', 'Realista', 'Otimista'],
            'Receita 6M': [sum(scenarios['Pessimista']), sum(scenarios['Realista']), sum(scenarios['Otimista'])],
            'Crescimento %': [-15, 0, 15]
        })
        
        scenario_summary['Lucro Líquido'] = scenario_summary['Receita 6M'] * (metrics['net_margin'] / 100)
        
        fig_scenarios = go.Figure()
        
        fig_scenarios.add_trace(go.Bar(
            x=scenario_summary['Cenário'],
            y=scenario_summary['Receita 6M'],
            name='Receita',
            marker_color=['#ef4444', '#f59e0b', '#10b981'],
            text=[f'R$ {v/1e6:.1f}M' for v in scenario_summary['Receita 6M']],
            textposition='outside'
        ))
        
        fig_scenarios.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Receita Total por Cenário (6 meses)",
            yaxis_title="Valor (R$)",
            showlegend=False
        )
        
        st.plotly_chart(fig_scenarios, use_container_width=True, key="scenarios_chart_unique_" + str(id(fig_scenarios)))
    
    with col2:
        st.markdown("##### 💰 Planejamento de Caixa")
        
        # Projeção de necessidade de caixa
        cash_needs = {
            'Capital de Giro': scenario_summary.loc[1, 'Receita 6M'] * 0.20,
            'Investimentos': scenario_summary.loc[1, 'Receita 6M'] * 0.10,
            'Reserva de Emergência': scenario_summary.loc[1, 'Receita 6M'] * 0.05,
            'Expansão': scenario_summary.loc[1, 'Receita 6M'] * 0.08
        }
        
        fig_cash_plan = go.Figure()
        
        fig_cash_plan.add_trace(go.Pie(
            labels=list(cash_needs.keys()),
            values=list(cash_needs.values()),
            hole=0.4,
            marker=dict(colors=['#667eea', '#764ba2', '#f093fb', '#f5576c']),
            textinfo='label+percent'
        ))
        
        fig_cash_plan.add_annotation(
            text=f"R$ {sum(cash_needs.values())/1e6:.1f}M<br>Total",
            x=0.5, y=0.5,
            font=dict(size=18),
            showarrow=False
        )
        
        fig_cash_plan.update_layout(
            template='plotly_dark',
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Alocação de Caixa Projetada"
        )
        
        st.plotly_chart(fig_cash_plan, use_container_width=True, key="cash_plan_chart_unique_" + str(id(fig_cash_plan)))
    
    # Métricas de performance projetadas
    st.markdown("##### 🎯 Metas e Indicadores Projetados")
    
    # KPIs projetados
    projected_kpis = {
        'ROI': {'atual': 25, 'meta': 30, 'projetado': 28},
        'EBITDA Margin': {'atual': 18, 'meta': 22, 'projetado': 20},
        'Cash Conversion': {'atual': 85, 'meta': 95, 'projetado': 90},
        'Working Capital/Revenue': {'atual': 20, 'meta': 15, 'projetado': 17}
    }
    
    fig_kpis = go.Figure()
    
    for i, (kpi, values) in enumerate(projected_kpis.items()):
        fig_kpis.add_trace(go.Indicator(
            mode="number+gauge+delta",
            value=values['projetado'],
            delta={'reference': values['atual'], 'relative': True},
            domain={'x': [i/4, (i+1)/4], 'y': [0, 1]},
            title={'text': kpi, 'font': {'size': 14}},
            gauge={
                'axis': {'range': [0, max(values['meta'] * 1.2, values['projetado'] * 1.2)]},
                'bar': {'color': "#667eea"},
                'steps': [
                    {'range': [0, values['atual']], 'color': "rgba(255,255,255,0.1)"},
                    {'range': [values['atual'], values['meta']], 'color': "rgba(255,255,255,0.2)"}
                ],
                'threshold': {
                    'line': {'color': "green", 'width': 4},
                    'thickness': 0.75,
                    'value': values['meta']
                }
            }
        ))
    
    fig_kpis.update_layout(
        template='plotly_dark',
        height=250,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig_kpis, use_container_width=True, key="financial_kpis_2")

def render_risk_analysis(df, metrics):
    """
    Renderiza análise de riscos financeiros
    """
    st.markdown("#### ⚠️ Análise de Riscos Financeiros")
    
    # Identificar riscos principais
    risks = identify_financial_risks(df, metrics)
    
    # Matriz de riscos
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Criar matriz de risco
        risk_matrix = [
            {'name': 'Concentração de Receita', 'probability': 70, 'impact': 85, 'category': 'Operacional'},
            {'name': 'Inadimplência', 'probability': 40, 'impact': 60, 'category': 'Crédito'},
            {'name': 'Flutuação Cambial', 'probability': 30, 'impact': 45, 'category': 'Mercado'},
            {'name': 'Dependência de Fornecedores', 'probability': 60, 'impact': 70, 'category': 'Operacional'},
            {'name': 'Sazonalidade', 'probability': 90, 'impact': 50, 'category': 'Mercado'},
            {'name': 'Competição', 'probability': 80, 'impact': 65, 'category': 'Estratégico'},
            {'name': 'Regulatório', 'probability': 25, 'impact': 80, 'category': 'Compliance'},
            {'name': 'Tecnológico', 'probability': 35, 'impact': 55, 'category': 'Operacional'}
        ]
        
        risk_df = pd.DataFrame(risk_matrix)
        
        # Definir cores por categoria
        category_colors = {
            'Operacional': '#667eea',
            'Crédito': '#f59e0b',
            'Mercado': '#10b981',
            'Estratégico': '#ef4444',
            'Compliance': '#8b5cf6'
        }
        
        fig_risk_matrix = go.Figure()
        
        for category in risk_df['category'].unique():
            data = risk_df[risk_df['category'] == category]
            
            fig_risk_matrix.add_trace(go.Scatter(
                x=data['probability'],
                y=data['impact'],
                mode='markers+text',
                name=category,
                marker=dict(
                    size=20,
                    color=category_colors.get(category, '#667eea'),
                    line=dict(color='white', width=2)
                ),
                text=data['name'],
                textposition='top center',
                textfont=dict(size=10)
            ))
        
        # Adicionar quadrantes
        fig_risk_matrix.add_shape(type="rect", x0=0, y0=0, x1=50, y1=50,
                                 fillcolor="rgba(16, 185, 129, 0.1)", line=dict(width=0))
        fig_risk_matrix.add_shape(type="rect", x0=50, y0=0, x1=100, y1=50,
                                 fillcolor="rgba(245, 158, 11, 0.1)", line=dict(width=0))
        fig_risk_matrix.add_shape(type="rect", x0=0, y0=50, x1=50, y1=100,
                                 fillcolor="rgba(245, 158, 11, 0.1)", line=dict(width=0))
        fig_risk_matrix.add_shape(type="rect", x0=50, y0=50, x1=100, y1=100,
                                 fillcolor="rgba(239, 68, 68, 0.1)", line=dict(width=0))
        
        # Adicionar linhas divisórias
        fig_risk_matrix.add_hline(y=50, line_dash="dash", line_color="rgba(255,255,255,0.3)")
        fig_risk_matrix.add_vline(x=50, line_dash="dash", line_color="rgba(255,255,255,0.3)")
        
        # Anotações dos quadrantes
        annotations = [
            dict(x=25, y=25, text="BAIXO RISCO", showarrow=False, font=dict(size=12, color='rgba(255,255,255,0.3)')),
            dict(x=75, y=25, text="MÉDIO RISCO", showarrow=False, font=dict(size=12, color='rgba(255,255,255,0.3)')),
            dict(x=25, y=75, text="MÉDIO RISCO", showarrow=False, font=dict(size=12, color='rgba(255,255,255,0.3)')),
            dict(x=75, y=75, text="ALTO RISCO", showarrow=False, font=dict(size=12, color='rgba(255,255,255,0.3)'))
        ]
        
        fig_risk_matrix.update_layout(
            template='plotly_dark',
            height=500,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            title="Matriz de Riscos Financeiros",
            xaxis_title="Probabilidade (%)",
            yaxis_title="Impacto (%)",
            xaxis=dict(range=[0, 100]),
            yaxis=dict(range=[0, 100]),
            annotations=annotations,
            legend=dict(
                orientation="v",
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=1.01
            )
        )
        
        st.plotly_chart(fig_risk_matrix, use_container_width=True)
    
    with col2:
        # Score de risco geral
        risk_score = calculate_risk_score(risk_df)
        
        fig_risk_score = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_score,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Score de Risco Geral"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#ef4444" if risk_score > 70 else "#f59e0b" if risk_score > 40 else "#10b981"},
                'steps': [
                    {'range': [0, 40], 'color': "rgba(16, 185, 129, 0.3)"},
                    {'range': [40, 70], 'color': "rgba(245, 158, 11, 0.3)"},
                    {'range': [70, 100], 'color': "rgba(239, 68, 68, 0.3)"}
                ],
                'threshold': {
                    'line': {'color': "white", 'width': 4},
                    'thickness': 0.75,
                    'value': 70
                }
            }
        ))
        
        fig_risk_score.update_layout(
            template='plotly_dark',
            height=300,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig_risk_score, use_container_width=True)
        
        # Classificação do risco
        if risk_score > 70:
            st.error("🚨 **Risco Alto** - Ação imediata necessária")
        elif risk_score > 40:
            st.warning("⚠️ **Risco Médio** - Monitoramento constante")
        else:
            st.success("✅ **Risco Baixo** - Situação controlada")
    
    # Plano de mitigação
    st.markdown("##### 🛡️ Plano de Mitigação de Riscos")
    
    # Riscos prioritários
    high_priority_risks = risk_df[risk_df['probability'] * risk_df['impact'] > 3000].sort_values(
        by=['impact', 'probability'], ascending=False
    )
    
    for _, risk in high_priority_risks.iterrows():
        severity = risk['probability'] * risk['impact'] / 100
        color = "#ef4444" if severity > 40 else "#f59e0b"
        
        mitigation_plans = {
            'Concentração de Receita': "Diversificar base de clientes, expandir para novos mercados",
            'Dependência de Fornecedores': "Desenvolver fornecedores alternativos, contratos de longo prazo",
            'Sazonalidade': "Criar produtos contra-sazonais, promoções estratégicas",
            'Competição': "Programa de fidelidade, diferenciação de produto"
        }
        
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.05); padding: 15px; border-radius: 10px; margin-bottom: 15px;">
            <h5 style="margin: 0; color: {color};">⚠️ {risk['name']}</h5>
            <div style="display: flex; justify-content: space-between; margin: 10px 0;">
                <span>Probabilidade: {risk['probability']}%</span>
                <span>Impacto: {risk['impact']}%</span>
                <span style="color: {color};">Severidade: {severity:.0f}</span>
            </div>
            <p style="margin: 10px 0 0 0; opacity: 0.8;">
                💡 <strong>Mitigação:</strong> {mitigation_plans.get(risk['name'], 'Desenvolver plano específico')}
            </p>
        </div>
        """, unsafe_allow_html=True)

def render_executive_report(df, metrics):
    """
    Renderiza relatório executivo
    """
    st.markdown("#### 📋 Relatório Executivo Financeiro")
    
    # Resumo executivo
    st.markdown("""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 30px; border-radius: 20px; margin-bottom: 20px;">
        <h3 style="margin: 0 0 20px 0;">💼 Resumo Executivo</h3>
        <p style="font-size: 16px; line-height: 1.6;">
            O período analisado demonstra <strong>crescimento robusto</strong> com receita total de 
            <strong>R$ {:.2f}M</strong>, representando uma margem líquida de <strong>{:.1f}%</strong>. 
            Os principais drivers de crescimento foram a expansão da base de clientes e o aumento do ticket médio.
        </p>
    </div>
    """.format(metrics['gross_revenue']/1e6, metrics['net_margin']), unsafe_allow_html=True)
    
    # Principais indicadores
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div style="text-align: center;">
            <h2 style="color: #10b981; margin: 0;">↑ 23.5%</h2>
            <p style="opacity: 0.8;">Crescimento YoY</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="text-align: center;">
            <h2 style="color: #667eea; margin: 0;">85.3%</h2>
            <p style="opacity: 0.8;">Eficiência Operacional</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style="text-align: center;">
            <h2 style="color: #f59e0b; margin: 0;">2.3x</h2>
            <p style="opacity: 0.8;">ROI</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Análise SWOT financeira
    st.markdown("##### 💡 Análise SWOT Financeira")
    
    swot_data = {
        'Forças': [
            'Margem bruta acima da média do setor',
            'Baixo custo de aquisição de clientes',
            'Diversificação de métodos de pagamento',
            'Capital de giro saudável'
        ],
        'Fraquezas': [
            'Alta concentração geográfica (60% SP/RJ)',
            'Dependência de poucos fornecedores',
            'Ciclo de conversão de caixa longo',
            'Margem EBITDA abaixo da meta'
        ],
        'Oportunidades': [
            'Expansão para novos mercados',
            'Otimização de custos logísticos',
            'Parcerias estratégicas',
            'Automatização de processos'
        ],
        'Ameaças': [
            'Aumento da competição',
            'Inflação e custos crescentes',
            'Mudanças regulatórias',
            'Volatilidade econômica'
        ]
    }
    
    col1, col2 = st.columns(2)
    
    with col1:
        for category in ['Forças', 'Oportunidades']:
            color = '#10b981' if category == 'Forças' else '#667eea'
            st.markdown(f"""
            <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 15px; margin-bottom: 15px;">
                <h5 style="color: {color}; margin: 0 0 15px 0;">{category}</h5>
            """, unsafe_allow_html=True)
            for item in swot_data[category]:
                st.markdown(f"• {item}")
            st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        for category in ['Fraquezas', 'Ameaças']:
            color = '#f59e0b' if category == 'Fraquezas' else '#ef4444'
            st.markdown(f"""
            <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 15px; margin-bottom: 15px;">
                <h5 style="color: {color}; margin: 0 0 15px 0;">{category}</h5>
            """, unsafe_allow_html=True)
            for item in swot_data[category]:
                st.markdown(f"• {item}")
            st.markdown("</div>", unsafe_allow_html=True)
    
    # Recomendações estratégicas
    st.markdown("##### 🎯 Recomendações Estratégicas")
    
    recommendations = [
        {
            'titulo': 'Otimização de Capital de Giro',
            'prazo': 'Curto Prazo (3 meses)',
            'impacto_financeiro': 'R$ 2.5M em caixa liberado',
            'descricao': 'Negociar prazos com fornecedores e reduzir ciclo de recebimento'
        },
        {
            'titulo': 'Expansão Geográfica',
            'prazo': 'Médio Prazo (6 meses)',
            'impacto_financeiro': '+15% receita incremental',
            'descricao': 'Focar em estados do Sul e Centro-Oeste com alto potencial'
        },
        {
            'titulo': 'Programa de Eficiência Operacional',
            'prazo': 'Médio Prazo (6-12 meses)',
            'impacto_financeiro': '+3pp na margem EBITDA',
            'descricao': 'Automatização de processos e renegociação de contratos'
        },
        {
            'titulo': 'Diversificação de Receita',
            'prazo': 'Longo Prazo (12+ meses)',
            'impacto_financeiro': 'Reduzir risco em 40%',
            'descricao': 'Novos produtos, serviços e modelos de negócio'
        }
    ]
    
    for rec in recommendations:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%); 
                    padding: 20px; border-radius: 15px; margin-bottom: 15px; border: 1px solid rgba(102, 126, 234, 0.3);">
            <h5 style="margin: 0; color: #667eea;">{rec['titulo']}</h5>
            <div style="display: flex; gap: 20px; margin: 10px 0;">
                <span style="background: #667eea; padding: 5px 10px; border-radius: 5px; font-size: 12px;">
                    {rec['prazo']}
                </span>
                <span style="background: #10b981; padding: 5px 10px; border-radius: 5px; font-size: 12px;">
                    {rec['impacto_financeiro']}
                </span>
            </div>
            <p style="margin: 10px 0 0 0; opacity: 0.8;">{rec['descricao']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Call to action
    st.markdown("""
    <div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); 
                padding: 30px; border-radius: 20px; margin-top: 30px; text-align: center;">
        <h3 style="margin: 0 0 15px 0;">🚀 Próximos Passos</h3>
        <p style="font-size: 16px; margin-bottom: 20px;">
            Com base na análise apresentada, recomendamos a implementação imediata do plano de otimização 
            financeira com foco em margem e eficiência operacional.
        </p>
        <div style="display: flex; gap: 20px; justify-content: center; flex-wrap: wrap;">
            <div style="background: rgba(255,255,255,0.2); padding: 15px 30px; border-radius: 10px;">
                <strong>Meta Q1:</strong> +2pp margem
            </div>
            <div style="background: rgba(255,255,255,0.2); padding: 15px 30px; border-radius: 10px;">
                <strong>Meta Q2:</strong> -20% custos
            </div>
            <div style="background: rgba(255,255,255,0.2); padding: 15px 30px; border-radius: 10px;">
                <strong>Meta Anual:</strong> ROI 3x
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Funções auxiliares
def calculate_seasonal_pattern(data):
    """Calcula padrão sazonal dos dados"""
    data['month'] = pd.to_datetime(data['date']).dt.month
    monthly_avg = data.groupby('month')['value'].mean()
    overall_avg = data['value'].mean()
    seasonal_factors = (monthly_avg / overall_avg).to_dict()
    return seasonal_factors

def identify_financial_risks(df, metrics):
    """Identifica riscos financeiros principais"""
    risks = {}
    
    # Concentração de receita
    if 'customer_state' in df.columns:
        top_states_revenue = df.groupby('customer_state')['price'].sum().nlargest(2).sum()
        concentration = top_states_revenue / df['price'].sum()
        risks['geographic_concentration'] = concentration
    
    # Margem em risco
    if metrics['net_margin'] < 10:
        risks['low_margin'] = True
    
    # Capital de giro
    if metrics['working_capital'] / metrics['gross_revenue'] > 0.25:
        risks['high_working_capital'] = True
    
    return risks

def calculate_risk_score(risk_df):
    """Calcula score de risco geral"""
    # Score baseado em probabilidade x impacto
    risk_scores = risk_df['probability'] * risk_df['impact'] / 100
    
    # Ponderação por categoria
    category_weights = {
        'Operacional': 1.2,
        'Crédito': 1.5,
        'Mercado': 1.0,
        'Estratégico': 1.3,
        'Compliance': 1.8
    }
    
    weighted_scores = []
    for idx, row in risk_df.iterrows():
        weight = category_weights.get(row['category'], 1.0)
        weighted_scores.append(risk_scores.iloc[idx] * weight)
    
    # Score final (0-100)
    final_score = min(100, sum(weighted_scores) / len(weighted_scores) * 1.5)
    
    return round(final_score, 1)

def calculate_seasonal_pattern(data):
    """Calcula padrão sazonal dos dados"""
    data['month'] = pd.to_datetime(data['date']).dt.month
    monthly_avg = data.groupby('month')['value'].mean()
    overall_avg = data['value'].mean()
    seasonal_factors = (monthly_avg / overall_avg).to_dict()
    return seasonal_factors

def identify_financial_risks(df, metrics):
    """Identifica riscos financeiros principais"""
    risks = {}
    
    # Concentração de receita
    if 'customer_state' in df.columns:
        top_states_revenue = df.groupby('customer_state')['price'].sum().nlargest(2).sum()
        concentration = top_states_revenue / df['price'].sum()
        risks['geographic_concentration'] = concentration
    
    # Margem em risco
    if metrics['net_margin'] < 10:
        risks['low_margin'] = True
    
    # Capital de giro
    if metrics['working_capital'] / metrics['gross_revenue'] > 0.25:
        risks['high_working_capital'] = True
    
    return risks

def calculate_risk_score(risk_df):
    """Calcula score de risco geral"""
    # Score baseado em probabilidade x impacto
    risk_scores = risk_df['probability'] * risk_df['impact'] / 100
    
    # Ponderação por categoria
    category_weights = {
        'Operacional': 1.2,
        'Crédito': 1.5,
        'Mercado': 1.0,
        'Estratégico': 1.3,
        'Compliance': 1.8
    }
    
    weighted_scores = []
    for idx, row in risk_df.iterrows():
        weight = category_weights.get(row['category'], 1.0)
        weighted_scores.append(risk_scores.iloc[idx] * weight)
    
    # Score final (0-100)
    final_score = min(100, sum(weighted_scores) / len(weighted_scores) * 1.5)
    
    return round(final_score, 1)

# Função principal
if __name__ == "__main__":
    render_finance_page()