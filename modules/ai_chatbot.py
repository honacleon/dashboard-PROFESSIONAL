import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import random

def render_ai_chatbot_page():
    """
    Renderiza a página do IA Chatbot para demonstração
    """
    # Header da página
    st.markdown('<h1 class="page-title">🤖 IA Chatbot</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color: #fbbf24; font-size: 1.1rem; margin-bottom: 2rem;">Assistente IA para Analytics e Business Intelligence</p>', unsafe_allow_html=True)
    
    # Status do assistente
    col_status1, col_status2, col_status3 = st.columns([1, 2, 1])
    with col_status2:
        st.markdown("""
        <div style="text-align: center; padding: 15px; background: linear-gradient(135deg, #18181b 0%, #2a2a2f 100%); 
                    border: 1px solid #10b981; border-radius: 15px; margin-bottom: 20px;">
            <span style="color: #10b981; font-size: 12px;">●</span>
            <span style="color: white; margin-left: 8px; font-weight: 600;">Aurum AI - Online</span>
            <span style="color: #a0a0a0; margin-left: 15px; font-size: 12px;">Últimas 24h: 127 consultas</span>
        </div>
        """, unsafe_allow_html=True)
    
    # Interface do chat
    render_chat_interface()

def render_chat_interface():
    """
    Renderiza a interface principal do chat
    """
    # Histórico de mensagens com melhor visual
    render_chat_history()
    
    # Área de input e sugestões
    render_input_area()

def render_chat_history():
    """
    Renderiza o histórico de conversas pré-populado
    """
    # Container do histórico de chat
    st.markdown("""
    <div style="background: linear-gradient(135deg, #18181b 0%, #1f1f23 100%); 
                border-radius: 15px; border: 1px solid rgba(251, 191, 36, 0.3); 
                padding: 20px; margin-bottom: 20px; max-height: 600px; overflow-y: auto;">
    """, unsafe_allow_html=True)
    
    chat_history = [
        {
            "type": "user",
            "message": "Qual foi o desempenho de vendas do último trimestre?",
            "time": "14:32"
        },
        {
            "type": "ai",
            "message": "Analisando os dados do Q3 2024, identifiquei que o faturamento total foi de R$ 2.847.234, representando um crescimento de 23,5% em relação ao trimestre anterior. Os principais drivers foram:\n\n📈 Eletrônicos: +31% (R$ 892K)\n🏠 Casa & Decoração: +18% (R$ 654K)\n👔 Moda: +15% (R$ 523K)\n\nDestaque para o mês de setembro com pico de R$ 1.2M em vendas.",
            "time": "14:32"
        },
        {
            "type": "user", 
            "message": "Quais são os principais KPIs que devo acompanhar?",
            "time": "14:35"
        },
        {
            "type": "ai",
            "message": "Com base no seu perfil de negócio, recomendo monitorar estes KPIs essenciais:\n\n🎯 **Vendas & Revenue**\n• Taxa de conversão (atual: 3.2%)\n• Ticket médio (R$ 287)\n• LTV/CAC ratio (4.1:1)\n\n👥 **Customer Analytics**\n• Taxa de churn (8.5% mensal)\n• NPS Score (72 pontos)\n• Tempo de retenção (14.2 meses)\n\n📊 **Operacional**\n• Margem bruta (34.8%)\n• Giro de estoque (6.2x/ano)\n• Tempo de entrega médio (5.3 dias)",
            "time": "14:36"
        },
        {
            "type": "user",
            "message": "Identifique oportunidades de otimização na operação",
            "time": "14:40"
        },
        {
            "type": "ai", 
            "message": "Identifiquei 4 oportunidades prioritárias:\n\n🚀 **Alto Impacto**\n1. **Logística**: Otimizar rotas de entrega pode reduzir 15% nos custos (economia projetada: R$ 45K/mês)\n2. **Estoque**: Implementar ABC Analysis reduziria 23% do capital parado\n\n💡 **Médio Impacto**\n3. **Pricing**: Ajuste dinâmico de preços pode aumentar margem em 8%\n4. **Cross-sell**: Produtos complementares podem elevar ticket médio em R$ 67\n\nQuer que eu detalhe alguma dessas oportunidades?",
            "time": "14:41"
        }
    ]
    
    for msg in chat_history:
        if msg["type"] == "user":
            st.markdown(f"""
            <div style="display: flex; justify-content: flex-end; margin-bottom: 20px;">
                <div style="max-width: 70%; background: linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%); 
                           color: #18181b; padding: 15px 20px; border-radius: 20px 20px 5px 20px; 
                           font-weight: 500; box-shadow: 0 2px 10px rgba(251, 191, 36, 0.3);">
                    {msg["message"]}
                    <div style="font-size: 11px; opacity: 0.7; margin-top: 8px; text-align: right;">{msg["time"]}</div>
                </div>
                <div style="width: 40px; height: 40px; background: linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%); 
                           border-radius: 50%; margin-left: 12px; display: flex; align-items: center; 
                           justify-content: center; color: #18181b; font-weight: bold; font-size: 16px;
                           box-shadow: 0 2px 8px rgba(251, 191, 36, 0.4);">👤</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="display: flex; justify-content: flex-start; margin-bottom: 20px;">
                <div style="width: 40px; height: 40px; background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%); 
                           border-radius: 50%; margin-right: 12px; display: flex; align-items: center; 
                           justify-content: center; color: white; font-weight: bold; font-size: 18px;
                           box-shadow: 0 2px 8px rgba(99, 102, 241, 0.4);">🤖</div>
                <div style="max-width: 70%; background: rgba(255, 255, 255, 0.08); color: white; 
                           padding: 15px 20px; border-radius: 20px 20px 20px 5px; 
                           border: 1px solid rgba(255, 255, 255, 0.15);
                           box-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);">
                    {msg["message"]}
                    <div style="font-size: 11px; opacity: 0.6; margin-top: 8px; text-align: left;">{msg["time"]}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    # Fechar container do histórico
    st.markdown("</div>", unsafe_allow_html=True)

def render_input_area():
    """
    Renderiza a área de input e sugestões de perguntas
    """
    # Sugestões de perguntas populares
    st.markdown("##### 💡 Perguntas Populares")
    
    suggestions = [
        "📊 Como está o desempenho das vendas hoje?",
        "👥 Quais clientes têm maior risco de churn?", 
        "📈 Qual a previsão de faturamento para próximo mês?",
        "🎯 Quais produtos devo promover esta semana?",
        "💰 Como otimizar minha margem de lucro?",
        "📍 Quais regiões têm melhor performance?"
    ]
    
    # Mostrar sugestões em colunas
    col1, col2, col3 = st.columns(3)
    for i, suggestion in enumerate(suggestions[:6]):
        col = [col1, col2, col3][i % 3]
        with col:
            if st.button(suggestion, key=f"suggestion_{i}", use_container_width=True):
                handle_suggestion_click(suggestion)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Área de input principal
    col_input, col_send = st.columns([4, 1])
    
    with col_input:
        user_input = st.text_input(
            "Mensagem",
            placeholder="Digite sua pergunta sobre dados, analytics ou insights...",
            key="chat_input",
            label_visibility="collapsed"
        )
    
    with col_send:
        send_button = st.button("Enviar", use_container_width=True, type="primary")
    
    # Processar input do usuário
    if send_button and user_input.strip():
        handle_user_input(user_input.strip())
    
    # Mostrar typing indicator se necessário
    if 'show_typing' in st.session_state and st.session_state.show_typing:
        show_typing_indicator()

def handle_suggestion_click(suggestion):
    """
    Processa clique em sugestão de pergunta
    """
    st.session_state.show_typing = True
    
    # Simular delay de processamento
    time.sleep(0.5)
    
    # Mostrar resposta baseada na sugestão
    responses = {
        "📊 Como está o desempenho das vendas hoje?": 
            "📈 **Vendas de Hoje (até agora)**\n\n• Faturamento: R$ 23.847\n• Pedidos: 89 unidades\n• Ticket médio: R$ 268\n• Conversão: 4.2% (+0.8% vs ontem)\n\n🔥 **Destaques**:\n• Pico de vendas às 14h (R$ 5.2K)\n• Categoria líder: Eletrônicos (41%)\n• Meta do dia: 73% concluída",
        
        "👥 Quais clientes têm maior risco de churn?":
            "🚨 **Clientes de Alto Risco** (próximos 30 dias)\n\n• CL-10234: 89% risco - Sem compra há 67 dias\n• CL-10891: 84% risco - Ticket médio em queda\n• CL-10456: 78% risco - Múltiplas reclamações\n\n💡 **Ações Recomendadas**:\n✉️ Campanha de reativação personalizada\n🎁 Oferta especial baseada no histórico\n📞 Contato proativo do CS",
        
        "📈 Qual a previsão de faturamento para próximo mês?":
            "🔮 **Previsão Novembro 2024**\n\n• Faturamento Projetado: R$ 1.847.239\n• Crescimento vs Outubro: +12.3%\n• Intervalo de Confiança: R$ 1.651K - R$ 2.043K\n\n📊 **Fatores de Influência**:\n• Black Friday (impacto: +28%)\n• Sazonalidade positiva\n• Lançamento de produtos novos\n• Campanhas de marketing planejadas",
        
        "🎯 Quais produtos devo promover esta semana?":
            "🚀 **Top 5 Produtos para Promoção**\n\n1. **Smartphone XYZ** - Estoque alto, margem 34%\n2. **Fone Bluetooth ABC** - Tendência crescente\n3. **Notebook DEF** - Época de volta às aulas\n4. **Smartwatch GHI** - Cross-sell com smartphones\n5. **Câmera JKL** - Sazonalidade favorável\n\n💰 **ROI Estimado**: 2.8x com margem promocional de 15%",
        
        "💰 Como otimizar minha margem de lucro?":
            "💡 **5 Estratégias de Otimização**\n\n1. **Precificação Dinâmica** (+3.2% margem)\n2. **Negociação com Fornecedores** (+5.8% margem)\n3. **Redução de Devoluções** (+1.9% margem)\n4. **Cross-selling Inteligente** (+4.1% margem)\n5. **Otimização Logística** (+2.3% margem)\n\n🎯 **Impacto Total**: +17.3% na margem bruta\n💰 **Incremento Mensal**: R$ 89.400",
        
        "📍 Quais regiões têm melhor performance?":
            "🏆 **Top 5 Regiões - Performance**\n\n1. **São Paulo** - R$ 1.247K (+18% vs mês anterior)\n2. **Rio de Janeiro** - R$ 847K (+12% vs mês anterior)\n3. **Minas Gerais** - R$ 623K (+25% vs mês anterior)\n4. **Rio Grande do Sul** - R$ 441K (+8% vs mês anterior)\n5. **Paraná** - R$ 398K (+15% vs mês anterior)\n\n📈 **Oportunidades**: Nordeste com potencial inexplorado"
    }
    
    response = responses.get(suggestion, "Desculpe, não consegui processar essa consulta no momento.")
    
    # Adicionar resposta ao histórico (simulado)
    st.success(f"**Aurum AI**: {response}")
    
    st.session_state.show_typing = False

def handle_user_input(user_input):
    """
    Processa input digitado pelo usuário
    """
    st.session_state.show_typing = True
    
    # Simular processamento IA
    time.sleep(1)
    
    # Gerar resposta baseada em keywords
    response = generate_ai_response(user_input)
    
    # Mostrar resposta
    st.success(f"**Aurum AI**: {response}")
    
    st.session_state.show_typing = False
    
    # Limpar input
    st.session_state.chat_input = ""

def generate_ai_response(user_input):
    """
    Gera resposta simulada baseada no input do usuário
    """
    input_lower = user_input.lower()
    
    # Respostas baseadas em keywords
    if any(word in input_lower for word in ['venda', 'vendas', 'faturamento', 'receita']):
        return """📊 **Análise de Vendas**

Com base nos dados atuais, identifiquei:
• Faturamento YTD: R$ 28.4M (+15.3% vs ano anterior)
• Crescimento médio mensal: 8.7%
• Sazonalidade: picos em maio e novembro

**Recomendações**:
• Aproveitar tendência crescente em eletrônicos
• Investir em marketing para Q4
• Otimizar mix de produtos de menor performance"""

    elif any(word in input_lower for word in ['cliente', 'clientes', 'churn', 'retenção']):
        return """👥 **Análise de Clientes**

**Métricas Principais**:
• Base ativa: 45.231 clientes
• Taxa de churn mensal: 8.5%
• LTV médio: R$ 671
• Tempo médio de relacionamento: 14.2 meses

**Insights**:
• Clientes premium (top 20%) geram 67% do faturamento
• Programa de fidelidade aumenta retenção em 31%
• Principais motivos de churn: preço (34%) e atendimento (28%)"""

    elif any(word in input_lower for word in ['previsão', 'forecast', 'futuro', 'próximo']):
        return """🔮 **Previsões & Projeções**

**Próximos 90 dias**:
• Faturamento projetado: R$ 4.2M
• Crescimento esperado: +18.5%
• Confiança do modelo: 94.2%

**Fatores de influência**:
• Sazonalidade: +12% (Black Friday)
• Lançamentos: +6% (novos produtos)
• Marketing: +8% (campanhas planejadas)
• Economia: -2% (cenário conservador)"""

    elif any(word in input_lower for word in ['produto', 'produtos', 'categoria', 'estoque']):
        return """🛒 **Análise de Produtos**

**Top Performers (último mês)**:
1. Smartphones: R$ 892K (+23%)
2. Laptops: R$ 654K (+18%) 
3. Fones de Ouvido: R$ 387K (+45%)
4. Smartwatches: R$ 298K (+31%)
5. Tablets: R$ 234K (+12%)

**Alertas**:
• 12 produtos com estoque baixo
• 3 categorias em tendência de queda
• Oportunidade: acessórios têm margem 40% maior"""

    elif any(word in input_lower for word in ['região', 'estado', 'geografia', 'localização']):
        return """📍 **Análise Geográfica**

**Performance por Região**:
• **Sudeste**: 52% das vendas (R$ 14.8M)
• **Sul**: 23% das vendas (R$ 6.5M) 
• **Nordeste**: 15% das vendas (R$ 4.3M)
• **Centro-Oeste**: 7% das vendas (R$ 2.0M)
• **Norte**: 3% das vendas (R$ 0.8M)

**Oportunidades**:
• Nordeste: +67% potencial de crescimento
• Logística: otimizar rotas Sul/Sudeste"""

    elif any(word in input_lower for word in ['financeiro', 'margem', 'lucro', 'custo']):
        return """💰 **Análise Financeira**

**Indicadores Principais**:
• Margem Bruta: 34.8% (meta: 35%)
• EBITDA: R$ 3.2M (11.3% da receita)
• ROI Marketing: 4.2:1
• Custo de aquisição (CAC): R$ 87

**Otimizações Identificadas**:
• Renegociação com fornecedores: +2.1% margem
• Redução de devoluções: +1.3% margem  
• Otimização logística: +0.8% margem"""

    else:
        return """🤖 **Assistente Aurum AI**

Olá! Sou especializado em análises de business intelligence e dados. 

**Posso te ajudar com**:
📊 Análises de vendas e performance
👥 Insights sobre clientes e comportamento  
🔮 Previsões e projeções futuras
🛒 Otimização de produtos e estoque
📍 Análises geográficas e regionais
💰 Métricas financeiras e rentabilidade

Digite uma pergunta específica ou escolha uma das sugestões acima!"""

def show_typing_indicator():
    """
    Mostra indicador de digitação
    """
    st.markdown("""
    <div style="display: flex; justify-content: flex-start; margin-bottom: 15px;">
        <div style="width: 35px; height: 35px; background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%); 
                   border-radius: 50%; margin-right: 10px; display: flex; align-items: center; 
                   justify-content: center; color: white; font-weight: bold;">🤖</div>
        <div style="background: rgba(255, 255, 255, 0.05); color: #a0a0a0; 
                   padding: 12px 18px; border-radius: 18px 18px 18px 4px; 
                   border: 1px solid rgba(255, 255, 255, 0.1);">
            <div style="display: flex; align-items: center;">
                <span>Aurum AI está digitando</span>
                <div style="margin-left: 8px;">
                    <span style="animation: blink 1.4s infinite both;">●</span>
                    <span style="animation: blink 1.4s infinite both; animation-delay: 0.2s;">●</span>
                    <span style="animation: blink 1.4s infinite both; animation-delay: 0.4s;">●</span>
                </div>
            </div>
        </div>
    </div>
    
    <style>
    @keyframes blink {
        0%, 80%, 100% { opacity: 0; }
        40% { opacity: 1; }
    }
    </style>
    """, unsafe_allow_html=True)