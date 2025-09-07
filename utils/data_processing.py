import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# Cache para melhor performance
@st.cache_data
def load_olist_data(data_path='data/'):
    """
    Carrega todos os datasets de business intelligence
    """
    try:
        # Carregar datasets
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
    
    except Exception as e:
        st.error(f"Erro ao carregar dados: {str(e)}")
        # Retornar dados simulados para demo
        return generate_sample_data()

def generate_sample_data():
    """
    Gera dados de exemplo para demonstração
    """
    np.random.seed(42)
    n_orders = 10000
    
    # Simular dados principais
    orders = pd.DataFrame({
        'order_id': [f'order_{i}' for i in range(n_orders)],
        'customer_id': [f'customer_{np.random.randint(1, 2000)}' for _ in range(n_orders)],
        'order_status': np.random.choice(['delivered', 'shipped', 'processing'], n_orders, p=[0.9, 0.07, 0.03]),
        'order_purchase_timestamp': pd.date_range(start='2017-01-01', end='2018-12-31', periods=n_orders),
        'order_delivered_customer_date': pd.date_range(start='2017-01-08', end='2019-01-07', periods=n_orders),
    })
    
    # Simular itens
    order_items = pd.DataFrame({
        'order_id': orders['order_id'].values,
        'product_id': [f'product_{np.random.randint(1, 500)}' for _ in range(n_orders)],
        'seller_id': [f'seller_{np.random.randint(1, 100)}' for _ in range(n_orders)],
        'price': np.random.uniform(10, 1000, n_orders),
        'freight_value': np.random.uniform(5, 50, n_orders)
    })
    
    # Simular clientes
    unique_customers = orders['customer_id'].unique()
    customers = pd.DataFrame({
        'customer_id': unique_customers,
        'customer_city': np.random.choice(['São Paulo', 'Rio de Janeiro', 'Belo Horizonte', 
                                          'Brasília', 'Curitiba', 'Salvador'], len(unique_customers)),
        'customer_state': np.random.choice(['SP', 'RJ', 'MG', 'DF', 'PR', 'BA'], len(unique_customers))
    })
    
    # Simular pagamentos
    payments = pd.DataFrame({
        'order_id': orders['order_id'].values,
        'payment_type': np.random.choice(['credit_card', 'boleto', 'debit_card', 'voucher'], 
                                       n_orders, p=[0.7, 0.2, 0.08, 0.02]),
        'payment_installments': np.random.choice([1, 2, 3, 4, 5, 6], n_orders, p=[0.5, 0.2, 0.1, 0.1, 0.05, 0.05]),
        'payment_value': order_items['price'].values + order_items['freight_value'].values
    })
    
    # Simular reviews
    reviews = pd.DataFrame({
        'order_id': orders['order_id'].values,
        'review_score': np.random.choice([1, 2, 3, 4, 5], n_orders, p=[0.05, 0.05, 0.1, 0.3, 0.5])
    })
    
    # Criar df_main
    df_main = orders.merge(order_items, on='order_id') \
                   .merge(customers, on='customer_id') \
                   .merge(payments, on='order_id') \
                   .merge(reviews, on='order_id')
    
    # Adicionar categoria de produto
    df_main['product_category_name_english'] = np.random.choice(
        ['electronics', 'fashion', 'home_decor', 'sports', 'books', 'toys'], 
        len(df_main)
    )
    
    return {
        'orders': orders,
        'order_items': order_items,
        'customers': customers,
        'payments': payments,
        'reviews': reviews,
        'products': pd.DataFrame(),
        'sellers': pd.DataFrame(),
        'df_main': df_main
    }

def calculate_kpis(df):
    """
    Calcula KPIs principais
    """
    kpis = {}
    
    # Receita Total
    kpis['total_revenue'] = df['price'].sum()
    
    # Número de Pedidos
    kpis['total_orders'] = df['order_id'].nunique()
    
    # Ticket Médio
    kpis['avg_ticket'] = kpis['total_revenue'] / kpis['total_orders']
    
    # Clientes Únicos
    kpis['unique_customers'] = df['customer_id'].nunique()
    
    # Taxa de Conversão (simulada)
    kpis['conversion_rate'] = 0.025  # 2.5%
    
    # NPS Score
    if 'review_score' in df.columns:
        kpis['nps_score'] = calculate_nps(df['review_score'])
    else:
        kpis['nps_score'] = 72
    
    # Tempo Médio de Entrega
    if 'order_delivered_customer_date' in df.columns and 'order_purchase_timestamp' in df.columns:
        delivery_time = (df['order_delivered_customer_date'] - df['order_purchase_timestamp']).dt.days
        kpis['avg_delivery_days'] = delivery_time.mean()
    else:
        kpis['avg_delivery_days'] = 12.5
    
    # Taxa de Recompra
    orders_per_customer = df.groupby('customer_id')['order_id'].nunique()
    kpis['repurchase_rate'] = (orders_per_customer > 1).sum() / len(orders_per_customer)
    
    return kpis

def calculate_nps(scores):
    """
    Calcula Net Promoter Score
    """
    promoters = (scores >= 4).sum()
    detractors = (scores <= 2).sum()
    total = len(scores)
    
    nps = ((promoters - detractors) / total) * 100
    return round(nps, 1)

def prepare_time_series(df, date_col='order_purchase_timestamp', value_col='price', freq='D'):
    """
    Prepara dados para análise de série temporal
    """
    # Agregar por período
    ts_data = df.groupby(pd.Grouper(key=date_col, freq=freq))[value_col].sum().reset_index()
    ts_data.columns = ['date', 'value']
    
    # Preencher datas faltantes
    ts_data = ts_data.set_index('date').asfreq(freq, fill_value=0).reset_index()
    
    return ts_data

def calculate_rfm(df):
    """
    Calcula segmentação RFM (Recency, Frequency, Monetary)
    """
    # Data de referência (última data do dataset)
    reference_date = df['order_purchase_timestamp'].max()
    
    # Calcular RFM
    rfm = df.groupby('customer_id').agg({
        'order_purchase_timestamp': lambda x: (reference_date - x.max()).days,  # Recency
        'order_id': 'nunique',  # Frequency
        'price': 'sum'  # Monetary
    }).reset_index()
    
    rfm.columns = ['customer_id', 'recency', 'frequency', 'monetary']
    
    # Criar quartis
    rfm['r_quartile'] = pd.qcut(rfm['recency'], 4, labels=[4, 3, 2, 1])
    rfm['f_quartile'] = pd.qcut(rfm['frequency'].rank(method='first'), 4, labels=[1, 2, 3, 4])
    rfm['m_quartile'] = pd.qcut(rfm['monetary'], 4, labels=[1, 2, 3, 4])
    
    # Criar score RFM
    rfm['rfm_score'] = rfm['r_quartile'].astype(str) + rfm['f_quartile'].astype(str) + rfm['m_quartile'].astype(str)
    
    # Segmentar clientes
    def segment_customers(row):
        if row['rfm_score'] in ['444', '434', '443']:
            return 'Champions'
        elif row['rfm_score'] in ['433', '432', '423', '424', '442']:
            return 'Loyal Customers'
        elif row['rfm_score'] in ['333', '334', '343', '344', '433', '434']:
            return 'Potential Loyalists'
        elif row['rfm_score'] in ['411', '412', '421', '422']:
            return 'New Customers'
        elif row['rfm_score'] in ['311', '312', '321', '322']:
            return 'Promising'
        elif row['rfm_score'] in ['211', '212', '221', '222']:
            return 'Need Attention'
        elif row['rfm_score'] in ['111', '112', '121', '122']:
            return 'At Risk'
        else:
            return 'Others'
    
    rfm['segment'] = rfm.apply(segment_customers, axis=1)
    
    return rfm

def calculate_cohort_retention(df):
    """
    Calcula análise de cohort para retenção
    """
    # Criar cohort baseado no mês da primeira compra
    df['order_month'] = df['order_purchase_timestamp'].dt.to_period('M')
    df['cohort'] = df.groupby('customer_id')['order_purchase_timestamp'].transform('min').dt.to_period('M')
    
    # Calcular períodos desde o cohort
    df['cohort_period'] = (df['order_month'] - df['cohort']).apply(lambda x: x.n)
    
    # Criar matriz de retenção
    cohort_data = df.groupby(['cohort', 'cohort_period'])['customer_id'].nunique().unstack(fill_value=0)
    
    # Calcular percentuais de retenção
    cohort_size = cohort_data.iloc[:, 0]
    retention_matrix = cohort_data.divide(cohort_size, axis=0) * 100
    
    return retention_matrix

def predict_next_month_revenue(df, model_type='linear'):
    """
    Prevê receita do próximo mês usando diferentes modelos
    """
    # Preparar dados
    ts_data = prepare_time_series(df, freq='M')
    
    if len(ts_data) < 3:
        # Dados insuficientes, retornar estimativa simples
        return ts_data['value'].mean() * 1.1
    
    # Usar média móvel simples para previsão básica
    last_3_months = ts_data['value'].tail(3).mean()
    growth_rate = ts_data['value'].pct_change().mean()
    
    prediction = last_3_months * (1 + growth_rate)
    
    return prediction

def detect_anomalies(df, column='price', threshold=3):
    """
    Detecta anomalias usando z-score
    """
    z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
    anomalies = df[z_scores > threshold]
    
    return anomalies

def create_customer_segments(df):
    """
    Cria segmentos de clientes usando K-means
    """
    # Preparar features
    customer_features = df.groupby('customer_id').agg({
        'order_id': 'nunique',
        'price': ['sum', 'mean'],
        'review_score': 'mean'
    }).reset_index()
    
    customer_features.columns = ['customer_id', 'n_orders', 'total_spent', 'avg_ticket', 'avg_rating']
    
    # Normalizar features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(customer_features[['n_orders', 'total_spent', 'avg_ticket', 'avg_rating']].fillna(0))
    
    # Aplicar K-means
    kmeans = KMeans(n_clusters=4, random_state=42)
    customer_features['segment'] = kmeans.fit_predict(features_scaled)
    
    # Nomear segmentos
    segment_names = {
        0: 'Price Sensitive',
        1: 'Premium Customers',
        2: 'Regular Buyers',
        3: 'New Customers'
    }
    
    customer_features['segment_name'] = customer_features['segment'].map(segment_names)
    
    return customer_features