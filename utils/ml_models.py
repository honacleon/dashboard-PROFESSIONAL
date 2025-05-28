import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.cluster import KMeans
import xgboost as xgb
from prophet import Prophet
import streamlit as st
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

@st.cache_data
def prepare_features_for_ml(df):
    """
    Prepara features para modelos de ML
    """
    # Criar features temporais
    df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
    df['year'] = df['order_purchase_timestamp'].dt.year
    df['month'] = df['order_purchase_timestamp'].dt.month
    df['day'] = df['order_purchase_timestamp'].dt.day
    df['dayofweek'] = df['order_purchase_timestamp'].dt.dayofweek
    df['hour'] = df['order_purchase_timestamp'].dt.hour
    df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
    
    # Features de cliente
    customer_features = df.groupby('customer_id').agg({
        'order_id': 'count',
        'price': ['mean', 'sum', 'std'],
        'review_score': 'mean'
    }).reset_index()
    
    customer_features.columns = ['customer_id', 'customer_orders', 'customer_avg_price', 
                                 'customer_total_spent', 'customer_price_std', 'customer_avg_review']
    
    # Merge com dataset principal
    df = df.merge(customer_features, on='customer_id', how='left')
    
    return df

@st.cache_resource
def train_sales_forecast_model(df):
    """
    Treina modelo de previsão de vendas usando Prophet
    """
    # Preparar dados para Prophet
    daily_sales = df.groupby(df['order_purchase_timestamp'].dt.date)['price'].sum().reset_index()
    daily_sales.columns = ['ds', 'y']
    
    # Adicionar sazonalidades e feriados brasileiros
    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=True,
        seasonality_mode='multiplicative',
        changepoint_prior_scale=0.05
    )
    
    # Adicionar feriados brasileiros
    brazilian_holidays = pd.DataFrame({
        'holiday': 'brazilian_holidays',
        'ds': pd.to_datetime([
            '2017-11-24', '2018-11-23',  # Black Friday
            '2017-12-25', '2018-12-25',  # Natal
            '2017-06-12', '2018-06-12',  # Dia dos Namorados
            '2017-05-14', '2018-05-13',  # Dia das Mães
        ]),
        'lower_window': -1,
        'upper_window': 1,
    })
    
    model.add_country_holidays(country_name='BR')
    
    # Treinar modelo
    model.fit(daily_sales)
    
    # Fazer previsões para próximos 90 dias
    future = model.make_future_dataframe(periods=90, freq='D')
    forecast = model.predict(future)
    
    return model, forecast

@st.cache_resource
def train_churn_prediction_model(df):
    """
    Treina modelo de previsão de churn usando Random Forest
    """
    # Preparar features
    customer_data = df.groupby('customer_id').agg({
        'order_id': 'count',
        'price': ['mean', 'sum'],
        'review_score': 'mean',
        'order_purchase_timestamp': ['min', 'max']
    }).reset_index()
    
    customer_data.columns = ['customer_id', 'n_orders', 'avg_price', 'total_spent', 
                            'avg_review', 'first_order', 'last_order']
    
    # Calcular dias desde última compra
    customer_data['days_since_last_order'] = (pd.Timestamp.now() - customer_data['last_order']).dt.days
    customer_data['customer_lifetime_days'] = (customer_data['last_order'] - customer_data['first_order']).dt.days
    
    # Criar target: churn se não comprou nos últimos 90 dias
    customer_data['churned'] = (customer_data['days_since_last_order'] > 90).astype(int)
    
    # Features para o modelo
    feature_cols = ['n_orders', 'avg_price', 'total_spent', 'avg_review', 'customer_lifetime_days']
    X = customer_data[feature_cols].fillna(0)
    y = customer_data['churned']
    
    # Dividir dados
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Treinar Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=42
    )
    
    rf_model.fit(X_train, y_train)
    
    # Avaliar modelo
    y_pred = rf_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return rf_model, accuracy, feature_importance, X.columns

@st.cache_resource
def train_ltv_prediction_model(df):
    """
    Treina modelo de previsão de Customer Lifetime Value usando XGBoost
    """
    # Preparar dados por cliente
    customer_ltv = df.groupby('customer_id').agg({
        'order_id': 'count',
        'price': ['sum', 'mean', 'std'],
        'review_score': 'mean',
        'order_purchase_timestamp': ['min', 'max'],
        'payment_installments': 'mean',
        'freight_value': 'mean'
    }).reset_index()
    
    customer_ltv.columns = ['customer_id', 'n_orders', 'total_revenue', 'avg_order_value', 
                           'order_value_std', 'avg_review', 'first_order', 'last_order',
                           'avg_installments', 'avg_freight']
    
    # Calcular tempo de vida do cliente
    customer_ltv['lifetime_days'] = (customer_ltv['last_order'] - customer_ltv['first_order']).dt.days + 1
    customer_ltv['revenue_per_day'] = customer_ltv['total_revenue'] / customer_ltv['lifetime_days']
    
    # Projetar LTV para próximos 365 dias
    customer_ltv['projected_ltv'] = customer_ltv['revenue_per_day'] * 365
    
    # Features para modelo
    feature_cols = ['n_orders', 'avg_order_value', 'order_value_std', 'avg_review', 
                   'lifetime_days', 'avg_installments', 'avg_freight']
    
    X = customer_ltv[feature_cols].fillna(0)
    y = customer_ltv['projected_ltv']
    
    # Remover outliers extremos
    y_q99 = y.quantile(0.99)
    mask = y <= y_q99
    X = X[mask]
    y = y[mask]
    
    # Dividir dados
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Treinar XGBoost
    xgb_model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    
    xgb_model.fit(X_train, y_train)
    
    # Avaliar modelo
    y_pred = xgb_model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    return xgb_model, r2, X.columns

@st.cache_data
def calculate_product_recommendations(df, n_recommendations=5):
    """
    Sistema de recomendação baseado em collaborative filtering
    """
    # Criar matriz de interação usuário-produto
    user_product_matrix = df.pivot_table(
        index='customer_id',
        columns='product_id',
        values='review_score',
        fill_value=0
    )
    
    # Calcular similaridade entre produtos (correlação)
    product_similarity = user_product_matrix.corr()
    
    # Função para recomendar produtos
    def get_recommendations(product_id, similarity_matrix, n=n_recommendations):
        if product_id not in similarity_matrix.columns:
            return []
        
        # Pegar produtos similares
        similar_products = similarity_matrix[product_id].sort_values(ascending=False)
        
        # Remover o próprio produto e pegar top N
        recommendations = similar_products[similar_products.index != product_id].head(n)
        
        return recommendations.index.tolist()
    
    # Criar dicionário de recomendações para produtos populares
    popular_products = df['product_id'].value_counts().head(20).index
    recommendations_dict = {}
    
    for product in popular_products:
        recommendations_dict[product] = get_recommendations(product, product_similarity)
    
    return recommendations_dict, product_similarity

@st.cache_data
def sentiment_analysis_reviews(df):
    """
    Análise de sentimento simples baseada em score e keywords
    """
    # Classificar sentimento baseado no score
    def classify_sentiment(score):
        if score >= 4:
            return 'Positivo'
        elif score == 3:
            return 'Neutro'
        else:
            return 'Negativo'
    
    df['sentiment'] = df['review_score'].apply(classify_sentiment)
    
    # Análise por categoria de produto
    sentiment_by_category = df.groupby(['product_category_name_english', 'sentiment']).size().unstack(fill_value=0)
    
    # Calcular percentuais
    sentiment_percentages = sentiment_by_category.div(sentiment_by_category.sum(axis=1), axis=0) * 100
    
    # Identificar categorias problemáticas (>20% reviews negativos)
    problematic_categories = sentiment_percentages[sentiment_percentages['Negativo'] > 20].index.tolist()
    
    return sentiment_percentages, problematic_categories

@st.cache_data
def detect_seasonal_patterns(df):
    """
    Detecta padrões sazonais nas vendas
    """
    # Agregação por mês
    df['year_month'] = pd.to_datetime(df['order_purchase_timestamp']).dt.to_period('M')
    monthly_sales = df.groupby('year_month')['price'].agg(['sum', 'count']).reset_index()
    
    # Calcular média móvel para identificar tendência
    monthly_sales['ma_3'] = monthly_sales['sum'].rolling(window=3, center=True).mean()
    monthly_sales['seasonal_index'] = monthly_sales['sum'] / monthly_sales['ma_3']
    
    # Identificar meses de alta e baixa temporada
    high_season_threshold = 1.1  # 10% acima da média
    low_season_threshold = 0.9   # 10% abaixo da média
    
    high_season_months = monthly_sales[monthly_sales['seasonal_index'] > high_season_threshold]['year_month'].tolist()
    low_season_months = monthly_sales[monthly_sales['seasonal_index'] < low_season_threshold]['year_month'].tolist()
    
    return monthly_sales, high_season_months, low_season_months

def predict_next_purchase_date(customer_id, df, model=None):
    """
    Prevê quando um cliente fará sua próxima compra
    """
    # Histórico do cliente
    customer_history = df[df['customer_id'] == customer_id].sort_values('order_purchase_timestamp')
    
    if len(customer_history) < 2:
        return None, "Dados insuficientes para previsão"
    
    # Calcular intervalo médio entre compras
    purchase_dates = pd.to_datetime(customer_history['order_purchase_timestamp'])
    intervals = purchase_dates.diff().dropna().dt.days
    avg_interval = intervals.mean()
    
    # Última compra
    last_purchase = purchase_dates.max()
    
    # Previsão simples
    next_purchase = last_purchase + timedelta(days=int(avg_interval))
    
    # Calcular probabilidade de compra nos próximos 30 dias
    days_since_last = (datetime.now() - last_purchase).days
    probability = max(0, min(1, days_since_last / avg_interval))
    
    return next_purchase, probability

def calculate_market_basket_analysis(df, min_support=0.01):
    """
    Análise de cesta de mercado para identificar produtos frequentemente comprados juntos
    """
    # Agrupar produtos por pedido
    basket = df.groupby(['order_id', 'product_id'])['order_item_id'].count().unstack(fill_value=0)
    
    # Converter para binário (comprou ou não)
    basket = basket.applymap(lambda x: 1 if x > 0 else 0)
    
    # Calcular frequência de pares de produtos
    product_pairs = {}
    products = basket.columns
    
    for i in range(len(products)):
        for j in range(i+1, len(products)):
            product1, product2 = products[i], products[j]
            
            # Contar co-ocorrências
            both_bought = ((basket[product1] == 1) & (basket[product2] == 1)).sum()
            
            if both_bought > 0:
                support = both_bought / len(basket)
                
                if support >= min_support:
                    product_pairs[(product1, product2)] = {
                        'support': support,
                        'count': both_bought
                    }
    
    # Ordenar por support
    top_pairs = sorted(product_pairs.items(), key=lambda x: x[1]['support'], reverse=True)[:20]
    
    return top_pairs

def anomaly_detection_orders(df, threshold=3):
    """
    Detecta pedidos anômalos (possíveis fraudes ou erros)
    """
    # Features para detecção de anomalias
    order_features = df.groupby('order_id').agg({
        'price': 'sum',
        'freight_value': 'sum',
        'product_id': 'count',
        'payment_installments': 'max',
        'payment_value': 'sum'
    }).reset_index()
    
    order_features.columns = ['order_id', 'total_price', 'total_freight', 
                             'n_items', 'max_installments', 'total_payment']
    
    # Calcular z-scores
    for col in ['total_price', 'total_freight', 'n_items']:
        mean = order_features[col].mean()
        std = order_features[col].std()
        order_features[f'{col}_zscore'] = np.abs((order_features[col] - mean) / std)
    
    # Identificar anomalias
    anomaly_mask = (
        (order_features['total_price_zscore'] > threshold) |
        (order_features['total_freight_zscore'] > threshold) |
        (order_features['n_items_zscore'] > threshold)
    )
    
    anomalous_orders = order_features[anomaly_mask]
    
    return anomalous_orders, order_features