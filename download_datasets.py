import os
import requests
import zipfile
import io
import shutil

print("Iniciando download dos datasets da Olist...")

# URLs para os arquivos
olist_data_url = "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets"
base_url = "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets"

# Lista de arquivos necessários
files = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv"
]

# Diretório de destino
data_dir = "data"
os.makedirs(data_dir, exist_ok=True)

# Baixar e salvar os arquivos
for file in files:
    try:
        print(f"Baixando {file}...")
        url = f"{base_url}/{file}"
        response = requests.get(url)
        
        if response.status_code == 200:
            with open(os.path.join(data_dir, file), 'wb') as f:
                f.write(response.content)
            print(f"✓ {file} baixado com sucesso!")
        else:
            print(f"❌ Erro ao baixar {file}: Status code {response.status_code}")
            
            # Tentar URL alternativa
            alt_url = f"https://raw.githubusercontent.com/carlosfab/dataset/master/olist/{file}"
            alt_response = requests.get(alt_url)
            
            if alt_response.status_code == 200:
                with open(os.path.join(data_dir, file), 'wb') as f:
                    f.write(alt_response.content)
                print(f"✓ {file} baixado com sucesso (fonte alternativa)!")
            else:
                print(f"❌ Falha no backup também: Status code {alt_response.status_code}")
                
    except Exception as e:
        print(f"❌ Erro ao processar {file}: {str(e)}")

# Tentar baixar todo o dataset como um zip
try:
    print("\nTentando baixar o dataset completo como arquivo zip...")
    zip_url = "https://aicamp-data.s3.amazonaws.com/public/olist_data.zip"
    zip_response = requests.get(zip_url)
    
    if zip_response.status_code == 200:
        print("✓ Arquivo zip baixado com sucesso!")
        with zipfile.ZipFile(io.BytesIO(zip_response.content)) as zip_ref:
            zip_ref.extractall(data_dir)
        print("✓ Arquivos extraídos com sucesso!")
    else:
        print(f"❌ Erro ao baixar o arquivo zip: Status code {zip_response.status_code}")
        
except Exception as e:
    print(f"❌ Erro ao processar o arquivo zip: {str(e)}")

print("\nVerificando arquivos baixados...")
successfully_downloaded = []
for file in files:
    file_path = os.path.join(data_dir, file)
    if os.path.exists(file_path):
        file_size = os.path.getsize(file_path)
        print(f"✓ {file} - {file_size/1024:.1f} KB")
        successfully_downloaded.append(file)
    else:
        print(f"❌ {file} não encontrado")

print(f"\nBaixados {len(successfully_downloaded)}/{len(files)} arquivos")

if len(successfully_downloaded) < len(files):
    print("\nGerando dados sintéticos para os arquivos ausentes...")
    # Os dados sintéticos serão gerados automaticamente pelo dashboard quando necessário
    print("O dashboard gerará dados sintéticos para testes quando necessário.")

print("\nProcesso concluído!")
