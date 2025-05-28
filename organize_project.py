import os
import shutil

def create_project_structure():
    """
    Cria a estrutura de pastas do projeto e move os arquivos para os locais corretos
    """
    
    # Definir estrutura de pastas
    folders = [
        '.streamlit',
        'data',
        'data/raw',
        'data/processed',
        'utils',
        'pages',
        'assets',
        'assets/images',
        'assets/styles',
        'notebooks',
        'models',
        'models/saved',
        'reports',
        'tests'
    ]
    
    # Criar pastas
    print("📁 Criando estrutura de pastas...")
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"  ✓ Criada pasta: {folder}")
    
    # Mover arquivos para locais corretos
    print("\n📦 Organizando arquivos...")
    
    # Mover arquivo de configuração do Streamlit
    if os.path.exists('config.toml') and not os.path.exists('.streamlit/config.toml'):
        shutil.move('config.toml', '.streamlit/config.toml')
        print("  ✓ config.toml → .streamlit/config.toml")
    
    # Mover arquivos de utilidades
    utils_files = ['data_processing.py', 'ml_models.py']
    for file in utils_files:
        if os.path.exists(file) and not os.path.exists(f'utils/{file}'):
            shutil.move(file, f'utils/{file}')
            print(f"  ✓ {file} → utils/{file}")
    
    # Criar __init__.py nas pastas Python
    python_folders = ['utils', 'pages', 'models', 'tests']
    for folder in python_folders:
        init_file = os.path.join(folder, '__init__.py')
        if not os.path.exists(init_file):
            with open(init_file, 'w') as f:
                f.write('# -*- coding: utf-8 -*-\n')
            print(f"  ✓ Criado {init_file}")
    
    # Criar arquivo .gitignore
    if not os.path.exists('.gitignore'):
        gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/
.env

# Streamlit
.streamlit/secrets.toml
*.log

# Data
data/raw/*.csv
data/processed/*.csv
*.xlsx
*.xls

# Models
models/saved/*.pkl
models/saved/*.joblib
models/saved/*.h5

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Jupyter
.ipynb_checkpoints/
*.ipynb

# Reports
reports/*.html
reports/*.pdf

# Temp
temp/
tmp/
cache/
"""
        with open('.gitignore', 'w') as f:
            f.write(gitignore_content)
        print("  ✓ Criado .gitignore")
    
    # Criar arquivo de exemplo de secrets para Streamlit
    secrets_example = """.streamlit/secrets.toml.example"""
    if not os.path.exists(secrets_example):
        secrets_content = """# Exemplo de arquivo de configuração de secrets
# Renomeie este arquivo para secrets.toml e adicione suas credenciais

[database]
host = "localhost"
port = 5432
database = "olist_db"
username = "seu_usuario"
password = "sua_senha"

[api_keys]
openai_api_key = "sua_chave_api"
google_maps_api_key = "sua_chave_api"

[aws]
access_key_id = "seu_access_key"
secret_access_key = "seu_secret_key"
region = "us-east-1"
"""
        with open(secrets_example, 'w') as f:
            f.write(secrets_content)
        print(f"  ✓ Criado {secrets_example}")
    
    # Criar README para cada pasta importante
    folder_readmes = {
        'data': """# 📊 Pasta de Dados

## Estrutura:
- **raw/**: Dados originais do Olist (não versionados no git)
- **processed/**: Dados processados e transformados

## Como adicionar os dados:
1. Baixe o dataset do Kaggle: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
2. Extraia todos os CSVs para a pasta `raw/`
""",
        'utils': """# 🛠️ Utilitários

## Arquivos:
- **data_processing.py**: Funções para processar e transformar dados
- **ml_models.py**: Modelos de Machine Learning e IA
""",
        'pages': """# 📑 Páginas do Dashboard

## Estrutura:
- **ml_predictions.py**: Página de ML & Previsões
- **sales_analysis.py**: Análise de Vendas
- **customer_analytics.py**: Customer Analytics  
- **geo_analysis.py**: Análise Geográfica
- **financial_analysis.py**: Análise Financeira
""",
        'models': """# 🤖 Modelos Treinados

## Estrutura:
- **saved/**: Modelos serializados (.pkl, .joblib)
- Scripts para treinar e salvar modelos
""",
        'assets': """# 🎨 Assets

## Estrutura:
- **images/**: Imagens, logos, ícones
- **styles/**: Arquivos CSS customizados
- **data/**: Dados estáticos (JSON, etc)
"""
    }
    
    for folder, content in folder_readmes.items():
        readme_path = os.path.join(folder, 'README.md')
        if not os.path.exists(readme_path):
            with open(readme_path, 'w') as f:
                f.write(content)
            print(f"  ✓ Criado {readme_path}")
    
    # Criar script de inicialização
    if not os.path.exists('run.py'):
        run_content = """#!/usr/bin/env python
# -*- coding: utf-8 -*-
\"\"\"
Script para executar o dashboard Olist Analytics
\"\"\"

import os
import sys
import subprocess

def main():
    \"\"\"Executa o dashboard Streamlit\"\"\"
    
    # Verificar se o ambiente virtual está ativado
    if not hasattr(sys, 'real_prefix') and not (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("⚠️  Atenção: Ambiente virtual não detectado!")
        print("   Recomenda-se usar um ambiente virtual.")
        print("   Para criar: python -m venv venv")
        print("   Para ativar: venv\\\\Scripts\\\\activate (Windows) ou source venv/bin/activate (Linux/Mac)")
        response = input("\\nDeseja continuar assim mesmo? (s/n): ")
        if response.lower() != 's':
            return
    
    # Verificar se as dependências estão instaladas
    try:
        import streamlit
        import pandas
        import plotly
    except ImportError:
        print("❌ Dependências não encontradas!")
        print("   Execute: pip install -r requirements.txt")
        return
    
    # Executar Streamlit
    print("🚀 Iniciando Olist Analytics Dashboard...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])

if __name__ == "__main__":
    main()
"""
        with open('run.py', 'w') as f:
            f.write(run_content)
        os.chmod('run.py', 0o755)  # Tornar executável
        print("  ✓ Criado run.py")
    
    print("\n✅ Estrutura do projeto organizada com sucesso!")
    print("\n📝 Próximos passos:")
    print("1. Baixe os dados do Olist e coloque em data/raw/")
    print("2. Execute: python run.py")
    print("3. Acesse: http://localhost:8501")

if __name__ == "__main__":
    create_project_structure()
    
    print("\n📁 Estrutura final do projeto:")
    print("""
CaseOlist/
├── 📄 app.py                    # Aplicação principal
├── 📄 run.py                    # Script de inicialização
├── 📄 requirements.txt          # Dependências
├── 📄 README.md                 # Documentação
├── 📄 .gitignore               # Arquivos ignorados pelo git
├── 📄 organize_project.py      # Este script (pode ser deletado após uso)
│
├── 📁 .streamlit/              # Configurações do Streamlit
│   ├── config.toml
│   └── secrets.toml.example
│
├── 📁 data/                    # Datasets
│   ├── README.md
│   ├── raw/                    # Dados originais
│   └── processed/              # Dados processados
│
├── 📁 utils/                   # Utilitários
│   ├── __init__.py
│   ├── README.md
│   ├── data_processing.py
│   └── ml_models.py
│
├── 📁 pages/                   # Páginas do dashboard
│   ├── __init__.py
│   ├── README.md
│   ├── ml_predictions.py       # (a ser criado)
│   ├── sales_analysis.py       # (a ser criado)
│   ├── customer_analytics.py   # (a ser criado)
│   ├── geo_analysis.py         # (a ser criado)
│   └── financial_analysis.py   # (a ser criado)
│
├── 📁 models/                  # Modelos ML
│   ├── __init__.py
│   ├── README.md
│   └── saved/                  # Modelos treinados
│
├── 📁 assets/                  # Recursos visuais
│   ├── README.md
│   ├── images/                 # Imagens e logos
│   └── styles/                 # CSS customizado
│
├── 📁 notebooks/               # Jupyter notebooks
├── 📁 reports/                 # Relatórios gerados
└── 📁 tests/                   # Testes unitários
        └── __init__.py
    """)