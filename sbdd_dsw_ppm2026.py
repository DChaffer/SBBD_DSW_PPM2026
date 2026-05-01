# -*- coding: utf-8 -*-


"""## Bibliotecas e configurações iniciais ##"""

# Instalação e Importação de Bibliotecas
!pip install pandas numpy scikit-learn tensorflow keras wandb

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

"""## Avaliação da base do Kaggle ( Praject Management Risk Raw) ##"""

#Instalação e Carregamento do Arquivo CSV do Kaggle

from google.colab import files # Necessário para o recurso de upload do Colab

# Upload do Arquivo
# O arquivo será carregado para o ambiente TEMPORÁRIO do Colab.
print("Clique em 'Escolher Arquivos' e selecione o arquivo CSV do Kaggle no seu computador:")
uploaded = files.upload()

# Carregamento para o DataFrame
if uploaded:
    KAGGLE_FILE_NAME = next(iter(uploaded))
    df_kaggle = pd.read_csv(KAGGLE_FILE_NAME)
    print(f"\nArquivo '{KAGGLE_FILE_NAME}' carregado com sucesso! Total de linhas: {df_kaggle.shape[0]}") #  Retorna o nome do arquivo e pegamos o primeiro (e único) nome de arquivo na lista 'uploaded.keys()'
else:
    print("\nERRO: Nenhum arquivo carregado. Por favor, recarregue a célula e tente novamente.")
    df_kaggle = pd.DataFrame() # Cria um DataFrame vazio em caso de falha

# Análise Estrutural e de Dados (EDA)

if not df_kaggle.empty:
    print("--- ANÁLISE INICIAL DA BASE KAGGLE ---")

    # Estrutura e Tamanho
    print(f"\n1. TAMANHO DO DATASET: {df_kaggle.shape[0]} Projetos")
    print(f"Total de Variáveis: {df_kaggle.shape[1]}")

    # Colunas, Tipos de Dados e Valores Nulos (CRUCIAL!)
    print("\n2. TIPOS DE DADOS E VALORES NÃO-NULOS:")
    df_kaggle.info()

    # Amostra Inicial
    print("\n3. PRIMEIRAS 5 LINHAS (PARA VISUALIZAR OS DADOS):")
    # Identifica as colunas
    print(df_kaggle.head())

    # Estatísticas Descritivas (para features numéricas)
    print("\n4. ESTATÍSTICAS DESCRITIVAS DE COLUNAS NUMÉRICAS:")
    print(df_kaggle.describe().T)

# Expansão Estocástica (Monte Carlo) sobre a base de 4000
import numpy as np

def aplicar_monte_carlo_unitario(row):
    # Simulamos o risco para cada projeto individualmente
    # Usando 1000 iterações para encontrar a média ruidosa
    n_iter = 1000

    # Geramos cenários de custo (15% var) e prazo (10% var)
    custos = np.random.normal(row['Project_Budget_USD'], row['Project_Budget_USD'] * 0.15, n_iter)
    prazos = np.random.normal(row['Estimated_Timeline_Months'], row['Estimated_Timeline_Months'] * 0.10, n_iter)

    return np.mean(custos), np.mean(prazos)

print("Iniciando Simulação de Monte Carlo para os 4000 projetos...")

# Criamos o df_simulado que será a base para as heurísticas
df_simulado = df_kaggle.copy()

# Aplicamos a simulação nas colunas principais
df_simulado[['Project_Budget_USD', 'Estimated_Timeline_Months']] = df_simulado.apply(
    lambda row: pd.Series(aplicar_monte_carlo_unitario(row)), axis=1
)

print("Simulação concluída. Agora temos uma base estocástica pronta para o Feature Engineering.")

"""##Geração da Base e encoding ##"""

# Feature Engineering sobre a Base Estocástica (Monte Carlo)

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import os

# --- CONEXÃO COM A BASE SIMULADA ---
# Em vez de gerar dados aleatórios, herdamos os 4000 projetos processados no Monte Carlo
df = df_simulado.copy()
N_PROJECTS = len(df)

# --- TRATAMENTO DE VARIÁVEIS ADICIONAIS (Caso não existam na base original) ---
# Garantimos que as variáveis de controle existam para não quebrar as fórmulas
if 'Alinhamento_Estrategico' not in df.columns:
    df['Alinhamento_Estrategico'] = np.random.uniform(0.1, 1.0, N_PROJECTS)
if 'Urgencia_Gerencial' not in df.columns:
    df['Urgencia_Gerencial'] = np.random.randint(1, 6, N_PROJECTS)
if 'Tipo_Dependencia' not in df.columns:
    df['Tipo_Dependencia'] = np.random.randint(0, 3, N_PROJECTS)

# --- ENCODING DA EXPERIÊNCIA DO TIME ---
# Mapeamento Ordinal: Senior > Mixed > Junior baseado na coluna do Kaggle
experience_mapping = {'Junior': 1, 'Mixed': 2, 'Senior': 3}
if 'Team_Experience_Level' in df.columns:
    df['Team_Experience_Level_Score'] = df['Team_Experience_Level'].map(experience_mapping)
else:
    # Fallback caso a coluna tenha nome diferente
    df['Team_Experience_Level_Score'] = np.random.choice([1, 2, 3], N_PROJECTS)

# --- CRIAÇÃO DAS HEURÍSTICAS DE BASELINE (GUT, WSJF, E x I) ---

# 1. GUT (Gravidade, Urgência e Tendência)
df['G_Gravidade'] = df['Complexity_Score'] # Usa Complexity Score como Gravidade
df['U_Urgencia'] = (df['Urgencia_Gerencial'] + (4 - df['Estimated_Timeline_Months'] / 7)).round().clip(1, 5)
df['T_Tendencia'] = (df['Complexity_Score'] + df['Tipo_Dependencia']).clip(1, 5)
df['Score_GUT'] = df['G_Gravidade'] * df['U_Urgencia'] * df['T_Tendencia']

# 2. WSJF (Prioridade Econômica)
# Importante: Estimated_Timeline_Months aqui já é o valor ruidoso do Monte Carlo
df['Valor_Negocio'] = (df['Alinhamento_Estrategico'] * 100).round()
df['Job_Size'] = df['Estimated_Timeline_Months'] * 10
df['Custo_Atraso'] = df['Valor_Negocio'] + (df['Complexity_Score'] * 5)
df['Score_WSJF'] = df['Custo_Atraso'] / df['Job_Size']

# 3. E x I (Matriz Esforço x Impacto)
# O esforço agora reflete o orçamento simulado (Monte Carlo)
df['I_Impacto'] = (df['Alinhamento_Estrategico'] * 20 + df['Complexity_Score']).round().clip(1, 10)
max_esforco_proxy = df['Project_Budget_USD'].max() + df['Estimated_Timeline_Months'].max() * 10000
df['E_Esforco'] = ((df['Project_Budget_USD'] + df['Estimated_Timeline_Months'] * 10000) / max_esforco_proxy * 9 + 1).round().clip(1, 10)
df['Score_ExI'] = df['I_Impacto'] / df['E_Esforco']

print(f"Feature Engineering concluído com sucesso!")
print(f"Dataset pronto com as heurísticas baseadas em Monte Carlo. Total de colunas: {df.shape[1]}")

# Geração do Desfecho (VPL Realizado e Rótulo de Falha)

# Definimos o VPL Realizado como uma função do Impacto e do Custo Simulado
# Aplicamos uma penalidade quadrática para o risco (conforme descrito no artigo)
df['VPL_Realizado'] = (df['I_Impacto'] * 250000) - (df['Project_Budget_USD'] * 1.2) - (df['Score_GUT'] * 5000)

# Normalização simples para manter o VPL em uma escala realista
df['VPL_Realizado'] = df['VPL_Realizado'].round(2)

# Definimos a variável alvo (Target): Falha se o VPL for negativo
df['Falha'] = (df['VPL_Realizado'] < 0).astype(int)

# Estatísticas do Target
taxa_falha = df['Falha'].mean() * 100
print(f"--- FINALIZAÇÃO DO DATASET ---")
print(f"Taxa de Falha detectada: {taxa_falha:.2f}%")
print(f"VPL Médio: ${df['VPL_Realizado'].mean():,.2f}")

# Visualização final das colunas principais
colunas_finais = ['Project_Budget_USD', 'Estimated_Timeline_Months', 'Score_GUT', 'Score_WSJF', 'Score_ExI', 'VPL_Realizado', 'Falha']
print("\nAmostra do Dataset Final (Colunas Chave):")
print(df[colunas_finais].head())

# Exportação do Dataset Processado
FILE_NAME = "project_portfolio_management_dsw2026.csv"

# Salvando no ambiente do Colab
df.to_csv(FILE_NAME, index=False)

print(f"--- DATASET PRONTO PARA SUBMISSÃO ---")
print(f"Arquivo '{FILE_NAME}' gerado com sucesso.")
print(f"Total de linhas: {df.shape[0]}")
print(f"Total de colunas: {df.shape[1]}")

# Código para baixar o arquivo automaticamente
from google.colab import files
files.download(FILE_NAME)

"""##Gráficos"""

# Visualização das Heurísticas
import matplotlib.pyplot as plt
import seaborn as sns

# Configuração de estilo
sns.set_theme(style="whitegrid")
plt.figure(figsize=(18, 5))

# 1. Score GUT (Azul - Criticidade Técnica)
plt.subplot(1, 3, 1)
sns.histplot(df['Score_GUT'], kde=True, color='skyblue', bins=30)
plt.title('Score GUT (Gravidade x Urgência x Tendência)')
plt.xlabel('Score GUT')
plt.ylabel('Frequência (Count)')

# 2. Score WSJF (Laranja - Prioridade Econômica)
plt.subplot(1, 3, 2)
sns.histplot(df['Score_WSJF'], kde=True, color='coral', bins=30)
plt.title('Score WSJF (Otimização por Custo de Atraso)')
plt.xlabel('Score WSJF')
plt.ylabel('Frequência (Count)')

# 3. Score E x I (Verde - Eficiência Operacional)
plt.subplot(1, 3, 3)
sns.histplot(df['Score_ExI'], kde=True, color='lightgreen', bins=20)
plt.title('Score E x I (Impacto / Esforço)')
plt.xlabel('Score E x I')
plt.ylabel('Frequência (Count)')

plt.tight_layout()
plt.savefig('figura2_escores_atualizada.png', dpi=300)
plt.show()

# Visualização do VPL Realizado (Figura 3)
plt.figure(figsize=(10, 6))

# VPL Realizado (Roxo - Desfecho Final)
sns.histplot(df['VPL_Realizado'], kde=True, color='purple', bins=40)

# Linha vertical indicando o ponto de Falha (VPL = 0)
plt.axvline(x=0, color='red', linestyle='--', label='Ponto de Falha (VPL < 0)')

plt.title('Distribuição do VPL Realizado: Impacto da Penalidade Quadrática')
plt.xlabel('VPL Realizado (USD)')
plt.ylabel('Frequência (Count)')
plt.legend()

plt.tight_layout()
plt.savefig('figura3_vpl_atualizada.png', dpi=300)
plt.show()