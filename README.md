# SBBD_DSW_PPM2026: Dataset Semi-Sintético para PPM: Heurísticas de Negócio e Incerteza Estocástica em Ambientes de Simulação

Este repositório contém o artefato técnico apresentado no **Dataset Showcase Workshop (DSW)** da **VIII EDIÇÃO SBBD 2026**. O projeto disponibiliza um *dataset* semissintético de alta fidelidade voltado para o Gerenciamento de Portfólio de Projetos (PPM), integrando heurísticas de negócio e modelagem de incerteza estocástica.

## 📊 Visão Geral do Artefato
* **Volume:** 4.000 instâncias de projetos corporativos.
* **Variável Target:** `Target_Status` (Binário: 0 para Sucesso, 1 para Falha).
* **Taxa de Falha:** 25,17% de desfechos com VPL Realizado <= 0.
* **Simulação:** Geração via Monte Carlo com 1.000 iterações por registro para convergência estatística.

## 🛠️ Engenharia de Dados
O diferencial deste conjunto de dados reside na incorporação de regras de domínio como atributos preditores (*features*):
* **WSJF (Weighted Shortest Job First):** Priorização baseada em fluxo de valor.
* **Matriz GUT:** Criticidade técnica baseada em Gravidade, Urgência e Tendência.
* **Matriz Esforço x Impacto:** Identificação de *Quick Wins* operacionais.
* **Incerteza:** Calibrado com desvio padrão de 15% para custos e 10% para cronogramas.

## 📂 Arquivos Disponíveis
* `PPM_Dataset_SBBD2026.csv`: Dataset consolidado e rotulado.
* `sbdd_dsw_ppm2026.py`: Script Python para a geração estocástica e extração das heurísticas.
* `Requirements.txt`: Dependências necessárias para execução (pandas, numpy, etc.)

## ⚖️ Licença
Este *dataset* é derivado de uma base seminal disponível publicamente e é distribuído sob a licença **MIT** para fins de pesquisa e desenvolvimento acadêmico.
