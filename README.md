# CardioCheck AI ❤️‍🩹

Uma solução híbrida para triagem cardiovascular que combina Machine Learning com as regras clínicas da SBC 2024 — diagnóstico rápido, explicável e pronto para uso em protótipos clínicos e educacionais. 🧠📊

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-%23FF4B4B.svg?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.2-orange)
![Status](https://img.shields.io/badge/Status-Em%20desenvolvimento-red)

**Sobre o Projeto**

CardioCheck AI é uma ferramenta híbrida de triagem cardiovascular que une dois pilares:
- Análise estatística baseada em modelos de Machine Learning (treinados com dados agrupados em `organiza_database/cardio_train.csv`).
- Regras clínicas padronizadas da **SBC 2024** para interpretação e suporte ao diagnóstico.

O objetivo é fornecer um diagnóstico inicial em tempo real, uma estimativa de risco futuro (10 anos) e recomendações educacionais, tudo apresentado com explicabilidade (XAI) para favorecer a confiança clínica e a auditoria das decisões do modelo. ⚖️🩺

**Funcionalidades Chave**

- **Diagnóstico em Tempo Real:** Input interativo via `app.py` com resultado imediato para triagem.
- **Cálculo de Risco Futuro (10 anos):** Estimativas de probabilidade baseadas no modelo treinado e fatores clínicos.
- **Dicas Personalizadas:** Recomendações educativas alinhadas às diretrizes da SBC para reduzir risco cardiovascular.
- **IA Explicável (XAI):** Visualizações integradas — gráficos de árvore de decisão, importância das features e explicadores que facilitam entender o porquê das previsões. 🧩

**Como funciona (resumo técnico)**

- Os dados são pré-processados e um modelo (ex.: árvore, ensemble) é treinado em `organiza_database/treinar_modelov3.py`.
- O modelo serializado é carregado em tempo de execução para inferência rápida (ex.: `joblib` / `pickle`).
- Regras da SBC 2024 são aplicadas em camadas de lógica para ajustar e complementar a saída do modelo estatístico.

**Instalação & Uso (Windows — PowerShell)**

1. Clone o repositório:

```
git clone https://github.com/seu-usuario/CardioCheck-AI.git
cd CardioCheck-AI
```

2. Crie e ative um ambiente virtual (PowerShell):

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Instale dependências:

```
pip install -r requirements.txt
```

4. Execute a interface interativa (Streamlit):

```
streamlit run app.py
```

Observação: se não houver `requirements.txt`, instale as dependências principais manualmente (`pandas`, `scikit-learn`, `streamlit`, `joblib`, `altair`).

**Tecnologias**

- **Linguagem:** Python
- **Framework web:** `streamlit`
- **Machine Learning:** `scikit-learn`, `joblib`
- **Manipulação de dados:** `pandas`, `numpy`
- **Visualização & XAI:** `altair`, `matplotlib` (ou `seaborn`), visualização de árvores de decisão
- **Arquivos de dados / scripts:** `organiza_database/cardio_train.csv`, `organiza_database/treinar_modelov3.py`, `app.py`

**Estrutura do Repositório (resumo)**

- `app.py` : Interface Streamlit para interação e inferência em tempo real.
- `organiza_database/treinar_modelov3.py` : Script de treinamento e experimentos com o dataset.
- `organiza_database/cardio_train.csv` : Dataset de treino (anônimizado).

**Aviso Legal ⚠️**

Este projeto é **educacional** e não substitui avaliação médica profissional. As previsões e recomendações fornecidas pelo CardioCheck AI devem ser usadas apenas como suporte inicial e precisam ser interpretadas por profissionais de saúde. Nem os autores nem os mantenedores se responsabilizam por decisões clínicas baseadas exclusivamente nesta ferramenta.