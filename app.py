import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import export_graphviz, DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, ConfusionMatrixDisplay
import graphviz
import altair as alt

# --- Classificação Médica SBC 2024 ---
def classificar_pressao(sistolica, diastolica):
    if sistolica >= 180 or diastolica >= 110:
        return "Hipertensão Estágio 3 (Crise)", "inverse"
    elif sistolica >= 160 or diastolica >= 100:
        return "Hipertensão Estágio 2", "inverse"
    elif sistolica >= 140 or diastolica >= 90:
        return "Hipertensão Estágio 1", "inverse"
    elif (sistolica >= 120) or (diastolica >= 80):
        return "⚠️ Pré-Hipertensão", "off"
    elif sistolica < 90 or diastolica < 60:
        return "Hipotensão (Baixa)", "off"
    else:
        return "Pressão Ótima", "off"

@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load('modelo_hipertenaov3.pkl')
        scaler = joblib.load('scaler_hipertenaov3.pkl')
        importances = joblib.load('feature_importancesv3.pkl')
        return model, scaler, importances
    except Exception as e:
        st.error(f"Erro ao carregar artefatos: {e}")
        st.stop()

model, scaler, importances = load_artifacts()

st.title("App de Prevenção de Hipertensão com IA")
st.write("Insira seus dados e veja o risco + dicas personalizadas!")

with st.sidebar:
    st.header("🩺 Glossário Rápido")
    st.write("**Pressão Sistólica (ap_hi)**: Número maior da pressão (ex: 120 em 120/80).")
    st.write("**Pressão Diastólica (ap_lo)**: Número menor (ex: 80 em 120/80).")
    st.write("**IMC (Índice de Massa Corporal)**: Calculado automaticamente. Normal: 18.5-24.9.")
    st.write("**Hábitos**: Fumo, álcool e atividade influenciam diretamente.")
    st.write("App educacional. Desenvolvido com base em dados do Kaggle e diretrizes da OMS/SBC.")

mapeamento_genero = {"Mulher": 1, "Homem": 2}
mapeamento_binario = {"Não": 0, "Sim": 1}
mapeamento_niveis = {"Normal": 1, "Acima do normal": 2, "Alto": 3}

genero_label = st.selectbox("Gênero", ["Mulher", "Homem"])
idade = st.number_input("Idade", 1, 100, 30)
altura = st.number_input("Altura (cm)", 100, 250, 170)
peso = st.number_input("Peso (kg)", 30, 200, 70)
pressao_sistolica = st.number_input("Pressão Sistólica", 80, 200, 120)
pressao_diastolica = st.number_input("Pressão Diastólica", 50, 120, 80)
colesterol_label = st.selectbox("Colesterol", ["Normal", "Acima do normal", "Alto"])
glicose_label = st.selectbox("Glicose", ["Normal", "Acima do normal", "Alto"])
fuma_label = st.selectbox("Você fuma?", ["Não", "Sim"])
bebe_label = st.selectbox("Você bebe álcool?", ["Não", "Sim"])
ativo_label = st.selectbox("Você é ativo fisicamente?", ["Não", "Sim"], index=1)

def calcular_risco_futuro(idade, imc, fuma, bebe, ativo, colesterol, glicose, genero):
    risco_base = 10
    idade_futura = min(idade + 10, 80)
    risco_idade = (idade_futura / 80) * 30
    pontos_ruins = 0
    if imc > 25: pontos_ruins += 15
    if imc > 30: pontos_ruins += 10
    if fuma == 1: pontos_ruins += 15
    if bebe == 1: pontos_ruins += 10
    if ativo == 0: pontos_ruins += 20
    if colesterol >= 2: pontos_ruins += 10
    if glicose >= 2: pontos_ruins += 15
    if genero == 2: pontos_ruins += 5
    return min(risco_base + risco_idade + pontos_ruins, 95)

if st.button("Calcular Riscos"):
    genero = mapeamento_genero[genero_label]
    fuma = mapeamento_binario[fuma_label]
    bebe = mapeamento_binario[bebe_label]
    ativo = mapeamento_binario[ativo_label]
    colesterol = mapeamento_niveis[colesterol_label]
    glicose = mapeamento_niveis[glicose_label]

    if pressao_diastolica >= pressao_sistolica:
        st.error("Erro: Diastólica não pode ser maior ou igual à Sistólica.")
        st.stop()

    if pressao_sistolica > 180 or pressao_diastolica > 110:
        st.warning("Crise hipertensiva! Procure atendimento médico imediato.")
    elif pressao_sistolica < 90 or pressao_diastolica < 60:
        st.warning("Pressão baixa. Se sentir mal, procure um médico.")

    imc = peso / ((altura / 100) ** 2)
    st.info(f"**IMC calculado: {imc:.1f}**")

    input_data = pd.DataFrame({
        'age': [idade], 'gender': [genero], 'height': [altura], 'weight': [peso],
        'ap_hi': [pressao_sistolica], 'ap_lo': [pressao_diastolica], 'cholesterol': [colesterol],
        'gluc': [glicose], 'smoke': [fuma], 'alco': [bebe], 'active': [ativo],
        'imc': [imc], 'habitos_risco': [(colesterol>1) + (glicose>1) + fuma + bebe + (1-ativo)]
    })
    features = ['age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc',
                'smoke', 'alco', 'active', 'habitos_risco', 'imc']
    input_scaled = scaler.transform(input_data[features])

    risco_imediato = model.predict(input_scaled)[0]
    prob_imediato = model.predict_proba(input_scaled)[0][1] * 100
    prob_futuro = calcular_risco_futuro(idade, imc, fuma, bebe, ativo, colesterol, glicose, genero)
    classificacao_medica, delta_color_medica = classificar_pressao(pressao_sistolica, pressao_diastolica)

    feature_names = {
        'ap_hi': 'Pressão Sistólica', 'ap_lo': 'Pressão Diastólica', 'imc': 'IMC',
        'age': 'Idade', 'habitos_risco': 'Hábitos Ruins', 'gender': 'Gênero',
        'cholesterol': 'Colesterol', 'gluc': 'Glicose', 'active': 'Atividade Física',
        'smoke': 'Fumo', 'alco': 'Álcool', 'weight': 'Peso', 'height': 'Altura'
    }

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Risco Imediato (IA)", f"{prob_imediato:.1f}%",
                  delta="Alto Risco" if risco_imediato == 1 else "Baixo Risco",
                  delta_color="inverse" if risco_imediato == 1 else "normal")
    with col2:
        st.metric("Risco em 10 Anos", f"{prob_futuro:.1f}%",
                  delta="Risco Alto" if prob_futuro > 50 else "Risco Moderado",
                  delta_color="inverse" if prob_futuro > 50 else "off")
    with col3:
        st.metric("Classificação da Pressão", f"{pressao_sistolica}/{pressao_diastolica} mmHg",
                  delta=classificacao_medica, delta_color=delta_color_medica)

    st.markdown("---")
# --- Organizar Saída com st.tabs ---
    tab1, tab2, tab3, tab4 = st.tabs([
        "💡 Dicas Personalizadas", 
        "📊 Fatores de Risco (IA)", 
        "🌳 Detalhes da Árvore de Decisão",
        "📈 Performance do Modelo"
    ])

    with tab1:
        st.subheader("Recomendações Personalizadas")
        dicas_count = 0
        if prob_futuro > 50:
            st.warning("🔴 **Prioridade Alta:** Seu risco futuro é ALTO. Mudanças de hábito agora são cruciais.")
            dicas_count += 1
        if fuma == 1:
            st.warning("🚭 **Pare de Fumar:** Reduz o risco em até 20%.")
            dicas_count += 1
        if ativo == 0:
            st.warning("🏃 **Seja Ativo:** Exercícios regulares reduzem o risco em até 20%.")
            dicas_count += 1
        if imc > 25:
            st.warning(f"⚖️ **Controle o Peso (IMC: {imc:.1f}):** Perder peso reduz significativamente o risco.")
            dicas_count += 1
        if colesterol >= 2 or glicose >= 2:
            st.warning("🍎 **Controle Dieta/Exames:** Reduza gorduras e açúcares. Faça exames regulares.")
            dicas_count += 1
        if bebe == 1:
            st.warning("🍺 **Reduza o Álcool:** Limite a 1 dose/dia.")
            dicas_count += 1
        if dicas_count == 0:
            st.success("✅ Seus hábitos parecem saudáveis. Continue assim!")
        st.info("Monitore sua pressão e consulte um médico regularmente.")

    with tab2:
        st.subheader("Fatores de Risco (IA)")
        st.write("Top 3 fatores mais relevantes no modelo:")
        top_factors_df = importances.sort_values('importance', ascending=False).head(3).copy()
        top_factors_df['feature'] = top_factors_df['feature'].map(feature_names).fillna(top_factors_df['feature'])
        for _, row in top_factors_df.iterrows():
            st.write(f"- **{row['feature']}**: {row['importance']:.1%} de impacto")

        st.markdown("---")
        st.write("Importância de todos os fatores:")
        importances_plot = importances.copy()
        importances_plot['feature'] = importances_plot['feature'].map(feature_names).fillna(importances_plot['feature'])
        importances_plot['Importância (%)'] = importances_plot['importance'] * 100
        importances_plot = importances_plot.sort_values('importance', ascending=False)
        chart = alt.Chart(importances_plot).mark_bar().encode(
            x=alt.X('Importância (%)', title='Importância (%)'),
            y=alt.Y('feature', title='Fator', sort='-x'),
            tooltip=['feature', alt.Tooltip('Importância (%)', format='.1f')]
        ).properties(title='Impacto de Cada Fator na Previsão').interactive()
        st.altair_chart(chart, use_container_width=True)

    with tab3:
        st.subheader("Seu Caminho na Árvore de Decisão")
        try:
            tree_model = model.estimators_[0] if hasattr(model, 'estimators_') else model
            if tree_model:
                tree_ = tree_model.tree_
                node_indicator = tree_model.decision_path(input_scaled)
                node_index = node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]
                rules_list = []
                for node_id in node_index:
                    if tree_.children_left[node_id] == tree_.children_right[node_id]:
                        class_value = np.argmax(tree_.value[node_id])
                        class_name = "Alto Risco" if class_value == 1 else "Baixo Risco"
                        rules_list.append(f"**Resultado Final (Nó {node_id}): {class_name}**")
                    else:
                        feature_idx = tree_.feature[node_id]
                        feature_key = features[feature_idx]
                        feature_name = feature_names.get(feature_key, feature_key)
                        threshold = tree_.threshold[node_id]
                        valor_usuario = input_data[feature_key].iloc[0]
                        if input_scaled[0][feature_idx] <= threshold:
                            regra = f"Regra (Nó {node_id}): **{feature_name}** (Seu valor: {valor_usuario}) ≤ limiar"
                        else:
                            regra = f"Regra (Nó {node_id}): **{feature_name}** (Seu valor: {valor_usuario}) > limiar"
                        rules_list.append(regra)
                with st.expander("🔍 Ver Caminho Detalhado da Árvore"):
                    for r in rules_list:
                        st.markdown(f"- {r}")
                st.markdown("---")
                st.write("**Gráfico da Árvore (3 primeiros níveis):**")
                dot_data = export_graphviz(
                    tree_model, out_file=None, feature_names=features,
                    class_names=["Baixo Risco", "Alto Risco"],
                    filled=True, rounded=True, special_characters=True, max_depth=3
                )
                graph = graphviz.Source(dot_data)
                st.graphviz_chart(graph)
            else:
                st.error("Modelo não é árvore ou floresta.")
        except Exception as e:
            st.error(f"Erro ao gerar árvore: {e}")

    with tab4:
        st.subheader("📈 Avaliação da Performance do Modelo")
        try:
            X_test = joblib.load('X_test.pkl')
            y_test = joblib.load('y_test.pkl')
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred)
            rec = recall_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred)

            st.metric("Acurácia", f"{acc:.2%}")
            st.metric("Precisão", f"{prec:.2%}")
            st.metric("Recall", f"{rec:.2%}")

            st.markdown("### Matriz de Confusão")
            fig, ax = plt.subplots()
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Baixo Risco", "Alto Risco"])
            disp.plot(ax=ax, cmap='Blues', values_format='d')
            st.pyplot(fig)

            st.info("Acurácia mostra acertos gerais. Precisão e Recall avaliam equilíbrio entre classes.")
        except Exception as e:
            st.error(f"Erro ao carregar dados de avaliação: {e}")