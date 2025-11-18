import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import joblib

# --- Carregamento do Dataset ---
def load_dataset(file_path):
    try:
        df = pd.read_csv(file_path, sep=';')
        print("Dataset carregado com separador ;.")
        return df
    except:
        try:
            df = pd.read_csv(file_path)
            print("Dataset carregado com separador padrão (,).")
            return df
        except Exception as e:
            raise ValueError(f"Erro ao carregar: {e}")

df = load_dataset('cardio_train.csv')
print("Forma:", df.shape)
print("Colunas:", df.columns.tolist())

# --- Criação do Target ---
df['hipertensao'] = ((df['ap_hi'] >= 140) | (df['ap_lo'] >= 90)).astype(int)
print(f"Distribuição de hipertensão: {df['hipertensao'].value_counts().to_dict()}")

# --- Pré-processamento ---
df['age'] = df['age'] / 365.25  # Converter idade para anos
if 'id' in df.columns:
    df = df.drop(['id'], axis=1)

# Score de hábitos ruins
df['habitos_risco'] = (
    (df['cholesterol'] > 1).astype(int) +
    (df['gluc'] > 1).astype(int) +
    df['smoke'] +
    df['alco'] +
    (1 - df['active'])
)

# --- Seleção de Features ---
features = ['age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo',
            'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'habitos_risco']

X = df[features]
y = df['hipertensao']

# Calcular IMC
X['imc'] = X['weight'] / ((X['height'] / 100) ** 2)
features.append('imc')

# --- Limpeza de Dados ---
mask = (
    (df['ap_hi'] < 250) & (df['ap_hi'] > 50) &
    (df['ap_lo'] < 150) & (df['ap_lo'] > 30) &
    (df['height'] > 50) & (df['weight'] > 20)
)
X = X[mask]
y = y[mask]
print(f"Dados após limpeza: {len(y)} linhas")

# --- Divisão em Treino/Teste ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Normalização ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Treinamento do Modelo ---
model = RandomForestClassifier(
    n_estimators=200, random_state=42, class_weight='balanced'
)
model.fit(X_train_scaled, y_train)

# --- Avaliação ---
predictions = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, predictions)
print(f"\nAcurácia: {accuracy:.2%}")
print("\nRelatório:")
print(classification_report(y_test, predictions, target_names=['Normal', 'Hipertenso']))

# --- Importância das Features ---
importances = pd.DataFrame({
    'feature': features,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print("\nImportâncias:")
print(importances.head())

# --- Salvamento dos Artefatos ---
joblib.dump(model, 'modelo_hipertenaov3.pkl')
joblib.dump(scaler, 'scaler_hipertenaov3.pkl')
joblib.dump(importances, 'feature_importancesv3.pkl')
joblib.dump(X_test_scaled, 'X_test.pkl')
joblib.dump(y_test, 'y_test.pkl')
print("\nModelo e dados de teste salvos com sucesso!")