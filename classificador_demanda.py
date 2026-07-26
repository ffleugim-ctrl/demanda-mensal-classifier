"""
classificador_demanda.py

Treina um classificador (Árvore de Decisão) pra prever se um mês vai ter
demanda BAIXA, MEDIA ou ALTA, com base em: campanha, feriado e dia de pico.

Roda depois de "gerar_dataset.py".
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, classification_report

# 1. Carregar os dados
df = pd.read_csv("dataset_demanda.csv")

# 2. Separar features (X) e o alvo que queremos prever (y)
features = ["mes_idx", "teve_campanha", "teve_feriado", "dia_pico_semana"]
X = df[features]
y = df["classe_demanda"]

# 3. Separar em treino (80%) e teste (20%)
#    -> o modelo aprende com o treino e é avaliado no teste (dados que nunca viu)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Criar e treinar o modelo
modelo = DecisionTreeClassifier(max_depth=4, random_state=42)
modelo.fit(X_train, y_train)

# 5. Avaliar no conjunto de teste
y_pred = modelo.predict(X_test)
acuracia = accuracy_score(y_test, y_pred)

print(f"Acurácia no conjunto de teste: {acuracia:.1%}\n")
print("Relatório detalhado:")
print(classification_report(y_test, y_pred, zero_division=0))

print("Como o modelo está 'pensando' (regras da árvore):")
print(export_text(modelo, feature_names=features))

# 6. Exemplo: prever a demanda de um mês novo/hipotético
exemplo_novo_mes = pd.DataFrame([{
    "mes_idx": 10,          # Novembro
    "teve_campanha": 1,     # Black Friday
    "teve_feriado": 0,
    "dia_pico_semana": 4,   # Sexta
}])

previsao = modelo.predict(exemplo_novo_mes)[0]
print(f"\nExemplo -> Previsão de demanda para o mês simulado: {previsao.upper()}")
