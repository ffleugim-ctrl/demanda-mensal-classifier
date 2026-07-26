"""
gerar_dataset.py

Gera um histórico SINTÉTICO de demanda mensal (ex: volume de rezagos/devoluções).
Isso simula dados reais pra você treinar o modelo sem depender de planilha real ainda.

Depois, quando quiser evoluir o projeto, é só trocar essa função por uma leitura
de CSV/planilha real (ex: pandas.read_csv ou dados exportados do Meli).
"""

import pandas as pd
import numpy as np

np.random.seed(42)  # garante que os números "aleatórios" sejam sempre os mesmos

MESES = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun",
         "Jul", "Ago", "Set", "Out", "Nov", "Dez"]

ANOS = [2023, 2024, 2025]

def gerar_linha(mes_idx, ano):
    """Gera os dados de UM mês/ano."""

    # Feature 1: teve campanha forte no mês? (Black Friday, Dia das Mães etc)
    meses_campanha = [4, 10, 11]  # Mai, Nov, Dez (índice 0 = Jan)
    teve_campanha = 1 if mes_idx in meses_campanha else 0

    # Feature 2: teve feriado prolongado?
    meses_feriado = [0, 3, 8]  # Jan, Abr, Set
    teve_feriado = 1 if mes_idx in meses_feriado else 0

    # Feature 3: dia da semana que mais concentrou volume (0=Seg ... 6=Dom)
    dia_pico = np.random.choice([0, 1, 2, 3, 4, 5, 6])

    # Volume base + ruído
    volume_base = 1000
    volume = volume_base
    volume += 400 if teve_campanha else 0
    volume += 150 if teve_feriado else -100  # feriado atrasa operação, reduz volume processado
    volume += np.random.normal(0, 120)  # ruído aleatório (variação natural)
    volume = max(int(volume), 0)

    return {
        "ano": ano,
        "mes": MESES[mes_idx],
        "mes_idx": mes_idx,
        "teve_campanha": teve_campanha,
        "teve_feriado": teve_feriado,
        "dia_pico_semana": dia_pico,
        "volume": volume,
    }

def classificar_demanda(volume, p33, p66):
    """Transforma o volume numérico em categoria: baixa / media / alta"""
    if volume <= p33:
        return "baixa"
    elif volume <= p66:
        return "media"
    else:
        return "alta"

def gerar_dataset():
    linhas = []
    for ano in ANOS:
        for mes_idx in range(12):
            linhas.append(gerar_linha(mes_idx, ano))

    df = pd.DataFrame(linhas)

    # Define os limites de corte (percentis) pra criar as 3 classes de forma equilibrada
    p33 = df["volume"].quantile(0.33)
    p66 = df["volume"].quantile(0.66)

    df["classe_demanda"] = df["volume"].apply(lambda v: classificar_demanda(v, p33, p66))

    return df

if __name__ == "__main__":
    df = gerar_dataset()
    df.to_csv("dataset_demanda.csv", index=False)
    print(f"Dataset gerado com {len(df)} linhas -> dataset_demanda.csv")
    print(df.head(10))
    print("\nDistribuição das classes:")
    print(df["classe_demanda"].value_counts())
