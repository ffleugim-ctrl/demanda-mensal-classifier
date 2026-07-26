# IA Demanda Mensal

Projeto de portfólio: um classificador de demanda mensal (baixa / média / alta), construído com Python + scikit-learn, com um frontend (HTML/JS) para visualizar as previsões.

Pensado como ponto de partida simples — a ideia é ir evoluindo com commits incrementais ao longo do tempo, não entregar tudo pronto de uma vez.

## O que tem aqui

| Arquivo | O que faz |
|---|---|
| `gerar_dataset.py` | Gera um histórico sintético de 36 meses (2023-2025) com features simples: campanha, feriado, dia de pico de volume |
| `dataset_demanda.csv` | Saída do script acima — o dataset usado para treinar o modelo |
| `classificador_demanda.py` | Treina uma Árvore de Decisão (scikit-learn) para prever a classe de demanda e mostra as regras que ela aprendeu |
| `index.html` | Painel visual (semáforo) que simula a previsão do modelo direto no navegador |

## Como rodar a parte Python

```bash
pip install pandas scikit-learn numpy
python gerar_dataset.py        # gera o dataset_demanda.csv
python classificador_demanda.py  # treina o modelo e mostra acurácia + regras
```

## Como ver o frontend

Basta abrir `index.html` em qualquer navegador. Não precisa de servidor.

## ⚠️ Limitações conhecidas (por design, nesta primeira versão)

1. **Frontend e modelo não estão conectados de verdade.** As regras de decisão em `index.html` foram copiadas manualmente da saída do `classificador_demanda.py`. Se o modelo for retreinado com dados diferentes, o site **não** vai refletir isso automaticamente.
2. **Dataset é 100% sintético**, gerado com `numpy.random`. Não representa volume real de operação ainda.
3. **Modelo é intencionalmente simples**: 4 features, 36 amostras, ~62% de acurácia no teste. Serve para aprendizado do fluxo completo, não para uso em produção.
4. **Sem testes automatizados, tratamento de erros ou persistência de dados.**

## Roadmap (próximos commits)

- [ ] Conectar o frontend ao modelo de verdade via uma API (Flask) + `fetch()` no JS
- [ ] Adicionar mais features ao dataset/modelo
- [ ] Testar outros algoritmos (Regressão Logística, Random Forest) e comparar
- [ ] Trocar dados sintéticos por dados reais de operação
- [ ] Evoluir o frontend para um dashboard com histórico, não só previsão pontual

## Contexto

Projeto de aprendizado, ligado ao trabalho na área de Devolução ao Vendedor (Rezagos) em um centro de distribuição, como forma de aplicar dados no dia a dia operacional.
