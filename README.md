# Detecção de fraude em cartão de crédito

Desafio de Projeto da DIO — detecção de fraude em transações reais de cartão de crédito.

> Este README está em construção. Preencha cada seção com os resultados do **seu** notebook, mantendo as saídas salvas nele.

## O problema e o desbalanceamento

- O que acontece quando 99,83% das transações são normais e só 0,17% são fraude?
- Por que um modelo que sempre responde "não é fraude" tem acurácia alta e ainda assim é inútil?
- Quais métricas fazem sentido para a classe de fraude e o que cada uma mede?

## Preparação dos dados

- Como o dataset foi carregado (link da Base de Dados, sem baixar o CSV para o repositório)?
- O que foi feito com `Amount` (`np.log1p`) e com a padronização (`StandardScaler`)?
- Como `train_test_split` com `stratify` preservou a proporção de fraudes?

## Comparação dos modelos

Preencha a tabela com os valores obtidos na **classe de fraude (1)** do seu teste:

| Modelo | Recall (fraude) | Precisão (fraude) | F1 (fraude) |
|--------|-----------------|-------------------|-------------|
| Regressão Logística (baseline) | | | |
| Random Forest (`class_weight='balanced'`) | | | |
| XGBoost | | | |
| Modelo final (pipeline + limiar ajustado) | | | |

- O que a curva ROC e a curva de Precisão-Recall mostraram?

## Limiar de decisão e explicação

- Por que testar um limiar diferente de 0,5? Qual limiar você escolheu e por quê?
- O que a importância das variáveis e o SHAP revelaram sobre as decisões do modelo?

## O que mudou em relação à Expert

- Quais variações você testou (undersampling, oversampling, pipeline, GridSearchCV, outras features ou modelos)?
- O que aprendeu com essas tentativas?

## Como executar

```bash
python3 -m venv ~/.venvs/ml
~/.venvs/ml/bin/pip install -r requirements.txt
~/.venvs/ml/bin/jupyter lab deteccao_fraude.ipynb
```

Ou abra o notebook no Google Colab (que já vem com as bibliotecas principais).
O CSV **não** entra no repositório: o notebook lê os dados direto pelo link da Base de Dados.
