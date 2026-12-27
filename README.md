# Detecção de fraude em cartão de crédito

Desafio de Projeto da DIO: detecção de fraude em transações reais de cartão de crédito, com foco nas métricas que importam quando a classe de interesse é rara.

Notebook: [`deteccao_fraude.ipynb`](deteccao_fraude.ipynb) (executado do início ao fim, com tabelas e curvas salvas).

Base de Dados: `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv` (lida direto pelo `pd.read_csv` no notebook; o CSV não está neste repositório por passar do limite de 100 MB do GitHub).

## O problema e por que o desbalanceamento muda a avaliação

A base tem **284.807 transações** e **31 colunas**: `Time` (segundos desde a primeira transação), `Amount` (valor), `V1`–`V28` (componentes PCA anônimas) e `Class` (0 = normal, 1 = fraude).

A proporção medida com `value_counts(normalize=True)` foi:

| Classe | Proporção | Quantidade |
|--------|-----------|------------|
| 0 (normal) | 99,8273% | 284.315 |
| 1 (fraude) | 0,1727% | 492 |

Um modelo que respondesse `0` ("não é fraude") para **todas** as transações teria **99,8273% de acurácia** e **0% de recall na classe de fraude** — não pegaria nenhuma fraude e ainda assim pareceria excelente. Por isso a avaliação sai da acurácia e vai para a classe de fraude:

- **Recall:** das fraudes reais, quantas o modelo encontrou (`TP / (TP + FN)`).
- **Precisão:** das transações marcadas como fraude, quantas eram mesmo fraude (`TP / (TP + FP)`).
- **F1:** equilíbrio entre as duas.

Em fraude há um **custo assimétrico dos erros**: deixar passar uma fraude (falso negativo) custa o dinheiro do cliente, enquanto bloquear uma compra legítima (falso positivo) custa um incômodo. Isso justifica preferir mais recall, aceitando mais falsos positivos de forma consciente e medida.

## Preparação dos dados

- **Leitura:** `pd.read_csv` direto do link, sem salvar o arquivo no repositório.
- **Valor:** criei `Amount_log = np.log1p(df["Amount"])` e removi a `Amount` original de `X` para não duplicar a mesma informação em escalas diferentes. `Amount` ia de 0,00 a 25.691,16 (média 88,35 contra mediana 22,00: cauda longa); depois de `log1p`, o máximo cai para 10,15 e a distribuição fica mais simétrica. `log1p(0) = 0`, então transações de valor zero continuam válidas.
- **Padronização:** `StandardScaler` em `Amount_log`, `Time` e `V1`–`V28`, para colocar todas na mesma escala — importante para a Regressão Logística. O scaler foi ajustado **somente no treino** (`fit_transform` no treino, `transform` no teste), evitando vazamento de dados.
- **Divisão:** `train_test_split` com `test_size=0.3`, `stratify=y` e `random_state=42`, preservando a proporção de fraudes:

| Conjunto | Linhas | Fraudes | Proporção |
|----------|--------|---------|-----------|
| Treino | 199.364 | 344 | 0,00173 |
| Teste | 85.443 | 148 | 0,00173 |

**Decisão importante:** o conjunto de teste **não foi rebalanceado**. Treinar com mais peso/mais fraudes é legítimo; rebalancear o teste mudaria a proporção real e tornaria as métricas enganosas (num teste com maioria de fraudes, até um modelo que acusa tudo teria recall 100%).

## Comparação dos modelos

Todos avaliados no mesmo teste de **85.443 transações com 148 fraudes**:

| Modelo | Acurácia | Recall (fraude) | Precisão (fraude) | F1 (fraude) | Fraudes pegas | Normais bloqueados |
|--------|----------|-----------------|-------------------|-------------|---------------|--------------------|
| Regressão Logística (baseline, sem peso) | 99,92% | 0,6216 (92/148) | 0,8598 | 0,7216 | 92 | 15 |
| Random Forest (`class_weight='balanced'`) | 99,94% | 0,7365 (109/148) | 0,9160 | 0,8165 | 109 | 10 |
| XGBoost (`scale_pos_weight=579`) | 99,74% | **0,8514 (126/148)** | 0,3889 | 0,5339 | **126** | 198 |
| Pipeline RF + scaler, limiar 0,5 | 99,94% | 0,7500 (111/148) | 0,9098 | 0,8222 | 111 | 11 |
| Pipeline RF + scaler, limiar 0,3 | 99,93% | 0,7973 (118/148) | 0,8082 | 0,8027 | 118 | 28 |
| **GridSearchCV (recall) + limiar 0,3** | 99,92% | 0,8243 (122/148) | 0,7485 | 0,7846 | 122 | 38 |

Leituras principais:

- A acurácia é quase igual entre a Regressão Logística (99,92%) e o Random Forest (99,94%), mas o recall da fraude salta de **62% para 74%** — comparar só por acurácia esconderia a diferença que importa.
- O `class_weight='balanced'` deu mais penalidade aos erros na classe minoritária (cada fraude errada pesa ~578× mais que um normal errado) e **melhorou recall e precisão ao mesmo tempo** no Random Forest.
- O XGBoost teve a **menor acurácia** e o **maior recall**, mas bloqueou 198 normais: o preço de pegar mais fraudes aparece na precisão (0,3889).
- As curvas **ROC** e **Precisão-Recall** (com a linha do acaso em 0,00173) estão salvas no notebook. A curva Precisão-Recall é a mais útil aqui: mostra diretamente a troca entre capturar fraudes e gerar falsos positivos.

## Limiar de decisão e explicação do modelo

**Limiar escolhido: 0,3 no Random Forest do Pipeline.** Com `predict_proba`, baixar o corte de 0,5 para 0,3 exigiu menos confirmação para acusar fraude:

| Limiar | Fraudes pegas | Fraudes escapadas | Normais bloqueados | Recall | Precisão |
|--------|---------------|-------------------|--------------------|--------|----------|
| 0,5 | 111 | 37 | 11 | 0,7500 | 0,9098 |
| 0,3 | 118 | 30 | 28 | 0,7973 | 0,8082 |

Ganhamos **+7 fraudes detectadas** ao custo de **+17 transações normais bloqueadas**. O `GridSearchCV` com `scoring='recall'` escolheu `min_samples_leaf=2` e `n_estimators=50` (recall de 0,8053 na validação cruzada), chegando a 0,8243 no teste com o mesmo limiar 0,3. Vale registrar que otimizar **recall puro** não olha o custo dos falsos positivos — por isso a escolha final do limiar precisa ser justificada pelo custo de cada erro, e não apenas pelo maior número.

### Importância global (Random Forest ajustado)

No agregado, o modelo elegeu **V14** como a variável mais decisiva (**0,2786** de importância), seguida de **V4** (0,1032), **V10** (0,1010), **V17** (0,0979) e **V3** (0,0856). Ou seja: quando olhamos o conjunto inteiro de transações, é V14 que mais separa fraude de não-fraude — é o "eixo" que o modelo mais usa para dividir a base.

### SHAP local (transação de índice 355)

Já na explicação desta transação — uma fraude real que o modelo marcou com **probabilidade 0,9999** — o `waterfall` do SHAP mostrou que a decisão não veio de uma variável só. Várias features empurraram a probabilidade para cima, cada uma com um peso diferente, e o padrão de contribuições não é idêntico ao ranking global. Isso é esperado: a importância global é uma média sobre toda a base, enquanto o SHAP local mostra o que pesou naquele caso. Uma variável pode ser pouco importante no agregado e ainda assim ser o gatilho de uma transação específica — e vice-versa.

### Por que isso importa na prática

Em fraude, essas duas visões respondem perguntas diferentes:

- **Global →** "quais variáveis o modelo mais usa no geral?" Serve para auditar o modelo, detectar viés e orientar engenharia de features.
- **Local →** "por que esta transação foi sinalizada?" Serve para explicar a decisão ao time de negócio, ao cliente ou a um auditor — e é o que sustenta a lógica de custo (confirmar antes de bloquear, por exemplo).

### Limitação honesta desta base

Aqui não temos "hora do dia" nem "conta de destino". `Time` é apenas o segundo desde a primeira transação (0 a ~172.792, ≈ 48 h) e `V1`–`V28` são componentes PCA anônimas, sem significado de negócio. Então o SHAP mostra quais variáveis empurraram a probabilidade para cima ou para baixo, mas não consegue dizer "foi porque era de madrugada" ou "foi porque o destino era estranho". Reconhecer isso é parte da maturidade técnica: o modelo é explicável no nível estatístico, não no nível semântico. Para ganhar essa camada, seria preciso uma base com features interpretáveis (horário, canal, país, histórico do cliente) — o que fica como evolução natural do projeto.

## O que mudou em relação à Expert

Segui o roteiro da Aula (explorar → preparar → treinar → avaliar → ajustar → explicar) e acrescentei:

- **Pipeline de ponta a ponta** (`StandardScaler` + `RandomForestClassifier`), treinado direto em `X_train`, garantindo que a padronização seja ajustada em cada fold da validação cruzada sem vazamento.
- **Ajuste de limiar explícito (0,5 → 0,3)** comparando recall, precisão e matriz de confusão, com a justificativa do custo assimétrico dos erros.
- **`GridSearchCV` por `recall`** (e não por acurácia), com discussão do efeito colateral na precisão.
- **Peso proporcional no XGBoost** (`scale_pos_weight = n_normal / n_fraude ≈ 579`), para comparar com o `class_weight='balanced'` do Random Forest.
- **SHAP global e local**, incluindo o `waterfall` de uma fraude real e a ressalva de que as variáveis são anônimas.
- **Teste mantido no desbalanceamento original** — não rebalanceei a avaliação, para que os números reflitam o problema real.
- **Ambiente Python local** (`~/.venvs/ml` + `requirements.txt`), sem depender do Google Colab.

**Ficou para evoluir:** comparar undersampling e oversampling no treino (a regra da Expert é testar), levar o Random Forest e o XGBoost para o Pipeline com ajuste de limiar, ampliar a grade do `GridSearchCV` e criar variáveis de comportamento ao longo do `Time`.

## Como executar

```bash
python3 -m venv ~/.venvs/ml
~/.venvs/ml/bin/pip install -r requirements.txt
~/.venvs/ml/bin/jupyter lab deteccao_fraude.ipynb
```

Ou abra `deteccao_fraude.ipynb` no Google Colab (que já vem com as bibliotecas principais). O CSV **não** entra no repositório: o notebook lê os dados direto pelo link da Base de Dados.
