# Sequential LIBRAS — Classificação de Sinais Sequenciais em LIBRAS

Projeto de classificação de sinais dinâmicos/sequenciais da Língua Brasileira de Sinais (**LIBRAS**) baseado em sequências de **keypoints corporais, manuais e faciais (2D)** extraídos via **MediaPipe** e classificados por três arquiteturas sequenciais em **PyTorch** (**BiLSTM**, **BiGRU** e **Transformer**), utilizando o dataset [**MINDS-LIBRAS**](https://www.kaggle.com/datasets/j0aopsantos/minds-libras/data) (20 classes).

Todo o experimento — da cópia dos vídeos e análise exploratória até o treinamento comparativo, avaliação em sinalizadores inéditos, diagnóstico de *domain shift* e inferência em vídeos personalizados — está consolidado em [`pipeline.ipynb`](pipeline.ipynb).

---

## Sumário

1. [Visão Geral e Fluxo do Processamento](#1-visão-geral-e-fluxo-do-processamento)
2. [Organização dos Vídeos e Dataset (MINDS-LIBRAS)](#2-organização-dos-vídeos-e-dataset-minds-libras)
3. [Divisão de Treino, Validação e Teste (Split por Sinalizador)](#3-divisão-de-treino-validação-e-teste-split-por-sinalizador)
4. [Extração de Keypoints e Normalização Espacial 2D](#4-extração-de-keypoints-e-normalização-espacial-2d)
5. [Padronização Temporal e Data Augmentation](#5-padronização-temporal-e-data-augmentation)
6. [Arquiteturas de Redes Utilizadas](#6-arquiteturas-de-redes-utilizadas)
7. [Treinamento e Validação Comparativa](#7-treinamento-e-validação-comparativa)
8. [Resultados e Gráficos Obtidos](#8-resultados-e-gráficos-obtidos)
9. [Inferência em Vídeos Personalizados Novos e Diagnóstico de Domain Shift](#9-inferência-em-vídeos-personalizados-novos-e-diagnóstico-de-domain-shift)
10. [Estrutura do Repositório e Execução](#10-estrutura-do-repositório-e-execução)
11. [Principais Aprendizados e Próximos Passos](#11-principais-aprendizados-e-próximos-passos)
12. [Referências](#12-referências)

---

## 1. Visão Geral e Fluxo do Processamento

Em vez de processar diretamente frames RGB com CNNs 3D (o que exige alto custo computacional e tende a memorizar fundo, iluminação e roupas), este projeto representa cada vídeo como uma **série temporal de coordenadas anatômicas normalizadas**.

```mermaid
flowchart LR
    A["Vídeos Brutos<br/>(800 MP4 / 20 classes)"] --> B["Passo 1: Cópia Local,<br/>EDA e Split por Sinalizador"]
    B --> C["Passo 2: MediaPipe<br/>(80 Landmarks 2D = 160 features)<br/>+ Normalização pelos Ombros"]
    C --> D["Passos 3-4: Data Augmentation<br/>(apenas treino) +<br/>Interpolação Temporal (T=45)"]
    D --> E["Passos 5-6: Treinamento<br/>BiLSTM / BiGRU / Transformer"]
    E --> F["Passo 7: Curvas, Teste<br/>e Matrizes de Confusão"]
    F --> G["Inferência em Vídeos Novos<br/>+ Diagnóstico de Domain Shift"]
```

### Resumo dos Passos do Pipeline

| Etapa | Descrição |
| :--- | :--- |
| **Passo 0 — Ambiente e Configuração** | Instalação do MediaPipe, download dos modelos `.task` (`pose`, `hand`, `face`), montagem do Google Drive, fixação de sementes (`RANDOM_SEED = 42`) e detecção de GPU (`cuda`). |
| **Passo 1 — Cópia Local, EDA e Split** | Cópia tolerante a falhas dos 800 vídeos do Drive para o disco local do Colab, extração de classe/sinalizador via regex, contagem de frames e divisão agrupada por sinalizador salva em `dataset_metadata.csv`. |
| **Passo 2 — Extração de Keypoints 2D** | Extração frame a frame de **80 landmarks 2D** (160 features) com normalização espacial pelo centro e distância dos ombros, com cache em `.npy` e renderização qualitativa de esqueletos em vídeo. |
| **Passos 3 e 4 — Padronização Temporal e Data Augmentation** | Interpolação linear de qualquer vídeo para `T = 45` frames e aplicação *on-the-fly* de *augmentations* temporal (descarte de frames) e espacial 2D (escala, rotação e ruído) no `LibrasDataset`. |
| **Passo 5 — Definição das Arquiteturas** | Implementação em PyTorch das redes **BiLSTM**, **BiGRU** e **Transformer** (com token `[CLS]` e *Positional Encoding* senoidal). |
| **Passo 6 — Treinamento e Validação** | Treinamento comparativo com `AdamW`, `CrossEntropyLoss` com *label smoothing*, `CosineAnnealingLR`, *gradient clipping* e *Early Stopping* salvando os melhores checkpoints. |
| **Passo 7 — Avaliação no Teste** | Geração das curvas de perda e acurácia, relatórios de classificação (*precision*, *recall*, *F1-score*) e matrizes de confusão no conjunto de teste. |
| **Inferência e Diagnóstico em Vídeos Novos** | Testes em vídeos externos e gravações próprias, análise de *domain shift*, mitigação do desvio facial (*inferência sem rosto*), análise de janela ativa e tratamento de vídeos espelhados. |

---

## 2. Organização dos Vídeos e Dataset (MINDS-LIBRAS)

O conjunto de dados utilizado é o [**MINDS-LIBRAS** (disponível no Kaggle)](https://www.kaggle.com/datasets/j0aopsantos/minds-libras/data), composto por **800 vídeos válidos** em formato `.mp4` (resolução `1920×1080`, ~30,2–30,3 FPS, gravados em estúdio com fundo verde padronizado), perfeitamente balanceados entre **20 classes** de sinais em LIBRAS (**40 vídeos por classe**).

### Padrão de Nomenclatura e Metadados

Os vídeos ficam organizados no diretório fonte (`LIBRAS-DATASET`) seguindo a convenção:

```text
<ID_CLASSE><NomeClasse>Sinalizador<ID>-<Repetição>.mp4
```

Exemplos:
- `01AcontecerSinalizador01-1.mp4`
- `07BancoSinalizador08-4.mp4`

Durante o **Passo 1**, os arquivos são copiados do Google Drive para o armazenamento local (`/content/LIBRAS-DATASET`) por uma rotina com retentativas e *remount* automático (`copy_drive_videos_safely`) para evitar quedas de I/O durante a extração. Em seguida, uma expressão regular extrai automaticamente a classe (`class_name`) e o identificador do sinalizador (`signer_id`), registrando tudo em `dataset_metadata.csv`.

### Características do Dataset

- **Total de vídeos válidos:** 800
- **Número de classes:** 20 (40 vídeos por classe)
- **Número de sinalizadores:** 8 (`Sinalizador01`, `Sinalizador02`, `Sinalizador05`, `Sinalizador06`, `Sinalizador08`, `Sinalizador10`, `Sinalizador11`, `Sinalizador12`) — cada sinalizador executa 5 repetições de cada sinal (`8 × 20 × 5 = 800`)
- **Duração em frames:** mínimo de **71 frames**, mediana de **137,0 frames** (~4,5 s) e máximo de **233 frames**

**Classes utilizadas (20):**
`Acontecer`, `Aluno`, `Amarelo`, `America`, `Aproveitar`, `Bala`, `Banco`, `Banheiro`, `Barulho`, `Cinco`, `Conhecer`, `Espelho`, `Esquina`, `Filho`, `Maca`, `Medo`, `Ruim`, `Sapo`, `Vacina`, `Vontade`.

---

## 3. Divisão de Treino, Validação e Teste (Split por Sinalizador)

Os 8 sinalizadores foram embaralhados com semente fixa (`RANDOM_SEED = 42`) e particionados em grupos totalmente disjuntos (*Group Split / Signer-Independent*):

| Conjunto | Proporção | Vídeos | Vídeos / Classe | Sinalizadores |
| :--- | :---: | :---: | :---: | :--- |
| **Treino (`train`)** | 50,0% | 400 | 20 | `Sinalizador05`, `Sinalizador06`, `Sinalizador08`, `Sinalizador12` |
| **Validação (`val`)** | 25,0% | 200 | 10 | `Sinalizador02`, `Sinalizador11` |
| **Teste (`test`)** | 25,0% | 200 | 10 | `Sinalizador01`, `Sinalizador10` |

### Por que a divisão foi feita por sinalizador?

Em reconhecimento de língua de sinais, uma divisão aleatória por vídeo causaria **vazamento de dados (*data leakage*) de identidade**: execuções diferentes da mesma pessoa apareceriam no treino, na validação e no teste. Nesse cenário, o modelo pode memorizar proporções corporais, ritmo, postura ou idiossincrasias daquele sinalizador e apresentar uma acurácia artificialmente inflada que não se sustenta diante de usuários novos.

Ao separar **estritamente por sinalizador**:
- A **validação** orienta o *Early Stopping* e a seleção de hiperparâmetros/checkpoints com base na generalização para **pessoas nunca vistas no treino**;
- O **teste** mede o desempenho real *signer-independent* sobre 2 sinalizadores completamente inéditos (10 repetições por classe, totalizando 200 amostras).

---

## 4. Extração de Keypoints e Normalização Espacial 2D

A extração de características utiliza a API **MediaPipe Tasks Vision** com três detectores executados por frame (`running_mode=IMAGE`, confiança mínima `0.4`, com fallback automático GPU → CPU):

- `PoseLandmarker` (`pose_landmarker_lite.task`)
- `HandLandmarker` (`hand_landmarker.task`, `num_hands=2`)
- `FaceLandmarker` (`face_landmarker.task`)

### Subconjunto Compacto de 80 Landmarks 2D (160 Features)

A seleção de um subconjunto enxuto de pontos corporais em 2D é fundamentada na literatura recente de reconhecimento de sinais em LIBRAS — em especial no artigo [*"Proper Body Landmark Subset Enables More Accurate and 5X Faster Recognition of Isolated Signs in LIBRAS"*](https://arxiv.org/abs/2510.24887) (`arXiv:2510.24887`, aceito para apresentação no **IEEE SAS 2026**), que demonstra como escolher um subconjunto adequado de landmarks corporais (aliado a estratégias de imputação temporal, como *spline*) permite reconhecer sinais isolados da LIBRAS com **mais de 5× mais velocidade** e desempenho igual ou superior ao estado da arte.

Inspirado nessas abordagens de seleção enxuta de landmarks 2D (*ASL-2nd*, tag `v3_asl2nd_80_2d`), cada frame é representado por **80 pontos 2D `(x, y)`**, resultando em um vetor contínuo de **160 features** por frame (salvo em arquivos `.npy` de formato `(num_frames, 160)` com mecanismo de cache para não reprocessar vídeos já extraídos):

| Bloco Anatômico | Pontos | Features `(x, y)` | Índices no Vetor | Descrição |
| :--- | :---: | :---: | :---: | :--- |
| **Mão Esquerda (LH)** | 21 | 42 | `0:42` | Todos os 21 pontos da mão esquerda |
| **Mão Direita (RH)** | 21 | 42 | `42:84` | Todos os 21 pontos da mão direita |
| **Pose (Tronco e Braços)** | 12 | 24 | `84:108` | Índices `[0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23]` (nariz, ombros, cotovelos, pulsos, referências manuais e quadril) |
| **Face (Expressões)** | 26 | 52 | `108:160` | Contorno labial, sobrancelhas e cantos dos olhos (`[61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375, 70, 107, 336, 285, 33, 263]`) |
| **Total** | **80** | **160** | `0:160` | — |

### Normalização Espacial 2D

Para tornar os keypoints invariantes à posição da pessoa no quadro e à distância em relação à câmera, quando a pose e ambos os ombros (índices `11` e `12`) são detectados:

1. Calcula-se o **ponto médio entre os ombros**: $\mathbf{c} = \frac{\mathbf{p}_{\text{ombro\_E}} + \mathbf{p}_{\text{ombro\_D}}}{2}$;
2. Calcula-se a **largura dos ombros**: $d = \|\mathbf{p}_{\text{ombro\_E}} - \mathbf{p}_{\text{ombro\_D}}\|_2$;
3. Todos os blocos detectados (pose, mãos e face) são transladados e reescalados por:

$$\mathbf{p}_{\text{norm}} = \frac{\mathbf{p} - \mathbf{c}}{d}$$

Blocos não detectados em um frame permanecem preenchidos com `0.0`. O notebook também inclui uma célula de inspeção visual que desenha o esqueleto extraído (pose em azul, mãos em verde e face em roxo) sobre vídeos de amostra em H.264.

---

## 5. Padronização Temporal e Data Augmentation

Como os sinais possuem durações variáveis (entre 71 e 233 frames), as sequências precisam ser padronizadas antes de entrar nas redes neurais.

### Padronização Temporal

Todas as sequências (treino, validação, teste e inferência) são reamostradas para um comprimento fixo de **`T = 45` frames** por meio de **interpolação linear** (`np.interp`) aplicada independentemente a cada uma das 160 features, gerando tensores de entrada de dimensão `(45, 160)`.

### Data Augmentation (Apenas no Treino)

Para compensar o número limitado de sinalizadores no treino (4 pessoas / 400 vídeos) e reduzir *overfitting*, o `LibrasDataset` aplica **on-the-fly** (exclusivamente quando `is_training=True`) duas etapas de aumento de dados:

1. **Augmentation Temporal (antes da interpolação):**
   - **Frame Drop aleatório:** descarta uniformemente entre **0% e 15%** dos frames (`max_drop_rate = 0.15`, preservando ao menos 10 frames e mantendo a ordem temporal), simulando variações naturais de ritmo e velocidade do sinalizador.
2. **Augmentation Espacial 2D (após a interpolação, via `apply_spatial_augmentation_2d`):**
   - **Escala aleatória:** multiplicação das coordenadas por fator uniforme em **`[0.9, 1.1]`**;
   - **Rotação 2D no plano XY:** rotação aleatória entre **`-10°` e `+10°`**;
   - **Ruído Gaussiano:** adição de ruído $\mathcal{N}(0, 0.01^2)$ para aumentar a robustez contra trepidações (*jitter*) da detecção do MediaPipe.

---

## 6. Arquiteturas de Redes Utilizadas

Três arquiteturas sequenciais foram avaliadas sob exatamente o mesmo pré-processamento e divisão de dados, recebendo tensores de formato `(Batch, 45, 160)` e produzindo logits para as **20 classes**:

### 1. BiLSTM (`LibrasBiRNN`, `rnn_type='LSTM'`)
- **Projeção inicial:** `Linear(160 → 128)` → `BatchNorm1d(45)` → `ReLU` → `Dropout(0.4)`
- **Backbone recorrente:** `LSTM` bidirecional com **2 camadas**, `hidden_dim = 128` por direção (saída `256`) e `dropout = 0.4` entre camadas
- **Agregação temporal:** *Global Average Pooling* (média ao longo dos 45 passos temporais)
- **Classificador:** `Linear(256 → 128)` → `ReLU` → `Dropout(0.4)` → `Linear(128 → 20)`

### 2. BiGRU (`LibrasBiRNN`, `rnn_type='GRU'`)
- Mesma estrutura de projeção, *pooling* temporal e classificador da BiLSTM, substituindo as células LSTM por **GRUs bidirecionais** (arquitetura mais enxuta, com menos parâmetros por célula).

### 3. Transformer (`LibrasTransformer`)
- **Embedding espacial:** `Linear(160 → 128)` → `LayerNorm(128)` → `Dropout(0.35)`
- **Token `[CLS]` e Codificação Posicional:** concatenação de um token `[CLS]` aprendível no início da sequência (comprimento `46`) seguido de *Positional Encoding* senoidal
- **Backbone de atenção:** `TransformerEncoder` com **2 camadas**, **4 cabeças de atenção** (`nhead = 4`), `d_model = 128`, `dim_feedforward = 256`, ativação `GELU` e `dropout = 0.35`
- **Classificador (sobre o estado final do token `[CLS]`):** `LayerNorm(128)` → `Linear(128 → 64)` → `GELU` → `Dropout(0.35)` → `Linear(64 → 20)`

---

## 7. Treinamento e Validação Comparativa

Todos os modelos foram treinados na GPU com controle de reprodutibilidade (`set_seed(42)` antes de cada arquitetura):

| Hiperparâmetro | BiLSTM | BiGRU | Transformer |
| :--- | :---: | :---: | :---: |
| **Função de Perda** | `CrossEntropyLoss(label_smoothing=0.1)` | `CrossEntropyLoss(label_smoothing=0.1)` | `CrossEntropyLoss(label_smoothing=0.1)` |
| **Otimizador** | `AdamW` (`weight_decay=1e-4`) | `AdamW` (`weight_decay=1e-4`) | `AdamW` (`weight_decay=1e-4`) |
| **Learning Rate inicial** | `1e-3` | `1e-3` | `5e-4` |
| **Scheduler** | `CosineAnnealingLR` (`T_max=80`, `eta_min=1e-6`) | `CosineAnnealingLR` (`T_max=80`, `eta_min=1e-6`) | `CosineAnnealingLR` (`T_max=80`, `eta_min=1e-6`) |
| **Batch Size** | `16` | `16` | `16` |
| **Dropout** | `0.40` | `0.40` | `0.35` |
| **Gradient Clipping** | `max_norm = 1.0` | `max_norm = 1.0` | `max_norm = 1.0` |
| **Épocas Máx. / Early Stopping** | 80 / `patience = 15` | 80 / `patience = 15` | 80 / `patience = 15` |
| **Critério de Checkpoint** | Menor `val_loss` | Menor `val_loss` | Menor `val_loss` |

### Curvas de Treinamento e Validação

![Curvas de Perda (Loss) e Acurácia (%) de Treino e Validação](assets/curvas_treinamento.png)

Observa-se que:
- O **Transformer** converge mais rapidamente em validação e mantém a menor distância (*gap*) entre treino e validação, atingindo `val_loss = 0.8757` na época 55 (com pico de acurácia de validação de **95,00%** na época 51) e encerrando por *Early Stopping* na época 70.
- A **BiGRU** completa as 80 épocas com boa estabilidade, alcançando melhor `val_loss = 0.9426` e **89,50%** de acurácia na validação (época 72).
- A **BiLSTM** apresenta maior *gap* entre treino (99,75%) e validação, encerrando por *Early Stopping* na época 76 com melhor `val_loss = 1.1268` na época 61 (**81,50%** de acurácia na validação; pico de **83,00%** na época 52).

---

## 8. Resultados e Gráficos Obtidos

A avaliação final foi realizada carregando o melhor checkpoint de cada arquitetura e testando nos **200 vídeos de sinalizadores inéditos** (`Sinalizador01` e `Sinalizador10`, 10 amostras por classe).

### Tabela Comparativa Geral

| Arquitetura | Época de Parada | Melhor Val Loss (Época) | Val Acc (Melhor Loss) | **Acurácia no Teste** | **Macro Precision** | **Macro Recall** | **Macro F1-Score** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BiLSTM** | 76 *(Early Stopping)* | `1.1268` (ép. 61) | 81,50% | **72,50%** | 0,77 | 0,73 | **0,72** |
| **BiGRU** | 80 | `0.9426` (ép. 72) | 89,50% | **79,00%** | 0,77 | 0,79 | **0,77** |
| **Transformer** | 70 *(Early Stopping)* | **`0.8757`** (ép. 55) | **93,50%** | **91,50%** | **0,92** | **0,91** | **0,91** |

O **Transformer** superou as redes recorrentes por uma margem expressiva (**+12,5 p.p.** sobre BiGRU e **+19,0 p.p.** sobre BiLSTM no teste), demonstrando que o mecanismo de autoatenção global captura melhor as relações de longo alcance entre configuração de mão, trajetória e postura de sinalizadores inéditos.

### Matrizes de Confusão no Conjunto de Teste

#### Transformer — 91,50% de Acurácia no Teste
![Matriz de Confusão - Transformer](assets/matriz_confusao_transformer.png)

- Atingiu **F1 = 1,00** (10/10 acertos sem falsos positivos) em **7 classes**: `Acontecer`, `America`, `Banco`, `Cinco`, `Conhecer`, `Espelho` e `Vacina`.
- Atingiu **100% de recall** em 14 das 20 classes.
- Os principais erros concentraram-se em `Filho` (F1 = 0,59; 3 confundidos com `Aproveitar` e 2 com `Medo`), `Medo` (F1 = 0,74) e `Ruim` (F1 = 0,75; 3 confundidos com `Sapo`).

#### BiGRU — 79,00% de Acurácia no Teste
![Matriz de Confusão - BiGRU](assets/matriz_confusao_bigru.png)

- Obteve **F1 = 1,00** em `Barulho` e `Vontade` e ≥ 0,90 em `Amarelo`, `America`, `Aproveitar`, `Bala`, `Banco` e `Conhecer`.
- Apresentou falha sistemática na classe `Banheiro` (0/10 acertos — todas as 10 amostras foram confundidas com `Acontecer`), além de confusões entre `Cinco`/`Espelho` e `Medo`/`Filho`.

#### BiLSTM — 72,50% de Acurácia no Teste
![Matriz de Confusão - BiLSTM](assets/matriz_confusao_bilstm.png)

- Obteve melhor desempenho em `Esquina`, `Ruim` e `Vontade` (F1 = 0,95).
- Sofreu maior confusão interclasse, especialmente em `Medo` (F1 = 0,42), `Filho` (F1 = 0,50), `Cinco` (F1 = 0,55) e `Banheiro` (F1 = 0,57 — 6 amostras previstas como `Acontecer`).

---

## 9. Inferência em Vídeos Personalizados Novos e Diagnóstico de Domain Shift

Para avaliar o comportamento do pipeline no **mundo real** (fora das condições controladas de estúdio do MINDS-LIBRAS), foram testados vídeos coletados externamente e gravações próprias.

### 9.1. Primeira Bateria: 9 Vídeos Externos Inéditos

Foram avaliados 9 vídeos inéditos — 8 pertencentes ao vocabulário (`video-acontecer.mp4`, `video-amarelo.mp4`, `aluno.mp4`, `vontade.mp4`, `filho.mp4`, `banheiro.mp4`, `barulho.mp4`, `ruim.mp4`) e 1 propositalmente fora do vocabulário (`video-oi.mp4`).

Na inferência direta original, a acurácia caiu drasticamente frente ao conjunto de teste:
- **BiLSTM:** `1/8` (`video-acontecer.mp4`)
- **BiGRU:** `1/8` (`vontade.mp4`)
- **Transformer:** `3/8` (`video-acontecer.mp4`, `vontade.mp4`, `ruim.mp4`)

### 9.2. Diagnóstico Sistemático de Domain Shift

Uma célula diagnóstica completa comparou os vídeos novos com o dataset de treino/validação/teste em 6 dimensões: metadados (resolução, FPS, duração), enquadramento (`ombro/altura`, posição e pulsos no quadro), taxa de detecção do MediaPipe, desvio estatístico (`|z|` médio por feature), tempo ocioso e testes de sensibilidade (recorte de trecho ativo e espelhamento horizontal).

#### Descoberta Principal: O Viés de Detecção Facial (`0,57%` vs. `79–100%`)

![Taxa de detecção MediaPipe: treino vs. vídeos inéditos](assets/diagnostico_deteccao_mediapipe.png)

![Desvio de distribuição (|z| médio) vs. treino](assets/diagnostico_zscore_domain_shift.png)

- Nos vídeos do **treino** (MINDS-LIBRAS, enquadramento mais distante em 1080p), o `FaceLandmarker` detectou rosto em apenas **0,57% dos frames**. Na prática, as redes foram treinadas com as **52 features faciais quase sempre zeradas**.
- Nos **vídeos novos** (enquadramento mais próximo do rosto), o rosto foi detectado em **79% a 100% dos frames** em 7 dos 9 vídeos. Isso introduziu valores não nulos nas 52 colunas faciais, elevando o desvio `|z|` médio de `0,55–0,99` (faixa de treino/val/teste) para **`2,67` a `3,26`** (quase 30% das features com $|z| > 3$).
- **Confirmação direta:** os únicos dois vídeos novos com `|z|` dentro da distribuição do treino (`video-acontecer.mp4` com `|z| = 0,596` e `vontade.mp4` com `|z| = 0,563`) foram exatamente aqueles com **0% de detecção facial** — e ambos foram acertados pelo Transformer logo na primeira tentativa.

#### Outros Fatores de Domain Shift Observados

![Posição normalizada dos pulsos: treino vs. vídeos novos](assets/diagnostico_posicao_pulsos.png)

![Comparativo de enquadramento: sinalizadores do dataset vs. vídeos inéditos](assets/diagnostico_enquadramento_comparativo.png)

- **Enquadramento fechado e pulsos cortados:** em vídeos como `video-amarelo.mp4`, `video-oi.mp4` (0% dos pulsos no quadro) e `ruim.mp4` (6,7% dos pulsos no quadro), o plano muito próximo altera a escala (`ombro/altura` até `0,58` vs. `0,28–0,35` no dataset).
- **Duração excessiva e tempo ocioso:** vídeos como `banheiro.mp4` (495 frames / 16,5 s), `filho.mp4` (432 frames / 14,4 s) e `aluno.mp4` (399 frames a 60 FPS) ultrapassam amplamente o máximo do treino (233 frames) e acumulam longos trechos parados que diluem o sinal ao interpolar para 45 frames.

### 9.3. Mitigação Imediata: Inferência "Sem Rosto" (Zerando o Bloco Facial)

Sem retreinar nenhum modelo, simplesmente zerar as colunas faciais (`108:160`) durante a inferência para alinhar a entrada à distribuição real do treino melhorou **todas as arquiteturas** nos 8 vídeos externos:

| Modelo | Acertos (Original) | Acertos (Sem Rosto) | Ganho |
| :--- | :---: | :---: | :---: |
| **BiLSTM** | `1/8` (12,5%) | **`2/8`** (25,0%) | +1 acerto (`ruim.mp4` com 97%) |
| **BiGRU** | `1/8` (12,5%) | **`3/8`** (37,5%) | +2 acertos (`video-amarelo.mp4` 84%, `ruim.mp4` 92%) |
| **Transformer** | `3/8` (37,5%) | **`5/8`** (62,5%) | +2 acertos (`video-amarelo.mp4` 50%, `banheiro.mp4` 56%) |

### 9.4. Inferência Autônoma em Vídeos Personalizados Gravados

Com base nos achados do diagnóstico, foi criada uma célula autônoma de inferência sem rosto (`extract_frame_no_face`) com alertas de qualidade (duração e taxa de detecção), ensemble por **média das probabilidades** dos 3 modelos e visualização do esqueleto com **janela ativa do sinal** (baseada na velocidade dos pulsos).

#### Teste 1 — Vídeo personalizado `espelho.mp4` (848×478, 30 FPS, 123 frames / 4,1 s)
Detecção: Pose `100%` | Mão E `3%` | Mão D `52%` | Alguma Mão `55%` | Janela ativa estimada: frames `40` a `106`.

| Modelo | Predição | Confiança | Rank da Classe Esperada (`Espelho`) |
| :--- | :---: | :---: | :---: |
| **BiLSTM** | `Espelho` | **94%** | **1º** |
| **BiGRU** | `Espelho` | **92%** | **1º** |
| **Transformer** | `Espelho` | **95%** | **1º** |
| **Ensemble (Média)** | **`Espelho`** | **94%** | **1º** |

Quando o vídeo personalizado respeita enquadramento, duração e orientação próximos aos do dataset e mantém o bloco facial zerado, **todos os modelos e o ensemble acertam em uníssono com >92% de confiança**.

#### Teste 2 — Impacto do Espelhamento em Câmera Frontal (`vontade-eu.mp4`, 124 frames)

Gravações feitas com câmera frontal (*selfie*) frequentemente invertem esquerda e direita. Testou-se a aplicação de **espelhamento de landmarks** (inversão do eixo $x$ + permutação simétrica dos índices esquerda $\leftrightarrow$ direita de mãos, pose e face) combinado ou não ao recorte do trecho ativo (*trim* para 110 frames):

| Modelo | Original (`124 frames`) | Aparado (`110 frames`) | Espelhado (`124 frames`) | Aparado + Espelhado (`110 frames`) |
| :--- | :--- | :--- | :--- | :--- |
| **BiLSTM** | `America` (80,9%) — *rank 11* | `America` (80,7%) — *rank 11* | **`Vontade` (84,4%) — rank 1** | **`Vontade` (85,4%) — rank 1** |
| **BiGRU** | `America` (30,6%) — *rank 4* | `Banheiro` (28,1%) — *rank 4* | **`Vontade` (92,1%) — rank 1** | **`Vontade` (89,2%) — rank 1** |
| **Transformer** | `Banheiro` (84,3%) — *rank 18* | `Banheiro` (84,1%) — *rank 17* | `Medo` (30,9%) — *rank 6* | `Medo` (26,1%) — *rank 6* |

No pipeline comparativo final (`run_mirroring_inference_pipeline`) sobre `vontade-eu.mp4`, `vontade.mp4`, `ruim.mp4` e `banheiro.mp4`, confirmou-se que o espelhamento corrige gravações invertidas (`vontade-eu.mp4`), enquanto degrada vídeos já gravados na orientação padrão do treino (`vontade.mp4`, `ruim.mp4`, `banheiro.mp4`) — evidenciando a importância de incluir espelhamento ou padronização de lateralidade na próxima iteração de treinamento.

---

## 10. Estrutura do Repositório e Execução

```text
sequential-libras/
├── pipeline.ipynb                                # Notebook completo (EDA, extração, treino, avaliação e inferência)
├── README.md                                     # Documentação do projeto
└── assets/                                       # Gráficos extraídos do notebook
    ├── curvas_treinamento.png
    ├── matriz_confusao_bilstm.png
    ├── matriz_confusao_bigru.png
    ├── matriz_confusao_transformer.png
    ├── diagnostico_deteccao_mediapipe.png
    ├── diagnostico_zscore_domain_shift.png
    ├── diagnostico_posicao_pulsos.png
    └── diagnostico_enquadramento_comparativo.png
```

### Requisitos e Como Executar

O notebook [`pipeline.ipynb`](pipeline.ipynb) foi desenvolvido para execução no **Google Colab** com GPU e integração ao Google Drive:

- **Principais dependências:** `torch`, `mediapipe`, `opencv-python`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn` e `ffmpeg` (para renderização opcional de vídeos com esqueleto).
- **Para treinar do zero:** configure os caminhos `DRIVE_VIDEOS_DIR`, `PROCESSED_DATA_DIR` e `CHECKPOINTS_DIR` no **Passo 0** e execute as células sequencialmente do Passo 0 ao Passo 7.
- **Para rodar apenas inferência em um vídeo novo** (com checkpoints já treinados): utilize diretamente a célula autônoma de inferência sem rosto (Célula 22), ajustando `VIDEO_PATH` e `CHECKPOINTS_DIR`.

---

## 11. Principais Aprendizados e Próximos Passos

- **Remover ou corrigir o bloco facial no retreinamento:** como o `FaceLandmarker` falhou em 99,4% dos frames do MINDS-LIBRAS, treinar diretamente com os **54 landmarks úteis** (42 mãos + 12 pose = 108 features) — ou utilizar um detector facial adequado para planos abertos — eliminará a principal fonte de *domain shift* observada.
- **Incluir espelhamento e recorte temporal ativo no pipeline de treino:** adicionar *horizontal flip* (com permutação E↔D) e recorte automático da janela ativa por velocidade dos pulsos tende a aumentar a robustez para sinalizadores canhotos, câmeras frontais (*selfie*) e vídeos com longas pausas iniciais/finais.
- **Expandir diversidade de sinalizadores e avaliar sinais contínuos:** ampliar o número de sinalizadores no treinamento (ou aplicar *cross-validation Leave-One-Signer-Out*) e evoluir o classificador de sinais isolados para reconhecimento contínuo via janelas deslizantes ou decodificação CTC.

---

## 12. Referências

- **Dataset MINDS-LIBRAS (Kaggle):** https://www.kaggle.com/datasets/j0aopsantos/minds-libras/data
- **Artigo — Extração e Seleção de Subconjunto de Keypoints 2D em LIBRAS:** *Proper Body Landmark Subset Enables More Accurate and 5X Faster Recognition of Isolated Signs in LIBRAS* ([arXiv:2510.24887](https://arxiv.org/abs/2510.24887), aceito para apresentação no **IEEE SAS 2026**) — demonstra como selecionar um subconjunto adequado de pontos corporais e aplicar imputação por *spline* permite reconhecer sinais isolados da LIBRAS com mais de 5× mais velocidade e desempenho igual ou superior ao estado da arte.
