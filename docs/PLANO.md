# Plano do projeto: deteção de sopros cardíacos (CirCor)

Documento interno do grupo, atualizado a 29 nov 2026, a um dia da entrega.
Entrega: 30 nov 2026, 23:59. Apresentações: 3 e 10 dez.

O entregável é o `main.ipynb`. Quando abaixo falamos em "secção X", é a secção desse notebook.

## 1. O que falta entregar

| Entregável (secção 5 do enunciado) | Estado a 29 nov |
|---|---|
| Código que treina os modelos e reproduz os resultados, com instruções | feito (P1 e P2); falta o fecho do P4 |
| WA e matriz de confusão por paciente de cada classificador, no teste ou na CV | feito: CV na secção 6, teste na secção 7 |
| Slides em PDF (10 min + apêndice) | por fazer |
| CSV com as previsões nos dados ocultos | gerado em `results/PLX_GYY_test_results.csv`; falta pôr a turma e o grupo no `GROUP_TAG` |
| Autoavaliação | por fazer |

## 2. Divisão de trabalho

| Membro | Responsável por |
|---|---|
| A | leitura das gravações de qualquer pasta (dev, teste e ocultos), CSV dos ocultos, README, zip; secções 7 a 9 |
| B | CNN: retreino, ensemble dos folds, avaliação no teste |
| C | RNN: CV, ablação de λ, figura da saída seg |
| todos | slides e autoavaliação |

Cada um tem de conseguir explicar o projeto todo, porque o enunciado penaliza quem não souber. Antes de fechar os
slides, cada um lê as secções dos outros.

## 3. Tarefas até à entrega

### P1. Treino com o código atual (28 nov, à noite)

| Tarefa | Estado |
|---|---|
| `RETRAIN_CNN` e `RETRAIN_RNN` lidos do ambiente, para correr com nbconvert sem editar o notebook | feito |
| Determinismo das operações do TensorFlow no setup, para um retreino dar os mesmos números | feito |
| Secção 5: RNN com CV de 5 folds (no máximo 60 épocas, paciência 10) em duas configurações, `rnn_L05` (λ = 0,5) e `rnn_L0` (λ = 0) | feito |
| Modelos dos 5 folds guardados para todas as configurações, porque fazem falta no teste e nos ocultos | feito |
| Secção 6 com as quatro configurações (WA por fold, matriz de confusão, recall) | feito |
| Correr o notebook de raiz com `RETRAIN_CNN=1 RETRAIN_RNN=1` | feito (28 nov, das 22:39 às 00:01; CNN cerca de 35 min, RNN cerca de 45 min) |

### P2. Código que falta (29 nov)

O teste só foi usado no ponto 4, e o modelo para os ocultos foi escolhido no ponto 3, só com a CV.

| Tarefa | Estado |
|---|---|
| 1. `read_recordings` lê os `<id>.txt` de qualquer pasta, sem rótulos; `preprocess_rnn` aceita a falta do `.tsv`; cache própria para os ocultos e variável `HIDDEN_DIR` | feito |
| 2. Ensemble dos 5 modelos dos folds (`predict_folds` e `ensemble`, que reaproveitam o `predict_recordings`) | feito |
| 3. Secção 6: interpretação com os números novos, ablação de λ, peso do Unknown com CV aninhada, ensemble CNN+RNN nos OOF, escolha dos modelos | feito (decisões 15, 18 e 19) |
| 4. Secção 7: teste avaliado uma vez (WA, IC por bootstrap, WA de cada modelo de fold, matriz, recall), em `results/test_metrics.csv` e `results/test_predictions.csv` | feito |
| 5. Secção 8: CSV dos ocultos, com asserts (100 linhas, IDs do template, valores válidos) | feito |
| 6. Secção 9: consequências práticas (CV e teste), conclusões, limitações e trabalho futuro | feito |
| 7. Introdução do notebook com as 9 secções; README atualizado | feito |
| Correr o notebook de raiz sem treinar e confirmar que os números não mudam | feito |

### P3. Slides (29 e 30 nov)

Uns 11 slides para 10 minutos: problema e métrica; protocolo; a exploração que motivou as escolhas (espectro na
sístole, Unknown sem anotação); CNN; RNN; treino; uma previsão por paciente; E1 contra E2 (o que mudámos e porquê);
ablação de λ; resultados no teste; discussão e conclusões. No apêndice: curvas de treino, a tabela post-hoc completa,
a tentativa do Unknown e a WA por campanha. Nenhum número entra nos slides sem vir de um output executado.

### P4. Fecho (30 nov)

- Correr o notebook de raiz com `RETRAIN_*` desligados e confirmar que os números dos slides batem com os outputs.
- README: estado final, resultados na CV e no teste, como gerar o CSV dos ocultos, tempos de treino.
- Apagar os `.npy` antigos em `cache/cnn/` (o código atual guarda `.npz`).
- Zip para o Moodle: `main.ipynb` executado, `src/`, `splits/`, `results/` (com os modelos finais), `README.md` e
  `requirements.txt`. Fora: `cache/`, `docs/`, `.pytest_cache`, `__pycache__` e os dados.
- CSV com o nome certo, slides em PDF, autoavaliação. Submeter ao fim da tarde, não à última hora.

## 4. Registo de decisões

Para cada decisão pusemos a evidência que a justifica (com a secção do `main.ipynb`) e a alternativa "por defeito"
que não escolhemos. Esta tabela vai servir de base à parte da implementação nos slides.

| # | Decisão | Evidência | Alternativa que não escolhemos |
|---|---|---|---|
| 1 | Agrupar os splits por criança (juntando `Patient ID` e `Additional ID`) | 70 crianças aparecem com dois IDs, uma visita em cada campanha (secção 2) | Dividir só por `Patient ID`, o que punha a mesma criança no treino e no teste |
| 2 | Estratificar por sopro x campanha | CC2014 tem 16% Present e CC2015 tem 21% (secção 2) | Estratificar só pelo sopro |
| 3 | Teste de 20% fechado + CV de 5 folds no resto | Só há 68 Unknown no total, por isso um único split de validação seria muito ruidoso | Um único train/val/test |
| 4 | Explorar o áudio só no desenvolvimento | O enunciado proíbe usar o teste em decisões de pré-processamento | Explorar os 942 pacientes (a primeira versão fazia isto; corrigimos a 3 nov) |
| 5 | Rótulos por gravação conforme o local | Em 54 de 143 Present (dev) o sopro não se ouve em todos os locais (secção 2) | Copiar o rótulo do paciente para todas as gravações |
| 6 | 2 kHz + banco de 5 filtros entre 25 e 800 Hz | Na sístole, as Present têm 2,5 a 5 vezes mais potência entre 25 e 800 Hz e praticamente a mesma acima de 800 Hz; na gravação inteira quase não há diferença (secção 3) | Banda completa a 4 kHz |
| 7 | CNN 1D sobre as bandas (e não CNN 2D sobre mel) | Bandas de Potes et al. (vencedores da PhysioNet 2016) e a análise do espectro; mantém a resolução temporal fina do S1/S2 | CNN 2D sobre mel-espectrograma (a escolha mais comum) |
| 8 | Normalização robusta (mediana/MAD) + corte em 20 | Picos de fricção; o corte apanha 0,72% das amostras (secção 3). Ainda não testámos se ajuda | z-score simples |
| 9 | Janelas de 4 s, receptive field de cerca de 0,92 s | Ciclo cardíaco: mediana 0,58 s, p95 0,81 s; todas as gravações têm mais de 5 s (secções 2 e 3) | Gravação inteira com padding |
| 10 | Saída auxiliar de segmentação na RNN (os .tsv só servem de alvo no treino) | Os sopros são quase sempre sistólicos; as Unknown têm 69% do tempo sem anotação, contra 41-45% (secção 3) | LSTM sobre MFCC; ou usar os .tsv como entrada (os dados ocultos não os trazem) |
| 11 | GRU em vez de LSTM | Cerca de 2000 gravações de treino por fold, por isso menos parâmetros | LSTM |
| 12 | Early stopping no WA por paciente (callback nosso) | É a métrica com que somos avaliados; a `val_loss` é calculada por crop | `val_loss` |
| 13 | CE sem pesos + P(Present) = máximo sobre os locais + regra de Bayes (`argmax w_c p_c`) | O denominador do WA é constante, logo a decisão ótima é `argmax w_c p_c`. No retreino a E2 fica com 0,817 contra 0,783 da E1, e ganha em 4 dos 5 folds (secção 6) | CE com class weights + argmax |
| 14 | Modelo final = ensemble dos 5 modelos dos folds | Cada um tem um early stopping honesto, e assim não é preciso treinar outra vez sem validação | Treinar de novo em todo o dev com um número fixo de épocas |
| 15 | Regra de Bayes sem ajustes (u = 1) nas duas redes | Na CNN, mais peso ao Unknown baixa sempre a WA. Na RNN a WA quase não mexe, mas com CV aninhada o u escolhido muda de fold para fold e dá 0,800 contra 0,816 com u = 1 (secção 6) | Afinar o peso do Unknown nos OOF |
| 16 | RNN sem augmentation | O log-mel é normalizado por banda em cada gravação, o que anula uma mudança de ganho, e a polaridade não muda o espectro | Ganho e polaridade aleatórios, como na CNN |
| 17 | Manter a saída auxiliar (λ = 0,5) | Ablação com CV completa: 0,816 ± 0,033 com λ = 0,5 contra 0,800 ± 0,020 com λ = 0, melhor em 4 dos 5 folds, e 5 Unknown reconhecidos contra 0. A diferença é menor do que o desvio padrão, por isso nos slides dizemos que ajuda pouco, não que ajuda muito | λ = 0, ou seja, uma BiGRU só com a saída do sopro |
| 18 | Não juntar a CNN e a RNN | O ensemble das duas (média das probabilidades de cada gravação) dá 0,806 ± 0,040 na CV, abaixo de cada uma sozinha, e 0,808 com u por CV aninhada (secção 6) | Ensemble CNN+RNN para os ocultos |
| 19 | Mandar a E2 para os dados ocultos | Empata com a RNN na CV (0,817 contra 0,816), mas varia menos entre folds (0,027 contra 0,033) e reconhece mais Unknown (11 contra 5). Decidido antes de abrir o teste | RNN com λ = 0,5 |

## 5. Resultados (CV, conjunto de desenvolvimento, por paciente)

### No checkpoint (código de 3 nov)

Estes números vêm da versão antiga, com o `src/` dividido em módulos. Ficam aqui só como registo do checkpoint; os que
contam são os da tabela seguinte.

| Modelo | WA por fold | WA média ± dp | Recall P / U / A (OOF, folds juntos) |
|---|---|---|---|
| Sempre Present (referência) | - | 0,499 | 1 / 0 / 0 |
| CNN E1 (CE com pesos, média, argmax) | 0,768; 0,768; 0,751; 0,817; 0,790 | 0,779 ± 0,025 | 0,88 / 0,30 / 0,79 |
| CNN E2 (CE sem pesos, máximo para Present, Bayes) | 0,796; 0,825; 0,799; 0,827; 0,857 | 0,821 ± 0,025 | 0,91 / 0,11 / 0,91 |
| BiGRU, smoke run (fold 0, 10 épocas) | 0,806 (CNN E2 no mesmo fold: 0,796) | - | Unknown: 0/11 |

O que aprendemos:

1. A regra de decisão é o que mais conta. O mesmo modelo E2 com argmax fica em 0,693 e com a regra de Bayes sobe
   para 0,821. Usar o máximo sobre os locais dá mais cerca de 0,045 em relação à média.
2. Pôr os custos na loss e na decisão ao mesmo tempo estraga tudo. E1 (loss com pesos) + regra de Bayes cai para
   0,54-0,57, porque quase toda a gente passa a ser Present.
3. Os class weights deixam o treino instável. Uma gravação Unknown pesa cerca de 16 vezes mais do que uma Absent e as
   curvas de validação da E1 oscilam muito.
4. O ponto fraco é o Unknown. A E2 só reconhece 6 de 54 (37 vão para Absent).
5. Os números são otimistas, porque a época é escolhida no mesmo fold que reportamos. A estimativa honesta vai ser a
   do ensemble no teste. Nos slides não podemos dizer que "igualamos o vencedor do Challenge".

### Depois do retreino do P1 (código atual, 28 nov)

Fonte: `results/cv_summary.csv`, `results/cnn_posthoc_rules.csv` e as secções 5 e 6 do `main.ipynb`.

| Modelo | WA por fold | WA média ± dp | Recall P / U / A (OOF, folds juntos) |
|---|---|---|---|
| Sempre Present (referência) | - | 0,499 | 1 / 0 / 0 |
| CNN E1 | 0,761; 0,754; 0,747; 0,845; 0,808 | 0,783 ± 0,042 | 0,85 / 0,39 / 0,81 |
| CNN E2 | 0,789; 0,793; 0,813; 0,835; 0,853 | 0,817 ± 0,027 | 0,91 / 0,20 / 0,88 |
| BiGRU, λ = 0,5 (`rnn_L05`) | 0,858; 0,807; 0,768; 0,831; 0,818 | 0,816 ± 0,033 | 0,96 / 0,09 / 0,85 |
| BiGRU, λ = 0 (`rnn_L0`) | 0,813; 0,786; 0,772; 0,817; 0,815 | 0,800 ± 0,020 | 0,93 / 0,00 / 0,87 |

O que muda em relação ao checkpoint:

1. As conclusões sobre a CNN mantêm-se. A E2 com argmax fica em 0,702 e com Bayes em 0,817; o máximo sobre os locais
   dá mais 0,033 do que a média; E1 com Bayes cai para 0,57-0,61. A E2 ganha à E1 em 4 dos 5 folds (no fold 3 perde,
   0,835 contra 0,845).
2. Na média, a CNN E2 e a RNN com λ = 0,5 empatam (0,817 e 0,816), mas erram de maneira diferente. A RNN deixa passar
   menos sopros (4,2% contra 8,4%) e manda mais crianças saudáveis ao cardiologista (14,6% contra 7,4%). Isto é um bom
   sinal para o ensemble das duas.
3. A saída auxiliar ajuda pouco: mais 0,016 na média, menos do que o desvio padrão entre folds.
4. As curvas da RNN são ruidosas. Em vários folds a melhor época é a 3 ou a 5, o que quer dizer que o early stopping
   pode estar a apanhar um pico ao acaso. É mais uma razão para os números da CV serem otimistas.
5. O Unknown continua a ser o ponto fraco: 11 de 54 na E2, 5 na RNN com λ = 0,5 e nenhum com λ = 0.

### Teste (secção 7, avaliado uma vez a 29 nov)

Ensemble dos 5 modelos dos folds de cada configuração. 189 pacientes: 36 Present, 14 Unknown, 139 Absent. Fonte:
`results/test_metrics.csv`.

| Modelo | WA | IC 95% (bootstrap) | WA de cada modelo de fold | Acertos P / U / A |
|---|---|---|---|---|
| Sempre Present (referência) | 0,499 | - | - | 36 / 0 / 0 |
| CNN E2 | 0,812 | 0,737 a 0,877 | 0,799 ± 0,014 | 33 / 1 / 125 |
| BiGRU, λ = 0,5 | 0,812 | 0,741 a 0,875 | 0,790 ± 0,043 | 34 / 0 / 123 |

1. Empate exato: as duas têm 293 de 361 na soma ponderada. O intervalo de confiança tem uns 14 pontos de largura, por
   isso o teste não as separa.
2. O teste fica perto da CV (0,817 e 0,816). Os modelos dos folds sozinhos ficam abaixo (0,799 e 0,790), ou seja, a CV
   era um pouco otimista e o ensemble dos folds recupera quase toda a diferença.
3. O Unknown continua o ponto fraco: a E2 acerta 1 de 14 (manda 6 ao cardiologista e dá 7 como saudáveis), a RNN
   nenhum.
4. A RNN manda ao cardiologista 16 crianças sem sopro, contra 9 da E2, e só falha menos um sopro (2 contra 3).

### Dados ocultos (secção 8)

A E2 prevê 34 Present, 2 Unknown e 64 Absent nos 100 pacientes. É mais Present do que seria de esperar (21% na CC2015
pública, e a E2 manda cerca de 25 em cada 100 ao cardiologista na CV e no teste). Pode ser acaso numa amostra de 100
ou uma diferença nos dados; sem rótulos não há como saber, e não se ajusta nada a partir destes dados.

### Tentativa: mais peso ao Unknown na decisão (OOF do retreino)

Multiplicámos o peso do Unknown na regra de Bayes (3) por u, sem treinar nada de novo:

| u | CNN E2: WA | CNN E2: Unknown | RNN λ = 0,5: WA | RNN λ = 0,5: Unknown |
|---|---|---|---|---|
| 1 | 0,816 | 11 de 54 | 0,816 | 5 de 54 |
| 1,5 | 0,803 | 19 de 54 | 0,819 | 10 de 54 |
| 2 | 0,773 | 30 de 54 | 0,815 | 12 de 54 |
| 3 | 0,700 | 36 de 54 | 0,815 | 27 de 54 |
| 4 | 0,652 | 43 de 54 | 0,797 | 32 de 54 |

(WA com os folds todos juntos, por isso pode diferir um pouco da média dos folds.)

Na CNN, os Unknown que se ganham são pagos com Present e Absent e a WA desce sempre. Na RNN a WA quase não mexe até
u = 3, e com u = 3 reconhece metade dos Unknown. Para não afinar nos mesmos dados em que medimos, estimámos o ganho
com CV aninhada (u escolhido em 4 folds e medido no quinto): 0,803 na CNN e 0,800 na RNN, as duas abaixo de u = 1. Na
RNN o u escolhido muda de fold para fold (3; 1,5; 1; 1,5; 1,5), sinal de que a diferença é ruído. Ficámos com u = 1
(decisão 15). Já no checkpoint o resultado da CNN era o mesmo (com u = 2, 0,809 contra 0,821).

A WA por campanha também mudou com o retreino. Na CNN E2 é 0,802 na CC2014 (308 pacientes) e 0,825 na CC2015 (445);
na RNN com λ = 0,5 é 0,831 e 0,807. No checkpoint a E2 tinha 0,833 e 0,813. Ou seja, não há uma campanha que seja
sempre mais difícil.

## 6. Riscos e dúvidas

- Resolvido no P1: os resultados guardados até ao checkpoint (OOF da CNN e smoke run da RNN, de 3 nov) eram iguais
  byte a byte aos da versão antiga do repositório, e a cache da CNN estava em `.npy`, um formato que o `load_inputs`
  atual já não lê. Ou seja, o notebook atual nunca tinha treinado a CNN. Agora todos os números vêm do código atual.
  Os ficheiros do smoke run (`results/rnn_smoke_*`, `results/figures/rnn_smoke_curves.png` e o modelo) ficaram só para
  o apêndice dos slides; tiram-se do zip.
- Dados ocultos: 100 pacientes, todos da CC2015, sem .tsv nem rótulos. Os `.txt` têm o formato público, a gravação
  mais curta tem 5,4 s e nenhum ID está ligado a pacientes públicos. Nenhum modelo precisa dos .tsv na inferência,
  mas a leitura das gravações e o `preprocess_rnn` têm de deixar de depender deles (P2, ponto 1).
- Formato do CSV: o README dos dados ocultos pede as colunas `ID,Murmur` e o nome
  `PL<turma>_G<grupo>_test_results.csv`. O exemplo do enunciado usa `patient_id,murmur`; seguimos o template. Falta
  pôr a turma e o número do grupo no `GROUP_TAG` (célula de setup) e voltar a correr a secção 8, ou só renomear o
  ficheiro.
- Os ocultos são todos CC2015. Nos OOF não há uma campanha que seja sempre mais difícil (parte 5), por isso não
  ajustamos nada por campanha.
- A classe Unknown é pequena (54 pacientes no dev, cerca de 11 por fold, 14 no teste), por isso o recall de Unknown é
  muito ruidoso. Convém olhar para a matriz dos OOF com os folds todos juntos e não só para a média.
- Ruído nos rótulos: em 15 dos 70 pares ligados as duas visitas têm rótulos diferentes.
- Otimismo da CV (ver o ponto 5 da parte 5).
- Disciplina com o teste: só entrou na secção 7, com as configurações já escolhidas na CV. A partir daqui não se
  muda nada nos modelos por causa do teste; se mudarmos, temos de o dizer nos slides.
- Tempo de CPU: a CV da CNN demora cerca de 35 min (as duas configurações) e a da RNN cerca de 45 min (as duas). O
  notebook inteiro com retreino levou 1h22. O resto do trabalho usa os resultados guardados.

## 7. Regras do grupo

1. Nenhum número entra nos slides ou neste documento sem vir de um output executado (`main.ipynb` ou CSV em
   `results/`).
2. Cada experiência nova tem um nome (`cnn_E3`, ...), o OOF guardado em `results/` e uma linha no registo de decisões.
3. Quem mexer no código corre o `main.ipynb` de raiz antes de partilhar: os asserts confirmam que a métrica, a
   divisão e as regras de decisão continuam certas.
