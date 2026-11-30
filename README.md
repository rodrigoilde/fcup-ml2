# Deteção de sopros cardíacos em fonocardiogramas (CirCor DigiScope)

Machine Learning II (CC3043), FCUP, 2026/2027. Projeto de grupo.

Para cada paciente queremos prever, a partir das gravações de auscultação, se tem um sopro cardíaco (Present), se não
tem (Absent) ou se não dá para saber (Unknown). Os modelos são avaliados com a weighted accuracy do PhysioNet
Challenge 2022 (pesos 5 / 3 / 1).

Dos três classificadores do enunciado implementámos dois:

- uma CNN 1D sobre o sinal dividido em 5 bandas de frequência, entre 25 e 800 Hz;
- uma GRU bidirecional multitarefa sobre frames log-mel, com uma saída auxiliar que prevê o estado do ciclo cardíaco
  (S1, sístole, S2, diástole ou não anotado) em cada frame.

O entregável é o [`main.ipynb`](main.ipynb), e é lá que está quase todo o código. Segue a ordem em que pensámos o
problema:

1. Regras do problema: o que temos de prever, quanto custa cada erro e que regras saem daí (a métrica e as regras de
   decisão)
2. Dados: limpeza e divisão em teste e desenvolvimento
3. Do áudio às entradas das redes
4. Modelos
5. Treino e validação
6. Avaliação na cross-validation e escolha dos modelos
7. Avaliação no teste
8. Previsões nos dados ocultos
9. Consequências práticas e conclusões

Fora do notebook só está `src/training.py`, com a maquinaria de treino do Keras (o dataset de crops, a inferência por
janelas, o callback de early stopping e o ciclo de CV). A métrica e as regras de decisão são definidas no notebook e
passadas a esse código como argumento.

As duas redes foram avaliadas com cross-validation de 5 folds e, uma única vez, no conjunto de teste. As previsões
para os dados ocultos são geradas na secção 8 e ficam em `results/`.

## Instalação

```bash
conda activate ml2
pip install -r requirements.txt
```

Qualquer ambiente com Python 3.11 serve. O dataset não vem incluído. Por defeito, o código procura os dados públicos
do CirCor (v1.0.3) ao lado deste repositório:

```
../the-circor-digiscope-phonocardiogram-dataset-1.0.3/
    training_data.csv
    training_data/   (<patient>.txt, <patient>_<loc>.wav/.hea/.tsv)
```

Para usar outra pasta, basta definir a variável de ambiente `CIRCOR_DIR`.

Os dados ocultos são procurados em `../CirCor_test_students/` (com a pasta `test_data/` e o template
`PLX_GYY_test_results.csv`), ou na pasta indicada em `HIDDEN_DIR`. A secção 8 escreve as previsões em
`results/<GROUP_TAG>_test_results.csv`, e o `GROUP_TAG` (turma e grupo) está na célula de setup. Se a pasta não
existir, o notebook salta essa parte.

## Como correr

```bash
jupyter notebook main.ipynb
```

Depois é só correr as células por ordem. As verificações que antes estavam em testes à parte (a métrica num exemplo
feito à mão, as regras de decisão, os pares de IDs ligados, a divisão e os rótulos por local) são agora asserts no
próprio notebook, junto do código que verificam. O `splits/splits.csv` vem no repositório, e o notebook
volta a calcular a divisão e confirma que dá exatamente o mesmo. Se o ficheiro não existir, é o notebook que o cria.

O notebook só treina uma configuração se faltar algum dos seus ficheiros em `results/`: as previsões out-of-fold, as
curvas ou os modelos dos 5 folds. Os modelos dos folds não vêm com o código, porque são 20 ficheiros com cerca de 45 MB.
Por isso, na primeira execução o notebook treina as quatro configurações, o que demora uns 80 min no CPU de um
portátil, e volta a escrever os ficheiros de `results/`. Os outputs que estão no `main.ipynb` e o CSV dos dados ocultos
que entregámos são os da nossa execução. Depois da primeira vez os modelos ficam guardados e o notebook já não treina
nada. Para obrigar a treinar tudo de novo há duas variáveis de ambiente:

```bash
RETRAIN_CNN=1 RETRAIN_RNN=1 jupyter notebook main.ipynb
```

| Variável | O que treina | Tempo no CPU de um portátil |
|---|---|---|
| `RETRAIN_CNN=1` | CV de 5 folds das duas configurações da CNN (E1 e E2) | uns 35 min |
| `RETRAIN_RNN=1` | CV de 5 folds das duas configurações da RNN (λ = 0.5 e λ = 0) | uns 45 min |

O setup liga o determinismo das operações do TensorFlow, por isso voltar a treinar na mesma máquina dá exatamente os
mesmos resultados. Noutra máquina, ou com outras versões das bibliotecas, os números podem mudar um pouco. Sem treinar,
o notebook corre em poucos minutos. Os arrays pré-processados ficam em `cache/` e os modelos treinados em
`results/models/`, e as duas pastas são criadas automaticamente.

## Protocolo de avaliação

Agrupamos por criança e não só pelo Patient ID. Há 70 crianças que foram gravadas nas duas campanhas e que aparecem
com dois Patient ID, ligados pelo `Additional ID`. Os IDs ligados ficam com o mesmo `group_id` e vão sempre para o
mesmo subconjunto.

O conjunto de teste tem 20% dos pacientes (189) e está estratificado por sopro x campanha. Só foi usado uma vez, no
fim (secção 7), com as configurações já escolhidas. Para todas as decisões sobre os modelos (incluindo qual mandar
para os dados ocultos) usamos cross-validation de 5 folds nos restantes 753 pacientes (o conjunto de
desenvolvimento). As análises do áudio que levaram às escolhas de
pré-processamento também usam só o conjunto de desenvolvimento.

Fazemos uma previsão por paciente. Na matriz de confusão por paciente, as linhas são a classe prevista e as colunas a
verdadeira, como na Tabela 1 do enunciado.

## Resultados

Desenvolvimento, CV de 5 folds, previsões out-of-fold, por paciente:

| Modelo | Loss | Agregação / decisão | WA (média ± desvio padrão nos folds) |
|---|---|---|---|
| prever sempre Present (referência) | - | - | 0.499 |
| CNN 1D, E1 | CE com class weights | média / argmax | 0.783 ± 0.042 |
| CNN 1D, E2 | CE sem pesos | máximo para Present / regra de Bayes para o WA | 0.817 ± 0.027 |
| BiGRU multitarefa, λ = 0.5 | CE + 0.5 x CE da segmentação | máximo para Present / Bayes | 0.816 ± 0.033 |
| BiGRU sem saída auxiliar, λ = 0 | CE | máximo para Present / Bayes | 0.800 ± 0.020 |

São valores de validação: a época do early stopping é escolhida no mesmo fold, por isso são otimistas. Com estes
resultados escolhemos a E2 e a BiGRU com λ = 0.5, e a E2 para os dados ocultos.

Teste (189 pacientes, avaliado uma vez), com o ensemble dos 5 modelos dos folds de cada configuração:

| Modelo | WA | IC 95% (bootstrap) | WA de cada modelo de fold (média ± dp) | Recall P / U / A |
|---|---|---|---|---|
| prever sempre Present (referência) | 0.499 | - | - | 1 / 0 / 0 |
| CNN 1D, E2 | 0.812 | 0.737 a 0.877 | 0.799 ± 0.014 | 0.917 / 0.071 / 0.899 |
| BiGRU multitarefa, λ = 0.5 | 0.812 | 0.741 a 0.875 | 0.790 ± 0.043 | 0.944 / 0.000 / 0.885 |

As matrizes de confusão, as métricas adicionais (recall de cada classe) e a interpretação estão nas secções 6 (CV) e
7 (teste) do `main.ipynb`. O que isto quer dizer na prática, as conclusões e as limitações estão na secção 9.

## Estrutura do repositório

```
main.ipynb           o notebook entregável (executado, com outputs), com quase todo o código
src/training.py      maquinaria de treino: dataset de crops, inferência por janelas, early stopping, ciclo de CV
splits/splits.csv    a divisão fixa (o notebook confirma que é reproduzível)
results/             previsões out-of-fold, curvas, resumos da CV, figuras e o CSV dos dados ocultos
```
