# Classes raras em ataques de canal lateral com redes neurais: do simulador ao chip real (v1 a v5)

Estudo de canal lateral com aprendizado profundo, em cinco versões. Da v1 à v4, os dados são **simulados** e imitam uma multiplicação do ML-KEM (FIPS 203). Na v5, o método foi levado para **medições reais** de um chip com AES protegido por máscara (ASCAD).

**Resultado principal:** no simulador, uma rede podia aprender algo útil e mesmo assim errar quase todas as chaves, porque superestimava uma classe muito rara. Corrigir ou descartar essa classe depois do treino recuperou a maior parte desses ataques. Nos dados reais da v5, o problema não apareceu, e por isso a correção não pôde ser confirmada ali.

O alvo é sempre **um pedaço da chave**: um coeficiente com 5 valores possíveis (v1 a v4) ou um byte com 256 valores possíveis (v5). A chave inteira não foi testada.

## Perguntas e respostas

| Pergunta | Resposta | Evidência |
| --- | --- | --- |
| Uma rede consegue aprender com a máscara de 1ª ordem ativa? | Sim, nos dois tipos de dados | 100% de acerto em parte dos treinos simulados e em 2 das 3 redes no chip real |
| Superestimar a classe rara derruba o ataque? | Sim, no simulador | Os 10 treinos com exagero de 1,64 vez ou mais ficaram em 20% de acerto, o mesmo que chutar |
| Dá para consertar sem treinar de novo? | Em geral, sim, no simulador | De 20% para 76% a 100%, conforme a rede e o método. Na troca de aparelho, só com normalização por medição |
| O mesmo problema aparece no chip real? | Não apareceu na v5 | O exagero ficou entre 0,97 e 1,17 vez nas três redes |

## As cinco versões

| Versão | Dados | O que testou | Notebook |
| --- | --- | --- | --- |
| v1 | Simulados | Três redes contra máscara de 1ª ordem | `mlkem_dl_sca_colab.ipynb` |
| v2 | Simulados | Quatro formas de tratar a classe rara, com as mesmas redes | `mlkem_dl_sca_v2_calibration.ipynb` |
| v3 | Simulados | Máscara com desalinhamento no tempo e rede com atenção | `mlkem_dl_sca_v3.ipynb` |
| v4 | Simulados | Três sementes e troca de aparelho | `mlkem_dl_sca_v4_multiseed_crossdevice.ipynb` |
| v5 | **Reais** (ASCAD) | As mesmas ideias em um chip com AES e máscara | `mlkem_dl_sca_v5_real_ascad.ipynb` |

## Método

### Alvo

- **v1 a v4:** `y = (a · s) mod 3329`, em que `a` é público e muda a cada medição, e `s` é o segredo, com valores em {−2, −1, 0, 1, 2}.
- **v5:** saída da S-box do AES para o byte 2 da chave, com 256 hipóteses.

As redes preveem o **peso de Hamming** (quantos bits valem 1) desse valor. A classe rara é o peso 0. Na simulação ela tem probabilidade de 1/3329, o que dá cerca de 14 exemplos em 45 mil. No ASCAD, os pesos 0 e 8 têm probabilidade de 1/256 cada, com 228 e 223 exemplos em 60 mil.

### Simulador (v1 a v4)

Cada medição tem 200 pontos: pulsos gaussianos proporcionais ao peso de Hamming, mais ruído gaussiano. Com a máscara booleana, `y` é dividido em `y XOR m` e `m`, que aparecem em instantes diferentes (pontos 55 e 145).

| | v1 e v2 | v3 | v4, sementes | v4, troca de aparelho |
| --- | --- | --- | --- | --- |
| Máscara | Sim | Sim | Sim | **Não** |
| Desalinhamento | 0 | ±6 pontos | ±6 pontos | ±4 pontos |
| Ruído (desvio-padrão) | 0,55 | 0,45 | 0,45 | 1,3 |
| Medições de treino | 45 mil | 55 mil | 45 mil | 18 mil |
| Ataques por treino | 50 | 50 | 50 | 60 |
| Medições por ataque | 600 | 700 | 700 | 80 |

O teste estatístico TVLA de 1ª ordem ficou abaixo do limite de 4,5 na v2 (2,34) e na v3 (2,65). O de 2ª ordem passou do limite nas duas (6,84 e 4,92). Ou seja, o vazamento simulado só aparece quando as duas partes são combinadas.

### Redes

| Rede | Arquitetura |
| --- | --- |
| MLP | Camadas densas de 256, 256 e 128 |
| CNN | 3 convoluções 1D (32, 64 e 64 filtros) e uma camada densa de 256 |
| DilatedGated (v1 e v2) | Convolução inicial e 3 convoluções dilatadas (2, 8 e 24) com atalho residual |
| DilatedAttn (v3 a v5) | Convolução inicial, 2 convoluções dilatadas (2 e 8) e atenção com 4 cabeças |

### Quatro formas de tratar a classe rara

O ataque soma, medição a medição, `log p(classe | medição) − log P(classe)` para cada hipótese. O que muda é o segundo termo:

| Nome no código | O que faz |
| --- | --- |
| `data_prior` | Divide pela frequência real de cada classe |
| `model_marginal_prior` | Divide pela frequência média que a própria rede prevê |
| `temp_scaled_marginal` | Igual ao anterior, com ajuste de temperatura |
| `exclude_hw0` (na v5, `exclude_hw_tails`) | Ignora a classe rara na soma |

### Medidas

- **Acerto (SR):** fração dos ataques em que a resposta certa termina em 1º lugar. Na simulação, chutar dá 20%.
- **GE:** posição média da resposta certa. O ideal é 1.
- **NTGE:** número de medições a partir do qual a GE fica em até 1,05 e não sobe mais. Quanto menor, melhor.
- **Exagero da classe rara (`hw0_bias_ratio`):** frequência que a rede dá ao peso 0, dividida pela frequência real. O ideal é 1.

## Resultados no simulador (v1 a v4)

### v1: aprender não bastou

As três redes tinham informação positiva (PI acima de 0), mas só a CNN acertou.

| Rede | PI (bits) | Acerto | NTGE |
| --- | --- | --- | --- |
| MLP | +0,0219 | 20% | não firmou em 600 |
| CNN | +0,0335 | 100% | 191 |
| DilatedGated | +0,0291 | 20% | não firmou em 600 |

As duas que falharam só acertavam quando a resposta era `s = 0`.

### v2 e v3: o exagero da classe rara acompanha a falha

| Versão e rede | Exagero | `data_prior` | `model_marginal_prior` | `temp_scaled_marginal` | `exclude_hw0` |
| --- | --- | --- | --- | --- | --- |
| v2, MLP | 8,17 | 20% | 78% | 78% | 82% |
| v2, CNN | 1,19 | 100% | 98% | 98% | 96% |
| v2, DilatedGated | 5,14 | 20% | 76% | 76% | 94% |
| v3, MLP | 1,25 | 100% | 100% | 100% | 100% |
| v3, CNN | 2,26 | 20% | 100% | 100% | 100% |
| v3, DilatedAttn | 1,12 | 100% | 100% | 100% | 100% |

- A CNN acertou na v2 e falhou na v3. Isso indica que a falha não vem só do tipo de rede.
- Descartar a classe tem custo quando a rede já está calibrada. Na v3, a DilatedAttn passou de 210 para 276 medições.
- Na v2, `model_marginal_prior` inverteu o erro da MLP e da DilatedGated: elas passaram a errar todos os casos de `s = 0`.

### v4: três sementes

Média e desvio-padrão do acerto, com as sementes 42, 123 e 2026:

| Rede | Exagero | `data_prior` | `temp_scaled_marginal` | `exclude_hw0` |
| --- | --- | --- | --- | --- |
| MLP | 0,94 ± 0,23 | 93,3 ± 9,4% | 100,0 ± 0,0% | 100,0 ± 0,0% |
| CNN | 2,03 ± 0,36 | 20,0 ± 0,0% | 97,3 ± 3,8% | 100,0 ± 0,0% |
| DilatedAttn | 2,41 ± 0,99 | 33,3 ± 18,9% | 94,0 ± 2,8% | 99,3 ± 0,9% |

### O padrão em 18 treinos

Acerto com `data_prior` em cada faixa de exagero, juntando v2, v3, as três sementes da v4 e a troca de aparelho com normalização por medição:

| Exagero | Treinos | Acerto |
| --- | --- | --- |
| 0,65 | 1 | 80% (erra só `s = 0`) |
| 0,95 a 1,25 | 6 | 100% |
| 1,40 | 1 | 60% |
| 1,64 a 8,17 | 10 | 20% (acerta só `s = 0`) |

As faixas foram traçadas **depois** de ver os resultados. Elas descrevem esses 18 treinos, mas não são um limite testado em dados novos. Os 3 treinos da troca de aparelho com normalização global ficaram fora da contagem. Todos deram 20%, um deles com exagero de 1,40.

### v4: troca de aparelho simulada

O aparelho atacado tinha outro ganho (1,35 vez), outro deslocamento (+1,2) e mais ruído (1,4 vez). Este teste **não usa máscara** e tem 1 semente.

| Normalização | Rede | `data_prior` | `temp_scaled_marginal` | `exclude_hw0` |
| --- | --- | --- | --- | --- |
| Global (do aparelho de treino) | MLP | 20% | 20% | 20% |
| Global | CNN | 20% | 23,3% | 20% |
| Global | DilatedAttn | 20% | 20% | 20% |
| Por medição | MLP | 100% | 100% | 100% |
| Por medição | CNN | 20% | 100% | 100% |
| Por medição | DilatedAttn | 20% | 100% | 100% |

A normalização por medição bastou para a MLP. A CNN e a DilatedAttn precisaram dela e também do tratamento da classe rara. Com os dois, o NTGE ficou entre 11 e 16.

## Resultados no chip real (v5)

Foram 60 mil medições de treino, 10 mil de validação e 50 ataques de 2.000 medições, com 1 semente.

| Rede | PI (bits) | Exagero (peso 0 / peso 8) | Forma de tratar | Acerto | NTGE |
| --- | --- | --- | --- | --- | --- |
| MLP | −0,0017 | 1,01 / 0,98 | `data_prior` | 100% | 1.156 |
| | | | `model_marginal_prior` | 100% | 1.106 |
| | | | `temp_scaled_marginal` | 100% | 1.106 |
| | | | `exclude_hw_tails` | 100% | 1.294 |
| CNN | −0,0101 | 1,02 / 0,97 | `data_prior` | 90% | não firmou em 2.000 |
| | | | `model_marginal_prior` | 94% | não firmou em 2.000 |
| | | | `temp_scaled_marginal` | 94% | não firmou em 2.000 |
| | | | `exclude_hw_tails` | 96% | não firmou em 2.000 |
| DilatedAttn | +0,0011 | 1,00 / 1,17 | `data_prior` | 100% | 1.824 |
| | | | `model_marginal_prior` | 100% | 1.617 |
| | | | `temp_scaled_marginal` | 100% | 1.617 |
| | | | `exclude_hw_tails` | 100% | 1.447 |

- **O ataque funcionou em dados reais.** Duas das três redes acertaram o byte em todos os 50 ataques.
- **O colapso da simulação não apareceu.** As três redes ficaram perto do valor ideal de exagero, então a v5 não testou o conserto na situação em que ele seria necessário.
- **Descartar as classes raras não teve efeito claro.** Piorou o NTGE da MLP, melhorou o da DilatedAttn e, na CNN, mudou o resultado de 1 ataque em 50 em relação a `model_marginal_prior`.
- **A PI voltou a enganar, agora no sentido contrário.** Na MLP ela ficou um pouco abaixo de zero, e o ataque acertou 100%.

## Por que o efeito pode ser do simulador

Esta explicação vem da leitura do código e não foi testada isoladamente. Na simulação, uma das 5 hipóteses é `s = 0`. Nela, `a · 0 = 0` em toda medição, então a pontuação dessa hipótese usa **sempre** a classe rara. Um pequeno exagero nessa classe se acumula centenas de vezes a favor de uma única resposta.

No AES da v5 isso não acontece: para qualquer hipótese de chave, a classe muda com o texto de entrada, e a rara aparece em cerca de 1 a cada 256 medições. Além disso, a rede viu bem mais exemplos raros no treino (228, contra cerca de 14).

No ML-KEM real, o segredo pequeno passa por uma transformação (NTT) antes da multiplicação, e o valor 0 deixa de ser uma hipótese tão especial.

## Limites

- **v1 a v4 são simuladas.** O vazamento segue exatamente o modelo que as redes foram feitas para ler. Um chip real é mais complicado.
- **Segredo pequeno.** Com 5 hipóteses, o problema da simulação é muito mais fácil do que o real.
- **v5 é AES, não ML-KEM.** O conjunto real de ML-KEM planejado (SOLO) estava com os arquivos restritos.
- **v5 tem 1 semente, 1 byte e 1 chave.** Os 50 ataques sorteiam medições do mesmo grupo de 20 mil, então não são independentes entre si.
- **Ataque com treino prévio.** O treino usa medições com valores internos conhecidos, o que exige acesso de laboratório a um aparelho equivalente.
- **Origem dos números.** Os da v1 à v4 vêm do rascunho técnico escrito na época das rodadas, e os da v5, do log de execução. Os notebooks estão sem as saídas salvas.

## Continuação (v6 a v9)

As versões seguintes repetiram o ASCAD com 5 sementes e foram para medições reais de ML-KEM. Em 60 comparações, descartar as classes raras venceu 12, manter venceu 27 e houve 21 empates. A vantagem vista no simulador não se confirmou nos dados reais.

## Como rodar

Abra um notebook no Google Colab ou no Kaggle, ligue a GPU T4 e execute todas as células. A v5 baixa o ASCAD sozinha (cerca de 418 MB). Os resultados podem variar um pouco de uma execução para outra.

## Referências

1. NIST. [FIPS 203: Module-Lattice-Based Key-Encapsulation Mechanism Standard](https://csrc.nist.gov/pubs/fips/203/final).
2. ANSSI. [ASCAD, repositório oficial](https://github.com/ANSSI-FR/ASCAD).
3. ANSSI. [ASCAD ATMega 8515 variable key](https://www.data.gouv.fr/datasets/ascad-atmega-8515-variable-key), o conjunto usado na v5.
