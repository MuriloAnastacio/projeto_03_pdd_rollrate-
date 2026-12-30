# Modelagem de PDD com Roll Rate

## Objetivo
Desenvolver modelo simplificado de provisão de perdas utilizando metodologia de Roll Rate e cálculo de PD implícita por bucket de atraso.

## Componentes
- Simulação de carteira de crédito
- Construção de matriz de transição (Roll Rate)
- Estimativa de PD
- Aplicação de LGD
- Cálculo de PDD consolidado
- Coverage Ratio por bucket

## Conceitos Aplicados
- EAD
- PD
- LGD
- Roll Rate
- Provisão IFRS-like simplificada

## Como a provisão é calculada
PDD = PD × LGD × EAD, com LGD de 75%. A PD de cada faixa é a probabilidade de o contrato estar em 90+ no período seguinte, lida diretamente na matriz de transição.

| Faixa | PD | Cobertura (PD × LGD) |
|---|---|---|
| Adimplente | 1% | 0,75% |
| 1-30 | 3% | 2,25% |
| 31-60 | 10% | 7,50% |
| 61-90 | 25% | 18,75% |
| 90+ | 80% | 60,00% |

## Limitações
- Carteira, matriz de transição e LGD são simuladas.
- A PD cobre um único período de transição, não a vida inteira do contrato.

## Insight
Permite projetar perdas futuras e avaliar necessidade de provisão conforme perfil de deterioração da carteira.
