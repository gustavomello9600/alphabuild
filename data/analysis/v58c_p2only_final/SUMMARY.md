# Auditoria Oficial Consolidada — AlphaBuild `v5.8c P2-only` (`soup_C1_50`)

- **Kernel Kaggle:** `gustavomello9600/alphabuilder-v5-8c-p2-only-gen17` (versão `3`, concluído em `2027-01-02T10:07:55Z`, parede `200.66 min`).
- **Modelo final promovido para o TCC:** **`soup_C1_50`** (interpolação WiSE-FT 50/50 entre `v57_gen16_best` e `armC1_ep3p0`; deriva relativa de pesos `0,002357`; apenas **`4.035` parâmetros modificados = `0,082%`** da rede, preservando **invariância bit-exata na Fase 1**).
- **SHA-256 `v57_gen16_best.pt` (base preservada):** `6c94db726271dd965fd75be40400ff6096e86f575189a982aa0896b6766dcb24`
- **SHA-256 `soup_C1_50.pt` (campeão final):** `e734e224e5b203765646278853143cf940f70422dc46fddfee169aaecc1a6ca3`
- **SHA-256 `armC1_ep3p0` (`epoch_3.pt`, 2º lugar):** `da46eeacad68e2170ec2a8093f14c9aead5780dc65dbf196109df4ee9a47357b`
- **Protocolo de inferência:** `v4.5` puro congelado (`160` sims MCTS, `forbid_p1_remove = False`, `fast_amg`), treinamento 100% BESO-free.
- **Reavaliação `T1–T6` no modelo final:** kernel `gustavomello9600/alphabuilder-v5-8c-final-t1-t6` submetido (`QUEUED`); preenchimento reservado à **Fase 2**, mantendo 100% intacto o disparo único histórico sobre `v57_gen16_best`.

## 1. Síntese Estatística no Regime de Desenvolvimento (`S1–S6` e `G1–G4`)

| Suíte (`n`) | `soup_C1_50` | `BESO 3D Pareto` | `Δ` médio | IC 95% Bootstrap | V / E / D (`±0,005`) | Conect. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Canônica `S1–S6` (`6`) | `+0.6548` | `+0.6235` | **`+0.0314`** | `[+0.0108; +0.0556]` | `5 / 0 / 1` | `6/6` |
| OOD moderada `G1–G4` (`4`) | `+0.6605` | `+0.6128` | **`+0.0476`** | `[+0.0158; +0.0794]` | **`4 / 0 / 0`** | `4/4` |
| **Conjunto `ALL 10` (`10`)** | **`+0.6571`** | `+0.6192` | **`+0.0379`** | **`[+0.0195; +0.0575]`** | **`9 / 0 / 1`** | **`10/10`** |
| **Combo 50/50** | **`+0.657633`** | `+0.618143` | **`+0.039491`** | — | **`9 / 0 / 1`** | **`10/10`** |
| `armC1_ep3p0` (`ALL 10` / Combo) | `+0.6557` / `+0.656559` | `+0.618143` | `+0.038417` | `[+0.0165; +0.0574]` | `8 / 1 / 1` | `10/10` |

## 2. Desempenho Cenário a Cenário (`soup_C1_50` vs. `Gen 16 best` vs. `BESO 3D Pareto`)

| Cenário | `soup_C1_50` | `Gen 16` | `BESO 3D` | `Δ vs BESO` | `C_AB` / `C_BESO` | `V_AB` / `V_BESO` (%) | `hol_AB` (%) | MEF (P2 / BESO) | Ilhas / Soltos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1` | `+0.6118` | `+0.6157` | `+0.5676` | `+0.0441` | `401.2` / `289.6` | `9.08` / `12.83` | `52.9` | `41` / `79` | `1` / `0` |
| `S2` | `+0.6058` | `+0.5903` | `+0.5210` | `+0.0848` | `378.9` / `381.1` | `9.67` / `13.02` | `46.0` | `72` / `80` | `1` / `0` |
| `S3` | `+0.6979` | `+0.6937` | `+0.7046` | `-0.0067` | `182.5` / `162.9` | `10.42` / `10.85` | `44.7` | `44` / `93` | `1` / `0` |
| `S4` | `+0.5512` | `+0.5475` | `+0.5259` | `+0.0253` | `727.6` / `471.5` | `7.89` / `11.54` | `58.2` | `81` / `83` | `1` / `0` |
| `S5` | `+0.6325` | `+0.6339` | `+0.6056` | `+0.0269` | `386.9` / `364.8` | `8.47` / `9.91` | `53.4` | `65` / `90` | `1` / `0` |
| `S6` | `+0.8296` | `+0.8306` | `+0.8160` | `+0.0136` | `94.2` / `124.3` | `9.18` / `8.04` | `47.7` | `40` / `108` | `1` / `0` |
| `G1` | `+0.5914` | `+0.5968` | `+0.5176` | `+0.0738` | `373.9` / `203.0` | `10.33` / `16.99` | `45.6` | `41` / `63` | `1` / `0` |
| `G2` | `+0.8285` | `+0.7861` | `+0.8192` | `+0.0094` | `55.2` / `50.2` | `12.48` / `13.23` | `6.0` | `96` / `84` | `1` / `0` |
| `G3` | `+0.5380` | `+0.5380` | `+0.4529` | `+0.0851` | `756.2` / `601.8` | `8.18` / `12.97` | `58.1` | `56` / `80` | `1` / `0` |
| `G4` | `+0.6839` | `+0.6792` | `+0.6616` | `+0.0223` | `216.3` / `231.0` | `9.95` / `10.45` | `36.4` | `42` / `88` | `1` / `0` |
| **Média** | **`+0.6571`** | `+0.6512` | `+0.6192` | **`+0.0379`** | **`357.3`** / `288.0` | **`9.57`** / `11.98` | `44.9` | **`57.8`** / `84.8` | **`10/10` (`cc6=1`)** |

## 3. Ablação Controlada (`Arm C1` vs. `Arm C2`, 3 Épocas) e Triagem de 17 Candidatos em `G2_bridge_mbb`

- **Arm C1 (`p2_adapters_exact`, `4.035` params = `0,082%`, 12 tensores, P1 bit-exata):** `7/7` checkpoints conectados (`P1=27` idêntico em todos); `Ep 1..3`: `Train = 1,8966 -> 1,8608 -> 1,8456`, `CombVal = 1,4857 -> 1,4977 -> 1,4763`; `armC1_ep3p0 = +0,8219 > 0,8192` e WiSE-FT **`soup_C1_50 = +0,8285`** (`Δ = +0,0094` sobre BESO, `+0,0424` sobre Gen 16).
- **Arm C2 (`p2_adapters_and_value`, `12.613` params = `0,257%`, 18 tensores, cauda de valor descongelada):** apenas `ep0.5` (`+0,7987`) e `ep1.0` (`+0,8176`) conectaram; todos os `5` checkpoints tardios (`ep1.5..ep3.0`, `swa`) colapsaram em `-1,000 PHASE1_STAGNATION` (`V = 6,21%`), confirmando causalmente que descongelar até a cauda escalar de valor perturba a Fase 1.
- **Total triado:** `17` candidatos (`12/17` conectados: `7/7` `Arm C1`, `2/7` `Arm C2`, `3/3` *soups* WiSE-FT; `2/17` superaram o BESO 3D Pareto em `G2`).

## 4. Manifesto Criptográfico (`SHA-256`) dos Artefatos Ingeridos

| Arquivo em `data/analysis/v58c_p2only_final/` | Bytes | `SHA-256` |
| :--- | ---: | :--- |
| `compare_beso_v58c_armC1_ep3p0.json` | `6,057` | `db9205ad9e742ffb92c7d3cb536c8cd56546e066c797a6f003d6e549f4c6e7e5` |
| `compare_beso_v58c_soup_C1_50.json` | `6,028` | `5afbe9297d3394b3a45b5aa35614be478831831915e33f97f07ec8830e2d41c2` |
| `eval_v58c_armC1_ep3p0_canonical.json` | `22,980` | `1d0157a44dc6084dbe0a5caa9942803368b848412d3d91efe4e8a4a730b734f0` |
| `eval_v58c_armC1_ep3p0_ood.json` | `15,549` | `3c1f40e408d7a66c72adbab83da7800a4114049856b9d550ff96d4b9c7b58910` |
| `eval_v58c_soup_C1_50_canonical.json` | `22,856` | `aecf7089157ab9e874000b5ed75b081c750de64d0541ade4b39ea54868973203` |
| `eval_v58c_soup_C1_50_ood.json` | `15,500` | `133be8564aac362baeaa46f384463df60447fc3ec4896504db9590562ac103bb` |
| `g2_screening_v58c.json` | `7,178` | `39b892ffb56fc76d21901f51d69acbf2e231f24707c3b750f2203c5c234c9234` |
| `v58c_p2only_final_verdict.json` | `10,625` | `09da9f8ccf78d241bf5bd06efa50dbb6a176600cd9f6566df838e3490e7b33b5` |
| `v58c_training_log_summary.json` | `15,398` | `83a169acf7b7219705f12c5aaf4519cd707b0da6ca4b2830877156e01ee5c1e5` |
