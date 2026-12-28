# Checklist de Staging — Google Drive para Colab (AlphaBuild v5.6 Gen 14–15)

Suba os arquivos abaixo de `data/kaggle_stage/stage6_v56_gen13_partial/` para `MyDrive/alphabuild_colab/` **antes** de iniciar a sessão do Colab:

| Arquivo local | Destino no Google Drive | Tamanho | Obrigatório? | Observação |
| :--- | :--- | :---: | :---: | :--- |
| `v56_gen13_best.pt` | `MyDrive/alphabuild_colab/checkpoints/` | **18,82 MB** | **Sim** | Época 1 (`comb=0,6349`, `val_mae=0,0304`) |
| `v56_gen13_last.pt` | `MyDrive/alphabuild_colab/checkpoints/` | **18,82 MB** | **Sim** | Época 6 (referência/comparação) |
| `selfplay_v56_gen13.db` | `MyDrive/alphabuild_colab/replay/` | **666,99 MB** | **Sim** | 36 jogos / 2.737 passos (`integrity=ok`) |
| `stage6_v56_work/gen14_shards/` | `MyDrive/alphabuild_colab/replay/gen14_shards_v56_partial/` | **136,35 MB** | Opcional | Backup histórico (não misturar `bridge_mbb` `-1,0`) |

**Total mínimo obrigatório:** **`~704,63 MB`**.

### Passo a passo rápido
1. Crie `MyDrive/alphabuild_colab/{checkpoints,replay,outputs,logs}`.
2. Faça upload dos 3 arquivos obrigatórios acima.
3. Abra `notebooks/alphabuilder_v56_colab_gen14_gen15.ipynb` no Google Colab (runtime GPU **L4** ou **T4**).
4. Execute as células em ordem; todo o processamento roda em `/content/work/` (NVMe local) e sincroniza para `MyDrive/alphabuild_colab/outputs/` ao final de cada etapa.
