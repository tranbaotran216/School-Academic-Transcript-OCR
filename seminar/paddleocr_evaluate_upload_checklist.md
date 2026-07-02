# Checklist upload cho `paddleocr_evaluate.ipynb`

Notebook evaluate hien ho tro 2 layout:

```text
det_rec_v1/
|-- data_paddleocr/
|-- det_output/
|-- rec_output/
`-- patched_configs/

kaggle_output/
|-- detection/det_output/
`-- recognition/
```

## Cach dung nhanh voi workspace hien tai

Mac dinh notebook se tu ket hop:

- GT test/data: `out/paddleocr3_hocba_runs/det_rec_v1/data_paddleocr`
- Detection checkpoint/config: `kaggle_output/detection/det_output`
- Recognition checkpoint/config: `kaggle_output/recognition`

Neu chay tren Kaggle, upload folder/zip co cac phan tu tuong ung hoac set manual path trong cell Config.

## Bat buoc de evaluate

```text
data_paddleocr/
|-- det/
|   |-- images/
|   `-- test.txt
`-- rec/
    |-- images/
    |-- test.txt
    `-- ppocr_hocba_vn_dict.txt
```

Checkpoint/config:

```text
detection/det_output/
|-- config.yml
|-- latest.pdparams              # hoac iter_epoch_*.pdparams / best_accuracy.pdparams
`-- inference/                   # optional, co thi bo qua export DET

recognition/
|-- config.yml
|-- best_acc/best_accuracy.pdparams
|-- latest_ckpt/latest.pdparams  # optional fallback
`-- inference/                   # optional, co thi bo qua export REC
```

## Manual override trong notebook

Dung prefix checkpoint khong kem `.pdparams` hoac duong dan file `.pdparams` deu duoc:

```python
MANUAL_DATA_PADDLEOCR_ROOT = Path("/path/to/data_paddleocr")
MANUAL_DET_OUTPUT_DIR = Path("/path/to/detection/det_output")
MANUAL_REC_OUTPUT_DIR = Path("/path/to/recognition")
MANUAL_DET_CKPT_PREFIX = Path("/path/to/det/latest")
MANUAL_REC_CKPT_PREFIX = Path("/path/to/rec/best_accuracy")
MANUAL_DET_CFG = Path("/path/to/det/config.yml")
MANUAL_REC_CFG = Path("/path/to/rec/config.yml")
MANUAL_DET_INFER_DIR = Path("/path/to/det/inference")
MANUAL_REC_INFER_DIR = Path("/path/to/rec/inference")
```

## Output sau khi chay

Notebook se ghi vao `paddleocr_evaluate_outputs/`:

- `det_tools_eval_metrics.json`
- `det_test_custom_summary.json`
- `det_test_custom_predictions.csv`
- `det_bad_visualizations/`
- `rec_test_summary.json`
- `rec_test_predictions.csv`
- `rec_test_worst300.csv`
- `rec_bad_visualizations/`
- `det_flops_profile.json`
- `rec_flops_profile.json`
- `final_evaluate_summary.json`
- `paddleocr_evaluate_outputs.zip`

`*.pdopt` khong can cho evaluate/inference, chi can khi resume training.
