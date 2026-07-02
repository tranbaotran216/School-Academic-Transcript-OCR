# Fine-tune OCR hai stage cho hoc ba

Pipeline moi nam trong `ocr_finetune_pipeline.py` va dung dataset:

```text
full_datasets/
|-- dataset_metadata.json
|-- images/{hoctap,nhanxet,thongtin}/
`-- label/*.json
```

Schema annotation da inspect:

```json
{
  "input_path": "datasets/images/...",
  "boxes": [
    {
      "label": "noi dung chu",
      "coordinate": [x1, y1, x2, y2]
    }
  ]
}
```

`full_datasets/annotations/*.txt` la label recognition dang cu; script moi lay bbox/text tu `full_datasets/label/*.json` va dung metadata de lay split/category/grade.

## 1. Chuan bi du lieu

```powershell
python ocr_finetune_pipeline.py prepare `
  --dataset-root full_datasets `
  --output-dir outputs `
  --seed 42
```

Lenh nay tao:

- `outputs/prepared/paddle_det/{train,valid,test}.txt`
- `outputs/prepared/paddle_det/images/...`
- `outputs/prepared/vietocr_rec/images/...` crop tu GT bbox
- `outputs/prepared/vietocr_rec/annotations/{train,valid,test,train_balanced}.txt`
- `outputs/prepared/prepare_warnings.json`

Neu so bbox khong khop so label thi sample bi log warning va bo qua.

Oversampling recognition:

- `long-handwriting`: 4x
- `identity_text`: 3x
- `medium_text`: 2x
- nhom khac: 1x

Khi metadata khong co group, script tu suy ra theo `category`, ten file va do dai text.

## 2. Detection trong full pipeline: PP-OCRv5 official pretrained

Theo pipeline de xuat, detection dung `PP-OCRv5_server_det` official pretrained. Stage detection khong fine-tune, khong train detection head trong workflow chinh.

Full pipeline se goi PaddleOCR detector official de lay bbox, roi dua crop bbox vao recognizer:

- `--full-recognizer vietocr`: dung VietOCR da fine-tune.
- `--full-recognizer paddle_rec`: dung PaddleOCR `PP-OCRv5_server_rec` da fine-tune.

Voi nhanh VietOCR, neu detector khong detect duoc bbox hop le, pipeline dua ca anh vao VietOCR de fallback, giong `gradio_app.py`.

Lenh train/export detector ben duoi chi de lai cho thuc nghiem cu, khong dung trong workflow chinh.

```powershell
python ocr_finetune_pipeline.py train-det `
  --dataset-root full_datasets `
  --output-dir outputs `
  --paddleocr-root PaddleOCR `
  --model-version PP-OCRv5_server_det `
  --device gpu:0 `
  --epochs 50 `
  --batch-size 4 `
  --learning-rate 1e-4
```

Doi sang PP-OCRv4:

```powershell
python ocr_finetune_pipeline.py train-det --model-version PP-OCRv4_server_det
```

Checkpoint duoc luu vao:

```text
outputs/paddle_det/checkpoints/
```

Resume detection training sau khi crash/het VRAM:

```powershell
python ocr_finetune_pipeline.py train-det `
  --dataset-root full_datasets `
  --output-dir outputs `
  --paddleocr-root PaddleOCR `
  --model-version PP-OCRv5_server_det `
  --device gpu:0 `
  --epochs 50 `
  --batch-size 2 `
  --learning-rate 1e-4 `
  --det-resume-checkpoint outputs/paddle_det/checkpoints/latest
```

`--det-resume-checkpoint` nhan duoc ca checkpoint prefix va file `.pdparams`, vi du:

```text
outputs/paddle_det/checkpoints/latest
outputs/paddle_det/checkpoints/latest.pdparams
outputs/paddle_det/checkpoints/best_accuracy
outputs/paddle_det/checkpoints/best_accuracy.pdparams
```

Khi resume PaddleOCR detection, script set `Global.checkpoints` va tat `Global.pretrained_model` de tiep tuc dung optimizer/model state trong checkpoint.

## 3. Export PaddleOCR Detection inference model

```powershell
python ocr_finetune_pipeline.py export-det `
  --output-dir outputs `
  --paddleocr-root PaddleOCR `
  --model-version PP-OCRv5_server_det `
  --device gpu:0
```

Output:

```text
outputs/paddle_det/inference/
```

## 4. Eval Detection

```powershell
python ocr_finetune_pipeline.py eval-det `
  --dataset-root full_datasets `
  --output-dir outputs `
  --model-version PP-OCRv5_server_det `
  --device gpu:0 `
  --iou-threshold 0.5
```

Ghi:

- `outputs/paddle_det/eval_metrics.json`
- `outputs/paddle_det/predictions_test.json`

Metric gom precision, recall, hmean/F1 va FPS.

## 5. Train VietOCR Recognition bang GT bbox

Recognition train tren crop tu ground-truth bbox, khong dung bbox predict tu PaddleOCR.

```powershell
python ocr_finetune_pipeline.py train-rec `
  --dataset-root full_datasets `
  --output-dir outputs `
  --vietocr-config vietocr/best_model/vietocr_hocba_config_v4.yml `
  --device cuda `
  --vietocr-iters 12000 `
  --batch-size 16 `
  --learning-rate 2e-4
```

Tren Windows, VietOCR se mac dinh `dataloader.num_workers=0` de tranh loi:

```text
TypeError: cannot pickle 'Environment' object
```

Ly do la PyTorch multiprocessing tren Windows dung `spawn`, trong khi LMDB `Environment` cua VietOCR khong pickle duoc. Neu chay Linux/Kaggle va muon worker rieng cho VietOCR:

```powershell
python ocr_finetune_pipeline.py train-rec `
  --dataset-root full_datasets `
  --output-dir outputs `
  --device cuda `
  --vietocr-num-workers 2
```

Script se chay VietOCR trong thu muc `outputs/vietocr_rec/`, nen LMDB cache nhu `train_hocba_gt_bbox/` va `valid_hocba_gt_bbox/` se nam trong stage output nay.

Output tuong thich `gradio_app.py`:

```text
outputs/vietocr_rec/best_model/
|-- vietocr_hocba_config.yml
`-- weights.pth
```

Resume VietOCR training:

```powershell
python ocr_finetune_pipeline.py train-rec `
  --dataset-root full_datasets `
  --output-dir outputs `
  --vietocr-config vietocr/best_model/vietocr_hocba_config_v4.yml `
  --device cuda `
  --vietocr-iters 3000 `
  --batch-size 16 `
  --learning-rate 2e-4 `
  --vietocr-resume-checkpoint outputs/vietocr_rec/checkpoints/checkpoint.pth
```

Voi VietOCR, `--vietocr-iters` la so iteration train them sau checkpoint da load. Script goi `trainer.load_checkpoint(...)` truoc `trainer.train()`.

## 6. Eval VietOCR bang GT bbox

```powershell
python ocr_finetune_pipeline.py eval-rec `
  --dataset-root full_datasets `
  --output-dir outputs `
  --device cuda
```

Ghi:

- `outputs/vietocr_rec/eval_gt_bbox_metrics.json`
- `outputs/vietocr_rec/predictions_gt_bbox.json`
- `outputs/vietocr_rec/predictions_gt_bbox.csv`

Metric gom CER, WER va exact match accuracy.

## 7. Train PaddleOCR PP-OCRv5 Recognition bang GT bbox

Stage nay chi tune task recognition cua PaddleOCR `PP-OCRv5_server_rec`. Detection head khong duoc train trong stage nay. Du lieu recognition van la crop tu GT bbox trong `outputs/prepared/vietocr_rec/images/...`.

```powershell
python ocr_finetune_pipeline.py train-paddle-rec `
  --dataset-root full_datasets `
  --output-dir outputs `
  --paddleocr-root PaddleOCR `
  --rec-model-version PP-OCRv5_server_rec `
  --device gpu:0 `
  --epochs 50 `
  --batch-size 16 `
  --learning-rate 2e-4
```

Script mac dinh dung pretrained training model official:

```text
https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv5_server_rec_pretrained.pdparams
```

Co the override bang path/URL khac:

```powershell
python ocr_finetune_pipeline.py train-paddle-rec `
  --output-dir outputs `
  --paddleocr-root PaddleOCR `
  --paddle-rec-pretrained-model path/to/PP-OCRv5_server_rec_pretrained.pdparams
```

Export inference model recognition:

```powershell
python ocr_finetune_pipeline.py export-paddle-rec `
  --output-dir outputs `
  --paddleocr-root PaddleOCR `
  --rec-model-version PP-OCRv5_server_rec `
  --device gpu:0
```

Eval PaddleOCR recognition rieng bang GT bbox:

```powershell
python ocr_finetune_pipeline.py eval-paddle-rec `
  --dataset-root full_datasets `
  --output-dir outputs `
  --rec-model-version PP-OCRv5_server_rec `
  --device gpu:0
```

Ghi:

- `outputs/paddle_rec/eval_gt_bbox_metrics.json`
- `outputs/paddle_rec/predictions_gt_bbox.json`
- `outputs/paddle_rec/predictions_gt_bbox.csv`
- `outputs/paddle_rec/error_cases/`

Metric gom CER, WER va exact match accuracy, tuong tu VietOCR.

## 8. Eval full pipeline

Full pipeline chay giong `gradio_app.py`:

```text
image -> PaddleOCR detector -> crop predicted bbox -> VietOCR -> output text
```

Mac dinh `eval-full` chi danh gia tren split `test`. Split `train` dung de train recognizer, split `valid` dung de validation trong luc train, va split `test` dung cho tat ca lenh eval.

Detection trong full pipeline luon dung `PP-OCRv5_server_det` official pretrained:

```powershell
python ocr_finetune_pipeline.py eval-full `
  --dataset-root full_datasets `
  --output-dir outputs `
  --full-recognizer vietocr `
  --device gpu:0 `
  --iou-threshold 0.5
```

Neu can debug tren split khac, co the truyen `--eval-splits`, nhung khong nen dung ket qua do lam test metric chinh thuc:

```powershell
python ocr_finetune_pipeline.py eval-full `
  --dataset-root full_datasets `
  --output-dir outputs `
  --eval-splits test `
  --full-recognizer vietocr `
  --device gpu:0 `
  --iou-threshold 0.5
```

Eval full pipeline voi detection official PP-OCRv5 va recognition PaddleOCR PP-OCRv5 da fine-tune:

```powershell
python ocr_finetune_pipeline.py eval-full `
  --dataset-root full_datasets `
  --output-dir outputs `
  --full-recognizer paddle_rec `
  --rec-model-version PP-OCRv5_server_rec `
  --device gpu:0 `
  --iou-threshold 0.5
```

Output mac dinh cho test:

```text
outputs/full_pipeline/
├── test/
│   ├── eval_metrics.json
│   ├── predictions_test.json
│   ├── predictions_test.csv
│   └── error_cases/
├── eval_metrics_all_splits.json
└── predictions_all_splits.json
```

De giu tuong thich voi workflow cu, ket qua test cung duoc copy ra:

```text
outputs/full_pipeline/
├── eval_metrics.json
├── predictions_test.json
├── predictions_test.csv
└── error_cases/
```

`eval_metrics_all_splits.json` luu `metadata_split_counts` va `metadata_category_grade_split_counts` de doi chieu so luong train/valid/test trong dataset. Voi `full_datasets` hien tai, script doc theo metadata thuc te trong file; neu metadata lech bang thong ke ben ngoai, metrics se cho thay do lech nay.

`error_cases/` ve GT bbox mau xanh va predicted bbox mau do cho anh co FP/FN hoac text error.

Sau moi lan eval tren test set, script luu worst cases:

- Detection: `outputs/paddle_det/error_cases/`
- VietOCR GT bbox: `outputs/vietocr_rec/error_cases/`
- PaddleOCR recognition GT bbox: `outputs/paddle_rec/error_cases/`
- Full pipeline: `outputs/full_pipeline/error_cases/`

Recognition worst-case image co crop va text `GT/PRED` de debug sai ky tu/tu. Full/detection worst-case image ve GT bbox mau xanh va predicted bbox mau do.

## 9. Profile params, MACs va FLOPs

Tat ca lenh eval se chen them field `model_profile` vao file metrics JSON. Script cung co command rieng de tinh profile ma khong can chay eval:

```powershell
python ocr_finetune_pipeline.py profile-models `
  --output-dir outputs `
  --dataset-root full_datasets `
  --paddleocr-root PaddleOCR `
  --vietocr-config outputs/vietocr_rec/best_model/vietocr_hocba_config.yml `
  --device cpu
```

Output:

- `outputs/model_profiles.json`
- `outputs/paddle_det/model_profile.json`
- `outputs/vietocr_rec/model_profile.json`
- `outputs/paddle_rec/model_profile.json`
- `outputs/full_pipeline/model_profile.json` khi chay `eval-full`

Mac dinh input shape dung de profile:

- Detector PP-OCRv5: `--det-profile-input-shape 1 3 640 640`
- PaddleOCR PP-OCRv5_rec: `--paddle-rec-profile-input-shape 1 3 48 320`
- VietOCR: `--vietocr-profile-input-shape 1 3 64 1024`
- VietOCR target length: `--vietocr-profile-seq-len 64`

Quy uoc trong tat ca JSON:

```text
1 MAC = 2 FLOPs
```

Moi profile ghi:

- `parameter_count`, `parameters_million`
- `forward_macs`, `forward_gmacs`
- `forward_flops_1mac_eq_2flops`, `forward_gflops_1mac_eq_2flops`

Voi full pipeline, file profile ghi `pipeline_one_crop`:

```text
pipeline_one_crop = detector_forward + 1 * recognizer_forward
```

Chi phi that cho mot anh phu thuoc so bbox detector tra ve:

```text
full_image_macs  = detector_macs + num_detected_boxes * recognizer_macs
full_image_flops = 2 * full_image_macs
```

Voi nhanh VietOCR, FLOPs recognition la uoc luong bang PyTorch forward hook cho mot lan teacher-forcing forward, khong tinh day du vong decode autoregressive/beam search. Voi PaddleOCR, script dung `paddle.flops`; gia tri raw duoc report la MACs roi nhan 2 theo quy uoc tren.

## 10. Chay tat ca

```powershell
python ocr_finetune_pipeline.py all `
  --dataset-root full_datasets `
  --output-dir outputs `
  --paddleocr-root PaddleOCR `
  --full-recognizer vietocr `
  --device gpu:0 `
  --vietocr-iters 12000 `
  --batch-size 16
```

Lenh `all` khong train detection. Neu `--full-recognizer paddle_rec`, `all` se train/export/eval PaddleOCR recognition roi eval full pipeline voi detector official PP-OCRv5.

## 11. Load model moi trong gradio_app.py

`gradio_app.py` da ho tro bien moi truong:

```powershell
$env:PADDLE_DET_MODEL_DIR = "outputs/paddle_det/inference"
$env:VIETOCR_CONFIG = "outputs/vietocr_rec/best_model/vietocr_hocba_config.yml"
$env:VIETOCR_MODEL = "outputs/vietocr_rec/best_model/weights.pth"
python gradio_app.py
```

Trong UI, `Detector Source` co hai lua chon:

- `Official pretrained`: dung PP-OCRv5/PP-OCRv4 goc tu PaddleOCR, khong dung `PADDLE_DET_MODEL_DIR`.
- `Fine-tuned checkpoint`: load detector da export tu `PADDLE_DET_MODEL_DIR`.

Neu muon sua truc tiep trong file, cap nhat:

```python
VIETOCR_CONFIG = "outputs/vietocr_rec/best_model/vietocr_hocba_config.yml"
VIETOCR_MODEL = "outputs/vietocr_rec/best_model/weights.pth"
PADDLE_DET_MODEL_DIR = "outputs/paddle_det/inference"
```

## 12. Noi dung trinh bay slide: implementation va training method

Phan nay tom tat truc tiep tu `ocr_finetune_pipeline.py`, config da sinh trong `outputs/`, va log/metrics train-eval hien tai.

### Muc tieu bai toan

Bai toan la OCR cho anh hoc ba/academic record tieng Viet. Anh dau vao co nhieu vung text: diem so trong bang, thong tin ca nhan, nhan xet giao vien, ngay thang, ten truong, xep loai. Do do pipeline tach thanh 2 stage:

```text
Document image -> PP-OCRv5 text detection -> crop text regions -> text recognition -> structured output
```

Ly do tach 2 stage:

- Detection tap trung tim vi tri text tren anh tai lieu phuc tap.
- Recognition tap trung doc noi dung trong tung crop da duoc can chinh.
- Co the so sanh nhieu recognizer khac nhau tren cung mot detector.
- Recognition duoc train bang GT bbox de tranh loi detection lam nhieu training recognition.

### Dataset va preprocessing

Dataset doc tu:

```text
full_datasets/
├── dataset_metadata.json
├── images/{hoctap,nhanxet,thongtin}/
└── label/*.json
```

Metadata gom `id`, `json_file`, `image_file`, `category`, `grade`, `labels`, `split`. Annotation bbox/text lay tu `full_datasets/label/{json_file}` voi schema:

```json
{
  "boxes": [
    {
      "label": "text",
      "coordinate": [x1, y1, x2, y2]
    }
  ]
}
```

Split metadata hien tai:

| Split | Metadata images | Images co GT bbox hop le | Recognition crops |
|---|---:|---:|---:|
| Train | 1,829 | 1,798 | 5,724 |
| Valid | 261 | 256 | 767 |
| Test | 523 | 520 | 1,896 |

Recognition train set sau oversampling co 8,879 crops:

```text
outputs/prepared/vietocr_rec/annotations/train_balanced.txt
```

Oversampling:

- `long-handwriting`: 4x
- `identity_text`: 3x
- `medium_text`: 2x
- nhom khac: 1x

Neu so bbox khong khop so label, sample bi log warning va bo qua. Vi du trong `outputs/prepared/prepare_warnings.json` co nhieu sample `bbox_label_count_mismatch`, thuong xay ra o bang diem co so cell bbox khac so label metadata.

### Crop va label generation

Tu moi bbox GT, script cat crop bang perspective transform:

```text
polygon bbox -> crop_polygon_bgr() -> crop text image -> annotation line: relative_path<TAB>text
```

Detection data duoc convert sang PaddleOCR detection format:

```text
image_relative_path<TAB>[{"transcription": "...", "points": [[x,y], ...]}, ...]
```

Recognition data duoc dung chung cho VietOCR va PaddleOCR rec:

```text
outputs/prepared/vietocr_rec/images/{train,valid,test}/...
outputs/prepared/vietocr_rec/annotations/{train,valid,test,train_balanced}.txt
```

### Pipeline A: PP-OCRv5_det official + VietOCR fine-tuned

Kien truc:

```text
Input image
  -> PP-OCRv5_server_det official pretrained
  -> sort bboxes top-to-bottom, left-to-right
  -> perspective crop moi bbox
  -> VietOCR vgg_transformer fine-tuned
  -> recognized text list
```

Detector:

- Dung `PP-OCRv5_server_det` official pretrained cua PaddleOCR.
- Khong fine-tune detection trong workflow chinh.
- Detector chi tra bbox, khong dung PaddleOCR recognition.
- Neu detector khong tra bbox hop le, nhanh VietOCR fallback bang cach dua ca image vao VietOCR, giong `gradio_app.py`.

VietOCR recognizer:

- Base config: `vietocr/best_model/vietocr_hocba_config_v4.yml`.
- Backbone: `vgg19_bn`.
- Sequence model: Transformer encoder-decoder.
- Image preprocessing:
  - `image_height = 64`
  - `image_min_width = 32`
  - `image_max_width = 1024`
- Vocab duoc build tu train/valid/test annotation de bao phu dau tieng Viet.
- Train annotation: `annotations/train_balanced.txt`.
- Valid annotation: `annotations/valid.txt`.
- Test recognition bang GT bbox: `annotations/test.txt`.

Training VietOCR:

```text
iters: 12,000
batch_size: 16
optimizer max_lr: 2e-4
valid_every: 500
checkpoint_every: 500
device: cuda
num_workers: 0 on Windows
```

Ly do `num_workers=0` tren Windows: PyTorch multiprocessing dung `spawn`, LMDB `Environment` cua VietOCR khong pickle duoc. Fix nay tranh loi:

```text
TypeError: cannot pickle 'Environment' object
```

Log train cuoi:

```text
iter 12000 - train loss 0.503
valid loss 0.556
valid acc full seq 0.8426
valid acc per char 0.9381
```

Output model:

```text
outputs/vietocr_rec/best_model/
|-- vietocr_hocba_config.yml
`-- weights.pth
```

Eval VietOCR rieng bang GT bbox tren test:

| Metric | Value |
|---|---:|
| Test crops | 1,896 |
| CER | 0.1270 |
| WER | 0.2820 |
| Exact match accuracy | 0.7141 |

### Pipeline B: PP-OCRv5_det official + PP-OCRv5_rec fine-tuned

Kien truc:

```text
Input image
  -> PP-OCRv5_server_det official pretrained
  -> sort bboxes top-to-bottom, left-to-right
  -> perspective crop moi bbox
  -> PP-OCRv5_server_rec fine-tuned
  -> recognized text list
```

Detector:

- Giong Pipeline A: `PP-OCRv5_server_det` official pretrained.
- Detection head khong train/fine-tune.
- Muc tieu la so sanh recognition head: VietOCR vs PP-OCRv5_rec tren cung detection source.

PaddleOCR recognition model:

- Model: `PP-OCRv5_server_rec`.
- Algorithm trong config: `SVTR_HGNet`.
- Backbone: `PPHGNetV2_B4`.
- Head: `MultiHead` gom CTCHead va NRTRHead.
- Loss: `MultiLoss = CTCLoss + NRTRLoss`.
- Metric training: `RecMetric`, main indicator `acc`.
- Pretrained weight: official `PP-OCRv5_server_rec_pretrained.pdparams`.

Config da sinh:

```text
outputs/paddle_rec/rec_train_config.yml
```

Training PaddleOCR rec:

```text
epoch_num: 50
optimizer: Adam
learning_rate: 1e-4
lr schedule: Cosine, warmup_epoch=1
batch_size_per_card: 4
num_workers: 2
image_shape: 3 x 48 x 320
max_text_length: 74
```

Training data:

```text
Train: outputs/prepared/vietocr_rec/annotations/train_balanced.txt
Valid: outputs/prepared/vietocr_rec/annotations/valid.txt
```

Augmentation va encoding:

- `RecAug`
- `MultiLabelEncode`
- `CTCLabelDecode`
- Multi-scale sampler voi height 32/48/64 va width 320

Best validation metric tu log:

```text
best_epoch: 49
acc: 0.7446808412
norm_edit_dis: 0.9338453391
fps: 400.8591
```

Log train cuoi epoch 50 cho thay loss va throughput on-GPU:

```text
epoch 50/50, global_step 39250
acc around 0.875
norm_edit_dis around 0.972
loss around 1.288
ips around 94.37 samples/s
max_mem_reserved 2766 MB
```

Output model:

```text
outputs/paddle_rec/checkpoints/
outputs/paddle_rec/inference/
```

Eval PP-OCRv5_rec rieng bang GT bbox tren test:

| Metric | Value |
|---|---:|
| Test crops | 1,896 |
| CER | 0.0789 |
| WER | 0.2173 |
| Exact match accuracy | 0.7595 |

Ket qua nay tot hon VietOCR tren GT bbox trong run hien tai:

| Recognizer | CER ↓ | WER ↓ | Exact match ↑ |
|---|---:|---:|---:|
| VietOCR | 0.1270 | 0.2820 | 0.7141 |
| PP-OCRv5_rec | 0.0789 | 0.2173 | 0.7595 |

### Full pipeline evaluation

Full pipeline danh gia tren test set:

```text
image -> PP-OCRv5_det official -> predicted bbox -> crop -> recognizer -> text
```

Bbox predicted duoc match voi GT bbox bang IoU threshold 0.5. Text metric chi tinh tren cac bbox match duoc.

Run hien tai cua `outputs/full_pipeline/test/eval_metrics.json` la nhanh:

```text
PP-OCRv5_det official + PP-OCRv5_rec fine-tuned
```

Ket qua full pipeline test:

| Metric | Value |
|---|---:|
| Test images evaluated | 520 |
| Metadata test images | 523 |
| IoU threshold | 0.5 |
| Detection precision | 0.5312 |
| Detection recall | 0.5253 |
| Detection hmean/F1 | 0.5282 |
| Matched text samples | 996 |
| Text CER | 0.1062 |
| Text WER | 0.2725 |
| Text exact match | 0.6466 |

Nhan xet de dua vao slide:

- Recognition tren GT bbox tot hon full pipeline vi full pipeline phu thuoc chat luong bbox predicted.
- Detection official PP-OCRv5 chua fine-tune nen recall/precision chi khoang 0.53 tren dataset hoc ba nay.
- Loi full pipeline chu yeu den tu:
  - bbox miss/false positive
  - bbox cat chua sat text
  - text trong bang diem nho/mo
  - handwriting dai o vung nhan xet
- Worst cases duoc visualize trong `outputs/full_pipeline/test/error_cases/` va `outputs/full_pipeline/error_cases/`.

### Model size va computational cost

Profile duoc tinh trong `outputs/model_profiles.json`, quy uoc:

```text
1 MAC = 2 FLOPs
```

| Model | Params | MACs / forward | FLOPs / forward |
|---|---:|---:|---:|
| PP-OCRv5_det | 26.34M | 106.48 GMACs | 212.97 GFLOPs |
| VietOCR | 37.62M | 54.17 GMACs | 108.34 GFLOPs |
| PP-OCRv5_rec | 35.53M | 5.82 GMACs | 11.63 GFLOPs |

Pipeline one-crop cost:

| Pipeline | Params | MACs | FLOPs |
|---|---:|---:|---:|
| PP-OCRv5_det + VietOCR | 63.96M | 160.65 GMACs | 321.30 GFLOPs |
| PP-OCRv5_det + PP-OCRv5_rec | 61.87M | 112.30 GMACs | 224.60 GFLOPs |

Chi phi thuc te cho mot image phu thuoc so bbox detector tra ve:

```text
image_macs = detector_macs + num_detected_boxes * recognizer_macs
image_flops = 2 * image_macs
```

### Diem manh va han che

Diem manh:

- Pipeline modular, co the thay recognizer ma giu nguyen detector.
- Recognition train bang GT bbox nen label/crop on dinh.
- Co oversampling cho handwriting dai va identity text.
- Co evaluation rieng cho detection, recognition GT bbox, va full pipeline.
- Co worst-case visualization de phan tich loi bbox/text.

Han che hien tai:

- Detector official PP-OCRv5 khong duoc fine-tune theo domain hoc ba, nen full pipeline bi gioi han boi detection F1.
- Bbox trong bang diem nho va day dac lam detector de miss/merge/split sai.
- VietOCR FLOPs la uoc luong teacher-forcing forward, khong tinh day du autoregressive decode.
- Full pipeline text metric chi tinh tren bbox match duoc voi GT; bbox khong match duoc tinh vao detection FP/FN.

### Slide-friendly summary

```text
We implemented a two-stage OCR system for Vietnamese academic records.
The detector is official PP-OCRv5_server_det and is kept frozen.
Recognition is fine-tuned with GT crops using two alternatives:
1. VietOCR vgg_transformer
2. PaddleOCR PP-OCRv5_server_rec

On GT bbox recognition, PP-OCRv5_rec achieved lower CER/WER than VietOCR
(CER 7.89% vs 12.70%, WER 21.73% vs 28.20%).
In full pipeline evaluation, performance is mainly limited by the official
detector on this document domain, with detection F1 around 52.82%.
```

## Output structure

```text
outputs/
├── paddle_det/
│   ├── checkpoints/
│   ├── inference/
│   ├── eval_metrics.json
│   ├── predictions_test.json
│   └── error_cases/
├── vietocr_rec/
│   ├── checkpoints/
│   ├── best_model/
│   ├── eval_gt_bbox_metrics.json
│   ├── predictions_gt_bbox.json
│   └── error_cases/
├── paddle_rec/
│   ├── checkpoints/
│   ├── inference/
│   ├── eval_gt_bbox_metrics.json
│   ├── predictions_gt_bbox.json
│   └── error_cases/
└── full_pipeline/
    ├── eval_metrics.json
    ├── predictions_test.json
    └── error_cases/
```
