# !bin bash

paddleocr table_recognition_v2 \
  -i D:\projects\cs338\Trân\images\388_hocba_lop11_hoctap_bang_diemtrungbinh_62e60ab5-4627-422d-972a-4fca666b1afb.jpg \
  --use_doc_orientation_classify False \
  --use_doc_unwarping False \
  --save_path ./output \
  --device gpu:0