python src/stanza_test_with_scores.py \
    --lang1 hi \
    --lang2 en \
    --matrix_lang hi \
    --src baby_data/baby_train.hi \
    --tgt baby_data/baby_train.en \
    --gold_align output/baby_train.en-hi.align \
    --model_id mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --output output/hindi_ml_test_en-src_mistral.csv \
    --debug


#   --model_id meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --model_id mistralai/Ministral-3-8B-Instruct-2512-BF16 \