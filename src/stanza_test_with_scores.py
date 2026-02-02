import stanza
import argparse
import json
import pandas as pd
import numpy as np
import pickle
from tqdm import tqdm
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, Mistral3ForConditionalGeneration
import bitsandbytes as bnb

from utils import read_file, read_pickle

def init():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument('--lang1', type=str, default='en')
    arg_parser.add_argument('--lang2', type=str, default='hi')
    arg_parser.add_argument('--matrix_lang', type=str, default='hi', 
                           help='Matrix language (provides grammatical frame)')
    arg_parser.add_argument('--src', type=str, default='')
    arg_parser.add_argument('--tgt', type=str, default='')
    arg_parser.add_argument('--src_translated', type=str, default='')
    arg_parser.add_argument('--tgt_translated', type=str, default='')
    arg_parser.add_argument('--gold_align', type=str, default='')
    arg_parser.add_argument('--model_id', type=str)
    arg_parser.add_argument('--output', type=str)
    arg_parser.add_argument('--download_stanza', action='store_true',
                           help='Download Stanza models on first run')
    arg_parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    eot_token = {
        "meta-llama/Meta-Llama-3.1-8B-Instruct": "<|eot_id|>",
        "mistralai/Ministral-3-8B-Instruct-2512-BF16": "</s>"
    }

    args = arg_parser.parse_args()
    args.eot_token = eot_token[args.model_id]
    
    return args


class MLFAnalyser:
    def __init__(self, lang1='hi', lang2='en', download_models=True):
        self.lang1 = lang1
        self.lang2 = lang2
        if download_models:
            stanza.download(lang1)
            stanza.download(lang2)

        self.debug = args.debug
        self.nlp_models = self._load_nlp_models()

        self.nlp_lang1 = stanza.Pipeline(lang1, processors='tokenize,pos,lemma,depparse')
        self.nlp_lang2 = stanza.Pipeline(lang2, processors='tokenize,pos,lemma,depparse')

        # Define content morpheme POS tags (can be from EL)
        self.content_pos_tags = ['NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV', 'NUM']

        # Define system morpheme dependency relations with EXTERNAL relations
        # These MUST come from Matrix Language
        self.external_dep_relations = {
            # Grammatical relations that cross constituent boundaries
            'case',      # Case markers (relate NP to verb)
            'aux',       # Auxiliaries (agree with subject, scope over VP)
            'cop',       # Copulas (link subject and predicate)
            'mark',      # Complementizers/subordinators (link clauses)
            'cc',        # Coordinating conjunctions (link constituents)
            'det',       # Determiners (some theories treat as external)
            'clf',       # Classifiers
            'discourse', # Discourse markers
        }

        self.external_pos_tags = {
            'ADP',   # Adpositions (prepositions/postpositions)
            'AUX',   # Auxiliaries
            'SCONJ', # Subordinating conjunctions
            'CCONJ', # Coordinating conjunctions
            'PART',  # Particles (often grammatical)
        }

    def _load_nlp_models(self):
        models = {}
        models[self.lang1] = stanza.Pipeline(self.lang1, processors='tokenize,pos,lemma,depparse')
        models[self.lang2] = stanza.Pipeline(self.lang2, processors='tokenize,pos,lemma,depparse')
        return models

    def tag_morphemes(self, sentence, lang):
        nlp = self.nlp_models[lang]
        doc = nlp(sentence)
        morpheme_tags = []
        for sent in doc.sentences:
            for word in sent.words:
                morpheme_tags.append({
                    'text': word.text,
                    'lemma': word.lemma,
                    'index': word.id - 1,
                    'upos': word.upos,
                    'xpos': word.xpos,
                    'feats': word.feats,
                    'head': word.head - 1 if word.head > 0 else -1,
                    'deprel': word.deprel,
                    'type': 'content' if word.upos in self.content_pos_tags else 'system',
                    'has_external_relations': self.has_external_relations(word, lang),
                    'lang': lang
                })
        return morpheme_tags

    def has_external_relations(self, word, lang):
        # Check by dependency relations
        if word.deprel in self.external_dep_relations:
            return True
        # Check by POS tag
        if word.upos in self.external_pos_tags:
            return True

    """ No constituent boundary checking yet """

    def get_valid_mlf_switches(self, ml_sent, el_sent, alignment, ml_lang, el_lang):
        ml_morphemes = self.tag_morphemes(ml_sent, ml_lang)
        el_morphemes = self.tag_morphemes(el_sent, el_lang)

        align_pairs = [tuple(map(int, pair.split('-'))) for pair in alignment.strip().split()]

        valid_el_words = []
        ml_frame_words = []

        for ml_idx, el_idx in align_pairs:
            if ml_idx >= len(ml_morphemes) or el_idx >= len(el_morphemes):
                continue
        
            ml_morph = ml_morphemes[ml_idx]
            el_morph = el_morphemes[el_idx]

            """ The System Morpheme Principle - all system morphemes with
            grammatical relations external to their head constituent will come from ML """

            if ml_morph['type'] == 'system' and ml_morph['has_external_relations']:
                ml_frame_words.append({
                    'word': ml_morph['text'],
                    'reason': f"External system morpheme ({ml_morph.get('deprel', ml_morph.get('dep', 'unknown'))})"
                })
                continue

            """ Content Morphemes can be from Embedded Language """

            if el_morph['type'] == 'content':
                #at_boundary = self.is_at_phrase_boundary(ml_idx, ml_boundaries)
                valid_el_words.append({
                    'word': el_morph['text'],
                    'pos': el_morph['upos'],
                    #'at_boundary': at_boundary,
                    'ml_pos': ml_morph.get('upos', ml_morph.get('upos', 'UNKNOWN')),
                    'compatible': self._check_pos_compatibility(ml_morph, el_morph)
                })
    
        simple_el_words = [item['word'] for item in valid_el_words]
        simple_ml_words = [item['word'] for item in ml_frame_words]

        return simple_el_words, simple_ml_words, valid_el_words, ml_frame_words

    def _check_pos_compatibility(self, ml_morph, el_morph):
        """ Check if POS tags are compatible for switching """

        ml_pos = ml_morph.get('upos', ml_morph.get('upos', ''))
        el_pos = el_morph.get('upos', '')

        if self.debug:
            print(f"DEBUG POS CHECK: ML POS: {ml_pos}, EL POS: {el_pos}")

        if ml_pos == el_pos:
            return True
        if ml_pos in ['NOUN', 'PROPN'] and el_pos in ['NOUN', 'PROPN']:
            return True
    
        if ml_pos == 'VERB' and el_pos == 'VERB':
            return True

        return False

def create_mlf_alignment(src, tgt, alignment, matrix_lang, embedded_lang, lang1, lang2, 
                        example_ml, example_el, example_cs, mlf_analyzer):
    
    SYSTEM_PROMPT = (f"You are a Bilingual Hindi-English speaker. "
                    f"Generate code-mixed sentences where {matrix_lang} provides "
                    f"the grammatical frame (word order, case markers, auxiliaries, tense) "
                    f"and {embedded_lang} provides content words (nouns, verbs, adjectives). "
                    f"Use romanized script for non-English words.")
        
    prompts = []

    ml_is_src = (matrix_lang.lower() == lang1.lower())

    for src_sent, tgt_sent, align_text in zip(src, tgt, alignment):
        ml_sent = src_sent if ml_is_src else tgt_sent
        el_sent = tgt_sent if ml_is_src else src_sent
        ml_lang_code = lang1 if ml_is_src else lang2
        el_lang_code = lang2 if ml_is_src else lang1

        # Get MLF-valid switching points using full parsing
        valid_el_words, ml_frame_words, detailed_el, detailed_ml = mlf_analyzer.get_valid_mlf_switches(
            ml_sent, el_sent, align_text, ml_lang_code, el_lang_code
        )

        prompt = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Matrix Language ({matrix_lang}): {example_ml}\n"
                                       f"Embedded Language ({embedded_lang}) content words to use: ['goodness', 'reward']"},
            {"role": "assistant", "content": example_cs},
            {"role": "user", "content": f"Matrix Language ({matrix_lang}): {ml_sent}\n"
                                       f"Embedded Language ({embedded_lang}) content words to use: {valid_el_words}"}
        ]
        
        prompts.append(prompt)
    
    if args.debug:
        print(f"DEBUG Prompts: {prompts}")
    return prompts
    

def get_outputs(input_list, pipeline, terminators):
    """Generate outputs from model"""
    generated_texts = []
    all_scores = []
    model_id = args.model_id

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if "Ministral-3" in args.model_id:
        print(">> DETECTED MINISTRAL 3: Using Mistral3ForConditionalGeneration class")
        model = Mistral3ForConditionalGeneration.from_pretrained(
            args.model_id,
            device_map="auto",
            torch_dtype="auto",
            trust_remote_code=True
        )
    else:
        print(f">> DETECTED OTHER MODEL: Using AutoModelForCausalLM class")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            device_map="auto",
            torch_dtype="auto",
            trust_remote_code=True
        )

    print(f"Generating outputs for {len(input_list)} prompts...")
    
    # Iterate through inputs individually to handle scores cleanly
    for i, prompt in enumerate(tqdm(input_list)):
        # Apply Chat Template
        inputs = tokenizer.apply_chat_template(
            prompt, 
            add_generation_prompt=True, 
            return_tensors="pt"
        ).to(model.device)
        
        input_ids = inputs["input_ids"]
        input_length = input_ids.shape[1]

        # Generate
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            return_dict_in_generate=True,
            output_scores=True, # Critical for getting logits
            eos_token_id=terminators,
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )

        # Compute transition scores (log probabilities)
        # normalize_logits=True applies LogSoftmax
        transition_scores = model.compute_transition_scores(
            outputs.sequences, outputs.scores, normalize_logits=True
        )

        # Extract generated tokens (excluding input prompt)
        generated_tokens = outputs.sequences[:, input_length:]
        
        # Decode full text for main CSV
        text = tokenizer.decode(generated_tokens[0], skip_special_tokens=True)
        generated_texts.append(text)

        # Process individual token scores
        for tok_idx, (token_id, score) in enumerate(zip(generated_tokens[0], transition_scores[0])):
            # Stop processing if we hit a terminator to avoid logging padding scores
            if token_id in terminators:
                break
                
            score_val = score.cpu().numpy() # Log probability
            prob_val = np.exp(score_val)   # Probability
            token_text = tokenizer.decode(token_id)
            
            all_scores.append({
                "prompt_id": i,
                "token_index": tok_idx,
                "token_text": token_text,
                "token_id": token_id.cpu().item(),
                "log_prob": score_val,
                "probability": prob_val
            })

    return generated_texts, all_scores

def main(args):
    lang_dict = {
        'en': 'English',
        'hi': 'Hindi',
    }

    example_dict = {
        'en': 'The reward of goodness shall be nothing but goodness',
        'hi': 'अच्छाई का पुरस्कार अच्छाई के अलावा कुछ नहीं होगा',
    }

    example_cs_dict = {
    'cs': 'goodness ka reward keval goodness hee hoga.'
    }

    lang1 = args.lang1
    lang2 = args.lang2
   
    matrix_lang_code = args.matrix_lang
    embedded_lang_code = lang2 if matrix_lang_code == lang1 else lang1
    
    example_l1 = example_dict[lang1]
    example_l2 = example_dict[lang2]
    example_cs = example_cs_dict['cs']
    
    matrix_lang = lang_dict[matrix_lang_code]
    embedded_lang = lang_dict[embedded_lang_code]
    
    example_ml = example_l2 if matrix_lang_code == lang2 else example_l1
    example_el = example_l1 if matrix_lang_code == lang2 else example_l2
    
    
    # Initialize MLF analyzer with Stanza
    print("="*60)
    print("Initializing MLF Analyzer with Stanza")
    print("="*60)
    mlf_analyzer = MLFAnalyser(
        lang1=lang1, 
        lang2=lang2,
        download_models=args.download_stanza
    )
    
    # Load model
    print(f"\nLoading LLM: {args.model_id}")
    model_id = args.model_id
    pipeline = transformers.pipeline(
        "text-generation",
        model=model_id,
        model_kwargs={"torch_dtype": torch.bfloat16},
        device_map="auto",
    )
    
    terminators = [pipeline.tokenizer.eos_token_id]
    if args.eot_token:
        terminators.append(pipeline.tokenizer.convert_tokens_to_ids(args.eot_token))
    

    print("\nLoading data files...")
    src = read_file(args.src) if args.src else None
    tgt = read_file(args.tgt) if args.tgt else None
    src_translated = read_file(args.src_translated) if args.src_translated else None
    tgt_translated = read_file(args.tgt_translated) if args.tgt_translated else None
    gold_align = read_file(args.gold_align) if args.gold_align else None
    
    data = {}
    if src: data['src'] = src
    if tgt: data['tgt'] = tgt
    if src_translated: data['src_translated'] = src_translated
    if tgt_translated: data['tgt_translated'] = tgt_translated


    # MLF with Gold alignment
    print("\n" + "="*60)
    print(f"PHASE 2: MLF-Compliant (Gold Alignments)")
    print(f"  Matrix Language: {matrix_lang}")
    print(f"  Embedded Language: {embedded_lang}")
    print("="*60)
    if src and tgt and gold_align:
        mlf_gold = create_mlf_alignment(src, tgt, gold_align, matrix_lang_code, embedded_lang_code,
                                        lang1, lang2, example_ml, example_el, 
                                        example_cs, mlf_analyzer)
        if mlf_gold:
            print(f"Generating {len(mlf_gold)} MLF-compliant outputs...")
            generated_texts, score_data = get_outputs(mlf_gold, pipeline, terminators)
            data['mlf_gold'] = generated_texts
            pd.DataFrame(data).to_csv(args.output, index=False)
            print(f"✓ Saved to {args.output}")

            score_output_path = args.output.replace('.csv', '_scores.csv')
            if score_output_path == args.output: # Handle case where .csv wasn't in extension
                score_output_path = args.output + '_scores.csv'
                
            df_scores = pd.DataFrame(score_data)
            df_scores.to_csv(score_output_path, index=False)
            print(f"✓ Saved detailed token scores to {score_output_path}")

if __name__ == "__main__":
    args = init()
    main(args)