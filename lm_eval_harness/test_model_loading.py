"""Offline smoke test with the pinned lm-evaluation-harness on PYTHONPATH."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import lm_eval
from tokenizers import Tokenizer, models
import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from src.model.load_model_for_eval import get_lm_eval_model
from src.model.pretrained import PretrainedModelLoader


class ModelLoadingTest(unittest.TestCase):
    def test_local_checkpoint(self):
        harness = str(Path(lm_eval.__file__).resolve().parents[1])
        with TemporaryDirectory() as folder:
            checkpoint = str(Path(folder) / 'llama')
            model = LlamaForCausalLM(LlamaConfig(
                vocab_size=4, hidden_size=16, intermediate_size=32,
                num_attention_heads=2, num_hidden_layers=1,
            ))
            model.save_pretrained(checkpoint)
            vocab = {'<unk>': 0, '<s>': 1, '</s>': 2, 'hello': 3}
            tokenizer = Tokenizer(models.WordLevel(vocab, unk_token='<unk>'))
            PreTrainedTokenizerFast(
                tokenizer_object=tokenizer, eos_token='</s>',
            ).save_pretrained(checkpoint)
            kwargs = PretrainedModelLoader(
                checkpoint, device='cpu', device_map=None, torch_dtype='float32',
            ).loading_kwargs

            for linearized in (True, False):
                with self.subTest(linearized=linearized):
                    lm = get_lm_eval_model(kwargs, harness, hedgehog_model=linearized)
                    self.assertEqual(lm.tok_encode('hello'), [3])
                    self.assertFalse(lm.model.config.output_attentions)
                    expected = 'LolcatsLlamaForCausalLM' if linearized else 'LlamaForCausalLM'
                    self.assertEqual(type(lm.model).__name__, expected)
                    torch.testing.assert_close(
                        lm.model.get_input_embeddings().weight,
                        model.get_input_embeddings().weight,
                    )
