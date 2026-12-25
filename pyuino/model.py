import torch
from torch import nn
from typing import Optional
from transformers import GenerationMixin, GPTNeoXPreTrainedModel, GPTNeoXModel, GPTNeoXConfig
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.cache_utils import Cache


class YuinoModel(GPTNeoXPreTrainedModel, GenerationMixin):
    chive_vec = 300
    word_emb_size = 64
    pos_ids_size = 1588

    def __init__(self, config: GPTNeoXConfig):
        super().__init__(config)
        self.model = GPTNeoXModel(config)
        self.loss_func = nn.BCEWithLogitsLoss(reduction="none")
        self.w_loss_func = nn.MSELoss(reduction="none")
        self.p_loss_func = nn.CrossEntropyLoss(ignore_index=config.pad_token_id)
        self.sigmoid = nn.Sigmoid()

        self.word_emb = nn.Linear(self.chive_vec, self.word_emb_size)
        self.pos_emb = nn.Embedding(self.pos_ids_size, int(config.hidden_size / 2), dtype=config.dtype)
        self.lm_head = nn.Linear(config.hidden_size, (self.word_emb_size + self.pos_ids_size))
        self.w_head = nn.Linear(self.word_emb_size, self.chive_vec)
        self.post_init()

    def forward(
            self,
            inputs_embeds: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[Cache] = None,
            labels: Optional[torch.Tensor] = None,
            inputs_poss: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            cache_position: Optional[torch.LongTensor] = None,
            **kwargs,
    ) -> CausalLMOutputWithPast:

        if labels is not None:
            input_w_embs = self.sigmoid(self.word_emb(labels))
            input_p_embs = self.sigmoid(self.pos_emb(inputs_poss))
            inputs_embeds = torch.cat((input_w_embs, input_p_embs), dim=2)
            inputs_embeds = torch.where((inputs_embeds > 0.5), 1., 0.).to(inputs_embeds.dtype)

        # training model
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        logits = self.lm_head(outputs.last_hidden_state)

        loss = None
        if labels is not None:
            # get loss conv emb
            word_logits = logits[:, :, :self.word_emb_size]
            shift_emb_labels = inputs_embeds[:, 1:].contiguous()
            emp_emb_labels = torch.zeros((inputs_embeds.shape[0], 1, inputs_embeds.shape[2]), dtype=inputs_embeds.dtype, device=inputs_embeds.device)
            shift_emb_labels = torch.cat((shift_emb_labels, emp_emb_labels), dim=1)
            loss_c = self.loss_func(outputs.last_hidden_state, shift_emb_labels)
            loss_c = loss_c.view(loss_c.size(0), -1).sum(dim=1).mean()

            # get loss word emb
            w_dec = self.w_head(logits[:, :, :self.word_emb_size])
            shift_emb_labels = labels[:, 1:].contiguous()
            emp_emb_labels = torch.zeros((labels.shape[0], 1, labels.shape[2]), dtype=labels.dtype, device=labels.device)
            shift_emb_labels = torch.cat((shift_emb_labels, emp_emb_labels), dim=1)
            loss_w = self.w_loss_func(w_dec, shift_emb_labels)
            loss_w = loss_w.view(loss_w.size(0), -1).sum(dim=1).mean()

            # get loss pos emb
            pos_logits = logits[:, :, self.word_emb_size:]
            shift_pos_labels = inputs_poss[:, 1:].contiguous()
            emp_pos_labels = torch.zeros((inputs_poss.shape[0], 1), dtype=torch.long, device=inputs_poss.device)
            shift_pos_labels = torch.cat((shift_pos_labels, emp_pos_labels), dim=1)
            loss_p = self.p_loss_func(pos_logits.view(-1, self.pos_ids_size), shift_pos_labels.view(-1))

            loss = loss_c + loss_w + loss_p

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def get_word_id(self, labels: torch.Tensor) -> int:
        y = self.sigmoid(self.word_emb(labels.squeeze()))
        y = torch.where((y > 0.5), 1, 0)
        return sum(x * (1 << i) for i, x in enumerate(reversed(y.squeeze().tolist())))

    def get_pos_id(self, inputs_poss: torch.LongTensor) -> int:
        y = self.sigmoid(self.pos_emb(inputs_poss))
        y = torch.where((y > 0.5), 1, 0)
        return sum(x * (1 << i) for i, x in enumerate(reversed(y.squeeze().tolist())))
