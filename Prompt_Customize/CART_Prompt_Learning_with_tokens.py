import torch
import torch.nn as nn
import torch.nn.functional as F

from Simple_Tokenizier import SimpleTokenizer as _Tokenizer
from clip import load, tokenize


_tokenizer = _Tokenizer()


# ============================================================
# Prompt Learner
# ============================================================

class PromptLearner(nn.Module):
    """
    Global class-wise prompt learner.

    Only the context tokens are trainable.
    The CLIP text encoder remains frozen.
    """

    def __init__(
        self,
        clip_model,
        classnames,
        n_ctx=8,
        ctx_init=None,
        ctx_position="end",
        learned_cls=False,
        device="cuda",
    ):
        super().__init__()

        self.device = torch.device(device)
        self.dtype = clip_model.dtype

        self.n_cls = len(classnames)
        self.n_ctx = n_ctx
        self.learned_cls = learned_cls
        self.class_token_position = ctx_position

        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        self.clip_model = clip_model

        classnames = [
            name.replace("_", " ")
            for name in classnames
        ]
        self.classnames = classnames

        # ----------------------------------------------------
        # Initialize context tokens
        # ----------------------------------------------------
        if ctx_init is not None:
            ctx_init = ctx_init.replace("_", " ")

            if "[CLS]" in ctx_init:
                ctx_list = ctx_init.split(" ")
                self.split_idx = ctx_list.index("[CLS]")

                ctx_init = ctx_init.replace(
                    "[CLS] ",
                    "",
                )

                self.class_token_position = "middle"
            else:
                self.split_idx = None

            self.n_ctx = len(
                ctx_init.split(" ")
            )

            prompt = tokenize(
                ctx_init
            ).to(self.device)

            with torch.no_grad():
                embedding = (
                    clip_model
                    .token_embedding(prompt)
                    .type(self.dtype)
                )

            ctx_vectors = embedding[
                0,
                1:1 + self.n_ctx,
                :
            ]

            prompt_prefix = ctx_init

        else:
            self.split_idx = None

            ctx_vectors = torch.empty(
                self.n_ctx,
                self.ctx_dim,
                dtype=self.dtype,
                device=self.device,
            )

            nn.init.normal_(
                ctx_vectors,
                std=0.02,
            )

            prompt_prefix = " ".join(
                ["X"] * self.n_ctx
            )

        self.prompt_prefix = prompt_prefix

        self.ctx_init_state = (
            ctx_vectors
            .detach()
            .clone()
        )

        self.ctx = nn.Parameter(
            ctx_vectors
        )

        # ----------------------------------------------------
        # Build class prompts
        # ----------------------------------------------------
        if not self.learned_cls:
            self.name_lens = [
                len(_tokenizer.encode(name))
                for name in classnames
            ]

            prompts = [
                prompt_prefix
                + " "
                + name
                + "."
                for name in classnames
            ]

            self.cls = None

        else:
            cls_vectors = torch.empty(
                self.n_cls,
                1,
                self.ctx_dim,
                dtype=self.dtype,
                device=self.device,
            )

            nn.init.normal_(
                cls_vectors,
                std=0.02,
            )

            self.cls = nn.Parameter(
                cls_vectors
            )

            self.cls_init_state = (
                cls_vectors
                .detach()
                .clone()
            )

            self.name_lens = [
                1
                for _ in classnames
            ]

            prompts = [
                prompt_prefix
                + " X."
                for _ in classnames
            ]

        self._build_prompt_buffers(
            prompts
        )

    def _build_prompt_buffers(
        self,
        prompts,
    ):
        tokenized = torch.cat(
            [
                tokenize(p)
                for p in prompts
            ]
        ).to(self.device)

        self.tokenized_prompts = tokenized

        with torch.no_grad():
            embedding = (
                self.clip_model
                .token_embedding(tokenized)
                .type(self.dtype)
            )

        self.register_buffer(
            "token_prefix",
            embedding[:, :1, :],
        )

        self.register_buffer(
            "origin_embedds",
            embedding.detach().clone(),
        )

        if self.learned_cls:
            self.register_buffer(
                "token_suffix",
                embedding[
                    :,
                    1 + self.n_ctx + 1:,
                    :
                ],
            )
        else:
            self.register_buffer(
                "token_suffix",
                embedding[
                    :,
                    1 + self.n_ctx:,
                    :
                ],
            )

    def reset(self):
        with torch.no_grad():
            self.ctx.copy_(
                self.ctx_init_state
            )

            if (
                self.learned_cls
                and self.cls is not None
            ):
                self.cls.copy_(
                    self.cls_init_state
                )

    def forward(self):
        """
        Returns:
            prompts: [C, 77, D_text]
        """

        ctx = self.ctx

        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(
                self.n_cls,
                -1,
                -1,
            )

        prefix = self.token_prefix
        suffix = self.token_suffix

        # ----------------------------------------------------
        # Class token at end
        # ----------------------------------------------------
        if self.class_token_position == "end":

            if self.learned_cls:
                prompts = torch.cat(
                    [
                        prefix,
                        ctx,
                        self.cls,
                        suffix,
                    ],
                    dim=1,
                )

            else:
                prompts = torch.cat(
                    [
                        prefix,
                        ctx,
                        suffix,
                    ],
                    dim=1,
                )

        # ----------------------------------------------------
        # Class token in middle
        # ----------------------------------------------------
        elif (
            self.class_token_position
            == "middle"
        ):
            prompts = []

            half_n_ctx = (
                self.split_idx
                if self.split_idx is not None
                else self.n_ctx // 2
            )

            for i in range(self.n_cls):
                name_len = self.name_lens[i]

                prefix_i = prefix[
                    i:i + 1
                ]

                class_i = suffix[
                    i:i + 1,
                    :name_len,
                    :
                ]

                suffix_i = suffix[
                    i:i + 1,
                    name_len:,
                    :
                ]

                ctx_i_1 = ctx[
                    i:i + 1,
                    :half_n_ctx,
                    :
                ]

                ctx_i_2 = ctx[
                    i:i + 1,
                    half_n_ctx:,
                    :
                ]

                prompts.append(
                    torch.cat(
                        [
                            prefix_i,
                            ctx_i_1,
                            class_i,
                            ctx_i_2,
                            suffix_i,
                        ],
                        dim=1,
                    )
                )

            prompts = torch.cat(
                prompts,
                dim=0,
            )

        # ----------------------------------------------------
        # Class token at front
        # ----------------------------------------------------
        elif (
            self.class_token_position
            == "front"
        ):
            prompts = []

            for i in range(self.n_cls):
                name_len = self.name_lens[i]

                prefix_i = prefix[
                    i:i + 1
                ]

                class_i = suffix[
                    i:i + 1,
                    :name_len,
                    :
                ]

                suffix_i = suffix[
                    i:i + 1,
                    name_len:,
                    :
                ]

                ctx_i = ctx[
                    i:i + 1
                ]

                prompts.append(
                    torch.cat(
                        [
                            prefix_i,
                            class_i,
                            ctx_i,
                            suffix_i,
                        ],
                        dim=1,
                    )
                )

            prompts = torch.cat(
                prompts,
                dim=0,
            )

        else:
            raise ValueError(
                "Unknown class_token_position: "
                f"{self.class_token_position}"
            )

        return prompts


# ============================================================
# CART CLIP Prompt Tuning Model
# ============================================================

class ClipTuningModel(nn.Module):
    """
    CART gap-aware CLIP proxy.

    Main components:
      1. frozen CLIP image encoder
      2. frozen CLIP text encoder
      3. trainable prompt context
      4. optional robust-set visual token reweighting
      5. outputs logits / visual features / textual features

    Losses are intentionally NOT computed here.
    """

    def __init__(
        self,
        clip_arch,
        classnames,
        n_ctx=8,
        ctx_init=None,
        ctx_position="end",
        learned_cls=False,
        device="cuda",
        dtype=torch.float32,
    ):
        super().__init__()

        self.device = torch.device(
            device
        )

        self.ctx_init = ctx_init
        self.text_feats = None

        # ----------------------------------------------------
        # Load CLIP
        # ----------------------------------------------------
        clip_model, clip_preprocess = load(
            clip_arch
        )

        clip_model = clip_model.to(
            device=self.device,
            dtype=dtype,
        )

        self.preprocess = (
            clip_preprocess
        )

        # ----------------------------------------------------
        # CLIP components
        # ----------------------------------------------------
        self.image_encoder = (
            clip_model.visual
        )

        self.transformer = (
            clip_model.transformer
        )

        self.token_embedding = (
            clip_model.token_embedding
        )

        self.positional_embedding = (
            clip_model.positional_embedding
        )

        self.ln_final = (
            clip_model.ln_final
        )

        self.text_projection = (
            clip_model.text_projection
        )

        self.logit_scale = (
            clip_model.logit_scale
        )

        self.logit_scale.requires_grad_(
            False
        )

        # ----------------------------------------------------
        # Prompt learner
        # ----------------------------------------------------
        self.prompt_learner = (
            PromptLearner(
                clip_model=clip_model,
                classnames=classnames,
                n_ctx=n_ctx,
                ctx_init=ctx_init,
                ctx_position=ctx_position,
                learned_cls=learned_cls,
                device=device,
            )
        )

        # ----------------------------------------------------
        # Freeze CLIP encoders
        # ----------------------------------------------------
        self._freeze_backbone()

    @property
    def dtype(self):
        return (
            self.image_encoder
            .conv1
            .weight
            .dtype
        )

    @property
    def get_txt_feats(self):
        return self.text_feats

    def get_preprocess(self):
        return self.preprocess

    def _freeze_backbone(self):
        """
        Freeze both CLIP encoders.
        Only PromptLearner parameters remain trainable.
        """

        for p in (
            self.image_encoder
            .parameters()
        ):
            p.requires_grad_(False)

        for p in (
            self.transformer
            .parameters()
        ):
            p.requires_grad_(False)

        for p in (
            self.token_embedding
            .parameters()
        ):
            p.requires_grad_(False)

        for p in (
            self.ln_final
            .parameters()
        ):
            p.requires_grad_(False)

        if isinstance(
            self.text_projection,
            nn.Parameter,
        ):
            self.text_projection.requires_grad_(
                False
            )

    # ========================================================
    # Text Encoder
    # ========================================================

    def encode_text(
        self,
        prompts,
        tokenized_prompts,
    ):
        """
        Args:
            prompts:
                [C, 77, D_text]

            tokenized_prompts:
                [C, 77]

        Returns:
            text_features:
                [C, D]
        """

        x = (
            prompts
            + self.positional_embedding
            .type(self.dtype)
        )

        x = x.permute(
            1, 0, 2
        )

        x = self.transformer(
            x
        )

        x = x.permute(
            1, 0, 2
        )

        x = self.ln_final(
            x
        ).type(
            self.dtype
        )

        eot_idx = (
            tokenized_prompts
            .argmax(dim=-1)
        )

        batch_idx = torch.arange(
            x.shape[0],
            device=x.device,
        )

        text_features = (
            x[
                batch_idx,
                eot_idx,
            ]
            @ self.text_projection
        )

        text_features = F.normalize(
            text_features,
            p=2,
            dim=-1,
        )

        return text_features

    # ========================================================
    # Standard Image Encoder
    # ========================================================

    @torch.no_grad()
    def encode_image_standard(
        self,
        images,
    ):
        """
        Standard frozen CLIP visual encoding.

        Returns:
            image_features: [B, D]
        """

        image_features = (
            self.image_encoder(
                images
            )
        )

        image_features = F.normalize(
            image_features,
            p=2,
            dim=-1,
        )

        return image_features

    # ========================================================
    # Gap-aware Visual Token Reweighting
    # ========================================================

    @torch.no_grad()
    def encode_image_with_token_reweighting(
        self,
        images,
        text_features,
        candidate_mask_v,
        rho=0.5,
        clamp_tail=True,
    ):
        """
        CART visual token reweighting.

        candidate_mask_v:
            [B, C]
            candidate_mask_v[i,k] > 0
            iff k in C_v^{*,i}.

        Returns
        -------
        image_features:
            refined visual embedding [B,D]

        token_weights:
            omega_{i,n} [B,N]

        relevance:
            r^+_{i,n} [B,N]

        head_mask:
            Top-rho indicator [B,N]

        r_minus:
            CLS projection coefficient [B,N]
        """

        visual = self.image_encoder

        # ----------------------------------------------------
        # 1. Patch embedding
        # ----------------------------------------------------
        x = visual.conv1(
            images
        )

        x = x.reshape(
            x.shape[0],
            x.shape[1],
            -1,
        )

        x = x.permute(
            0, 2, 1
        )

        B, N, C_hidden = x.shape

        # ----------------------------------------------------
        # 2. CLS token
        # ----------------------------------------------------
        cls_token = (
            visual.class_embedding
            .to(x.dtype)
        )

        cls_token = (
            cls_token
            + torch.zeros(
                B,
                1,
                C_hidden,
                dtype=x.dtype,
                device=x.device,
            )
        )

        x = torch.cat(
            [
                cls_token,
                x,
            ],
            dim=1,
        )

        x = (
            x
            + visual.positional_embedding
            .to(x.dtype)
        )

        x = visual.ln_pre(
            x
        )

        # OpenAI CLIP transformer:
        # [sequence, batch, channel]
        x = x.permute(
            1, 0, 2
        )

        # ----------------------------------------------------
        # 3. H^{v,(L-1)}
        # ----------------------------------------------------
        blocks = (
            visual
            .transformer
            .resblocks
        )

        for block in blocks[:-1]:
            x = block(x)

        x_pen = x.permute(
            1, 0, 2
        )

        cls_pen = x_pen[
            :,
            0,
            :
        ]

        patch_hidden = x_pen[
            :,
            1:,
            :
        ]

        # ----------------------------------------------------
        # 4. Project patch tokens into cross-modal space
        #
        # e^v_{i,n} =
        # Norm(Project(h^{L-1}_{i,n}))
        # ----------------------------------------------------
        patch_crossmodal = (
            visual.ln_post(
                patch_hidden
            )
        )

        if visual.proj is not None:
            patch_crossmodal = (
                patch_crossmodal
                @ visual.proj
            )

        patch_crossmodal = F.normalize(
            patch_crossmodal,
            p=2,
            dim=-1,
        )

        # Visual token selection is training-free.
        # Detach learned text features for this branch.
        text_anchor = F.normalize(
            text_features.detach(),
            p=2,
            dim=-1,
        )

        # ----------------------------------------------------
        # 5. Token-text similarity
        #
        # s_{i,n,k}
        # ----------------------------------------------------
        similarity = torch.einsum(
            "bnd,kd->bnk",
            patch_crossmodal,
            text_anchor,
        )

        candidate_mask_v = (
            candidate_mask_v
            .to(
                device=similarity.device
            )
            > 0
        )

        # Candidate set should not be empty.
        # Fallback: all classes.
        empty_candidate = (
            candidate_mask_v
            .sum(dim=1)
            == 0
        )

        if empty_candidate.any():
            candidate_mask_v = (
                candidate_mask_v
                .clone()
            )

            candidate_mask_v[
                empty_candidate
            ] = True

        # ----------------------------------------------------
        # 6. r^+_{i,n}
        #
        # max over C_v^{*,i}
        # ----------------------------------------------------
        masked_similarity = (
            similarity
            .masked_fill(
                ~candidate_mask_v
                .unsqueeze(1),
                float("-inf"),
            )
        )

        relevance = (
            masked_similarity
            .max(dim=-1)
            .values
        )

        # ----------------------------------------------------
        # 7. Top-rho head tokens
        # ----------------------------------------------------
        if rho <= 0:
            raise ValueError(
                "rho must be > 0."
            )

        if rho <= 1.0:
            num_head = max(
                1,
                int(round(rho * N)),
            )

        else:
            num_head = min(
                N,
                int(rho),
            )

        head_idx = torch.topk(
            relevance,
            k=num_head,
            dim=1,
            largest=True,
            sorted=False,
        ).indices

        head_mask = torch.zeros(
            B,
            N,
            dtype=torch.bool,
            device=x.device,
        )

        head_mask.scatter_(
            1,
            head_idx,
            True,
        )

        # ----------------------------------------------------
        # 8. r^-_{i,n}
        #
        # scalar projection coefficient onto CLS direction
        # ----------------------------------------------------
        numerator = torch.einsum(
            "bnc,bc->bn",
            patch_hidden,
            cls_pen,
        )

        denominator = (
            cls_pen
            .pow(2)
            .sum(
                dim=-1,
                keepdim=True,
            )
            .clamp_min(1e-6)
        )

        r_minus = (
            numerator
            / denominator
        )

        if clamp_tail:
            r_minus = (
                r_minus.clamp(
                    min=0.0,
                    max=1.0,
                )
            )

        # ----------------------------------------------------
        # 9. Adaptive reweighting
        #
        # head: 1 + r^+
        # tail: 1 - r^-
        # ----------------------------------------------------
        r_plus_weight = (
            relevance.clamp(
                min=0.0,
                max=1.0,
            )
        )

        head_weight = (
            1.0
            + r_plus_weight
        )

        tail_weight = (
            1.0
            - r_minus
        )

        token_weights = torch.where(
            head_mask,
            head_weight,
            tail_weight,
        )

        # ----------------------------------------------------
        # 10. Reweight patch hidden states
        # ----------------------------------------------------
        weighted_patch_hidden = (
            patch_hidden
            * token_weights
            .unsqueeze(-1)
        )

        x_weighted = torch.cat(
            [
                cls_pen.unsqueeze(1),
                weighted_patch_hidden,
            ],
            dim=1,
        )

        x_weighted = (
            x_weighted
            .permute(
                1, 0, 2
            )
        )

        # ----------------------------------------------------
        # 11. Final L-th transformer block
        # ----------------------------------------------------
        x_final = blocks[-1](
            x_weighted
        )

        x_final = x_final.permute(
            1, 0, 2
        )

        # ----------------------------------------------------
        # 12. Refined CLS embedding
        # ----------------------------------------------------
        cls_final = x_final[
            :,
            0,
            :
        ]

        cls_final = (
            visual.ln_post(
                cls_final
            )
        )

        if visual.proj is not None:
            cls_final = (
                cls_final
                @ visual.proj
            )

        image_features = F.normalize(
            cls_final,
            p=2,
            dim=-1,
        )

        return (
            image_features,
            token_weights,
            relevance,
            head_mask,
            r_minus,
            patch_crossmodal,
        )

    # ========================================================
    # Main Forward
    # ========================================================

    def forward(
        self,
        images,
        candidate_mask_v=None,
        use_token_reweighting=False,
        token_rho=0.5,
        features=False,
        return_extra=False,
    ):
        """
        CART proxy forward.

        Parameters
        ----------
        images:
            [B,3,H,W]

        candidate_mask_v:
            [B,C].
            Nonzero positions define C_v^{*,i}.

        use_token_reweighting:
            False:
                standard frozen CLIP visual branch.

            True:
                robust-set conditioned token reweighting.

        token_rho:
            Top-rho ratio or explicit token count.

        features:
            False:
                return logits only.

            True:
                return:
                    logits,
                    image_features,
                    text_features

        return_extra:
            additionally return token diagnostics.

        Notes
        -----
        No training loss is computed inside forward().
        """

        # ----------------------------------------------------
        # 1. Current learnable text features
        # ----------------------------------------------------
        prompts = (
            self.prompt_learner()
        )

        tokenized_prompts = (
            self.prompt_learner
            .tokenized_prompts
        )

        text_features = (
            self.encode_text(
                prompts,
                tokenized_prompts,
            )
        )

        self.text_feats = (
            text_features
        )

        # ----------------------------------------------------
        # 2. Image branch
        # ----------------------------------------------------
        if use_token_reweighting:

            if candidate_mask_v is None:
                raise ValueError(
                    "candidate_mask_v must be "
                    "provided when "
                    "use_token_reweighting=True."
                )

            (
                image_features,
                token_weights,
                token_relevance,
                head_mask,
                tail_projection,
                image_tokens,
            ) = (
                self
                .encode_image_with_token_reweighting(
                    images=images,
                    text_features=text_features,
                    candidate_mask_v=candidate_mask_v,
                    rho=token_rho,
                )
            )

        else:
            image_features = (
                self.encode_image_standard(
                    images
                )
            )

            token_weights = None
            token_relevance = None
            head_mask = None
            tail_projection = None
            image_tokens = None

        # ----------------------------------------------------
        # 3. Proxy logits
        # ----------------------------------------------------
        logits = (
            self.logit_scale.exp()
            * image_features
            @ text_features.t()
        )

        # ----------------------------------------------------
        # 4. Main return
        # ----------------------------------------------------
        if features:
            out = (
                logits,
                image_features,
                text_features,
            )
        else:
            out = logits

        # ----------------------------------------------------
        # 5. Optional diagnostics
        # ----------------------------------------------------
        if return_extra:

            extra = {
                "text_features":
                    text_features,

                "image_features":
                    image_features,

                "token_weights":
                    token_weights,

                "token_relevance":
                    token_relevance,

                "head_mask":
                    head_mask,

                "tail_projection":
                    tail_projection,

                "image_tokens":
                    image_tokens,
            }

            return (
                out,
                extra,
            )

        return out


# ============================================================
# Loader
# ============================================================

def get_load_clip_tuning_model(
    clip_arch,
    classnames,
    device,
    n_ctx=8,
    ctx_position="end",
    ctx_init=None,
    load=False,
    learned_cls=False,
    dtype=torch.float32,
    ckpt=None,
    ckpt_path=None,
):
    """
    Build CART CLIP prompt-learning proxy.

    Recommended:
        batch-wise prompt tuning is NOT used.

    Example:
        model, preprocess = get_load_clip_tuning_model(
            clip_arch="ViT-B/32",
            classnames=classes,
            device=device,
            n_ctx=8,
            ctx_init="A_picture_of_a",
            ctx_position="end",
        )
    """

    model = ClipTuningModel(
        clip_arch=clip_arch,
        classnames=classnames,
        n_ctx=n_ctx,
        ctx_init=ctx_init,
        ctx_position=ctx_position,
        learned_cls=learned_cls,
        device=device,
        dtype=dtype,
    )

    preprocess = (
        model.get_preprocess()
    )

    if not load:
        return (
            model,
            preprocess,
        )

    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------
    if ckpt is None:

        if ckpt_path is None:
            raise ValueError(
                "When load=True, provide "
                "either ckpt or ckpt_path."
            )

        ckpt = torch.load(
            ckpt_path,
            map_location=device,
        )

    state = None

    if "prompt_state" in ckpt:
        state = ckpt[
            "prompt_state"
        ]

    elif "model_state" in ckpt:
        state = ckpt[
            "model_state"
        ]

    elif "state_dict" in ckpt:
        state = ckpt[
            "state_dict"
        ]

    if state is None:
        raise KeyError(
            "Checkpoint contains no supported "
            "prompt state key: "
            "'prompt_state', "
            "'model_state', or "
            "'state_dict'."
        )

    # If full model state was saved,
    # try to strip prompt_learner prefix.
    if any(
        key.startswith(
            "prompt_learner."
        )
        for key in state.keys()
    ):
        prompt_state = {
            key.replace(
                "prompt_learner.",
                "",
                1,
            ): value
            for key, value in state.items()
            if key.startswith(
                "prompt_learner."
            )
        }
    else:
        prompt_state = state

    missing, unexpected = (
        model.prompt_learner
        .load_state_dict(
            prompt_state,
            strict=False,
        )
    )

    if missing or unexpected:
        print(
            "[Prompt load] "
            f"missing={missing}, "
            f"unexpected={unexpected}"
        )
    else:
        print(
            "[Prompt load] "
            "loaded successfully."
        )

    return (
        model,
        preprocess,
    )


# # ============================================================
# # Optional external losses
# # ============================================================

# def proxy_class_balance_loss(
#     proxy_logits,
#     eps=1e-8,
# ):
#     """
#     ell_CB =
#         sum_k p_bar_k log p_bar_k
#     """

#     probs = F.softmax(
#         proxy_logits,
#         dim=-1,
#     )

#     p_bar = probs.mean(
#         dim=0
#     )

#     return (
#         p_bar
#         * torch.log(
#             p_bar + eps
#         )
#     ).sum()


# def mixmodal_contrastive_losses(
#     image_features,
#     text_features,
#     candidate_mask_v,
#     tau=0.07,
#     standard_infonce=True,
# ):
#     """
#     External batch-level losses.

#     candidate_mask_v[i,k] > 0
#         iff k in C_v^{*,i}.

#     Returns:
#         loss_cls
#         loss_delta
#     """

#     image_features = F.normalize(
#         image_features,
#         p=2,
#         dim=-1,
#     )

#     text_features = F.normalize(
#         text_features,
#         p=2,
#         dim=-1,
#     )

#     candidate_mask_v = (
#         candidate_mask_v
#         .to(image_features.device)
#         > 0
#     )

#     if (
#         candidate_mask_v
#         .sum(dim=1)
#         .eq(0)
#         .any()
#     ):
#         raise RuntimeError(
#             "Empty C_v^* encountered."
#         )

#     negative_mask = (
#         ~candidate_mask_v
#     )

#     # --------------------------------------------------------
#     # Image-text similarities
#     # --------------------------------------------------------
#     logits_it = (
#         image_features
#         @ text_features.t()
#     ) / tau

#     positive_logits = (
#         logits_it.masked_fill(
#             ~candidate_mask_v,
#             float("-inf"),
#         )
#     )

#     log_positive = (
#         torch.logsumexp(
#             positive_logits,
#             dim=1,
#         )
#     )

#     # --------------------------------------------------------
#     # L_CLS
#     # --------------------------------------------------------
#     if standard_infonce:
#         log_cls_denominator = (
#             torch.logsumexp(
#                 logits_it,
#                 dim=1,
#             )
#         )

#     else:
#         negative_logits = (
#             logits_it.masked_fill(
#                 ~negative_mask,
#                 float("-inf"),
#             )
#         )

#         log_cls_denominator = (
#             torch.logsumexp(
#                 negative_logits,
#                 dim=1,
#             )
#         )

#     loss_cls = -(
#         log_positive
#         - log_cls_denominator
#     ).mean()

#     # --------------------------------------------------------
#     # L_delta
#     # --------------------------------------------------------
#     logits_tt = (
#         text_features
#         @ text_features.t()
#     ) / tau

#     B, C = (
#         candidate_mask_v.shape
#     )

#     pair_mask = (
#         candidate_mask_v
#         .unsqueeze(2)
#         &
#         negative_mask
#         .unsqueeze(1)
#     )

#     logits_tt_batch = (
#         logits_tt
#         .unsqueeze(0)
#         .expand(
#             B,
#             -1,
#             -1,
#         )
#     )

#     pair_logits = (
#         logits_tt_batch
#         .masked_fill(
#             ~pair_mask,
#             float("-inf"),
#         )
#     )

#     log_delta_denominator = (
#         torch.logsumexp(
#             pair_logits.reshape(
#                 B,
#                 -1,
#             ),
#             dim=1,
#         )
#     )

#     loss_delta = -(
#         log_positive
#         - log_delta_denominator
#     ).mean()

#     return {
#         "loss_cls":
#             loss_cls,

#         "loss_delta":
#             loss_delta,
#     }
