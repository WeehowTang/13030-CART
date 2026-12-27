import torch
import torch.nn.functional as F


def proxy_class_balance_loss(
    proxy_logits: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Proxy-side class-balance regularization.

    ell_CB = sum_k p_bar_k log(p_bar_k)

    Args:
        proxy_logits:
            [B, C] proxy logits.

    Returns:
        Scalar class-balance loss.
    """
    probs = F.softmax(
        proxy_logits,
        dim=-1,
    )

    p_bar = probs.mean(
        dim=0
    )

    loss_cb = (
        p_bar
        * torch.log(
            p_bar + eps
        )
    ).sum()

    return loss_cb


def mixmodal_contrastive_losses(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    candidate_mask_v: torch.Tensor,
    tau: float = 1.0,
    standard_infonce: bool = True,
):
    """
    Mix-modal Contrastive Learning over robust candidate sets C_v^*.

    Args:
        image_features:
            [B, D] refined visual features \\bar{e}_i^v.

        text_features:
            [C, D] learned textual class embeddings \\dot{e}_k^t.

        candidate_mask_v:
            [B, C] bool/float mask.
            candidate_mask_v[i, k] > 0 iff
            k belongs to C_v^{*,i}.

        tau:
            Contrastive temperature.

        standard_infonce:
            True:
                L_CLS uses standard multi-positive InfoNCE:
                    positives / all classes

            False:
                L_CLS follows the manuscript form:
                    positives / negatives only

    Returns:
        dict:
            {
                "loss_cls": ...,
                "loss_delta": ...
            }
    """

    # ============================================================
    # 1. Normalize embeddings
    # ============================================================
    image_features = F.normalize(
        image_features,
        p=2,
        dim=-1,
    )

    text_features = F.normalize(
        text_features,
        p=2,
        dim=-1,
    )

    candidate_mask_v = (
        candidate_mask_v
        .to(image_features.device)
        > 0
    )

    if (
        candidate_mask_v
        .sum(dim=1)
        .eq(0)
        .any()
    ):
        raise RuntimeError(
            "Empty robust candidate set C_v^* encountered."
        )

    negative_mask = (
        ~candidate_mask_v
    )

    # ============================================================
    # 2. Image-text similarity
    #
    # < e_v , e_t > / tau
    # ============================================================
    logits_it = (
        image_features
        @ text_features.t()
    ) / tau                                        # [B, C]

    # ============================================================
    # 3. Positive term
    #
    # sum_{k in C_v^*}
    # exp(<e_v, e_t^k>/tau)
    #
    # implemented in log-space
    # ============================================================
    positive_logits = (
        logits_it.masked_fill(
            ~candidate_mask_v,
            float("-inf"),
        )
    )

    log_positive = torch.logsumexp(
        positive_logits,
        dim=1,
    )                                              # [B]

    # ============================================================
    # 4. L_CLS
    # ============================================================
    if standard_infonce:
        # Recommended multi-positive InfoNCE:
        #
        # numerator:
        #   candidate classes
        #
        # denominator:
        #   all classes
        log_cls_denominator = (
            torch.logsumexp(
                logits_it,
                dim=1,
            )
        )

    else:
        # Exact manuscript form:
        #
        # denominator:
        #   j not in C_v^*
        negative_logits = (
            logits_it.masked_fill(
                ~negative_mask,
                float("-inf"),
            )
        )

        log_cls_denominator = (
            torch.logsumexp(
                negative_logits,
                dim=1,
            )
        )

    loss_cls = -(
        log_positive
        - log_cls_denominator
    ).mean()

    # ============================================================
    # 5. L_delta
    #
    # numerator:
    #   matched image-text candidate semantics
    #
    # denominator:
    #   text-text inter-class similarity
    #
    # sum_{k in C_v^*}
    # sum_{j not in C_v^*}
    # exp(<e_t^j,e_t^k>/tau)
    # ============================================================
    logits_tt = (
        text_features
        @ text_features.t()
    ) / tau                                        # [C, C]

    B, C = (
        candidate_mask_v.shape
    )

    # k in C_v^*
    candidate_k_mask = (
        candidate_mask_v
        .unsqueeze(2)
    )                                              # [B,C,1]

    # j not in C_v^*
    negative_j_mask = (
        negative_mask
        .unsqueeze(1)
    )                                              # [B,1,C]

    pair_mask = (
        candidate_k_mask
        & negative_j_mask
    )                                              # [B,C,C]

    logits_tt_batch = (
        logits_tt
        .unsqueeze(0)
        .expand(
            B,
            -1,
            -1,
        )
    )

    pair_logits = (
        logits_tt_batch
        .masked_fill(
            ~pair_mask,
            float("-inf"),
        )
    )

    log_delta_denominator = (
        torch.logsumexp(
            pair_logits.reshape(
                B,
                -1,
            ),
            dim=1,
        )
    )                                              # [B]

    loss_delta = -(
        log_positive
        - log_delta_denominator
    ).mean()

    return {
        "loss_cls":
            loss_cls,

        "loss_delta":
            loss_delta,
    }

# def soft_distillation_loss(
#     student_logits: torch.Tensor,
#     teacher_logits: torch.Tensor,
#     T: float = 1.2,
# ) -> torch.Tensor:
#     """
#     Soft KL distillation between logits.

#     L_KD =
#         T^2 * KL(
#             sg(p_teacher^T)
#             ||
#             p_student^T
#         )

#     Args:
#         student_logits:
#             [B, C] student logits to optimize.

#         teacher_logits:
#             [B, C] teacher / merged logits.

#         T:
#             Distillation temperature.
#     """

#     # --------------------------------------------------------
#     # Teacher
#     # --------------------------------------------------------
#     teacher_soft = F.softmax(
#         teacher_logits.detach() / T,
#         dim=1,
#     )

#     # --------------------------------------------------------
#     # Student
#     # --------------------------------------------------------
#     student_log_soft = F.log_softmax(
#         student_logits / T,
#         dim=1,
#     )

#     # --------------------------------------------------------
#     # KL(
#     #   teacher || student
#     # )
#     # --------------------------------------------------------
#     loss_kd = F.kl_div(
#         student_log_soft,
#         teacher_soft,
#         reduction="batchmean",
#     )

#     return loss_kd * (T ** 2)
def information_max_loss(
    logits: torch.Tensor,
    tau: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Information Maximization regularization.

    L_IM = H(Y|X) - H(Y)

    where:
        H(Y|X):
            encourages confident sample-wise predictions.

        H(Y):
            encourages a globally diverse / class-balanced prediction.

    Args:
        logits:
            [B, C] proxy logits.

        tau:
            Softmax temperature.

        eps:
            Numerical stability.

    Returns:
        Scalar IM loss.
    """

    # ========================================================
    # Prediction distribution
    # ========================================================
    p = F.softmax(
        logits / tau,
        dim=1,
    ).clamp_min(eps)

    # ========================================================
    # Conditional entropy
    #
    # H(Y|X)
    # ========================================================
    cond_ent = -torch.mean(
        torch.sum(
            p * torch.log(p),
            dim=1,
        )
    )

    # ========================================================
    # Marginal entropy
    #
    # H(Y)
    # ========================================================
    marginal = p.mean(
        dim=0
    )

    marg_ent = -torch.sum(
        marginal
        * torch.log(
            marginal + eps
        )
    )

    # ========================================================
    # Information Maximization
    #
    # minimize:
    # H(Y|X) - H(Y)
    # ========================================================
    loss_im = (
        cond_ent
        - marg_ent
    )

    return loss_im

# ablation
# def cart_proxy_objective(
#     proxy_logits: torch.Tensor,
#     image_features: torch.Tensor,
#     text_features: torch.Tensor,
#     candidate_mask_v: torch.Tensor,

#     tau: float = 0.07,
#     lambda_v: float = 0.5,

#     # IM regularization
#     lambda_im: float = 1.0,
#     im_tau: float = 1.0,

#     standard_infonce: bool = True,
# ):
#     """
#     Full proxy-side CART objective:

#         L_CART =
#             L_CLS
#             + lambda_v * (
#                 L_delta
#                 + ell_CB
#             )
#             + lambda_im * L_IM

#     where:

#         L_IM =
#             H(Y|X) - H(Y)

#     Returns:
#         total_loss, loss_dict
#     """

#     # ========================================================
#     # 1. Mix-modal contrastive losses
#     # ========================================================
#     mix_losses = mixmodal_contrastive_losses(
#         image_features=image_features,
#         text_features=text_features,
#         candidate_mask_v=candidate_mask_v,
#         tau=tau,
#         standard_infonce=standard_infonce,
#     )

#     loss_cls = mix_losses[
#         "loss_cls"
#     ]

#     loss_delta = mix_losses[
#         "loss_delta"
#     ]

#     # ========================================================
#     # 2. Class-balance loss
#     # ========================================================
#     loss_cb = proxy_class_balance_loss(
#         proxy_logits
#     )

#     # ========================================================
#     # 3. Information Maximization
#     # ========================================================
#     loss_im = information_max_loss(
#         logits=proxy_logits,
#         tau=im_tau,
#     )

#     # ========================================================
#     # 4. Total objective  loss_cls+
#     # ========================================================
#     total_loss = (
#         lambda_v
#         * (
#             loss_delta
#         )
#         + 2.5*loss_im
#     )

#     # ========================================================
#     # 5. Logging
#     # ========================================================
#     loss_dict = {
#         "loss_total":
#             total_loss,

#         "loss_cls":
#             loss_cls,

#         "loss_delta":
#             loss_delta,

#         "loss_cb":
#             loss_cb,

#         "loss_im":
#             loss_im,
#     }

#     return (
#         total_loss,
#         loss_dict,
#     )
def cart_proxy_objective(
    proxy_logits: torch.Tensor,
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    candidate_mask_v: torch.Tensor,

    # merged-logits distillation
    merged_logits: torch.Tensor = None,

    tau: float = 0.07,
    lambda_v: float = 0.5,
    lambda_kd: float = 1.0,
    kd_T: float = 1.2,

    standard_infonce: bool = True,
):
    """
    Full proxy-side CART objective:

        L_CART =
            L_CLS
            + lambda_v * (
                L_delta
                + ell_CB
            )
            + lambda_kd * L_KD

    where

        L_KD =
            T^2 * KL(
                sg(p_merge^T)
                ||
                p_proxy^T
            )

    Args:
        proxy_logits:
            [B, C] current proxy logits.

        image_features:
            [B, D] refined visual features.

        text_features:
            [C, D] learned textual embeddings.

        candidate_mask_v:
            [B, C] robust candidate mask.

        merged_logits:
            [B, C] merged teacher logits.
            Should normally be detached before / inside KD.

        tau:
            Contrastive temperature.

        lambda_v:
            Weight for L_delta + L_CB.

        lambda_kd:
            Weight for merged-logits distillation.

        kd_T:
            Distillation temperature.

    Returns:
        total_loss, loss_dict
    """

    # ========================================================
    # 1. Mix-modal contrastive losses
    # ========================================================
    mix_losses = mixmodal_contrastive_losses(
        image_features=image_features,
        text_features=text_features,
        candidate_mask_v=candidate_mask_v,
        tau=tau,
        standard_infonce=standard_infonce,
    )

    loss_cls = mix_losses[
        "loss_cls"
    ]

    loss_delta = mix_losses[
        "loss_delta"
    ]

    # ========================================================
    # 2. Class balance
    # ========================================================
    loss_cb = proxy_class_balance_loss(
        proxy_logits
    )

    # ========================================================
    # 3. Merged-logits soft distillation
    # ========================================================
    if merged_logits is not None:

        loss_kd = soft_distillation_loss(
            student_logits=proxy_logits,
            teacher_logits=merged_logits,
            T=kd_T,
        )

    else:

        loss_kd = (
            proxy_logits.sum()
            * 0.0
        )

    # ========================================================
    # 4. Total CART objective
    # ========================================================
    total_loss = (
        loss_cls  + loss_kd
        + lambda_v
        * (
            loss_delta
            + loss_cb
        )
       
    )

    # ========================================================
    # 5. Logging
    # ========================================================
    loss_dict = {
        "loss_total":
            total_loss,

        "loss_cls":
            loss_cls,

        "loss_delta":
            loss_delta,

        "loss_cb":
            loss_cb,

        "loss_kd":
            loss_kd,
    }

    return (
        total_loss,
        loss_dict,
    )
