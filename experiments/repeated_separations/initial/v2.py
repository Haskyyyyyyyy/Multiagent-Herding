import os,sys,time,multiprocessing as mp,warnings,random
from pathlib import Path
import numpy as np,pandas as pd
import run_v2_eval_suite as v
import herding_classifier_router_eval as e
warnings.filterwarnings("ignore",message="enable_nested_tensor.*")
save=Path('chunks'); save.mkdir(exist_ok=True)
args0=sys.argv[1:]; sys.argv=v.common(save,'classifier_topk',50,99150)[2:]
args=e.parse_args()
spec,=e.build_method_specs(args)
assert spec['kind']=='classifier_topk_target'
original_tokens=e.build_real_entity_tokens_for_herder
original_owners=e.predict_visibility_owners
router=e.ClassifierTopKTargetRouterPolicy
original_switch=router._p_collect
def nearest(summary,*p,**kw):
 dogs=np.asarray(summary["dog_positions"],dtype=np.float32).reshape(-1,2)
 part=summary["partition"]
 groups=np.asarray(part.get("outlier_group_centroids",[]),dtype=np.float32).reshape(-1,2)
 if len(groups)==0: groups=np.asarray(part.get("outlier_positions",[]),dtype=np.float32).reshape(-1,2)
 return np.argmin(np.linalg.norm(groups[:,None,:]-dogs[None,:,:],axis=2),axis=1)
def geometric(self,env,obs):
 self._observe_classifier_only(env,obs)
 owners=self.role_encoder.latest_visibility_owners(env)
 assert owners is not None
 self.last_p_collect=np.isin(np.arange(len(obs)),owners).astype(np.float32)
 self.last_p_collect_step=int(env.step_count)
 return self.last_p_collect

def build():
    method_spec=spec
    policy = e.ClassifierTopKTargetRouterPolicy(
        classifier_script=args.router_classifier_script,
        classifier_run_dir=args.router_classifier_run_dir,
        drive_ckpt=args.router_drive_ckpt,
        collect_ckpt=args.router_collect_ckpt,
        device=method_spec["device"],
        role_encoder_kind=args.classifier_topk_role_encoder_kind,
        real_classifier_ckpt=args.real_classifier_ckpt,
        real_classifier_compat_mode=args.classifier_topk_real_classifier_compat_mode,
        real_classifier_latent_dim=args.classifier_topk_real_classifier_latent_dim,
        real_classifier_outlier_visibility_radius=args.classifier_topk_real_classifier_outlier_visibility_radius,
        real_classifier_outlier_visibility_mode=args.classifier_topk_real_classifier_outlier_visibility_mode,
        real_classifier_learned_visibility_ckpt=args.classifier_topk_real_classifier_learned_visibility_ckpt,
        real_classifier_visibility_owner_ablation=args.classifier_topk_real_classifier_visibility_owner_ablation,
        real_classifier_sort_visible_outliers_by_distance=args.classifier_topk_real_classifier_sort_visible_outliers_by_distance,
        budget_mode=args.classifier_topk_budget_mode,
        p_collect_threshold=args.classifier_topk_p_collect_threshold,
        p_collect_logit_scale=args.classifier_topk_p_collect_logit_scale,
        p_collect_bias=args.classifier_topk_p_collect_bias,
        no_classifier_p_collect=args.classifier_topk_no_classifier_p_collect,
        p_collect_margin_threshold=args.classifier_topk_p_collect_margin_threshold,
        classifier_update_period=args.classifier_topk_classifier_update_period,
        role_decode=args.classifier_topk_role_decode,
        pca_decoder_ref_steps=args.classifier_topk_pca_decoder_ref_steps,
        pca_decoder_stride=args.classifier_topk_pca_decoder_stride,
        gate_mode=args.classifier_topk_gate_mode,
        gate_threshold=args.classifier_topk_gate_threshold,
        gate_collect_if=args.classifier_topk_gate_collect_if,
        gate_collect_p=args.classifier_topk_gate_collect_p,
        gate_lock_initial=args.classifier_topk_gate_lock_initial,
        max_collect=args.classifier_topk_max_collect,
        min_drive_herders=args.classifier_topk_min_drive_herders,
        classifier_shuffle=args.classifier_topk_classifier_shuffle,
        classifier_shuffle_start_step=args.classifier_topk_classifier_shuffle_start_step,
        score_mode=args.classifier_topk_score_mode,
        scorer_ckpt=args.classifier_topk_scorer_ckpt,
        gate_scorer_ckpt=args.classifier_topk_gate_scorer_ckpt,
        gate_feature_profile=args.classifier_topk_gate_feature_profile,
        dedup_keep=args.classifier_topk_dedup_keep,
        option_hold_steps=args.classifier_topk_option_hold_steps,
        hold_until_complete=args.classifier_topk_hold_until_complete,
        collect_once_after_complete=args.classifier_topk_collect_once_after_complete,
        collect_once_min_confidence=args.classifier_topk_collect_once_min_confidence,
        collect_complete_dist=args.classifier_topk_collect_complete_dist,
        max_lock_steps=args.classifier_topk_max_lock_steps,
        target_conditioned_collect=args.classifier_topk_target_conditioned_collect,
        mask_drive_outlier_inputs=args.mask_drive_outlier_inputs,
        noinfo_sample_ablation=args.classifier_topk_noinfo_sample_ablation,
    )
    return policy
