"""Post-hoc arithmetic audit of the existing 100M RPC/T64 comparison."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PATHS = {
    'rpc': ROOT / 'GLIM4_P_RPC_NATURAL_100M_FULL_LOOP_REPAIRED_RESULT_20260901.json',
    'tail': ROOT / 'GLIM4_P_RPC_TRANSFORMER_T64_TAIL_FALSIFIER_20260902_V1' /
            'GLIM4_P_RPC_TRANSFORMER_T64_TAIL_FALSIFIER_RESULT_20260902.json',
    'ownership': ROOT / 'GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_100M_RESULT_20260901.json',
}
EXPECTED_SHA = {
    'rpc': '80b9b9a657b4c39043d81d210aa6b3a9bc801e04ab9f0545fd82d7a3fedb190c',
    'tail': 'd09e3a5a9fb9f5474ed94ef0915e14849c4d88ca985fa470cdea928c37b7258d',
    'ownership': 'e9f7af5040d2ecf82e9852213fdd49b9cb4e2e51a68f56ba09af18a0cac8be3b',
}


def main():
    sha = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in PATHS.items()}
    assert sha == EXPECTED_SHA
    rpc, tail, own = (json.loads(PATHS[name].read_text(encoding='utf8'))
                      for name in ('rpc', 'tail', 'ownership'))
    assert rpc['status'] == 'FULL_LOOP_100M_PASS__MATCHED_OWNERSHIP_PENDING'
    assert not rpc['failed_gates'] and all(rpc['gates'].values())
    assert tail['passed'] and tail['verdict'] == 'SEALED_NEGATIVE_RPC_TRANSFORMER_QUALITY_100M'
    assert tail['rpc']['source_result_sha256'] == sha['rpc']
    assert own['implementation_pass'] and own['ownership']['passed']
    arm = rpc['scores']['D1_D2_LOG']
    n = arm['symbols']
    assert n == 200000
    assert sum(v['symbols'] for v in arm['category'].values()) == n
    assert sum(v['symbols'] for v in arm['role'].values()) == n
    assert math.isclose(math.fsum(v['loss_bits'] for v in arm['category'].values()),
                        arm['loss_bits'], abs_tol=1e-7)
    assert math.isclose(math.fsum(v['loss_bits'] for v in arm['role'].values()),
                        arm['loss_bits'], abs_tol=1e-7)
    rpc_bpc = tail['rpc']['common_prior_full_200000_bpc']
    tf_bpc = tail['transformer']['mean_common_prior_full_200000_bpc']
    gap = rpc_bpc - tf_bpc
    assert math.isclose(gap, tail['comparison']['rpc_minus_transformer_mean_bpc'], abs_tol=1e-12)
    oov = arm['category']['oov_word_characters']
    oov_total_bpc = oov['loss_bits'] / n
    native_oov_advantage = own['ownership']['true_gain_bpc_vs_best_control']
    output = {
        'kind': 'POST_HOC_100M_QUALITY_HEADROOM_ARITHMETIC',
        'source_sha256': sha,
        'same_tail_symbols': n,
        'rpc_common_prior_bpc': rpc_bpc,
        'transformer_two_seed_mean_common_prior_bpc': tf_bpc,
        'gap_bpc': gap,
        'oov_word_characters': oov['symbols'],
        'oov_word_loss_bits': oov['loss_bits'],
        'oov_word_loss_bpc_all_characters': oov_total_bpc,
        'oov_only_zero_loss_oracle_rpc_bpc': rpc_bpc-oov_total_bpc,
        'oov_only_zero_loss_oracle_residual_gap_bpc': gap-oov_total_bpc,
        'word_start_events': arm['role']['word_start']['symbols'],
        'if_gap_closed_only_at_word_start_bits_per_event':
            gap*n/arm['role']['word_start']['symbols'],
        'native_q_true_oov_gain_vs_best_control_bpc_on_oov': native_oov_advantage,
        'native_q_true_oov_gain_weighted_by_oov_characters_bpc_all':
            native_oov_advantage*oov['symbols']/n,
        'interpretation': 'OOV-only intervention leaving all other losses fixed cannot catch the T64 two-seed mean on this tail.',
    }
    assert output['oov_only_zero_loss_oracle_residual_gap_bpc'] > 0
    (HERE / 'RESULT.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
