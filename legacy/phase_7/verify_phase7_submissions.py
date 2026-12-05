import os
import zipfile
import json

test_cand_file = 'cs781_phase7_output/local_eval/test_candidate_ids.json'
with open(test_cand_file, 'r', encoding='utf-8') as f:
    valid_test_cands = set(json.load(f))

submission_dir = 'cs781_phase7_output/submissions'
archives = [
    'submission_exp1_baseline_top4_ft.zip',
    'submission_exp2_compulsory_lorma.zip',
    'submission_exp3_comparative_lora.zip',
    'submission_exp4_knowledge_distillation.zip',
    'submission_exp5_hierarchical_hybrid.zip',
    'submission_exp6_rslora.zip'
]

print(f'Checking {len(archives)} submission archives against {len(valid_test_cands)} valid test candidate IDs...')
for arc in archives:
    arc_path = os.path.join(submission_dir, arc)
    assert os.path.exists(arc_path), f'Missing {arc_path}'
    with zipfile.ZipFile(arc_path) as zf:
        namelist = zf.namelist()
        assert 'prediction.json' in namelist, f'Missing prediction.json in {arc}'
        pred = json.loads(zf.read('prediction.json').decode('utf-8'))
        assert len(pred) == 237, f'Expected 237 test queries, got {len(pred)} in {arc}'
        for qid, cands in pred.items():
            assert len(cands) == 7, f'Query {qid} does not have exactly 7 candidates in {arc}'
            assert len(set(cands)) == 7, f'Query {qid} has duplicates in {arc}'
            for c in cands:
                assert c in valid_test_cands, f'Unknown candidate ID {c} in {arc}'
    print(f'  [PASS] {arc} ({os.path.getsize(arc_path):,} bytes) is 100% valid!')

# Check root submission.zip
with zipfile.ZipFile('submission.zip') as zf:
    assert 'prediction.json' in zf.namelist()
    pred = json.loads(zf.read('prediction.json').decode('utf-8'))
    assert len(pred) == 237
print(f'  [PASS] Root submission.zip ({os.path.getsize("submission.zip"):,} bytes) is 100% valid!')
print('ALL VERIFICATIONS PASSED!')
