# portable_baseline_60_82_safe_package

이 패키지는 기준 모델 `uvnet_gatv2_type_fusion_full_v2`를 보존하기 위한 안전 패키지입니다.

## 포함 목적

이 패키지는 두 가지를 모두 보존합니다.

1. 기존 60.82% 결과 검산
2. 동일 입력 데이터로 기준 모델 재학습

## 주요 구성

```text
code/
  gnn/
    train_uvnet_gatv2_type_fusion_full.py
data/
  pairs/
    train_pairs.json
    validation_pairs.json
    test_pairs.json
  manifest/
    graph_manifest_relative.csv
  graphs/
    *.pt
outputs_reference/
  uvnet_gatv2_type_fusion_full_v2/
    best_model.pt
    final_metrics.json
    validation_predictions.csv
    test_predictions.csv
tools/
  preflight_check.py
  check_reference_metrics.py
  summarize_run.py
run_reference_check.bat
run_retrain_all.bat
run_all.bat
ENVIRONMENT_REFERENCE.txt
```
## 실행 환경

권장 환경

- Python 3.10
- PyTorch
- PyTorch Geometric
- CUDA 지원 GPU

환경 생성

```bat
conda env create -f environment.yml
conda activate cad_interface_pair_env


## 먼저 해야 하는 검사

압축을 푼 뒤 다음을 실행합니다.

```bat
run_reference_check.bat
```

이 파일은 학습하지 않고 기존 `test_predictions.csv`를 이용해 60.82% 결과를 다시 계산합니다.

기대 결과:

```text
Accuracy 약 60.82%
Precision 약 60.65%
Recall 약 61.68%
F1-score 약 61.16%
TP/TN/FP/FN = 1014 / 985 / 658 / 630
```

## 재학습 실행

```bat
run_retrain_all.bat
```

또는

```bat
run_all.bat
```

실행 내용:

1. 필수 파일 확인
2. Train/Validation/Test pair JSON 로드
3. graph_manifest_relative.csv 로드
4. graph .pt 파일 로드
5. 기준 모델 학습
6. Validation 기준 threshold 선택
7. Test 예측 결과 저장
8. threshold 0.5 기준 요약 생성

## 결과 위치

재학습 결과:

```text
outputs/uvnet_gatv2_type_fusion_full_v2_retrain
```

요약:

```text
outputs/uvnet_gatv2_type_fusion_full_v2_retrain/00_result_summary/summary.md
outputs/uvnet_gatv2_type_fusion_full_v2_retrain/00_result_summary/summary.json
outputs/uvnet_gatv2_type_fusion_full_v2_retrain/00_result_summary/metrics_at_threshold_0_5.csv
```

## 주의

재학습 결과는 GPU, CUDA, PyTorch, AMP, sampler, random seed의 영향으로 기존 60.82%와 소수점 단위 또는 그 이상 차이가 날 수 있습니다.

정확한 60.82% 결과 보존은 `outputs_reference`의 `test_predictions.csv`, `validation_predictions.csv`, `final_metrics.json`, `best_model.pt`로 수행합니다.

따라서 원본 프로젝트 폴더를 삭제하기 전에는 반드시 다음 두 가지가 성공해야 합니다.

```bat
run_reference_check.bat
run_retrain_all.bat
```

## 패키지 검증 결과

본 패키지는 독립 폴더에서 검증을 완료하였다.

검증 항목

✓ graph (.pt) 파일 23,029개 확인

✓ Train / Validation / Test pair 확인

✓ Reference Accuracy 60.8153%

✓ TP/TN/FP/FN = 1014 / 985 / 658 / 630

✓ run_reference_check.bat 정상 실행 확인


## Reference Performance

Threshold : 0.500

Accuracy : 60.8153%

Precision : 60.6459%

Recall : 61.6788%

F1-score : 61.1580%

AUC : 63.9564%