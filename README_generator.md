# 가장 안전한 60.82 기준 모델 패키지 생성기

이 ZIP은 실제 full package가 아니라, 소영님 PC의 원본 파일을 모아서 `portable_baseline_60_82_safe_package.zip`을 만드는 생성기입니다.

## 실행

```bat
cd /d D:\soyoung\CAD_INTERFACE_PAIR
call _activate_cad_env.bat
python make_safe_package_60_82.py --overwrite
```

생성 결과:

```text
D:\soyoung\CAD_INTERFACE_PAIR\portable_baseline_60_82_safe_package
D:\soyoung\CAD_INTERFACE_PAIR\portable_baseline_60_82_safe_package.zip
```

## 생성되는 안전 패키지에 포함되는 것

- 학습 코드: `code/gnn`
- 필요 pair JSON: `data/pairs`
- 상대 경로 manifest: `data/manifest/graph_manifest_relative.csv`
- 실제 graph `.pt`: `data/graphs`
- 기존 60.82 기준 결과: `outputs_reference`
  - `best_model.pt`
  - `final_metrics.json`
  - `validation_predictions.csv`
  - `test_predictions.csv`
- 검산 스크립트
- 재학습 실행 bat
- README

## 원본 삭제 전 검증

생성된 `portable_baseline_60_82_safe_package.zip`을 다른 폴더에 풀고 다음 두 개가 성공해야 합니다.

```bat
run_reference_check.bat
run_retrain_all.bat
```

이 둘이 통과하기 전에는 원본 `D:\soyoung\cad_uvnet_pair`를 삭제하면 안 됩니다.
