# CAD_INTERFACE_PAIR

## 1. 고정 연구 파이프라인

최종 모델은 아래 순서를 유지한다.

```text
Input CAD Part Set
→ Same-assembly Candidate Pair Generation
→ B-Rep Raw Grid and Face-adjacency Graph
→ Face 10×10×7 UV Grid: points + normals + trimming mask
→ Edge 10×6 U Grid: points + tangents
→ Face 2D CNN + Edge 1D CNN
→ Shared Siamese GATv2 Encoder
→ Bidirectional Cross-Attention
→ Explicit Global Mean Graph Pooling
→ Part-pair Graph Representation
→ Interface Auxiliary Branch
   · Face–Face distance
   · Edge–Edge distance
   · Normal alignment
   · Tangent alignment
   · Label-free within-assembly rank features
→ Auxiliary MLP
→ Feature Fusion
→ MLP Classifier
→ Joint Compatibility Score
→ Candidate Pair Ranking
```

표형 분류기나 거리 특징만 사용하는 모델로 주 경로를 대체하지 않는다. 거리·정렬 특징은 UV-Net + GATv2 주 경로에 결합되는 보조 입력이다.

## 2. 독립 실행 기준

초기 압축 파일에는 사용자의 실제 Pair JSON과 대용량 그래프 텐서가 포함되어 있지 않다. 따라서 기존 프로젝트가 남아 있을 때 **한 번만** 데이터 복사를 실행해야 한다.

복사가 완료된 후에는 다음 자료가 모두 이 폴더 안에 저장된다.

```text
CAD_INTERFACE_PAIR/
├─ data/pairs/                    # train / validation / test JSON
├─ data/graphs/                   # 실제 UV-Net graph tensor
├─ data/manifest/graph_manifest.csv
├─ data/interface_features/       # 거리·정렬·순위 특징
├─ baseline_reference/
│  ├─ best_model.pt
│  ├─ final_metrics.json
│  └─ training_history.csv
├─ scripts/                       # 전처리·학습·평가 코드
├─ config/project_paths.json      # 프로젝트 내부 상대 경로만 사용
└─ outputs/
```

`setup_standalone_project.py`는 Pair JSON에 등장하는 부품의 그래프 파일만 `data\graphs`로 **물리 복사**한다. Manifest도 새 폴더 내부의 상대 경로로 다시 작성한다. 복사 완료 후 학습과 특징 생성 과정은 `D:\soyoung\cad_uvnet_pair`를 읽지 않는다.

Python, PyTorch, CUDA 환경은 프로젝트 데이터와 별개의 실행 환경이므로 기존 `cad_uvnet_env`를 사용한다.

## 3. 최초 한 번만 실행

압축을 다음 위치에 푼다.

```text
D:\soyoung\CAD_INTERFACE_PAIR
```

환경을 활성화한 뒤 다음 파일을 실행한다.

```bat
01_COPY_REQUIRED_DATA_ONCE.bat
```

또는 터미널에서 실행한다.

```bat
cd /d D:\soyoung\CAD_INTERFACE_PAIR
python scripts\setup_standalone_project.py --source_root D:\soyoung\cad_uvnet_pair
python scripts\verify_standalone_project.py
```

정상 완료 기준:

```text
STANDALONE SETUP DONE
VERIFICATION STATUS  : OK
External dependencies: 0
```

이 단계가 끝나면 기존 `cad_uvnet_pair`의 데이터 경로는 더 이상 필요하지 않다.

## 4. 인터페이스 특징 생성

```bat
02_BUILD_INTERFACE_FEATURES.bat
```

직접 실행 명령:

```bat
python scripts\build_interface_features.py --project_config config\project_paths.json --max_face_pairs 12 --max_edge_pairs 24
python scripts\check_interface_features.py --project_config config\project_paths.json
```

생성 파일:

```text
data\interface_features\train_interface_features.npz
data\interface_features\validation_interface_features.npz
data\interface_features\test_interface_features.npz
```

특징 계산에는 정답 label을 사용하지 않는다. 어셈블리 내 순위도 같은 split의 후보 거리·정렬값만 사용한다.

## 5. 전체 모델 학습

```bat
03_TRAIN_FULL_MODEL.bat
```

직접 실행 명령:

```bat
python scripts\train_cad_interface_pair.py --project_config config\project_paths.json --output_dir outputs\cad_interface_pair_full_v1 --epochs 60 --batch_size 8 --hidden_dim 128 --num_layers 3 --gat_heads 4 --cross_heads 4 --dropout 0.1 --lr 0.0003 --weight_decay 0.0001 --auxiliary_hidden_dim 128 --swap_probability 0.5 --threshold_metric acc --patience 10
```

기존 기준 체크포인트가 복사된 경우 다음 호환 가중치를 초기값으로 사용한다.

```text
Face CNN
Edge CNN
Shared Siamese GATv2
Cross-Attention
```

새 Auxiliary MLP와 최종 Feature Fusion 분류기는 새로 학습한다.

## 6. 독립성 재검사

```bat
04_VERIFY_STANDALONE.bat
```

검사는 다음 내용을 확인한다.

- 설정 파일의 모든 경로가 `CAD_INTERFACE_PAIR` 내부인지
- Pair JSON의 모든 body ID가 로컬 manifest에 존재하는지
- Manifest의 모든 그래프 텐서가 실제로 존재하는지
- 기존 `cad_uvnet_pair`를 가리키는 외부 그래프 경로가 없는지

## 7. 하이퍼파라미터 및 Ablation Study

```bat
python scripts\run_hp_search.py --project_config config\project_paths.json --epochs 60 --batch_size 8
```

```bat
python scripts\run_ablation_matrix.py --project_config config\project_paths.json --epochs 60 --batch_size 8
```

Ablation 옵션은 비교 실험용이다. 최종 모델의 고정 주 경로는 UV-Net raw grids → CNN → Shared Siamese GATv2 → Cross-Attention → Global Mean Graph Pooling → Interface Auxiliary Fusion → MLP 순서이다.

## 8. 78% 목표 해석

과거 약 78% 정확도는 거리·정렬·어셈블리 내 순위 특징을 사용한 진단용 표형 모델에서 확인된 값이다. 이 프로젝트는 해당 특징을 UV-Net + GATv2 주 경로에 보조적으로 결합한다.

따라서 78%는 목표값이며 실행 전 보장된 결과가 아니다. 최종 성능은 같은 어셈블리의 실제 joint / non-joint Test 결과로 판단한다.
