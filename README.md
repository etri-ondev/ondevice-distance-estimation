<h1 align="center">Monocular Distance Estimation of Visually Small Objects</h1>

<p align="center">
  영상에서 몇 픽셀만 차지하는 작은 표적을 탐지하고, 카메라 한 대로 거리를 추정하는 <b>SODTF + IAMDEM</b> 구현
</p>

<p align="center">
  <a href="https://doi.org/10.1109/ACCESS.2026.3703860"><img alt="Paper" src="https://img.shields.io/badge/IEEE%20Access-10.1109%2FACCESS.2026.3703860-00629B"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-AGPL--3.0-blue"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.9-3776AB">
  <img alt="PyTorch" src="https://img.shields.io/badge/pytorch-2.2-EE4C2C">
</p>

<p align="center">
  <img src="docs/assets/demo.gif" alt="표적이 1 m에서 20 m까지 멀어질 때 바운딩 박스 크기, 기준점, 추정 거리와 1픽셀 오차의 영향이 달라지는 과정" width="100%">
</p>

<p align="center"><sub>
  이 애니메이션은 실제 실험을 촬영한 영상이 아니라 논문에서 사용한 모형 차량을 대상으로 IAMDEM의 기하 모델을 바탕으로 제작한 시각 자료입니다. 표적이 멀어질수록 영상에서 차지하는 영역이 작아지고, 기준점의 1픽셀 오차가 거리 추정에 미치는 영향은 커집니다.
</sub></p>

## 개요

이 저장소에서는 IEEE Access 논문 [A Framework for Monocular Distance Estimation of Visually Small Objects Under Pixel-Sparse Conditions](https://doi.org/10.1109/ACCESS.2026.3703860)에서 제안한 방법의 구현 코드를 공개합니다. [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5)를 기반으로 하며, 모델 학습 및 검증, 객체 탐지, 탐지 결과와 카메라 보정값을 이용한 거리 추정, 배포용 모델 변환을 지원합니다.

멀리 있는 표적은 영상에서 몇 픽셀만 차지하기 때문에 바운딩 박스의 작은 위치 오차에도 추정 거리가 민감하게 달라집니다. 특히 박스 하단이 1~2픽셀만 어긋나도 기하 모델로 계산한 거리에 큰 오차가 발생할 수 있습니다. 이를 해결하기 위해 작은 표적 탐지와 거리 추정 방법을 함께 설계했습니다.

- **SODTF** (Small Object Detection Transformer Framework): 여러 분기에서 특징을 추출하고 self-attention을 통해 특징 맵 전체의 정보를 활용하여 작은 표적의 바운딩 박스를 안정적으로 예측합니다.
- **IAMDEM** (Inclined-Axis Monocular Distance Estimation Model): 카메라가 아래로 기울어진 설치 조건을 기하 모델에 반영하고, 바운딩 박스의 기준점을 보정하여 거리를 계산합니다.

논문의 두 시험 환경에서 거리 추정의 평균 절대 오차(MAE)는 각각 0.1528 m와 0.1052 m였습니다.

## 방법

### 전체 구조

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/framework-dark.png">
  <img src="docs/assets/framework-light.png" alt="카메라 영상에서 SODTF를 통한 표적 탐지, 기준점 보정, IAMDEM을 통한 표적의 위치 및 거리 계산으로 이어지는 전체 구조" width="100%">
</picture>

SODTF는 카메라 영상 한 장에서 표적을 탐지하여 바운딩 박스를 생성합니다. IAMDEM은 박스에서 기준점을 정한 뒤 표적의 지면 좌표와 거리를 계산합니다. 별도의 깊이 추정 네트워크 없이 기하식을 통해 거리를 직접 계산합니다.

### SODTF: 작은 표적 탐지

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/sodtf-dark.png">
  <img src="docs/assets/sodtf-light.png" alt="SODTF의 backbone, PANet 기반 neck, 3개 해상도의 탐지 head와 EFM 및 SVT의 내부 구조" width="100%">
</picture>

YOLO 계열 모델과 마찬가지로 특징 추출(backbone), 특징 융합(neck), 객체 탐지(head)의 3단 구조를 사용합니다.

| 구성 요소 | 역할                                                                                                      |
| --------- | --------------------------------------------------------------------------------------------------------- |
| CBNA      | 합성곱(Convolution), 배치 정규화(Batch Normalization), 활성화 함수(Activation)를 결합한 기본 블록         |
| EFM       | 입력을 두 분기로 나누고 한쪽 분기에 bottleneck 블록을 반복 적용한 뒤 두 분기의 특징을 결합하는 모듈       |
| SVT       | multi-head self-attention과 feed-forward network를 이용해 특징 맵 전체의 정보를 반영하는 Transformer 모듈 |
| SPPF      | 5×5 max-pooling을 세 번 연속 적용하여 서로 다른 수용 영역(receptive field)의 특징을 결합하는 모듈         |
| Neck      | PANet의 하향식 및 상향식 경로를 통해 서로 다른 해상도의 특징 맵을 융합                                    |
| Head      | P3, P4, P5의 세 해상도에서 바운딩 박스, 신뢰도, 클래스를 예측                                             |

### IAMDEM: 카메라 기울기를 고려한 거리 추정

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/iamdem-dark.png">
  <img src="docs/assets/iamdem-light.png" alt="IAMDEM의 기준점 보정 방법과 측면에서 본 전방 거리 및 위에서 본 측방 거리 계산 방법" width="100%">
</picture>

**기준점 설정 및 보정:** 바운딩 박스는 실제 표적보다 다소 크게 설정되는 경향이 있습니다. 이를 보완하기 위해 박스 하단의 중점을 세로 방향으로 보정하여 기준점으로 사용합니다. 표적이 영상 중심에서 좌우로 벗어난 경우에는 가로 좌표도 보정합니다.

```math
x_p = \frac{x_L + x_R}{2}, \qquad y_p = y_R + d, \qquad x'_p = x_p + \lambda k
```

**전방 거리:** 광축과 기준점 방향이 이루는 각도를 이용해 지면상의 전방 거리를 계산합니다.

```math
\beta = \arctan\frac{(y'_t - c_y)\, d_y}{f}, \qquad PO_G = \frac{h}{\tan(\alpha + \beta)}
```

**측방 거리와 최종 거리:** 삼각형의 닮음 관계를 이용해 측방 거리를 구한 뒤, 전방 거리와 측방 거리로 최종 거리를 계산합니다.

```math
PQ = \frac{(x'_t - c_x)\, d_x \sqrt{h^2 + PO_G^2}}{\sqrt{\left[(y'_t - c_y)\, d_y\right]^2 + f^2}}, \qquad O_GQ = \sqrt{PQ^2 + PO_G^2}
```

| 기호                           | 의미                                                             |
| ------------------------------ | ---------------------------------------------------------------- |
| $`(x_L, y_L)`$, $`(x_R, y_R)`$ | 바운딩 박스의 왼쪽 위 및 오른쪽 아래 꼭짓점 좌표                 |
| $`d`$                          | 기준점의 세로 보정량(논문에서는 민감도 분석을 통해 3픽셀로 설정) |
| $`\lambda`$, $`k`$             | 가로 보정 계수와 영상 중심에서 기준점까지의 기울기               |
| $`h`$, $`\alpha`$              | 카메라 설치 높이와 광축이 수평면과 이루는 각도                   |
| $`(c_x, c_y)`$, $`f`$          | 주점과 초점 거리                                                 |
| $`d_x`$, $`d_y`$               | 픽셀 하나의 실제 가로 및 세로 크기                               |

### 논문 용어와 관련 코드

| 논문                         | 코드                                                                        |
| ---------------------------- | --------------------------------------------------------------------------- |
| SODTF 모델 구성              | `models/yolov5s-transformer.yaml`                                           |
| CBNA                         | `Conv` (`models/common.py`)                                                 |
| EFM                          | `C3` (`models/common.py`)                                                   |
| SVT                          | `C3TR`, `TransformerBlock` (`models/common.py`)                             |
| SPPF                         | `SPPF` (`models/common.py`)                                                 |
| IAMDEM 거리 계산             | `DistanceEstimation.object_point_world_position()` (`estimate_distance.py`) |
| 카메라 내부 및 외부 파라미터 | `camera_parameters.xlsx`                                                    |

## 주요 결과

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-dark.png">
  <img src="docs/assets/results-light.png" alt="거리별 탐지 성공 여부와 탐지 모델 및 거리 추정 모델의 조합별 평균 절대 오차" width="100%">
</picture>

아래 수치는 모두 논문에 제시된 실험 결과입니다. 시험은 학습에 사용하지 않은 실내 복도(E2)와 실외(E4) 환경에서 수행했습니다.

**탐지 성능 비교** (논문 Table 4)

| 모델                  | Precision |     Recall |    mAP@0.5 | mAP@0.5:0.95 |
| --------------------- | --------: | ---------: | ---------: | -----------: |
| YOLOv5s               |    0.9509 |      0.895 |     0.9140 |       0.6263 |
| Attention 기반 YOLO   |    1.0000 |     0.9427 |     0.9430 |       0.4906 |
| Transformer 기반 YOLO |    0.9902 |     0.9949 |     0.9938 |       0.7417 |
| **SODTF**             |    0.9957 | **0.9958** | **0.9940** |   **0.7666** |

**탐지 모델의 구성 요소별 성능 비교** (논문 Table 6)

| 구성                               | 최대 탐지 거리 | 탐지 안정성 |
| ---------------------------------- | -------------: | ----------- |
| YOLOv5s                            |           15 m | 불안정      |
| YOLOv5s + CBNA + EFM               |           18 m | 보통        |
| YOLOv5s + CBNA + EFM + SVT (SODTF) |       **20 m** | 매우 안정   |

**탐지 모델과 거리 추정 모델의 조합별 오차** (논문 Table 7, E2 / E4)

| 탐지 모델 | 거리 추정 모델 |             MAE (m) |            MAPE (%) |
| --------- | -------------- | ------------------: | ------------------: |
| YOLOv5s   | 기존 기하 모델 |     0.9539 / 0.8962 |     18.751 / 16.147 |
| YOLOv5s   | IAMDEM         |     0.8583 / 0.8336 |     13.123 / 12.867 |
| SODTF     | 기존 기하 모델 |     0.5063 / 0.3879 |     5.4701 / 3.4909 |
| **SODTF** | **IAMDEM**     | **0.1528 / 0.1052** | **1.4280 / 0.7957** |

IAMDEM의 영상 한 장당 평균 처리 시간은 229.5 ms입니다.

**실험 조건과 한계:** 스마트폰 카메라를 지면에서 0.8 m 높이에 설치하고 아래로 약 10도 기울였습니다. 22.36 × 6.97 × 9.94 cm 크기의 모형 차량을 1 m에서 20 m까지 옮겨 가며 촬영했습니다. 학습에는 E1과 E3 환경의 영상 200장을, 시험에는 E2와 E4 환경의 영상 40장을 사용했습니다. 실험에 사용한 표적의 종류가 하나이고 데이터 규모가 제한적이므로, 카메라 설치 높이, 각도, 해상도 또는 표적이 달라지면 보정값을 다시 설정해야 합니다.

## 빠른 시작

```bash
# 1. 필요한 패키지 설치
python -m pip install -r requirements.txt

# 2. 학습
python train.py --img 640 --batch 16 --epochs 50 --data ./data/newcar.yaml --cfg ./models/yolov5s-transformer.yaml

# 3. 객체 탐지
python detect.py --source ./inference/indoor/ --weights ./runs/train/exp/weights/best.pt

# 4. 객체 탐지 및 거리 추정
python estimate_distance.py --source ./inference/outdoor/ --weights ./runs/train/exp/weights/best.pt --max-det 1
```

학습 가중치와 입력 영상은 저장소에 포함하지 않습니다. 입력 영상을 별도로 준비하고, 직접 학습하거나 별도로 확보한 모델 가중치의 경로를 `--weights`에 지정합니다.

## 저장소 구성

```text
ondevice-distance-estimation/
├── data/                       데이터셋 및 하이퍼파라미터 설정
├── docs/assets/                README에 사용한 이미지
├── models/                     모델 구조와 YAML 설정
├── utils/                      데이터 처리, 학습, 평가에 필요한 공통 기능 및 확장 기능
├── train.py                    모델 학습
├── val.py                      모델 검증
├── detect.py                   객체 탐지
├── estimate_distance.py        객체 탐지 및 거리 추정
├── export.py                   배포용 모델 변환
├── camera_parameters.xlsx      카메라 보정 파라미터
├── normalization.csv           정규화된 탐지 좌표 CSV 예시
├── requirements.txt            필요한 Python 패키지 목록
├── THIRD_PARTY_NOTICES.md      외부 구성 요소의 저작권 및 라이선스 고지
└── LICENSE
```

## 설치

기준 실행 환경은 다음과 같습니다.

```text
Python: 3.9.6
PyTorch: 2.2.2
Pandas: 2.2.3
NumPy: 1.26.4
```

운영체제와 GPU에 따라 호환되는 PyTorch 및 CUDA 버전을 별도로 설정해야 할 수 있습니다.

```bash
python -m pip install -r requirements.txt
```

거리 추정에 필요한 패키지가 설치되어 있지 않다면 다음 명령으로 설치합니다.

```bash
python -m pip install pandas numpy openpyxl plotly opencv-python ultralytics
```

설치 후 환경을 확인합니다.

```bash
python --version
python -c "import torch; print(torch.__version__)"
```

## 데이터셋 설정

학습 전에 `data/newcar.yaml`의 경로를 실제 데이터 위치에 맞게 수정합니다.

```yaml
train: datasets/newcar/train/images
val: datasets/newcar/val/images

nc: 1
names: ['car']
```

권장 디렉터리 구조는 다음과 같습니다.

```text
datasets/newcar/
├── train/
│   ├── images/
│   └── labels/
└── val/
    ├── images/
    └── labels/
```

각 이미지에 대응하는 YOLO 형식의 라벨 파일이 필요합니다. 바운딩 박스 좌표는 `[0, 1]` 범위로 정규화합니다.

```text
class_id x_center y_center width height
```

## 사용법

### 모델 선택

`--cfg` 옵션으로 학습할 모델의 설정 파일을 지정합니다.

| 설정 파일                                                                         | 설명                                        |
| --------------------------------------------------------------------------------- | ------------------------------------------- |
| `models/yolov5s-transformer.yaml`                                                 | SODTF의 Transformer 기반 모델 구성          |
| `models/yolov5s.yaml`                                                             | 기본 YOLOv5s                                |
| `models/yolov5s-attention.yaml`, `models/yolov5s-CA.yaml`, `models/CBPH-Net.yaml` | 성능 비교에 사용한 Attention 계열 모델 구성 |

### 학습

```bash
python train.py \
  --img 640 \
  --batch 16 \
  --epochs 50 \
  --data ./data/newcar.yaml \
  --cfg ./models/yolov5s-transformer.yaml
```

| 옵션        | 설명                             |
| ----------- | -------------------------------- |
| `--img`     | 입력 이미지 크기                 |
| `--batch`   | 배치 크기                        |
| `--epochs`  | 학습 반복 횟수                   |
| `--data`    | 데이터셋 설정 파일               |
| `--cfg`     | 모델 설정 파일                   |
| `--weights` | 초기 가중치                      |
| `--device`  | 학습에 사용할 장치(CPU 또는 GPU) |

학습 결과는 `runs/train/` 디렉터리에 저장됩니다.

### 검증

```bash
python val.py \
  --data ./data/newcar.yaml \
  --weights ./runs/train/exp/weights/best.pt \
  --img 640
```

검증 결과로 정밀도(Precision), 재현율(Recall), mAP를 출력합니다.

### 객체 탐지

```bash
python detect.py \
  --source ./inference/indoor/ \
  --weights ./runs/train/exp/weights/best.pt
```

웹캠을 사용하려면 `--source 0`을 지정합니다. 결과 이미지는 `runs/detect/` 디렉터리에 저장되며, 정규화된 바운딩 박스 좌표는 명령을 실행한 디렉터리의 `normalization.csv`에 추가로 기록됩니다. `--save-csv` 옵션을 지정하면 예측 결과를 요약한 `predictions.csv`도 저장됩니다.

### 단일 카메라 기반 거리 추정

`estimate_distance.py`는 탐지 결과와 카메라 보정 파라미터를 이용해 표적의 지면 좌표와 거리를 계산하고 이를 결과 이미지에 표시합니다.

```bash
python estimate_distance.py \
  --source ./inference/outdoor/ \
  --weights ./runs/train/exp/weights/best.pt \
  --max-det 1
```

기본 설정값은 논문의 실험 환경에 맞춰져 있습니다. 실행 전에 다음 항목을 확인하고, 카메라나 설치 조건이 달라지면 다시 보정해야 합니다.

| 항목                         | 위치                            | 기본값                          |
| ---------------------------- | ------------------------------- | ------------------------------- |
| 카메라 내부 및 외부 파라미터 | `camera_parameters.xlsx`        | 실험에 사용한 카메라의 보정값   |
| 이미지 해상도 `W`, `H`       | `DistanceEstimation.__init__()` | 3000, 4000                      |
| 카메라 설치 높이 `H`         | `object_point_world_position()` | 0.8 m                           |
| 각도 보정값 `angle_a`        | `object_point_world_position()` | 0.005 (E4 환경), E2 환경은 0.01 |

### 배포용 모델 변환(export)

```bash
python export.py --help
python export.py --weights ./runs/train/exp/weights/best.pt --include onnx
```

TorchScript, ONNX, TensorFlow 계열 등 여러 배포 형식을 지원합니다. 일부 형식으로 변환하려면 추가 패키지를 설치해야 합니다.

### 확장 기능

기반 프로젝트에서 제공하는 부가 기능입니다. 객체 탐지 및 거리 추정을 실행하는 데 필수적이지는 않습니다.

| 기능                                                  | 위치                                                      |
| ----------------------------------------------------- | --------------------------------------------------------- |
| 세그멘테이션 모델 설정과 유틸리티                     | `models/segment/`, `utils/segment/`                       |
| 실험 기록 도구 연동(ClearML, Comet, Weights & Biases) | `utils/loggers/`                                          |
| REST API 예제                                         | `utils/flask_rest_api/`                                   |
| 컨테이너 및 클라우드 배포 예제                        | `utils/docker/`, `utils/aws/`, `utils/google_app_engine/` |
| Triton Inference Server 연동                          | `utils/triton.py`                                         |

## 공개 범위

파일 크기, 개인정보 보호 및 실험 재현 조건을 고려하여 다음 항목은 저장소에 포함하지 않습니다.

- 학습 가중치 `*.pt`
- `runs/`의 학습 및 검증 결과
- `inference/`의 입력 이미지 및 실행 결과
- 개인 IDE 설정 파일 및 운영체제 메타데이터 파일
- 공개 권한이 확인되지 않은 데이터셋

가중치와 데이터셋을 별도로 배포할 때는 다운로드 경로, 파일 해시, 라이선스를 함께 명시합니다.

## 문제 해결

**`ModuleNotFoundError: No module named 'utils'`**
명령을 저장소 루트에서 실행했는지 확인합니다.

**`camera_parameters.xlsx`를 찾을 수 없음**
명령을 저장소 루트에서 실행했는지 확인합니다. 보정 파일 경로는 `DistanceEstimation.__init__()`의 `excel_path`에서 바꿀 수 있습니다.

**거리 추정 결과가 올바르지 않음**
다음을 차례로 확인합니다.

- 올바른 학습 가중치를 사용했는지
- 입력 이미지 해상도와 `W`, `H` 설정이 일치하는지
- 카메라 보정 행렬이 현재 사용 중인 카메라에 해당하는지
- 카메라 설치 높이와 각도 보정값이 실제 설치 조건에 맞는지
- 비교 실험에 사용한 코드, 가중치, 입력 영상 및 보정 파일이 동일한지

## 기여 방법

기능 추가 및 변경은 GitHub Issue와 Pull Request(PR)를 통해 관리합니다.

1. 작업할 이슈를 확인하거나 새로 등록합니다.
2. 저장소를 포크(fork)한 뒤 최신 `main` 브랜치를 기준으로 해당 이슈의 작업 브랜치를 만듭니다.
3. 기능을 구현하고 검증합니다.
4. `Closes #이슈번호`가 포함된 Pull Request를 생성합니다.
5. 관리자가 검토 후 병합합니다.

## 인용

이 저장소의 코드나 방법을 사용했다면 다음 논문을 인용해 주시기 바랍니다.

> J. Zhou, C. Sun, Y. Seo, and Y. Kim, "A Framework for Monocular Distance Estimation of Visually Small Objects Under Pixel-Sparse Conditions," *IEEE Access*, vol. 14, pp. 90487-90500, 2026, doi: [10.1109/ACCESS.2026.3703860](https://doi.org/10.1109/ACCESS.2026.3703860).

```bibtex
@article{zhou2026monocular,
  author  = {Zhou, Junhao and Sun, Chao and Seo, Yongbin and Kim, Youngok},
  title   = {A Framework for Monocular Distance Estimation of Visually Small Objects Under Pixel-Sparse Conditions},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {90487--90500},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3703860}
}
```

논문은 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)으로 공개되어 있습니다. 이 문서의 그림은 논문의 Fig. 1~6을 바탕으로 재구성했으며, 표적 차량 사진은 논문의 Fig. 7에서 가져왔습니다.

## 사사

이 저장소는 2026년도 정부(과학기술정보통신부)의 재원으로 정보통신기획평가원의 지원을 받아 수행된 연구의 결과물입니다(No.RS-2024-00461079, 무인이동체 감시장비에 탑재되는 환경 적응형 온디바이스 소프트웨어 기술 개발).

## 라이선스

이 프로젝트는 [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5)를 기반으로 하며, GNU Affero General Public License v3.0(AGPL-3.0)에 따라 배포됩니다. 재배포 조건은 [`LICENSE`](LICENSE)와 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)를 따릅니다.

기반 프로젝트와 각 소스 파일에 포함된 기존 저작권 및 라이선스 고지는 삭제하거나 변경하지 마십시오. 데이터셋, 학습 가중치, 외부 구성 요소의 이용 조건은 각각 별도로 확인해야 합니다.
