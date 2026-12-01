# ClearML 연동 안내

[ClearML](https://clear.ml/)은 학습 실험, 데이터 버전, 모델과 실행 환경을 기록할 수 있는 오픈소스 MLOps 도구입니다. 이 연동을 사용하면 YOLOv5 학습 지표와 산출물을 ClearML 서버에서 확인할 수 있습니다.

## 1. 설치 및 인증

```bash
python -m pip install "clearml>=1.2.0"
clearml-init
```

`clearml-init` 실행 후 ClearML Hosted Service 또는 기관에서 운영하는 ClearML 서버의 자격 증명을 입력합니다. 민감한 API 키는 저장소에 commit하지 마십시오.

## 2. 학습 실행

ClearML 패키지가 설치된 환경에서 기존 학습 명령을 실행하면 실험 기록이 활성화됩니다.

```bash
python train.py --img 640 --batch 16 --epochs 3 --data coco128.yaml --weights yolov5s.pt --cache
```

프로젝트명과 작업명을 지정할 수 있습니다.

```bash
python train.py --project my_project --name my_training --img 640 --batch 16 --epochs 3 --data coco128.yaml --weights yolov5s.pt --cache
```

ClearML은 `/`를 하위 프로젝트 구분자로 사용하므로 프로젝트명에 `/`를 사용할 때 주의하십시오.

## 3. 기록 항목

설정에 따라 다음 정보가 기록됩니다.

- 소스 코드와 미반영 변경 내용
- 설치된 Python 패키지
- 학습 하이퍼파라미터와 명령행 인자
- 콘솔 출력과 실행 환경 정보
- loss, precision, recall, mAP와 학습률
- 혼동 행렬, 라벨 분포와 검증 이미지
- 설정한 주기의 모델 checkpoint

모델 checkpoint 저장 주기는 `--save-period`로 지정합니다.

```bash
python train.py --save-period 10
```

## 4. 원격 실행

ClearML Agent를 사용하는 경우 실행 대상 queue와 장비 권한을 기관 정책에 맞게 설정합니다. 데이터셋 경로, 비밀정보와 외부 전송 가능 여부를 확인한 후 사용하십시오.

## 5. 데이터 및 보안 주의사항

- API 키와 서버 자격 증명을 저장소에 포함하지 마십시오.
- 비공개 데이터와 학습 이미지가 외부 서버로 전송되지 않도록 설정을 확인하십시오.
- 모델 가중치와 실험 산출물의 공개 범위를 별도로 결정하십시오.
- ClearML 자체 라이선스와 서비스 이용 조건을 확인하십시오.
