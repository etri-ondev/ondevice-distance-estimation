# Comet 연동 안내

[Comet](https://www.comet.com/)은 머신러닝 실험의 하이퍼파라미터, 학습·검증 지표, 데이터셋 정보와 모델 checkpoint를 기록하고 비교하는 도구입니다.

## 1. 설치

```shell
python -m pip install comet_ml
```

## 2. 인증 설정

환경 변수로 자격 증명을 설정할 수 있습니다.

```shell
export COMET_API_KEY=<Comet API 키>
export COMET_PROJECT_NAME=<Comet 프로젝트명>
```

또는 작업 디렉터리에 `.comet.config`를 만들 수 있습니다.

```ini
[comet]
api_key=<Comet API 키>
project_name=<Comet 프로젝트명>
```

API 키가 포함된 설정 파일은 저장소에 commit하지 마십시오.

## 3. 학습 실행

Comet이 설치되고 인증된 환경에서 학습 명령을 실행합니다.

```shell
python train.py --img 640 --batch 16 --epochs 5 --data coco128.yaml --weights yolov5s.pt
```

기본 설정에서는 다음 정보가 기록될 수 있습니다.

- 학습·검증 box loss, object loss와 classification loss
- precision, recall, mAP 지표
- 모델 하이퍼파라미터와 명령행 인자
- 혼동 행렬과 예측 이미지
- 시스템 지표와 설치 패키지

## 4. 모델 기록

모델 checkpoint 기록은 기본적으로 비활성화되어 있습니다. `--save-period`를 지정하면 설정한 epoch 간격으로 저장할 수 있습니다.

```shell
python train.py --save-period 10
```

최종 모델 이름은 다음 환경 변수로 지정할 수 있습니다.

```shell
export COMET_MODEL_NAME=<모델명>
```

## 5. 오프라인 실행

네트워크 연결 없이 실행해야 하는 환경에서는 Comet의 오프라인 모드를 사용하고, 생성된 오프라인 실험 파일의 보관·업로드 정책을 별도로 정하십시오.

## 6. 데이터 및 보안 주의사항

- API 키와 인증 설정을 공개 저장소에 포함하지 마십시오.
- 입력 이미지, 예측 결과와 모델이 외부 서비스로 전송되는 범위를 확인하십시오.
- 비공개 데이터셋을 사용하는 경우 기관 보안 정책과 반출 승인을 확인하십시오.
- Comet 서비스 이용 조건과 각 데이터·모델의 라이선스를 확인하십시오.
