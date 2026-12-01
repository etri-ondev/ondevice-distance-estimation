# Flask REST API 예제

이 디렉터리는 Flask를 이용해 YOLOv5s 객체 탐지 모델을 REST API로 제공하는 예제를 포함합니다. 예제 모델은 [PyTorch Hub](https://pytorch.org/hub/ultralytics_yolov5/)를 통해 불러옵니다.

## 설치

[Flask](https://flask.palletsprojects.com/)를 설치합니다.

```shell
python -m pip install Flask
```

## 서버 실행

다음 명령으로 API 서버를 실행합니다.

```shell
python restapi.py --port 5000
```

## 요청 예시

`curl`을 이용해 이미지를 전송합니다.

```shell
curl -X POST -F image=@zidane.jpg "http://localhost:5000/v1/object-detection/yolov5s"
```

응답은 탐지된 객체의 클래스, 신뢰도와 정규화된 바운딩 박스 좌표를 포함하는 JSON 배열입니다.

```json
[
  {
    "class": 0,
    "confidence": 0.8900438547,
    "height": 0.9318675399,
    "name": "person",
    "width": 0.3264600933,
    "xcenter": 0.7438579798,
    "ycenter": 0.5207948685
  }
]
```

Python 클라이언트 예시는 `example_request.py`를 참고하십시오.

## 주의사항

- 이 코드는 배포 구성을 설명하기 위한 예제입니다.
- 공개 서비스에 사용하려면 인증, 입력 검증, 요청 크기 제한, 오류 처리와 HTTPS 구성을 추가해야 합니다.
- 모델 가중치와 입력 이미지의 이용 조건을 별도로 확인해야 합니다.
