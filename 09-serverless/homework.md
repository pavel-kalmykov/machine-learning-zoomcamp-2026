## Homework 9: Serverless Deep Learning

Package the hair classifier behind an AWS Lambda-compatible handler and run it
locally in a Lambda container. Working directory: `09-serverless/`.

### Reference assets

```bash
PREFIX="https://github.com/alexeygrigorev/large-datasets/releases/download/hairstyle"
curl -fL -o hair_classifier_v1.onnx.data "${PREFIX}/hair_classifier_v1.onnx.data"
curl -fL -o hair_classifier_v1.onnx "${PREFIX}/hair_classifier_v1.onnx"
curl -fL -o sample.jpeg \
  "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
```

Checksums verified against `asset_manifest.json`:

```
2b1adcb51745b73609ac7efebf3b6199483a931ed6dfe35ab925978f4357c2d8  hair_classifier_v1.onnx
6ba88582d6098a535f918d9a56ad23800f919ad7bd5aad67e5b2bb3e289e5a7e  hair_classifier_v1.onnx.data
6b3ae4003b5b6d54b51ee4d5fc5f183126bb1be0bf7066e5a846785fdcbfd2f5  sample.jpeg
```

### Question 1: output node name

```python
import onnxruntime as ort

session = ort.InferenceSession(
    "hair_classifier_v1.onnx", providers=["CPUExecutionProvider"]
)
print([(i.name, i.shape) for i in session.get_inputs()])
print([(o.name, o.shape) for o in session.get_outputs()])
```

**Result**:

```
inputs:  [('input', ['s77', 3, 200, 200])]
outputs: [('output', ['s77', 1])]
```

**Answer**: `output`

### Question 2: target size

`prepare_image` resizes with `image.resize((200, 200), Image.Resampling.BILINEAR)`.

**Answer**: `200x200`

### Question 3: normalized input

First value of the R channel after `prepare_image` on `sample.jpeg`
(1024x1024 RGB, bilinear resize to 200x200, ImageNet normalization):

```python
round(float(tensor[0, 0, 0, 0]), 3)
```

**Result**:

```
-1.0561693
```

**Answer**: `-1.056`

### Question 4: local ONNX inference

```python
output = session.run(["output"], {"input": prepare_image(download_image(SAMPLE_URL))})[0]
round(float(output.ravel()[0]), 3)
```

**Result**:

```
0.72769725
```

**Answer**: `0.728`

### Question 5: Lambda runtime base image

First line of the checked-in `Dockerfile`:

```dockerfile
FROM public.ecr.aws/lambda/python:3.13@sha256:0fc65c4c9bace18ce7cb5b670119b847140a9c1c45f2b24d06ce4e35bef0a9be
```

**Answer**: `public.ecr.aws/lambda/python:3.13`

### Question 6: container invocation

```bash
docker build -t mlzoomcamp-2026-serverless .
docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless
curl -s -XPOST 'http://localhost:9000/2015-03-31/functions/function/invocations' \
  -H 'Content-Type: application/json' \
  -d '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}'
```

**Result**:

```json
{"statusCode": 200, "headers": {"Content-Type": "application/json"},
 "body": "{\"straight_probability\": 0.727697, \"straight\": true}"}
```

**Answer**: `0.728` (matches Question 4, as required)

## Submit the results

- Submit your results here: https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw09
