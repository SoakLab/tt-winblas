# 파이썬: 카드에 올려 둔 행렬

파이썬에서는 행렬을 카드에 둔 채로 계산할 수 있고, FP16도 됩니다. 이 부분에는 [윈도우용 TT-NN](https://github.com/SoakLab/tt-metal/tree/p150-windows/windows)이 필요합니다.

```python
import numpy as np
import ttnn
import tt_winblas

device = ttnn.open_device(device_id=0)
a = np.random.rand(4096, 4096)  # FP64. np.float16과 np.float32 행렬도 됩니다
b = np.random.rand(4096, 4096)
c = tt_winblas.matmul(a, b, device=device)  # NumPy 배열
```

`matmul`은 카드 메모리보다 큰 행렬도 곱합니다. 여러 번 곱할 때는 PyTorch처럼 행렬을 카드에 올려 두고 쓰세요. 한 번만 보내고, 달라고 할 때까지 아무것도 돌아오지 않습니다.

```python
x = tt_winblas.to_device(a, device)
y = tt_winblas.to_device(b, device)
z = x @ y @ y  # 모두 카드 안에서 계산합니다
c = z.numpy()
ttnn.close_device(device)
```

답의 형식은 NumPy와 같습니다. FP16끼리 곱하면 FP16이고, 두 행렬의 형식이 다르면 더 큰 쪽입니다.

FP16 곱의 오차는 보통 PC의 1~2배, 많아도 3배쯤입니다. `matmul(a, b, exact=True)`로 부르면 PC와 같아지고, 시간은 두 배 조금 넘게 걸립니다.
