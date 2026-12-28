# Matrices that stay on the card, in Python

For Python there is more: matrices that stay on the card, and FP16. This part needs [TT-NN for Windows](https://github.com/SoakLab/tt-metal/tree/p150-windows/windows).

```python
import numpy as np
import ttnn
import tt_winblas

device = ttnn.open_device(device_id=0)
a = np.random.rand(4096, 4096)  # FP64; matrices of np.float16 and np.float32 work too
b = np.random.rand(4096, 4096)
c = tt_winblas.matmul(a, b, device=device)  # a NumPy array
```

`matmul` takes matrices of any size, also larger than the memory of the card. To do several products, keep the matrices on the card, as in PyTorch. They are sent once, and nothing comes back until you ask for it:

```python
x = tt_winblas.to_device(a, device)
y = tt_winblas.to_device(b, device)
z = x @ y @ y  # all of this happens on the card
c = z.numpy()
ttnn.close_device(device)
```

The result has the type that NumPy would give it: FP16 for two FP16 matrices, and the larger type of the two if they differ.

The error of an FP16 product is up to about three times that of a processor, mostly one to two times. `matmul(a, b, exact=True)` makes it the same as a processor's and takes a bit more than twice the time.
