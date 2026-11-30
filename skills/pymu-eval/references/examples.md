# pymu-eval Code Examples

## 1. Scalars, Variables, Constants & Reuse

```python
from pymu_eval import Parser, eval_expr

# One-shot evaluation (pi and e are pre-defined)
circumference = eval_expr("2 * pi * r", r=4.0)

# Reusable compiled parser with in-place VariableRef updates
p = Parser("a * x^2 + b * x + c")
x = p.define_var("x", 0.0)
p.define_const("a", 2.0)
p.define_const("b", -3.0)
p.define_const("c", 1.0)

for val in (0.0, 1.0, 2.0, 3.0):
    x.value = val
    print(f"x={val}: {p.eval()}")
```

## 2. NumPy Arrays, Broadcasting & Vectorized Conditionals

```python
import numpy as np
from pymu_eval import Parser, eval_expr

# 2D broadcasting (shape (4, 1) with (1, 5) -> (4, 5))
gx = np.linspace(-2.0, 2.0, 5)[np.newaxis, :]
gy = np.linspace(-2.0, 2.0, 4)[:, np.newaxis]

wavelet = eval_expr("(1 - (x^2 + y^2)) * exp(-(x^2 + y^2) / 2)", x=gx, y=gy)

# Vectorized piecewise function using ternary (? :)
x = np.linspace(-3.0, 3.0, 7)
huber = eval_expr("abs(x) <= 1.5 ? 0.5 * x^2 : 1.5 * (abs(x) - 0.75)", x=x)

# Array variadic functions (element-wise across arrays and scalars)
clipped = eval_expr("min(max(x, -1.0), 1.0)", x=x)

# Element-wise 5-point numerical derivative over an array
p = Parser("x^3 - 3*x")
p.define_var("x", x)
dy_dx = p.diff("x")
```

## 3. xarray DataArrays & Datasets (Optional `[xarray]` Extra)

```python
import numpy as np
import xarray as xr
from pymu_eval import Parser, eval_expr

ds = xr.Dataset(
    data_vars={
        "red": (("lat", "lon"), np.array([[0.10, 0.20], [0.15, 0.30]])),
        "nir": (("lat", "lon"), np.array([[0.50, 0.60], [0.45, 0.25]])),
        "blue": (("lat", "lon"), np.array([[0.05, 0.08], [0.06, 0.12]])),
        "cloud": (("lat", "lon"), np.array([[0, 0], [1, 0]])),
    },
    coords={"lat": [51.5, 52.0], "lon": [-0.1, 0.2]},
)

# Cloud-masked NDVI preserving dims & coords
ds["ndvi"] = eval_expr(
    "cloud == 0 ? (nir - red) / (nir + red) : nan",
    ds,
    nan=np.nan,
)

# Multi-threshold classification with nested ternary
ds["veg_class"] = eval_expr(
    "cloud != 0 ? 0 : ndvi < 0.2 ? 1 : ndvi < 0.5 ? 2 : 3",
    ds,
)

# Using Dataset coordinates directly inside expressions
ds["cos_weighted_nir"] = eval_expr("nir * cos(lat * pi / 180)", ds)

# Binding an entire Dataset to a single variable name
res_ds = eval_expr("2 * bands + 1", bands=ds[["red", "nir", "blue"]])
```

## 4. Multi-Expression Evaluation & Assignments

```python
from pymu_eval import Parser

p = Parser()
a = p.define_var("a", 1.0)
b = p.define_var("b", 2.0)
p.set_expr("a = b + 3, b = a * 2, a + b")

all_results = p.eval_multi()  # [5.0, 10.0, 15.0]
assert a.value == 5.0 and b.value == 10.0
```

## 5. Custom Functions, String Functions, User Data & Operators

```python
from pymu_eval import EOprtAssociativity, EOprtPrecedence, Parser

p = Parser()

# Standard and variadic custom functions
p.define_fun("hypot2", lambda x, y: (x**2 + y**2) ** 0.5)
p.define_fun("sum_all", lambda *args: sum(args), argc=-1)

# Function with bound user_data context
scale_ctx = {"factor": 10.0}
p.define_fun_user_data("scaled", lambda ctx, v: ctx["factor"] * v, scale_ctx, argc=1)

# String function + string constant
p.define_str_const("mode", "fast")
p.define_str_fun("is_fast", lambda s, x: x * 2.0 if s == "fast" else x, argc=1)

# Custom prefix (infix), postfix, and binary operators
p.define_infix_oprt("~", lambda v: -v - 1.0)
p.define_postfix_oprt("%", lambda v: v / 100.0)
p.define_oprt(
    "#",
    lambda u, v: (u + v) / 2.0,
    prec=EOprtPrecedence.prADD_SUB,
    associativity=EOprtAssociativity.oaLEFT,
)

p.set_expr('hypot2(3, 4) + scaled(2) + is_fast(mode, 5) + 50% + (~1) + (10 # 20)')
print(p.eval())  # 5 + 20 + 10 + 0.5 + (-2) + 15 = 48.5
```

## 6. Variable Factory, Custom Value Recognizer & Locale

```python
from pymu_eval import Parser, VariableRef

# Auto-create variables on demand via var factory
env = {"alpha": 2.0, "beta": 3.0}
p = Parser("alpha * x + beta")
p.set_var_factory(lambda name: VariableRef(env.get(name, 1.0), name=name))
print(p.eval())  # 2.0 * 1.0 + 3.0 = 5.0

# European decimal / argument separators
p_eu = Parser()
p_eu.set_dec_sep(",")
p_eu.set_thousands_sep(".")
p_eu.set_arg_sep(";")
p_eu.set_expr("sum(1.000,5; 2,5)")
print(p_eu.eval())  # 1003.0
```

## 7. Bytecode Export / Import & Integer Mode (`ParserInt`)

```python
import numpy as np
from pymu_eval import Parser, ParserError, ParserInt

# Compile once, export bytecode, and restore into another parser
src = Parser("x^2 + 3*x + 1")
x_src = src.define_var("x", 4.0)
_ = src.eval()
bc = src.get_byte_code().copy()

dst = Parser()
dst.set_byte_code(bc)
print(dst.eval())  # 29.0 (uses shared VariableRef from exported bytecode)

# Integer & bitwise parsing
p_int = ParserInt("(0xff & mask) >> 1")
p_int.define_var("mask", np.array([0x0F, 0x3C, -8]))
print(p_int.eval())  # array([  7,  30, 124])

# Structured error handling (ParserInt raises ecDIV_BY_ZERO; float Parser yields inf)
try:
    ParserInt("1 / 0").eval()
except ParserError as err:
    print(err.code.name, err.msg)  # ecDIV_BY_ZERO Divide by zero.
```
