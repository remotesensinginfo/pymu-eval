---
name: pymu-eval
description: Use when writing, debugging, or explaining Python code that parses or evaluates mathematical expressions with pymu-eval (muParser syntax over scalars, NumPy ndarrays, xarray DataArrays/Datasets, custom functions/operators, numerical differentiation, or integer/bitwise expressions with ParserInt).
---

# pymu-eval

`pymu-eval` (imported as `pymu_eval`) is a pure-Python implementation of the C++ `muParser` mathematical expression syntax parser and Reverse Polish Notation (RPN) bytecode evaluator. It evaluates string expressions safely (without Python `eval()`) over scalars, NumPy `ndarray`s, and (optionally) `xarray.DataArray` and `xarray.Dataset` objects.

## Installation

```bash
pip install pymu-eval              # Core + NumPy support (default)
pip install "pymu-eval[xarray]"    # Core + NumPy + optional xarray support
```

Import from the top-level package `pymu_eval`:

```python
from pymu_eval import (
    Parser,
    ParserInt,
    ParserError,
    VariableRef,
    eval_expr,
    evaluate,  # alias for eval_expr
)
```

Every method on `Parser` / `ParserBase` / `ParserInt` / `ParserError` supports both Pythonic `snake_case` (`set_expr`, `define_var`, `eval`) and C++ `muParser` `CamelCase` (`SetExpr`, `DefineVar`, `Eval`).

---

## Choosing the Right Entry Point

| Need | Use | Notes |
| --- | --- | --- |
| One-shot expression | `eval_expr(expr, data=..., **vars)` | Pre-defines `pi`, `e`, `_pi`, `_e`; supports `constants=` and `functions=`. |
| Repeated evaluations / loops | `Parser(expr)` | Compiles expression to RPN bytecode once; reuse across updates via `VariableRef` or `p.eval(data)`. |
| Multiple comma-separated results | `p.eval_multi(...)` | Returns a `list` of all sub-expression results (`eval()` / `eval_expr()` only return the last). |
| 32-bit integer, hex/binary & bitwise | `ParserInt(expr)` | Supports `0xff`, `#1010`, `&`, `|`, `<<`, `>>`, `%`, `!`. |

---

## Core Code Examples

### 1. One-Shot Evaluation (Scalars & NumPy Arrays)

```python
import numpy as np
from pymu_eval import eval_expr

# Scalar expression (pi and e are built into eval_expr)
area = eval_expr("pi * r^2", r=3.0)

# Vectorized NumPy expression with broadcasting and ternary (? :)
a = np.array([-2.0, 0.0, 1.5, 4.0])
b = np.array([10.0, 20.0, 30.0, 40.0])
res = eval_expr("a > 0 ? a * b + sin(a) : -b", a=a, b=b)

# With extra one-off constants and custom functions
z = eval_expr(
    "clamp(x * gain, 0, 1)",
    x=np.linspace(-0.5, 1.5, 5),
    constants={"gain": 0.8},
    functions={"clamp": lambda v, lo, hi: np.clip(v, lo, hi)},
)
```

### 2. Reusable Compiled `Parser` & `VariableRef`

Compile once and update variable values in place for loops or tiles:

```python
import numpy as np
from pymu_eval import Parser

p = Parser("scale * sqrt(x^2 + y^2)")
x_ref = p.define_var("x", 3.0)
y_ref = p.define_var("y", 4.0)
p.define_const("scale", 2.5)

print(p.eval())  # 12.5

# Update in place via VariableRef (.value / .set()) or indexing (p["x"] = ...)
x_ref.value = np.array([3.0, 6.0])
y_ref.value = np.array([4.0, 8.0])
print(p.eval())  # array([12.5, 25.0])
```

### 3. `xarray.DataArray` and `xarray.Dataset` Evaluation

Requires `pip install "pymu-eval[xarray]"`. Both `data_vars` and `coords` of an `xarray.Dataset` are bound by name automatically when passed to `eval_expr`, `Parser.eval`, `Parser.define_vars`, or `Parser.define_dataset`:

```python
import numpy as np
import xarray as xr
from pymu_eval import Parser, eval_expr

ds = xr.Dataset(
    {
        "red": (("lat", "lon"), np.array([[0.1, 0.2], [0.15, 0.3]])),
        "nir": (("lat", "lon"), np.array([[0.5, 0.6], [0.45, 0.25]])),
        "cloud": (("lat", "lon"), np.array([[0, 0], [1, 0]])),
    },
    coords={"lat": [51.5, 52.0], "lon": [-0.1, 0.2]},
)

# Direct Dataset evaluation (preserves dims & coords; uses xr.where for ? :)
ndvi = eval_expr("cloud == 0 ? (nir - red) / (nir + red) : nan", ds, nan=np.nan)

# Reusable Parser across multiple Datasets (coords refresh automatically)
p = Parser("nir * cos(lat * _pi / 180)")
weighted = p.eval(ds)

# Or explicitly bind a Dataset and compute multiple outputs at once
p2 = Parser("ndvi = (nir - red) / (nir + red), cls = ndvi < 0.2 ? 1 : 2")
p2.define_dataset(ds)
p2.define_var("ndvi", 0.0)
p2.define_var("cls", 0.0)
ndvi_out, cls_out = p2.eval_multi()
```

### 4. Custom Functions, Operators & Differentiation

```python
from pymu_eval import EOprtAssociativity, EOprtPrecedence, Parser

p = Parser()
p.define_fun("hypot3", lambda u, v, w: (u**2 + v**2 + w**2) ** 0.5)
p.define_postfix_oprt("k", lambda v: v * 1000.0)
p.define_infix_oprt("~", lambda v: -v - 1.0)
p.define_oprt(
    "#",
    lambda u, v: (u + v) / 2.0,
    prec=EOprtPrecedence.prADD_SUB,
    associativity=EOprtAssociativity.oaLEFT,
)
p.set_expr("hypot3(3, 4, 12) + 2k + (~4) + (10 # 20)")
print(p.eval())  # 2023.0

# 5-point 4th-order numerical differentiation (scalars, ndarray, DataArray)
dp = Parser("sin(x) + x^2")
x_var = dp.define_var("x", 1.0)
dy_dx = dp.diff(x_var)          # or dp.diff("x", pos=1.0)
```

### 5. Integer & Bitwise Mode (`ParserInt`)

```python
import numpy as np
from pymu_eval import ParserInt

# Supports decimal, hex (0x...), binary (#...), shifts (<<, >>), &, |, %, !
p_int = ParserInt("(0xff & #10101010) | (1 << 4)")
print(p_int.eval())  # 186.0

# Works element-wise on NumPy arrays and xarray DataArrays
arr = np.array([0x0F, -8, 0xF0])
print(ParserInt("(0xff & mask) >> 1").eval(mask=arr))  # array([  7, 124, 120])
```

### 6. Error Handling (`ParserError`)

```python
from pymu_eval import ParserError, eval_expr

try:
    eval_expr("sin(x + * 2)", x=1.0)
except ParserError as err:
    print(err.code.name, err.pos, err.token, err.msg)
```

---

## Built-in Syntax Quick Reference

### Built-in Constants
- `Parser`: `_pi`, `_e`
- `eval_expr` / `evaluate`: `_pi`, `_e`, `pi`, `e`

### Built-in Operators (Lowest to Highest Precedence)
1. `=` (`-1`, left): assignment (`a = 5`; LHS must be a variable)
2. `? :` (`0`, right): ternary conditional (`cond ? then_expr : else_expr`)
3. `||` (`1`, `prLOR`, left): logical OR (`1.0` / `0.0`)
4. `&&` (`2`, `prLAND`, left): logical AND (`1.0` / `0.0`)
5. `|` (`3`, `prBOR`, left): bitwise OR (built into `ParserInt`)
6. `&` (`4`, `prBAND`, left): bitwise AND (built into `ParserInt`)
7. `<=`, `>=`, `!=`, `==`, `<`, `>` (`5`, `prCMP`, left): comparisons (`1.0` / `0.0`)
8. `+`, `-` (`6`, `prADD_SUB`, left): addition / subtraction
9. `*`, `/` (`7`, `prMUL_DIV`, left; plus `%` in `ParserInt`)
10. `-`, `+` unary prefix (`7`, `prINFIX`; unary `-` and `!` in `ParserInt`)
11. `^` (`8`, `prPOW`, right): exponentiation (`2^3^2 == 512`; plus `<<`, `>>` at level `8` in `ParserInt`)

### Built-in Functions
- **Parser (float/array)**:
  - Trig: `sin`, `cos`, `tan`, `cot`, `asin`, `acos`, `atan`, `atan2(y, x)`
  - Hyperbolic: `sinh`, `cosh`, `tanh`, `coth`, `asinh`, `acosh`, `atanh`
  - Log & Exp: `log` (natural log!), `ln`, `log2`, `log10`, `exp`, `sqrt`
  - Misc: `abs`, `sign`, `rint`, `rnd()`
  - Variadic (element-wise across args): `sum(...)`, `avg(...)`, `min(...)`, `max(...)`
- **ParserInt (signed 32-bit integer/array)**: `sign`, `abs`, `if(cond, a, b)`, `sum`, `min`, `max`

---

## Critical Gotchas & Rules

- **`^` is exponentiation, NOT bitwise XOR**: Both `Parser` and `ParserInt` treat `^` as power (right-associative: `-2^2 == -4`, `2^-2 == 0.25`, `2^3^2 == 512`).
- **`log(x)` is natural logarithm**: `log(x)` equals `ln(x)`. Use `log10(x)` or `log2(x)` for base 10 / base 2.
- **`pi` / `e` name conflict in `eval_expr`**: `eval_expr` pre-registers `pi` and `e` as constants, so passing `pi=...` or `e=...` as variables raises `ParserError` (`ecNAME_CONFLICT`). Use `Parser` directly if you need variables named `pi` or `e`.
- **Chained assignments**: `a = b = 5` is invalid; write `a = (b = 5)` or comma-separated `b = 5, a = b`.
- **Optional `xarray`**: Never assume `xarray` is installed unless the user installed `pymu-eval[xarray]` or already uses `xarray`.
- **Division by zero**: Floating-point `Parser` follows IEEE-754 (`1 / 0 -> inf`, `0 / 0 -> nan`), whereas `ParserInt` raises `ParserError` (`ecDIV_BY_ZERO`).
- **Assigning arrays to an existing scalar variable**: Use `p.set_var("x", arr)` (or `p["x"] = arr`) or `VariableRef.value = arr` before calling `p.eval()`; `set_var` automatically recompiles bytecode if switching between scalar and array types.

---

## Detailed References

Read these bundled reference files when you need complete method signatures, enum/error tables, or advanced patterns (string functions, `user_data` callbacks, variable factories, custom value recognizers, localization, bytecode export/import):
- [`references/api-and-syntax.md`](references/api-and-syntax.md): Complete API reference, operator/function tables, enums, and `EErrorCodes`.
- [`references/examples.md`](references/examples.md): Comprehensive runnable code examples for all `pymu-eval` features.
