# pymu-eval API & Syntax Reference

## 1. Top-Level Functions & Classes

Importable from `pymu_eval`:

- `eval_expr(expr, data=None, /, *, constants=None, functions=None, **variables)` (alias: `evaluate`)
  - Parses and evaluates `expr` in one call.
  - Pre-registers `pi`, `e` (alongside `_pi`, `_e`) as constants. Passing variables named `pi` or `e` raises `ParserError` (`ecNAME_CONFLICT`).
  - `data` may be a `Mapping[str, Any]` or an `xarray.Dataset` (if `xarray` is installed).
  - `constants` and `functions` accept mappings of extra named constants and callables.
  - If `expr` contains comma-separated sub-expressions, returns the last sub-expression's result.

- `Parser(expr=None)` (subclass of `ParserBase`)
  - Standard floating-point & array expression parser.
  - Pre-registers `_pi`, `_e`, unary `-`/`+`, and all standard math functions.
  - `expr` may be an expression `str` or another `ParserBase` to copy/assign from.

- `ParserInt(expr=None)` (subclass of `ParserBase`)
  - 32-bit signed integer parser supporting decimal, hex (`0xff`), binary (`#1010`), bitwise operators, arithmetic, and comparisons.
  - Operands are rounded (halves away from zero) and checked against signed 32-bit bounds (`[-2147483648, 2147483647]`).

- `VariableRef(value=0.0, name="")` (alias: `Variable`)
  - Mutable container holding a scalar, `np.ndarray`, `xr.DataArray`, or `xr.Dataset`.
  - Attributes/methods: `.value`, `.name`, `.get()`, `.set(val)`.

- `ParserError`
  - Properties / getters (both `snake_case` and `CamelCase`):
    - `code` / `get_code()` / `GetCode()` -> `EErrorCodes`
    - `msg` / `get_msg()` / `GetMsg()` -> `str`
    - `expr` / `get_expr()` / `GetExpr()` -> `str`
    - `token` / `get_token()` / `GetToken()` -> `str`
    - `pos` / `get_pos()` / `GetPos()` -> `int` (`-1` if unknown)

---

## 2. `ParserBase` / `Parser` Methods

Every `snake_case` method has a C++ `muParser` `CamelCase` alias (e.g., `set_expr` / `SetExpr`).

### Expression & Evaluation
- `set_expr(expr: str)` / `SetExpr(expr)` — Set formula string (max length `MaxLenExpression = 20000`).
- `get_expr() -> str` / `GetExpr()` — Return current expression string.
- `eval(data=None, bulk_size=None, **variables)` / `Eval(...)` — Compile (if needed) and evaluate expression. Supports:
  - `p.eval()`
  - `p.eval(mapping_or_dataset)`
  - `p.eval(a=arr1, b=arr2)`
  - `p.eval(results_array, bulk_size)` (C++ bulk evaluation into `results_array`)
- `eval_multi(data=None, **variables) -> list[Any]` / `EvalMulti(...)` — Evaluate comma-separated sub-expressions and return all results as a list.
- `get_num_results() -> int` / `GetNumResults()` — Number of comma-separated sub-expressions in last compiled formula.
- `diff(var, pos=None, epsilon=0.0)` / `Diff(...)` (on `Parser`) — 5-point 4th-order numerical derivative with respect to `var` (`str` name or `VariableRef`). Works on scalars, `np.ndarray`, and `xr.DataArray`.

### Variables & Constants
- `define_var(name, var=0.0) -> VariableRef` / `DefineVar(...)` — Register a variable and return its `VariableRef`.
- `define_vars(variables, *, include_coords=True)` / `DefineVars(...)` — Bind a `Mapping` or `xarray.Dataset`.
- `define_dataset(dataset, include_coords=True)` / `DefineDataset(...)` — Alias for binding an `xarray.Dataset`.
- `set_var(name, val)` / `SetVar(...)` (also `p[name] = val`, `p[name]`) — Update or define a variable; automatically recompiles if switching between scalar and array.
- `set_var_factory(factory, user_data=None)` / `SetVarFactory(...)` — Dynamically create undefined variables when lexed. `factory` takes `(name)` or `(name, user_data)` and returns a value or `VariableRef`.
- `remove_var(name)` / `RemoveVar(name)` — Remove a variable.
- `clear_var()` / `ClearVar()` — Remove all variables.
- `get_var() -> dict[str, VariableRef]` / `GetVar()`
- `get_var_values() -> dict[str, Any]`
- `get_used_var() -> dict[str, Optional[VariableRef]]` / `GetUsedVar()` — Return variables referenced in the current expression.
- `define_const(name, val)` / `DefineConst(...)` — Define a numeric constant.
- `define_str_const(name, val)` / `DefineStrConst(...)` — Define a string constant.
- `clear_const()` / `ClearConst()` — Clear numeric and string constants.
- `get_const() -> dict[str, Any]` / `GetConst()`

### Custom Functions & Operators
- `define_fun(name, func, allow_opt=True, *, argc=None, is_str_fun=False, is_mult_str_fun=False, is_bulk=False)` / `DefineFun(...)`
- `define_str_fun(name, func, argc=None)` / `DefineStrFun(...)` — First parameter is a `str`, followed by optional numeric arguments.
- `define_mult_str_fun(name, func)` / `DefineMultStrFun(...)` — Variadic string function `(str_arg, list_of_numeric_args)` or `(str_arg, *args)`.
- `define_bulk_fun(name, func, argc=None)` / `DefineBulkFun(...)` — Bulk callback `(bulk_idx, thread_id, *args)`.
- `define_fun_user_data(name, func, user_data, allow_opt=True, *, argc=None, is_str_fun=False)` / `DefineFunUserData(...)` — Passes `user_data` as first argument to `func`.
- `has_fun(name) -> bool` / `HasFun(name)`
- `get_fun_def() -> dict[str, ParserCallback]` / `GetFunDef()`
- `clear_fun()` / `ClearFun()`
- `define_oprt(name, func, prec=0, associativity=EOprtAssociativity.oaLEFT, allow_opt=False)` / `DefineOprt(...)`
- `define_postfix_oprt(name, func, allow_opt=True)` / `DefinePostfixOprt(...)`
- `define_infix_oprt(name, func, prec=EOprtPrecedence.prINFIX, allow_opt=True)` / `DefineInfixOprt(...)`
- `clear_oprt()`, `clear_postfix_oprt()`, `clear_infix_oprt()`

### Bytecode, Optimizer, Locale & Copying
- `enable_optimizer(is_on=True)` / `EnableOptimizer(is_on)`
- `enable_built_in_oprt(is_on=True)` / `EnableBuiltInOprt(is_on)`
- `has_built_in_oprt() -> bool` / `HasBuiltInOprt()`
- `get_byte_code() -> ParserByteCode` / `GetByteCode()`
- `set_byte_code(byte_code)` / `SetByteCode(byte_code)`
- `add_val_ident(callback)` / `AddValIdent(callback)` — Custom value/literal recognizer.
- `set_dec_sep(dec_sep)`, `set_thousands_sep(thousands_sep="")`, `set_arg_sep(arg_sep)`, `get_arg_sep()`, `reset_locale()`
- `define_name_chars(charset)`, `define_oprt_chars(charset)`, `define_infix_oprt_chars(charset)`
- `valid_name_chars()`, `valid_oprt_chars()`, `valid_infix_oprt_chars()`
- `assign(other)` / `Assign(other)`, `copy()`
- `get_version(info=EParserVersionInfo.pviFULL)` / `GetVersion(...)`

---

## 3. Built-in Mathematical Functions (`Parser`)

| Category | Functions |
| --- | --- |
| Trigonometric (radians) | `sin(x)`, `cos(x)`, `tan(x)`, `cot(x)`, `asin(x)`, `acos(x)`, `atan(x)`, `atan2(y, x)` |
| Hyperbolic | `sinh(x)`, `cosh(x)`, `tanh(x)`, `coth(x)`, `asinh(x)`, `acosh(x)`, `atanh(x)` |
| Log & Exponential | `ln(x)`, `log(x)` (natural log), `log2(x)`, `log10(x)`, `exp(x)`, `sqrt(x)` |
| Rounding & Sign | `abs(x)`, `sign(x)` (`-1`, `0`, `1`), `rint(x)` (`floor(x + 0.5)`) |
| Variadic (1+ args) | `sum(x1, ...)`, `avg(x1, ...)`, `min(x1, ...)`, `max(x1, ...)` |
| Random | `rnd()` (uniform float in `[0, 1)`) |

---

## 4. `ParserInt` Specifics

- **Literals**:
  - Decimal integers: `42` (no decimal points)
  - Hexadecimal: `0xff`, `0x1A`
  - Binary: `#1010`, `#11111111` (up to 31 binary digits)
- **Operators** (lowest to highest):
  - `? :` (ternary)
  - `||`, `&&` (logical OR / AND)
  - `|`, `&` (bitwise OR / AND)
  - `==`, `!=`, `<`, `<=`, `>`, `>=`
  - `+`, `-`
  - `*`, `/` (truncating toward zero), `%` (C++ remainder)
  - Prefix unary `-`, `!` (logical NOT) (`prINFIX = 7`)
  - `^` (integer power), `<<` (left shift with 32-bit wrap), `>>` (arithmetic sign-preserving right shift) (`8`)
- **Functions**: `sign(x)`, `abs(x)`, `if(cond, a, b)`, `sum(...)`, `min(...)`, `max(...)`
- **Overflow / Domain**: Shift counts outside `0..31`, NaN/inf inputs, or 32-bit signed integer overflow raise `ParserError` (`ecDOMAIN_ERROR`). Division or modulo by zero raises `ParserError` (`ecDIV_BY_ZERO`).

---

## 5. Enums & Error Codes

- `EOprtAssociativity`: `oaLEFT`, `oaRIGHT`, `oaNONE`
- `EOprtPrecedence`: `prLOR=1`, `prLAND=2`, `prBOR=3`, `prBAND=4`, `prCMP=5`, `prADD_SUB=6`, `prMUL_DIV=7`, `prPOW=8` (plus `prINFIX=7`, `prPOSTFIX=7`)
- `ETypeCode`: `tpSTR`, `tpDBL`, `tpVOID`
- `EParserVersionInfo`: `pviBRIEF`, `pviFULL`
- `EErrorCodes` (common codes): `ecUNASSIGNABLE_TOKEN`, `ecUNEXPECTED_OPERATOR`, `ecUNEXPECTED_EOF`, `ecMISSING_PARENS`, `ecTOO_MANY_PARAMS`, `ecTOO_FEW_PARAMS`, `ecDIV_BY_ZERO`, `ecDOMAIN_ERROR`, `ecNAME_CONFLICT`, `ecBUILTIN_OVERLOAD`, `ecMISSING_ELSE_CLAUSE`, `ecSTRING_EXPECTED`, `ecVAL_EXPECTED`, `ecEXPRESSION_TOO_LONG`, `ecIDENTIFIER_TOO_LONG`, `ecNESTING_LIMIT`, `ecLOCALE`
