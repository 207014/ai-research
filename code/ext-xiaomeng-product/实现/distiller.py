# -*- coding: utf-8 -*-
"""
distiller.py — V8 符号蒸馏（M15/J24：因果图→公式/法则的 PySR 包装）

施工手册引用：
  第 6 章：世界模型 L0（物理层动力学+因果图）
  6.1：因果图（干预学习积累因果边）
  6.2：符号蒸馏（PySR：fitness = MSE + β·complexity）
  6.3：公理筛查（蒸馏结果必须通过先验公理过滤）
  25.5 Step 6：接线 J24（因果图/记忆时间序列→公式/法则回写世界模型）
  附录 B.5：class CausalGraph, class SymbolicDistiller

接线：
  IN:  J24（因果图候选边 / 时间序列来自 memory）
  OUT: J24（公式/法则 → 回写世界模型 L0）

验收标准：
  6.2：蒸馏适应度正确计算（MSE + β·complexity）
  6.3：公理筛查过滤非法表达式
  蒸馏结果可评估（evaluate_law 返回数值）
  无 PySR 时的降级回退正常工作
"""

import math
import time
import re
import json
import ast
import operator
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Any
from enum import Enum


# =====================================================================
# 全局常量
# =====================================================================

BETA_COMPLEXITY = 0.01           # 复杂度惩罚系数 β
PYSR_AVAILABLE = False           # 设为 True 当 pysr 库可用时
PYSR_MAX_TIME_S = 30.0           # PySR 最低调度间隔
FALLBACK_MAX_COMPLEXITY = 5      # 降级模式最大复杂度
AXIOM_SCREENING = True           # 是否启用公理筛查
MIN_SAMPLES_FOR_DISTILL = 5      # 最少样本数
DEFAULT_VARIABLE = "x"           # 默认自变量名


# =====================================================================
# 异常与常量检测
# =====================================================================

ALLOWED_FUNCS = {"sin", "cos", "tan", "log", "exp", "sqrt", "abs"}

# 安全检查黑名单
FORBIDDEN_FUNCS = {
    "__import__", "exec", "eval", "compile", "open", "getattr",
    "setattr", "delattr", "globals", "locals",
}


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class Law:
    """
    蒸馏产出的定律/公式

    Fields:
        law_id: 定律唯一标识
        expression: 符号表达式字符串
        variables: 自变量名列表
        target_var: 因变量名
        fitness: 适应度（MSE + β·complexity，越高越好）
        complexity: 表达式复杂度（节点数/操作符数）
        mse: 均方误差
        r_squared: 决定系数
        timestamp: 蒸馏时间
        source: 来源（哪个因果图/序列）
    """
    law_id: str
    expression: str
    variables: list = field(default_factory=list)
    target_var: str = "y"
    fitness: float = 0.0
    complexity: int = 0
    mse: float = float('inf')
    r_squared: float = 0.0
    timestamp: float = 0.0
    source: str = ""

    def to_dict(self) -> dict:
        return {
            "law_id": self.law_id,
            "expression": self.expression,
            "variables": self.variables,
            "target_var": self.target_var,
            "fitness": self.fitness,
            "complexity": self.complexity,
            "mse": self.mse,
            "r_squared": self.r_squared,
            "timestamp": self.timestamp,
            "source": self.source,
        }

    def validate(self) -> bool:
        """
        验证表达式语法正确且通过公理筛查（6.3）
        """
        if not self.expression or len(self.expression) < 1:
            return False
        try:
            # 语法检查
            tree = ast.parse(self.expression, mode="eval")
            # 安全检查
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        if node.func.id in FORBIDDEN_FUNCS:
                            return False
                if isinstance(node, ast.Attribute):
                    return False  # 禁止属性访问
            # 公理筛查（6.3）
            if AXIOM_SCREENING:
                if not self._axiom_check(tree):
                    return False
            return True
        except (SyntaxError, ValueError, TypeError):
            return False

    def _axiom_check(self, tree: ast.AST) -> bool:
        """
        公理筛查（6.3）：过滤物理上不可能的表达式

        规则：
        1. 禁止除以零（常数零）
        2. 禁止负数的对数
        3. 禁止负数的平方根
        4. 表达式中的变量必须都在 variables 中
        """
        variables_set = set(self.variables)
        for node in ast.walk(tree):
            if isinstance(node, ast.Div):
                if isinstance(node.right, ast.Constant) and node.right.value == 0:
                    return False
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in ("log", "sqrt"):
                        if node.args:
                            arg = node.args[0]
                            if isinstance(arg, ast.Constant) and arg.value <= 0:
                                return False
            if isinstance(node, ast.Name):
                if node.id not in variables_set and node.id not in dir(math):
                    return False
        return True


@dataclass
class CausalEdge:
    """
    因果边（6.1）

    Fields:
        cause: 原因变量名
        effect: 效果变量名
        strength: 因果强度（互信息或回归系数）
        samples: 支撑样本数
        formula: 可选：精化为公式后的表达式
        timestamp: 记录时间
    """
    cause: str
    effect: str
    strength: float = 0.0
    samples: int = 0
    formula: str = ""
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        return {
            "cause": self.cause,
            "effect": self.effect,
            "strength": self.strength,
            "samples": self.samples,
            "formula": self.formula,
        }


# =====================================================================
# 因果图类
# =====================================================================

class CausalGraph:
    """
    因果图（6.1 L0 物理层）

    通过干预学习积累因果边，提供候选给蒸馏器。
    """

    def __init__(self):
        self.edges: list[CausalEdge] = []
        self.interventions: list[dict] = []
        self.variables: set = set()

    def add_intervention(self, action: str, delta_vars: dict):
        """
        记录一次干预及其效果

        Args:
            action: 动作名称
            delta_vars: {变量名: 变化量}
        """
        record = {
            "action": action,
            "delta_vars": dict(delta_vars),
            "timestamp": time.time(),
        }
        self.interventions.append(record)

        # 更新变量集
        self.variables.update(delta_vars.keys())

        # 更新因果边
        self._update_edges(action, delta_vars)

    def _update_edges(self, action: str, delta_vars: dict):
        """从干预记录更新因果边"""
        for var_name, delta in delta_vars.items():
            # 查找或创建边
            existing = None
            for edge in self.edges:
                if edge.cause == action and edge.effect == var_name:
                    existing = edge
                    break
            if existing is None:
                existing = CausalEdge(
                    cause=action,
                    effect=var_name,
                    strength=0.0,
                    samples=0,
                )
                self.edges.append(existing)

            # 更新统计
            existing.samples += 1
            # 指数移动平均更新强度
            alpha = 1.0 / max(1, existing.samples)
            existing.strength = (1 - alpha) * existing.strength + alpha * abs(delta)

    def candidate_laws(self) -> list[tuple]:
        """
        返回待蒸馏候选边列表

        Returns:
            list of (cause, effect, series_data) tuples
        """
        candidates = []
        for edge in self.edges:
            if edge.samples >= MIN_SAMPLES_FOR_DISTILL:
                candidates.append((edge.cause, edge.effect, edge.strength))
        return candidates

    def get_edge(self, cause: str, effect: str) -> Optional[CausalEdge]:
        """获取指定因果边"""
        for edge in self.edges:
            if edge.cause == cause and edge.effect == effect:
                return edge
        return None

    def get_stats(self) -> dict:
        return {
            "edge_count": len(self.edges),
            "intervention_count": len(self.interventions),
            "variable_count": len(self.variables),
            "strong_edges": sum(1 for e in self.edges if e.strength > 0.5),
        }


# =====================================================================
# 符号蒸馏器
# =====================================================================

class SymbolicDistiller:
    """
    符号蒸馏器（J24 接线点）

    包装 PySR（如有）或使用降级回退（多项式拟合+符号回归）。
    将时间序列/因果图数据蒸馏为符号公式。
    """

    def __init__(self):
        self.laws: list[Law] = []
        self.total_distillations: int = 0
        self.total_failures: int = 0
        self.last_distill_time: float = 0.0
        self.law_counter: int = 0
        self._math_safe = {
            "sin": math.sin, "cos": math.cos, "tan": math.tan,
            "log": lambda x: math.log(max(x, 1e-12)),
            "exp": math.exp, "sqrt": lambda x: math.sqrt(max(x, 0)),
            "abs": abs,
        }
        # Step 14b 新增：外部模块引用（惰性注入）
        self._schema_lib = None
        self._semantic_store = None

    def set_schema_lib(self, schema_lib):
        """注入 schema_lib 引用（Step 14b 新增）"""
        self._schema_lib = schema_lib

    def set_semantic_store(self, semantic_store):
        """注入 semantic_store 引用（Step 14b 新增）"""
        self._semantic_store = semantic_store

    def distill(self, series: np.ndarray,
                constraints: dict = None) -> Optional[Law]:
        """
        distill() — 执行符号蒸馏（J24 接线点）

        Step 14b 新增：蒸馏产物写回 schema_lib + semantic_store

        Args:
            series: 输入时间序列或数据点
            constraints: 约束 {target_var, max_complexity, variable_names, ...}

        Returns:
            Law 或 None（蒸馏失败）
        """
        if constraints is None:
            constraints = {}

        if len(series) < MIN_SAMPLES_FOR_DISTILL:
            return None

        self.total_distillations += 1
        self.last_distill_time = time.time()

        target_var = constraints.get("target_var", DEFAULT_VARIABLE)
        max_complexity = constraints.get("max_complexity", FALLBACK_MAX_COMPLEXITY)
        variable_names = constraints.get("variable_names", [DEFAULT_VARIABLE])

        law = None
        if PYSR_AVAILABLE:
            law = self._distill_pysr(series, constraints)
        else:
            law = self._distill_fallback(
                series, target_var, max_complexity, variable_names
            )

        # Step 14b 新增：蒸馏产物写回 schema_lib + semantic_store
        if law is not None and law.validate():
            self._write_law_to_memory(law)

        return law

    def _write_law_to_memory(self, law: Law):
        """Step 14b 新增：蒸馏产物→图式/公式库闭环"""
        if self._schema_lib is not None:
            # 将公式写入 schema_lib 的 dynamics 字段
            schema_id = law.law_id
            # 查找或创建关联图式
            existing = self._schema_lib.get_schema(schema_id)
            if existing is None:
                from .schema_lib import Schema
                schema = Schema(
                    schema_id=schema_id,
                    slots={},
                    relations=[],
                    invariants=[],
                    dynamics=[law.expression],
                    domain="universal",
                    evidence={
                        "instance_count": 1,
                        "first_seen": time.time(),
                        "last_seen": time.time(),
                        "source_domains": ["distill"],
                    },
                    labels={"en": law.expression},
                    c_schema=min(1.0, max(0.05, law.fitness)),
                    status="active",
                    learner_version="distiller_v1",
                )
                self._schema_lib.add_schema(schema)
            else:
                # 更新 dynamics
                if law.expression not in existing.dynamics:
                    existing.dynamics.append(law.expression)
                existing.c_schema = min(1.0, max(0.05, law.fitness))

        if self._semantic_store is not None:
            # 将公式写入 semantic_store.triples
            law_id = law.law_id
            variables = ",".join(law.variables)
            triple_subj = f"distill_law:{law_id}"
            self._semantic_store.add_triple(
                subject=triple_subj,
                predicate="expression",
                obj=law.expression,
                confidence=min(1.0, max(0.05, law.fitness)),
                source="distill",
            )
            self._semantic_store.add_triple(
                subject=triple_subj,
                predicate="variables",
                obj=variables,
                confidence=1.0,
                source="distill",
            )
            self._semantic_store.add_triple(
                subject=triple_subj,
                predicate="mse",
                obj=str(law.mse),
                confidence=1.0,
                source="distill",
            )

    def _distill_fallback(self, series: np.ndarray,
                          target_var: str,
                          max_complexity: int,
                          variable_names: list[str]) -> Optional[Law]:
        """
        降级回退蒸馏（多项式拟合 + 简单符号组合搜索）

        不使用 PySR 时的内置替代方案。
        """
        if len(series) < 3:
            return None

        x_vals = np.arange(len(series), dtype=float)
        y_vals = np.asarray(series, dtype=float)

        # 尝试多种候选表达式
        candidates = self._generate_candidates(x_vals, y_vals, max_complexity)

        if not candidates:
            return None

        # 选择最佳
        candidates.sort(key=lambda c: c[0])  # 按 MSE 升序
        best_mse, best_expr, best_complexity = candidates[0]

        # 计算适应度
        mse_val = best_mse
        complexity_val = best_complexity
        fitness_val = -mse_val - BETA_COMPLEXITY * complexity_val

        # 计算 R²
        ss_res = mse_val * len(y_vals)
        ss_tot = float(np.sum((y_vals - np.mean(y_vals)) ** 2))
        r2 = 1.0 - ss_res / (ss_tot + 1e-12)

        self.law_counter += 1
        law = Law(
            law_id=f"law_{self.law_counter}",
            expression=best_expr,
            variables=variable_names,
            target_var=target_var,
            fitness=fitness_val,
            complexity=complexity_val,
            mse=mse_val,
            r_squared=r2,
            timestamp=time.time(),
            source="fallback_distiller",
        )

        if law.validate():
            self.laws.append(law)
            return law
        else:
            self.total_failures += 1
            return None

    def _generate_candidates(self, x: np.ndarray, y: np.ndarray,
                             max_complexity: int) -> list[tuple]:
        """
        生成候选表达式并评估

        Returns:
            list of (mse, expression_string, complexity)
        """
        candidates = []

        # 1. 线性: y = a*x + b
        if len(x) >= 2:
            A = np.vstack([x, np.ones_like(x)]).T
            coeffs, *_ = np.linalg.lstsq(A, y, rcond=None)
            a, b = coeffs
            y_pred = a * x + b
            mse = float(np.mean((y - y_pred) ** 2))
            expr = f"{a:.6f}*{DEFAULT_VARIABLE} + {b:.6f}"
            candidates.append((mse, expr, 2))

        # 2. 二次: y = a*x² + b*x + c
        if len(x) >= 3:
            A = np.vstack([x ** 2, x, np.ones_like(x)]).T
            coeffs, *_ = np.linalg.lstsq(A, y, rcond=None)
            a, b, c = coeffs
            y_pred = a * x ** 2 + b * x + c
            mse = float(np.mean((y - y_pred) ** 2))
            expr = f"{a:.6f}*{DEFAULT_VARIABLE}**2 + {b:.6f}*{DEFAULT_VARIABLE} + {c:.6f}"
            candidates.append((mse, expr, 3))

        # 3. 三次: y = a*x³ + b*x² + c*x + d (max_complexity >= 4)
        if len(x) >= 4 and max_complexity >= 4:
            A = np.vstack([x ** 3, x ** 2, x, np.ones_like(x)]).T
            coeffs, *_ = np.linalg.lstsq(A, y, rcond=None)
            a, b, c, d = coeffs
            y_pred = a * x ** 3 + b * x ** 2 + c * x + d
            mse = float(np.mean((y - y_pred) ** 2))
            expr = (f"{a:.6f}*{DEFAULT_VARIABLE}**3 + {b:.6f}*{DEFAULT_VARIABLE}**2 + "
                    f"{c:.6f}*{DEFAULT_VARIABLE} + {d:.6f}")
            candidates.append((mse, expr, 4))

        # 4. 指数: y = a*exp(b*x)
        if np.all(y > 0) and len(x) >= 2:
            try:
                log_y = np.log(y)
                A = np.vstack([x, np.ones_like(x)]).T
                coeffs, *_ = np.linalg.lstsq(A, log_y, rcond=None)
                b, log_a = coeffs
                a = math.exp(log_a)
                y_pred = a * np.exp(b * x)
                mse = float(np.mean((y - y_pred) ** 2))
                expr = f"{a:.6f}*exp({b:.6f}*{DEFAULT_VARIABLE})"
                candidates.append((mse, expr, 2))
            except (np.linalg.LinAlgError, OverflowError):
                pass

        # 5. 对数: y = a*log(x) + b
        if np.all(x > 0) and len(x) >= 2:
            try:
                log_x = np.log(x)
                A = np.vstack([log_x, np.ones_like(x)]).T
                coeffs, *_ = np.linalg.lstsq(A, y, rcond=None)
                a, b = coeffs
                y_pred = a * log_x + b
                mse = float(np.mean((y - y_pred) ** 2))
                expr = f"{a:.6f}*log({DEFAULT_VARIABLE}) + {b:.6f}"
                candidates.append((mse, expr, 2))
            except (np.linalg.LinAlgError, ValueError):
                pass

        # 6. 幂律: y = a*x^b
        if np.all(x > 0) and np.all(y > 0) and len(x) >= 2:
            try:
                log_x = np.log(x)
                log_y = np.log(y)
                A = np.vstack([log_x, np.ones_like(log_x)]).T
                coeffs, *_ = np.linalg.lstsq(A, log_y, rcond=None)
                b, log_a = coeffs
                a = math.exp(log_a)
                y_pred = a * x ** b
                mse = float(np.mean((y - y_pred) ** 2))
                expr = f"{a:.6f}*{DEFAULT_VARIABLE}**{b:.6f}"
                candidates.append((mse, expr, 2))
            except (np.linalg.LinAlgError, OverflowError):
                pass

        return candidates

    def _distill_pysr(self, series: np.ndarray,
                      constraints: dict) -> Optional[Law]:
        """
        使用 PySR 进行符号蒸馏

        当 PYSR_AVAILABLE=True 时调用。
        当前为占位实现，返回降级结果。
        """
        # PySR 不可用时回退降级
        target_var = constraints.get("target_var", DEFAULT_VARIABLE)
        max_complexity = constraints.get("max_complexity", FALLBACK_MAX_COMPLEXITY)
        variable_names = constraints.get("variable_names", [DEFAULT_VARIABLE])
        return self._distill_fallback(series, target_var, max_complexity, variable_names)

    def evaluate_law(self, law: Law, variable_bindings: dict) -> float:
        """
        评估定律在给定变量绑定下的数值

        Args:
            law: 定律
            variable_bindings: {变量名: 数值}

        Returns:
            数值结果
        """
        # 构建求值环境
        env = dict(self._math_safe)
        env.update(variable_bindings)
        try:
            tree = ast.parse(law.expression, mode="eval")
            # 编译并求值
            code = compile(tree, "<string>", "eval")
            result = eval(code, {"__builtins__": {}}, env)
            return float(result)
        except Exception:
            return float('nan')

    def get_stats(self) -> dict:
        return {
            "laws_discovered": len(self.laws),
            "total_distillations": self.total_distillations,
            "total_failures": self.total_failures,
            "last_distill_time": self.last_distill_time,
            "pysr_available": PYSR_AVAILABLE,
        }

    def get_laws(self, limit: int = 10) -> list[dict]:
        """返回最近的定律列表（可审计）"""
        return [law.to_dict() for law in self.laws[-limit:]]


# =====================================================================
# 辅助函数
# =====================================================================

def fitness(mse: float, complexity: int, beta: float = BETA_COMPLEXITY) -> float:
    """
    蒸馏适应度（6.2）

    fitness = - (MSE + β · complexity)
    越高越好。
    """
    return -(mse + beta * complexity)


def compute_complexity(expression: str) -> int:
    """计算表达式复杂度（操作符节点数）"""
    try:
        tree = ast.parse(expression, mode="eval")
        # 统计所有节点
        nodes = list(ast.walk(tree))
        # 函数调用和二元操作符计入复杂度
        complexity = 0
        for node in nodes:
            if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Call)):
                complexity += 1
        return max(1, complexity)
    except SyntaxError:
        return 1


# =====================================================================
# 自测
# =====================================================================

def _test():
    """蒸馏器自测"""
    print("\n[TEST] distiller.py -- 符号蒸馏")

    # T1: Law 数据结构
    law = Law("law_test", "x**2 + 3*x + 1", ["x"], "y")
    assert law.law_id == "law_test"
    assert law.validate()
    d = law.to_dict()
    assert d["expression"] == "x**2 + 3*x + 1"

    # T2: Law 非法表达式（语法错误）
    invalid = Law("bad", "x +* y", ["x", "y"], "z")
    assert not invalid.validate()

    # T3: Law 禁止操作
    unsafe = Law("unsafe", "__import__('os')", [], "x")
    assert not unsafe.validate()

    # T4: CausalEdge
    edge = CausalEdge("push", "velocity", 0.85, 10)
    assert edge.cause == "push"
    assert abs(edge.strength - 0.85) < 1e-6

    # T5: CausalGraph
    cg = CausalGraph()
    cg.add_intervention("push", {"velocity": 2.0, "position": 1.0})
    cg.add_intervention("pull", {"velocity": -1.5, "position": -0.5})
    assert len(cg.edges) > 0
    candidates = cg.candidate_laws()
    assert isinstance(candidates, list)

    # T6: SymbolicDistiller
    sd = SymbolicDistiller()
    series = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = sd.distill(series, {"target_var": "y"})
    assert result is not None
    assert len(result.expression) > 0
    assert result.fitness > -1e6

    # T7: evaluate_law
    val = sd.evaluate_law(result, {"x": 2.0})
    assert isinstance(val, (int, float))

    # T8: 无效系列（样本不足）
    short = np.array([1.0])
    none_result = sd.distill(short)
    assert none_result is None

    # T9: fitness
    f = fitness(0.1, 3)
    assert f < 0  # 应为负值

    # T10: compute_complexity
    c = compute_complexity("x**2 + 3*x + 1")
    assert c >= 1

    # T11: get_stats
    stats = sd.get_stats()
    assert "laws_discovered" in stats

    # T12: CausalGraph get_stats
    cg_stats = cg.get_stats()
    assert "edge_count" in cg_stats

    print(f"  [PASS] distiller 自测通过 ({12} checks)")


if __name__ == "__main__":
    _test()