#!/usr/bin/env python3
"""依赖关系深度分析"""
import os
import re
from collections import defaultdict

# 扫描所有文件
all_files = []
for root, dirs, files in os.walk('.'):
    dirs[:] = [d for d in dirs if d not in ('venv', '__pycache__', '.git')]
    for f in files:
        if f.endswith('.py') and not f.startswith('test_') and not f.startswith('demo_'):
            all_files.append(os.path.join(root, f))

# 构建导入关系
imports_by_module = {}
imported_by = defaultdict(set)

for filepath in all_files:
    basename = os.path.basename(filepath)
    module_name = basename.replace('.py', '')
    
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            imports = set()
            
            # 匹配 from X import Y 和 import X
            for match in re.finditer(r'^(?:from|import)\s+([\w\.]+)', content, re.MULTILINE):
                imported = match.group(1).split('.')[0]
                # 只记录本地模块
                if any(af.endswith(imported + '.py') for af in all_files):
                    imports.add(imported)
                    imported_by[imported].add(module_name)
            
            imports_by_module[module_name] = imports
    except:
        imports_by_module[module_name] = set()

# 计算指标
print('='*70)
print('依赖关系深度分析')
print('='*70)

print('\n【承重墙模块 - 被依赖次数 >= 5】')
load_bearing = []
sorted_modules = sorted(imported_by.keys(), key=lambda m: -len(imported_by[m]))
for module in sorted_modules:
    count = len(imported_by[module])
    if count >= 5:
        load_bearing.append((module, count))
        dependents = ', '.join(sorted(list(imported_by[module]))[:5])
        if len(imported_by[module]) > 5:
            dependents += f' ... (+{len(imported_by[module])-5} more)'
        print(f'  {module:35} ← {count:2} 个模块依赖')
        print(f'    依赖方: {dependents}')

print(f'\n共 {len(load_bearing)} 个承重墙模块')

print('\n【孤岛模块 - 零导入依赖 + 未被任何模块导入】')
islands = []
for module, imports in sorted(imports_by_module.items()):
    if len(imports) == 0 and len(imported_by.get(module, set())) == 0:
        islands.append(module)
        # 读取文件信息
        filepath = next((f for f in all_files if f.endswith(module + '.py')), None)
        if filepath:
            try:
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    lines = len([l for l in f if l.strip() and not l.strip().startswith('#')])
            except:
                lines = 0
            print(f'  {module:40} {lines:4} 行')

print(f'\n共 {len(islands)} 个孤岛模块 (可能已废弃或仅被动态加载)')

print('\n【单向依赖链 - 可能的功能组】')
# 找出被同一组模块依赖的模块
dependency_groups = defaultdict(set)
for module, dependents in imported_by.items():
    if len(dependents) >= 3:
        key = frozenset(dependents)
        dependency_groups[key].add(module)

sorted_groups = sorted(dependency_groups.items(), key=lambda item: -len(item[1]))
for dependents, modules in sorted_groups:
    if len(modules) >= 2:
        print(f'  {len(dependents)} 个模块共同依赖:')
        print(f'    被依赖: {", ".join(sorted(modules))}')
        print(f'    依赖方: {", ".join(sorted(list(dependents)[:5]))}')
        if len(dependents) > 5:
            print(f'            ... (+{len(dependents)-5} more)')

print('\n【循环依赖检测】')
circular = []
for module_a, imports_a in imports_by_module.items():
    for module_b in imports_a:
        if module_a in imports_by_module.get(module_b, set()):
            pair = tuple(sorted([module_a, module_b]))
            if pair not in circular:
                circular.append(pair)

if circular:
    print('  检测到循环依赖 ⚠️:')
    for a, b in circular:
        print(f'    {a} ⇄ {b}')
else:
    print('  ✓ 未检测到循环依赖')

print('\n【高扇出模块 - 依赖超过10个模块】')
high_fanout = []
sorted_fanout = sorted(imports_by_module.items(), key=lambda item: -len(item[1]))
for module, imports in sorted_fanout:
    if len(imports) >= 10:
        high_fanout.append((module, len(imports)))
        print(f'  {module:40} → {len(imports):2} 个依赖')
        deps = ', '.join(sorted(list(imports))[:5])
        if len(imports) > 5:
            deps += f' ... (+{len(imports)-5} more)'
        print(f'    {deps}')

if not high_fanout:
    print('  ✓ 无高扇出模块 (良好的模块内聚性)')

print('\n' + '='*70)
print('✓ 依赖关系分析完成')
print('='*70)
