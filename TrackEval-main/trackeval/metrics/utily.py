import ast
import inspect

def extract_metric_names_from_class(cls):
    """
    从类的__init__方法中提取所有列表字面量里的指标名称
    
    参数:
        cls: 要分析的类
        
    返回:
        set: 所有在列表初始化中出现的指标名称
    """
    
    init_source = inspect.getsource(cls.__class__)   # 读取该类别的源码
    tree = ast.parse(init_source)  # 解析为AST语法树
    
    metric_names = set()
    for node in ast.walk(tree):
        # 根节点：类cls的定义
        if isinstance(node, ast.ClassDef):
            # 一层节点：FunctionDef类型节点表示类中的方法，Expr类型节点尚不明确。
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == '__init__':
                    # 二层节点：__init__方法中的所有成员
                    for stmt in item.body:
                        # 该成员为赋值表达式
                        if isinstance(stmt, ast.Assign):
                            # 赋值表达式的右端为列表
                            if isinstance(stmt.value, ast.List):
                                # 列表里的字符串元素(指标名称)保存
                                for element in stmt.value.elts:
                                    if isinstance(element, ast.Str):
                                        metric_names.add(element.s)
                                    elif isinstance(element, ast.Constant) and isinstance(element.value, str):
                                        metric_names.add(element.value)
    return list(metric_names)