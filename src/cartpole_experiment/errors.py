"""框架专用异常。"""


class FrameworkOnlyError(NotImplementedError):
    """表示入口已经定义，但算法或实验实现尚未由接手人员完成。"""


class ContractValidationError(ValueError):
    """表示配置或记录违反了已锁定的数据合同。"""
