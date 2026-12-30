# -*- coding: utf-8 -*-
"""服务层统一异常：携带 HTTP 状态码与机器可读错误码。"""
from __future__ import annotations


class ServiceError(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
