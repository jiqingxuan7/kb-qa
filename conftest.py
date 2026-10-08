# 让 pytest 能 import 项目根目录下的包（core / rag / agents / api ...）
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
